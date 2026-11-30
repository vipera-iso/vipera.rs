//! `vipera serve` — the HTTP surface from `contracts/http-chat.md`.
//!
//! One model, one stepping thread: the engine is not `Sync` (it owns the weights and the KV cache), so
//! exactly one thread calls [`Engine::step`]. Handlers keep the engine lock only long enough to attach
//! their sampler and queue a turn, then wait on a channel; the scheduler batches whatever is queued
//! into one forward pass, which is what makes four concurrent requests one batch rather than four
//! queueing turns. Everything else is the contract's shape: OpenAI-compatible request and response
//! bodies, `text/event-stream` for `stream: true`, the frozen error envelope, `GET /v1/models`,
//! `/health`, `/ready` and `/metrics`. The Ollama, KoboldAI and Responses routes are thin adapters:
//! they reshape a foreign body into one the handlers below already read, then reshape the reply
//! back; they do not add another generation path.
//!
//! No HTTP crate and no JSON crate: a chat endpoint is a request line, headers, one JSON body and one
//! response, and the project keeps its dependency list empty on purpose (`research.md`, R3).
//!
//! The surface is split by job: [`crate::http`] reads a request and writes a response, [`crate::tls`]
//! builds and reloads the TLS configuration, [`crate::handler`] turns a JSON body into a turn and a
//! turn into frames, and this module owns the process — the flags, the model load, the scheduler, the
//! connection loop, auth and metrics.
//!
//! What Phase 1 does not do, stated here rather than implied: request bodies must be `Content-Length`
//! framed (chunked bodies are refused with `invalid_request`). Requests carry a per-key (or, without a key, per peer) budget of 600 a
//! minute by default (`429` + `Retry-After` when exceeded); `--rate-limit N` changes the budget and
//! `--rate-limit 0` turns it off. Without a key every `authorization` value is caller-chosen, so it
//! cannot name a client. At most [`MAX_CONNECTIONS`] connections are served at once; past that the
//! server answers `503` instead of spawning another thread.

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use vipera_backend_cpu::CpuBackend;
use vipera_core::gguf::GgufFile;
use vipera_core::planner::KvCacheType;
use vipera_core::window::attention_window;
use vipera_core::{PlacementPlan, PlanRequest, SystemProbe, plan};
use vipera_errors::ViperaError;
use vipera_runtime::pipeline::ForwardPass;
use vipera_runtime::{
    DEFAULT_TOKENS_PER_BLOCK, Engine, EngineConfig, Generation, KvCache, KvConfig, SequenceState,
    StepReport,
};
use vipera_sampler::SamplerConfig;
use vipera_tokenizer::Tokenizer;
use vipera_traits::HardwareProbe;

use crate::handler::{chat, completions};
use crate::http::{
    Incoming, Request, Transport, read_request, respond, respond_error, respond_error_retry,
    respond_preflight,
};
use crate::json::{Json, quote, stringify};
use crate::tls::TlsSource;

pub use crate::tls::tls_config;

/// Connections that may be open at once. Each one owns a thread and up to [`MAX_BODY_BYTES`] raw
/// plus a parsed tree bounded by `json::MAX_NODES`, so this is a memory bound rather than a
/// concurrency target.
const MAX_CONNECTIONS: usize = 64;

/// Bytes kept free beyond the model file when deciding whether it can be read into memory at all.
const LOAD_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// Clients the rate limiter tracks at once. Beyond this the map is pruned, then its oldest bucket is
/// dropped: an unbounded map is a memory leak with a network trigger.
const MAX_BUCKETS: usize = 4096;

/// OpenAI accepts at most four stop sequences per request.
pub(crate) const MAX_STOP_SEQUENCES: usize = 4;

/// The engine batches at most four turns, so that is the ceiling for `n`.
pub(crate) const MAX_CHOICES: usize = 4;

/// Requests per minute per key (or, without a key, per peer address) unless `--rate-limit` says
/// otherwise. One conversation streams well under this; the budget is there so a runaway client
/// cannot pin the machine, and `--rate-limit 0` turns it off for a trusted box.
const DEFAULT_RATE_LIMIT: u32 = 600;

/// Run `vipera serve`: parse `args`, load the model, and serve until a signal arrives.
///
/// `args` are the flags after the subcommand. Returns the process exit code, which is `0` after a
/// clean shutdown; a bad flag or a model that fails to load comes back as the error instead.
pub fn command(args: &[String]) -> Result<u8, ViperaError> {
    let mut path: Option<&str> = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 8080;
    let mut api_key: Option<String> = None;
    let mut model_id: Option<String> = None;
    let mut ctx: Option<u64> = None;
    let mut kv_type = KvCacheType::F16;
    let mut rate_limit: Option<u32> = Some(DEFAULT_RATE_LIMIT);
    let mut tls_cert: Option<&str> = None;
    let mut tls_key: Option<&str> = None;
    #[cfg(feature = "acme")]
    let mut acme_domain: Option<String> = None;
    #[cfg(feature = "acme")]
    let mut acme_contact: Option<String> = None;
    #[cfg(feature = "acme")]
    let mut acme_directory = "https://acme-v02.api.letsencrypt.org/directory".to_owned();
    #[cfg(feature = "acme")]
    let mut acme_http_address = "0.0.0.0:80".to_owned();

    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--host" => {
                host = next_value(args, index, "--host")?.to_owned();
                index += 1;
            }
            "--port" => {
                port = next_number(args, index, "--port")?;
                index += 1;
            }
            "--api-key" => {
                api_key = Some(next_value(args, index, "--api-key")?.to_owned());
                index += 1;
            }
            "--model-id" => {
                model_id = Some(next_value(args, index, "--model-id")?.to_owned());
                index += 1;
            }
            "--ctx" => {
                ctx = Some(next_number(args, index, "--ctx")?);
                index += 1;
            }
            "--kv-type" => {
                kv_type = KvCacheType::parse(next_value(args, index, "--kv-type")?)?;
                index += 1;
            }
            "--tls-cert" => {
                tls_cert = Some(next_value(args, index, "--tls-cert")?);
                index += 1;
            }
            "--tls-key" => {
                tls_key = Some(next_value(args, index, "--tls-key")?);
                index += 1;
            }
            "--rate-limit" => {
                // Zero is the documented way to say "no budget"; the default is `DEFAULT_RATE_LIMIT`.
                rate_limit = budget_from_flag(next_number(args, index, "--rate-limit")?);
                index += 1;
            }
            #[cfg(feature = "acme")]
            "--acme-domain" => {
                acme_domain = Some(next_value(args, index, "--acme-domain")?.to_owned());
                index += 1;
            }
            #[cfg(feature = "acme")]
            "--acme-contact" => {
                acme_contact = Some(next_value(args, index, "--acme-contact")?.to_owned());
                index += 1;
            }
            #[cfg(feature = "acme")]
            "--acme-directory" => {
                acme_directory = next_value(args, index, "--acme-directory")?.to_owned();
                index += 1;
            }
            #[cfg(feature = "acme")]
            "--acme-http-address" => {
                acme_http_address = next_value(args, index, "--acme-http-address")?.to_owned();
                index += 1;
            }
            flag if flag.starts_with('-') => {
                return Err(ViperaError::usage(format!(
                    "unknown flag \"{flag}\" for serve"
                )));
            }
            other => {
                if path.is_some() {
                    return Err(ViperaError::usage(format!(
                        "unexpected extra argument \"{other}\""
                    )));
                }
                path = Some(other);
            }
        }
        index += 1;
    }

    let path = path.ok_or_else(|| ViperaError::usage("serve needs a model path"))?;
    let model_id = model_id.unwrap_or_else(|| default_model_id(path));

    // `--acme-domain` turns the `--tls-cert`/`--tls-key` pair into files this process writes and
    // then keeps current; the challenge listener has to come up before TLS can, and on a first
    // issuance there is nothing to serve until the CA has answered.
    #[cfg(feature = "acme")]
    if let Some(domain) = acme_domain {
        let (Some(cert), Some(key)) = (tls_cert, tls_key) else {
            return Err(ViperaError::usage(
                "--acme-domain needs --tls-cert and --tls-key: they name the files the certificate \
                 is written to",
            ));
        };
        crate::acme::spawn(
            crate::acme::Options {
                domain,
                contact: acme_contact,
                directory: acme_directory,
                http_address: acme_http_address,
                // `vipera serve` talks to a CA the platform already trusts; the test suite is the
                // only caller that names another root.
                root_cert: None,
            },
            std::path::Path::new(cert),
            std::path::Path::new(key),
        )?;
        if !std::path::Path::new(cert).is_file() || !std::path::Path::new(key).is_file() {
            crate::acme::wait_for_certificate(
                std::path::Path::new(cert),
                std::path::Path::new(key),
                std::time::Duration::from_secs(120),
            )?;
        }
    }

    let tls = match (tls_cert, tls_key) {
        (None, None) => None,
        (Some(_), None) => {
            return Err(ViperaError::usage("--tls-cert needs --tls-key"));
        }
        (None, Some(_)) => {
            return Err(ViperaError::usage("--tls-key needs --tls-cert"));
        }
        (Some(cert), Some(key)) => {
            let source = TlsSource::new(cert, key).map_err(|error| {
                ViperaError::invalid_argument(format!("TLS is not usable: {error}"))
            })?;
            Some(Arc::new(source))
        }
    };

    let served = Arc::new(Served::load(
        path,
        model_id,
        api_key.clone(),
        ctx,
        kv_type,
        rate_limit,
        tls,
    )?);
    let listener = TcpListener::bind((host.as_str(), port)).map_err(|error| {
        ViperaError::invalid_argument(format!("cannot bind {host}:{port}: {error}"))
    })?;
    let address = listener
        .local_addr()
        .map_err(|error| ViperaError::internal(format!("bound socket has no address: {error}")))?;
    // A model exposed beyond loopback without a key is an open door; refuse instead of warning.
    // Decide from the *bound* address, not the requested hostname: a name that
    // resolves to a non-loopback address must not bypass the key requirement.
    if !address.ip().is_loopback() && served.api_key.is_none() {
        return Err(ViperaError::usage(
            "binding serve to a non-loopback address needs --api-key",
        ));
    }
    {
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        // Ignore a closed pipe here: the server should keep serving.
        let scheme = if served.tls.is_some() {
            "https"
        } else {
            "http"
        };
        let _ = writeln!(
            out,
            "vipera: serving {} as \"{}\" on {scheme}://{address}",
            path, served.model
        );
        let _ = out.flush();
    }

    let connections = Arc::new(ConnectionBudget::new(MAX_CONNECTIONS));
    for incoming in listener.incoming() {
        match incoming {
            Ok(mut stream) => {
                let Some(slot) = connections.try_acquire() else {
                    // Refuse instead of spawning a thread the box cannot back with memory.
                    let _ = respond_error(
                        &mut stream,
                        503,
                        "overloaded",
                        "too many concurrent connections",
                    );
                    continue;
                };
                // A renewed certificate is a file write, not a restart: pick it up here, where
                // the socket is still ours and no request is in flight.
                if let Some(tls) = &served.tls
                    && tls.refresh()
                {
                    eprintln!("vipera: reloaded the TLS certificate");
                }
                // Small replies and streamed tokens: Nagle would hold them back.
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
                let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
                let served = Arc::clone(&served);
                match std::thread::Builder::new().spawn(move || {
                    // The slot lives as long as the connection's thread and frees itself on exit.
                    let _slot = slot;
                    if let Err(error) = handle(&served, stream) {
                        eprintln!("vipera: connection ended: {error}");
                    }
                }) {
                    Ok(_) => {}
                    Err(error) => eprintln!("vipera: cannot spawn connection thread: {error}"),
                }
            }
            Err(error) => eprintln!("vipera: accept failed: {error}"),
        }
    }
    Ok(0)
}

fn default_model_id(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("local")
        .to_owned()
}

/// The budget a `--rate-limit` value asks for: zero turns the budget off, anything else sets it.
fn budget_from_flag(limit: u32) -> Option<u32> {
    (limit > 0).then_some(limit)
}

fn next_value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str, ViperaError> {
    args.get(index + 1)
        .map(String::as_str)
        .ok_or_else(|| ViperaError::usage(format!("{flag} needs a value")))
}

fn resolve_model_path(path: &str) -> Result<String, ViperaError> {
    let candidate = std::path::Path::new(path);
    if !candidate.is_dir() {
        return Ok(path.to_owned());
    }
    let mut found = Vec::new();
    let entries = std::fs::read_dir(candidate).map_err(|error| {
        ViperaError::internal(format!("cannot list model directory \"{path}\": {error}"))
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            ViperaError::internal(format!("cannot read model directory \"{path}\": {error}"))
        })?;
        let entry_path = entry.path();
        if entry_path.is_file()
            && entry_path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            found.push(entry_path.to_string_lossy().into_owned());
        }
    }
    match found.len() {
        1 => Ok(found.into_iter().next().ok_or_else(|| {
            ViperaError::usage(format!(
                "directory \"{path}\" has no .gguf file after listing"
            ))
        })?),
        0 => Err(ViperaError::usage(format!(
            "directory \"{path}\" contains no .gguf file; pass a model file directly"
        ))),
        many => Err(ViperaError::usage(format!(
            "directory \"{path}\" contains {many} .gguf files; pass one model file directly"
        ))),
    }
}

/// Refuse a model file that cannot be held in RAM, before the read allocates it.
///
/// The planner can only answer after the header is parsed, and by then the bytes are already
/// resident. This check runs on the file length alone, so an oversized model is a usage error
/// instead of an OOM kill.
fn check_file_fits(file_bytes: u64, ram_total_bytes: u64) -> Result<(), ViperaError> {
    if file_bytes.saturating_add(LOAD_RESERVE_BYTES) > ram_total_bytes {
        return Err(ViperaError::infeasible(format!(
            "the model file is {file_bytes} bytes and this machine has {ram_total_bytes} bytes of RAM; \
             it cannot be read into memory"
        )));
    }
    Ok(())
}

/// Refuse a placement the planner calls infeasible, quoting the reasons it gave.
fn check_placement(placement: &PlacementPlan) -> Result<(), ViperaError> {
    if placement.feasible {
        return Ok(());
    }
    let reasons: Vec<&str> = placement
        .violations
        .iter()
        .map(|violation| violation.message.as_str())
        .collect();
    Err(ViperaError::infeasible(reasons.join("; ")))
}

fn next_number<T: std::str::FromStr>(
    args: &[String],
    index: usize,
    flag: &str,
) -> Result<T, ViperaError> {
    let raw = next_value(args, index, flag)?;
    raw.parse::<T>()
        .map_err(|_| ViperaError::usage(format!("{flag} needs a number, got \"{raw}\"")))
}

/// What a rate limit counts against.
///
/// With a configured key, the key is the identity: it is the only value authentication accepts. With
/// no key, the caller chooses the `authorization` value freely, so the peer address is the identity —
/// keying on an unauthenticated bearer would hand out a new bucket per request and grow the map
/// without bound.
fn rate_limit_client(api_key: Option<&str>, request: &Request, peer: &str) -> String {
    if api_key.is_some()
        && let Some(key) = request
            .header("authorization")
            .and_then(|value| value.strip_prefix("Bearer "))
    {
        let key = key.trim();
        if !key.is_empty() {
            return key.to_owned();
        }
    }
    peer.to_owned()
}

/// Counts open connections and refuses past its limit.
///
/// Every accepted socket owns a thread and can buffer [`MAX_BODY_BYTES`] of request, so an unbounded
/// accept loop is an unbounded allocation with a network trigger.
pub(crate) struct ConnectionBudget {
    limit: usize,
    active: AtomicUsize,
}

impl ConnectionBudget {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit,
            active: AtomicUsize::new(0),
        }
    }

    /// Take a slot, or `None` when every slot is busy. The slot returns its count when dropped.
    pub(crate) fn try_acquire(self: &Arc<Self>) -> Option<ConnectionSlot> {
        let mut active = self.active.load(Ordering::Relaxed);
        loop {
            if active >= self.limit {
                return None;
            }
            match self.active.compare_exchange_weak(
                active,
                active + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(ConnectionSlot {
                        budget: Arc::clone(self),
                    });
                }
                Err(current) => active = current,
            }
        }
    }
}

/// One connection's slot in a [`ConnectionBudget`].
pub(crate) struct ConnectionSlot {
    budget: Arc<ConnectionBudget>,
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.budget.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Token bucket per client, shared across handler threads.
pub(crate) struct RateLimiter {
    per_minute: f64,
    buckets: Mutex<HashMap<String, (f64, Instant)>>,
}

impl RateLimiter {
    fn new(per_minute: u32) -> Self {
        Self {
            per_minute: per_minute as f64,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    fn allow(&self, client: &str) -> Result<(), u64> {
        self.allow_at(client, Instant::now())
    }

    fn allow_at(&self, client: &str, now: Instant) -> Result<(), u64> {
        let mut buckets = match self.buckets.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !buckets.contains_key(client) && buckets.len() >= MAX_BUCKETS {
            // Drop buckets that have already refilled; if the map is still full every client is
            // active, so evict the least recently seen one.
            buckets.retain(|_, (_, last)| {
                now.saturating_duration_since(*last) < Duration::from_secs(60)
            });
            if buckets.len() >= MAX_BUCKETS
                && let Some(oldest) = buckets
                    .iter()
                    .min_by_key(|(_, (_, last))| *last)
                    .map(|(key, _)| key.clone())
            {
                buckets.remove(&oldest);
            }
        }
        let entry = buckets
            .entry(client.to_owned())
            .or_insert((self.per_minute, now));
        let elapsed = now.duration_since(entry.1).as_secs_f64();
        entry.0 = (entry.0 + elapsed * self.per_minute / 60.0).min(self.per_minute);
        entry.1 = now;
        if entry.0 >= 1.0 {
            entry.0 -= 1.0;
            Ok(())
        } else {
            let retry = ((1.0 - entry.0) * 60.0 / self.per_minute).ceil() as u64;
            Err(retry.max(1))
        }
    }
}

/// The loaded model plus everything the handlers share.
pub(crate) struct Served {
    pub(crate) engine: Arc<Mutex<Engine<CpuBackend>>>,
    pub(crate) router: Arc<Router>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) model: String,
    pub(crate) context_length: usize,
    pub(crate) api_key: Option<String>,
    pub(crate) rate_limit: Option<Arc<RateLimiter>>,
    pub(crate) metrics: Arc<Mutex<Metrics>>,
    /// `None` serves plain HTTP. `Some` completes a TLS handshake before reading the request, with
    /// the certificate and key `--tls-cert` / `--tls-key` named, re-read when they change.
    tls: Option<Arc<TlsSource>>,
}

impl Served {
    fn load(
        path: &str,
        model: String,
        api_key: Option<String>,
        ctx: Option<u64>,
        kv_type: KvCacheType,
        rate_limit: Option<u32>,
        tls: Option<Arc<TlsSource>>,
    ) -> Result<Served, ViperaError> {
        let path = resolve_model_path(path)?;
        // This build has no device backend, so plan the placement this process will actually run:
        // the same profile `verify --cpu` uses. Planning after the read would be too late for a file
        // the machine cannot hold, so the length is checked first.
        let mut hardware = SystemProbe::new().profile();
        hardware.devices.clear();
        let file_bytes = std::fs::metadata(&path)?.len();
        check_file_fits(file_bytes, hardware.ram_total_bytes)?;

        let bytes = std::fs::read(&path)?;
        let file = GgufFile::parse(&bytes)?;
        let limit = file.describe().context_limit.unwrap_or(2048);
        let context_length = ctx.unwrap_or(limit.min(2048));
        // The window makes the shapes past it unreachable, so the plan and the cache both pay for
        // the sinks and the window instead of the whole context. One ring per sequence, because up
        // to `max_batch` sequences are live at once.
        let window = attention_window();
        let sequences = 4;
        let placement = plan(
            &file,
            &hardware,
            &PlanRequest {
                ctx: context_length,
                kv_type,
                batch_size: if window.is_some() { sequences } else { 1 },
                window,
            },
        )?;
        check_placement(&placement)?;

        let tokenizer = Tokenizer::from_gguf(&file)?;
        let backend = CpuBackend::from_bytes(bytes, &file)?;
        let config = backend.config();

        let bytes_per_token = config.kv_bytes_per_token_for(kv_type).ok_or_else(|| {
            ViperaError::unsupported(format!(
                "this model cannot store its KV cache as {}",
                kv_type.as_str()
            ))
        })?;
        let kv = KvCache::new(KvConfig::for_run(
            bytes_per_token,
            DEFAULT_TOKENS_PER_BLOCK,
            context_length,
            window.map(|window| (window.tokens, window.sinks)),
            sequences,
        )?)?;

        let mut eos = Vec::new();
        for marker in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            if let Some(id) = tokenizer.token_id(marker)
                && !eos.contains(&id)
            {
                eos.push(id);
            }
        }
        let mut engine = Engine::new(
            kv,
            backend,
            EngineConfig {
                // The scheduler filters stop tokens out of the batch before it posts them, so it
                // needs its own copy.
                eos: eos.clone(),
                sampler: SamplerConfig {
                    temperature: 0.7,
                    ..SamplerConfig::default()
                },
                recent_window: 128,
                max_batch: 4,
                // A turn only speculates when it is the only one decoding; with company the batch
                // keeps the weight read shared.
                speculative: true,
            },
        );
        // A chat client resends the whole conversation each turn, so most of a request's prompt is
        // the previous request's. The server keeps finished prompts' KV and copies the shared
        // prefix instead of recomputing it. `VIPERA_PREFIX_CACHE=0` turns it off.
        engine.set_prefix_cache(vipera_runtime::engine::prefix_cache_enabled(true));

        let engine = Arc::new(Mutex::new(engine));
        let router = Arc::new(Router::new());
        let metrics = Arc::new(Mutex::new(Metrics::default()));
        {
            let engine = Arc::clone(&engine);
            let router = Arc::clone(&router);
            let metrics = Arc::clone(&metrics);
            std::thread::spawn(move || schedule(engine, router, eos, metrics));
        }

        Ok(Served {
            engine,
            router,
            tokenizer,
            model,
            context_length: usize::try_from(context_length).unwrap_or(usize::MAX),
            api_key,
            rate_limit: rate_limit.map(|limit| Arc::new(RateLimiter::new(limit))),
            metrics,
            tls,
        })
    }
}

/// Per-turn event queue bound. A streaming handler that stops draining (a slow or vanished client
/// blocked in a socket write) fills it; `try_send` then cancels the turn instead of queueing
/// tokens without limit. Non-streaming routes are fed no tokens, so one slot suffices for them.
pub(crate) const EVENT_QUEUE_CAPACITY: usize = 64;

/// One registered turn: where its events go, and whether it wants per-token events.
struct Route {
    sender: mpsc::SyncSender<Event>,
    streaming: bool,
}

/// What a handler receives from the scheduler: one token, the end of its turn, or a failure.
pub(crate) enum Event {
    Token {
        token: u32,
        logprob: Option<f32>,
        top_logprobs: Vec<(u32, f32)>,
    },
    Finished(Box<Generation>),
    Failed(String),
}

/// Hand-off between request handlers and the one thread that steps the engine.
///
/// The engine is not `Sync` (it owns the weights and the KV cache), so exactly one thread touches it.
/// A handler takes the engine lock only to attach its sampler and queue its turn, then waits on its
/// own channel; the scheduler batches whatever is queued into one forward pass and posts each token
/// to the handler that owns it.
pub(crate) struct Router {
    routes: Mutex<HashMap<u64, Route>>,
    /// Whether a turn was queued since the scheduler last looked.
    pending: Mutex<bool>,
    wake: Condvar,
    /// Handlers waiting for the engine lock to queue a new turn. The scheduler yields the engine
    /// while this is above zero: `std::sync::Mutex` is unfair, and a scheduler that reacquires it
    /// at once can keep a new request out for a whole prompt.
    pub(crate) admitting: AtomicUsize,
}

impl Router {
    fn new() -> Router {
        Router {
            routes: Mutex::new(HashMap::new()),
            pending: Mutex::new(false),
            wake: Condvar::new(),
            admitting: AtomicUsize::new(0),
        }
    }

    /// Note that a handler is about to queue a turn, and undo it when done.
    pub(crate) fn admitting(&self) -> AdmitGuard<'_> {
        self.admitting.fetch_add(1, Ordering::SeqCst);
        AdmitGuard { router: self }
    }

    /// Whether a handler is waiting to queue a turn right now.
    fn someone_is_admitting(&self) -> bool {
        self.admitting.load(Ordering::SeqCst) > 0
    }

    /// Point `sequence`'s tokens at `sender`. Called before the turn is queued, so a step can never
    /// draw a token for a sequence nobody is listening to. `streaming` routes also receive every
    /// `Event::Token`; non-streaming routes only need the terminal event, so they are not fed
    /// tokens that would fill a bounded queue.
    pub(crate) fn register(&self, sequence: u64, sender: mpsc::SyncSender<Event>, streaming: bool) {
        if let Ok(mut routes) = self.routes.lock() {
            routes.insert(sequence, Route { sender, streaming });
        }
    }

    /// Drop a route: the handler already has its generation, or the client is gone.
    pub(crate) fn unregister(&self, sequence: u64) {
        if let Ok(mut routes) = self.routes.lock() {
            routes.remove(&sequence);
        }
    }

    /// Tell the scheduler that a turn was queued.
    pub(crate) fn wake(&self) {
        if let Ok(mut pending) = self.pending.lock() {
            *pending = true;
        }
        self.wake.notify_one();
    }

    /// Block until a turn is queued. The flag is checked under the lock, so a queue that fills
    /// between stepping and waiting cannot be missed.
    fn wait_for_work(&self) {
        let mut pending = match self.pending.lock() {
            Ok(pending) => pending,
            Err(poisoned) => poisoned.into_inner(),
        };
        while !*pending {
            pending = match self.wake.wait(pending) {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        *pending = false;
    }

    /// Post the step's tokens and finished turns to their handlers. A finished turn's route is
    /// removed here, because nothing more will arrive for it. Returns the sequences to cancel on
    /// the engine: a route whose bounded queue is full (the handler is not draining: slow or gone
    /// client) or whose handler has dropped its receiver. The caller cancels them once the engine
    /// lock is free; cancelling is idempotent, and a handler seeing its route vanish treats it as
    /// gone.
    fn dispatch(&self, report: StepReport, eos: &[u32]) -> Vec<u64> {
        let mut cancel = Vec::new();
        let Ok(mut routes) = self.routes.lock() else {
            return cancel;
        };
        for step in report.tokens {
            if eos.contains(&step.token) {
                continue;
            }
            // `try_send` + cancel-on-full: backpressure stops the scheduler queueing tokens for a
            // handler that is not keeping up, instead of growing memory and generation work.
            let sender = routes
                .get(&step.sequence)
                .filter(|route| route.streaming)
                .map(|route| route.sender.clone());
            if let Some(sender) = sender {
                let event = Event::Token {
                    token: step.token,
                    logprob: step.logprob,
                    top_logprobs: step.top_logprobs,
                };
                if sender.try_send(event).is_err() {
                    routes.remove(&step.sequence);
                    cancel.push(step.sequence);
                }
            }
        }
        for generation in report.finished {
            let sequence = generation.sequence_id;
            if let Some(route) = routes.remove(&sequence)
                && route
                    .sender
                    .try_send(Event::Finished(Box::new(generation)))
                    .is_err()
            {
                cancel.push(sequence);
            }
        }
        for (sequence, message) in report.failed {
            if let Some(route) = routes.remove(&sequence)
                && route.sender.try_send(Event::Failed(message)).is_err()
            {
                cancel.push(sequence);
            }
        }
        cancel
    }

    /// Fail every waiting handler: a step that returned an error left no tokens to hand out.
    fn fail(&self, message: &str) {
        let Ok(mut routes) = self.routes.lock() else {
            return;
        };
        for (_, route) in routes.drain() {
            let _ = route.sender.try_send(Event::Failed(message.to_owned()));
        }
    }
}

/// Keeps the router's "a handler is waiting to queue" count honest while one does.
pub(crate) struct AdmitGuard<'a> {
    router: &'a Router,
}

impl Drop for AdmitGuard<'_> {
    fn drop(&mut self) {
        self.router.admitting.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Which phase a step's wall time belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepPhase {
    Prompt,
    Decode,
}

/// Sequence state before a step. The handler holds the engine lock while it registers a route, and
/// the scheduler holds it across this snapshot and the step, so every turn the step can see is here.
fn step_before<F: ForwardPass>(
    engine: &Engine<F>,
    router: &Router,
) -> Vec<(u64, SequenceState, usize)> {
    let ids: Vec<u64> = router
        .routes
        .lock()
        .map(|routes| routes.keys().copied().collect())
        .unwrap_or_default();
    ids.into_iter()
        .filter_map(|id| {
            engine
                .sequence(id)
                .map(|sequence| (id, sequence.state(), sequence.processed()))
        })
        .collect()
}

/// Charge a step to the work it actually did: a prompt chunk advances `processed`, while a token
/// draw is decode work even though the engine leaves the sequence in `Prefill` until that draw
/// happens. A sequence already in `Decode` is decode work too. A mixed batch shares one forward
/// pass, so neither phase is charged rather than inventing a split the engine does not report.
fn step_work<F: ForwardPass>(
    engine: &Engine<F>,
    before: &[(u64, SequenceState, usize)],
    drawn: usize,
    elapsed: Duration,
) -> (Option<StepPhase>, u64, u64, Duration) {
    let mut prompt_tokens = 0;
    let mut prefill = false;
    // The engine's `Sample` phase is private; the observable signal is a token drawn this step.
    let mut decode = drawn > 0;
    for (id, state, processed) in before {
        let Some(sequence) = engine.sequence(*id) else {
            continue;
        };
        match state {
            SequenceState::Admitted | SequenceState::Prefill => {
                let now = sequence.processed();
                if now > *processed {
                    prompt_tokens += (now - *processed) as u64;
                    prefill = true;
                }
            }
            SequenceState::Decode => decode = true,
            SequenceState::Finished | SequenceState::Cancelled | SequenceState::Failed => {}
        }
    }
    let phase = match (prefill, decode) {
        (true, false) => Some(StepPhase::Prompt),
        (false, true) => Some(StepPhase::Decode),
        _ => None,
    };
    let decode_tokens = if phase == Some(StepPhase::Decode) {
        drawn as u64
    } else {
        0
    };
    (phase, prompt_tokens, decode_tokens, elapsed)
}

/// The allocator's own wording for a cache it cannot grow. `Engine::step` turns a failed
/// `KvCache::reserve` into a `(sequence, message)` entry in `StepReport::failed`, so the counter has
/// to read that message rather than guess from the number of failures.
fn is_oom_message(message: &str) -> bool {
    message.contains("KV cache is full:") || message.contains("KV blocks but the cache has")
}

/// A step-level `Infeasible` error is a KV allocation refusal that escaped per-sequence recovery.
fn is_oom(error: &ViperaError) -> bool {
    matches!(error, ViperaError::Infeasible { .. }) && is_oom_message(&error.to_string())
}

/// Count each KV allocation refusal a step reported against the sequence that asked for it.
fn record_failed_ooms(metrics: &Mutex<Metrics>, failed: &[(u64, String)]) {
    let count = failed
        .iter()
        .filter(|(_, message)| is_oom_message(message))
        .count();
    if count > 0
        && let Ok(mut counters) = metrics.lock()
    {
        for _ in 0..count {
            counters.record_oom();
        }
    }
}

/// Fail the handlers waiting on a step that errored, and count a KV allocation refusal once.
fn record_step_failure(router: &Router, metrics: &Mutex<Metrics>, error: &ViperaError) {
    if is_oom(error)
        && let Ok(mut counters) = metrics.lock()
    {
        counters.record_oom();
    }
    router.fail(&error.to_string());
}

/// Step the engine while turns are queued, and post each token to the handler that asked for it.
///
/// One step is one forward pass over every turn the engine can batch (up to `max_batch`), so four
/// concurrent requests share one read of the weights. When nothing is queued the thread sleeps on
/// [`Router::wake`] instead of spinning.
fn schedule(
    engine: Arc<Mutex<Engine<CpuBackend>>>,
    router: Arc<Router>,
    eos: Vec<u32>,
    metrics: Arc<Mutex<Metrics>>,
) {
    loop {
        router.wait_for_work();
        loop {
            let (report, measured) = {
                // Recover a poisoned lock like Router::wait_for_work does, instead of
                // abandoning the scheduler forever (handlers would block indefinitely).
                let mut engine = match engine.lock() {
                    Ok(engine) => engine,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if !engine.has_work() {
                    break;
                }
                let before = step_before(&engine, &router);
                let started = Instant::now();
                let report = engine.step();
                let elapsed = started.elapsed();
                let measured = match &report {
                    Ok(report) => Some(step_work(&engine, &before, report.tokens.len(), elapsed)),
                    Err(_) => None,
                };
                (report, measured)
            };
            if let Some((phase, prompt_tokens, decode_tokens, elapsed)) = measured
                && let Ok(mut counters) = metrics.lock()
            {
                counters.record_step(phase, prompt_tokens, decode_tokens, elapsed);
            }
            match report {
                Ok(report) => {
                    record_failed_ooms(&metrics, &report.failed);
                    let cancel = router.dispatch(report, &eos);
                    if !cancel.is_empty() {
                        // The engine lock was released for `dispatch`; cancel backpressured or
                        // vanished turns at a step boundary. `cancel` is idempotent, so a handler
                        // already unwinding on the same sequence is harmless.
                        let mut engine = match engine.lock() {
                            Ok(engine) => engine,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        for sequence in cancel {
                            let _ = engine.cancel(sequence);
                        }
                    }
                }
                // The failed pass took its entries with it; the handlers still waiting are told, and
                // the scheduler goes back to sleep until new work arrives.
                Err(error) => {
                    record_step_failure(&router, &metrics, &error);
                    break;
                }
            }
            // The lock is free again, but a handler that wants to queue a turn may be waiting on it.
            // Pause for a moment so it can attach: a prefill chunk takes hundreds of milliseconds,
            // and a starving admit would wait out the whole prompt instead of one chunk.
            if router.someone_is_admitting() {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
    }
}

fn handle(served: &Served, mut stream: TcpStream) -> std::io::Result<()> {
    let peer = stream
        .peer_addr()
        .map(|addr| addr.ip().to_string())
        .unwrap_or_else(|_| "unknown".to_owned());
    if let Some(source) = &served.tls {
        let connection =
            rustls::ServerConnection::new(source.config().map_err(std::io::Error::other)?)
                .map_err(|error| std::io::Error::other(format!("TLS: {error}")))?;
        let mut tls = rustls::StreamOwned::new(connection, stream);
        let result = serve_connection(served, &mut tls, &peer);
        // `Connection: close` is the contract here, and over TLS that means close_notify before
        // the socket goes: a client that reads to the end treats a bare EOF as a truncated
        // response, not as the end of one. curl tolerates it; rustls' own client does not.
        tls.conn.send_close_notify();
        let _ = tls.flush();
        return result;
    }
    serve_connection(served, &mut stream, &peer)
}

fn serve_connection(
    served: &Served,
    stream: &mut dyn Transport,
    peer: &str,
) -> std::io::Result<()> {
    let started = Instant::now();
    let (method, path, status) = match read_request(stream)? {
        Incoming::Closed => return Ok(()),
        // A refusal is a response too. Without this arm a body that was too large, or a header
        // block that never ended, would be answered and then leave no trace in the log or on
        // `/metrics`, which is exactly what an operator needs when the server is being flooded.
        Incoming::Rejected { status } => (String::new(), String::new(), status),
        Incoming::Request(request) => {
            let status = route(served, stream, &request, started, peer)?;
            (request.method, request.path, status)
        }
    };
    let endpoint = endpoint_name(&path);
    if let Ok(mut metrics) = served.metrics.lock() {
        metrics.record(endpoint, status, started.elapsed().as_secs_f64());
    }
    // One line per request, in the same JSON-event shape `vipera generate` writes, so a log
    // collector reads both the same way. `VIPERA_ACCESS_LOG=0` silences it.
    if access_log_enabled() {
        eprintln!(
            "{{\"event\":\"request\",\"peer\":{},\"method\":{},\"path\":{},\"status\":{status},\"micros\":{}}}",
            quote(peer),
            quote(&method),
            quote(&path),
            started.elapsed().as_micros()
        );
    }
    Ok(())
}

/// Whether each request writes one line to stderr. On by default; `0`, `false`, `off` or `no`
/// silences it for a host that would rather have nothing between it and its log files.
fn access_log_enabled() -> bool {
    access_log_enabled_for(std::env::var("VIPERA_ACCESS_LOG").ok().as_deref())
}

/// [`access_log_enabled`] against a given value, so the rule can be tested without the process
/// environment.
fn access_log_enabled_for(value: Option<&str>) -> bool {
    value.is_none_or(|value| {
        let value = value.trim().to_ascii_lowercase();
        !matches!(value.as_str(), "0" | "false" | "off" | "no")
    })
}

fn route(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
    started: Instant,
    peer: &str,
) -> std::io::Result<u16> {
    // A preflight carries no credentials, so it has to be answered before authentication. It also
    // must not consume the rate limit: one user action would otherwise spend two requests.
    if request.method == "OPTIONS" {
        respond_preflight(stream)?;
        return Ok(204);
    }
    // G01: when a key is configured, protect every business route. /health is
    // the only public one (it reports nothing about the model).
    if let Some(key) = &served.api_key
        && !matches!(request.path.as_str(), "/health")
        && !request.authorized(key)
    {
        respond_error(stream, 401, "unauthorized", "missing or wrong API key")?;
        return Ok(401);
    }
    if let Some(limiter) = &served.rate_limit
        && !matches!(request.path.as_str(), "/health")
    {
        let client = rate_limit_client(served.api_key.as_deref(), request, peer);
        if let Err(retry) = limiter.allow(&client) {
            respond_error_retry(
                stream,
                429,
                "rate_limited",
                "request rate limit exceeded",
                retry,
            )?;
            return Ok(429);
        }
    }
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => {
            respond(stream, 200, "OK", "application/json", r#"{"status":"ok"}"#)?;
            Ok(200)
        }
        ("GET", "/ready") => {
            let body = format!(r#"{{"status":"ready","model":{}}}"#, quote(&served.model));
            respond(stream, 200, "OK", "application/json", &body)?;
            Ok(200)
        }
        ("GET", "/v1/models") => {
            let body = format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"local"}}]}}"#,
                quote(&served.model)
            );
            respond(stream, 200, "OK", "application/json", &body)?;
            Ok(200)
        }
        ("GET", "/metrics") => {
            let blocks = served
                .engine
                .lock()
                .map(|engine| engine.stats().kv_used_blocks)
                .unwrap_or(0);
            let body = served
                .metrics
                .lock()
                .map(|metrics| metrics.render(blocks))
                .unwrap_or_default();
            respond(stream, 200, "OK", "text/plain; version=0.0.4", &body)?;
            Ok(200)
        }
        ("GET", "/slots") => {
            let slots = match served.engine.lock() {
                Ok(engine) => slots_body(&engine, &served.router),
                Err(poisoned) => slots_body(&poisoned.into_inner(), &served.router),
            };
            respond(stream, 200, "OK", "application/json", &slots)?;
            Ok(200)
        }
        ("POST", "/v1/chat/completions") => chat(served, stream, request, started),
        ("POST", "/v1/completions") => completions(served, stream, request, started),
        ("POST", "/v1/embeddings") => embeddings(served, stream, request),
        ("POST", "/api/chat") => adapted(served, stream, request, started, OLLAMA_CHAT),
        ("POST", "/api/generate") => adapted(served, stream, request, started, OLLAMA_GENERATE),
        ("POST", "/v1/generate") => adapted(served, stream, request, started, KOBOLD_GENERATE),
        // Both paths name the same Responses adapter; neither adds another engine path.
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            adapted(served, stream, request, started, RESPONSES)
        }
        ("POST", "/tokenize") => tokenize(served, stream, request),
        ("POST", "/detokenize") => detokenize(served, stream, request),
        ("GET", _) | ("POST", _) | ("PUT", _) | ("DELETE", _) | ("PATCH", _) => {
            respond_error(stream, 404, "not_found", "no such route")?;
            Ok(404)
        }
        _ => {
            respond_error(stream, 405, "invalid_request", "method not allowed")?;
            Ok(405)
        }
    }
}

/// One entry per live route: the sequence id, its real lifecycle phase, the tokens already sent
/// through a forward pass, and the KV blocks and bytes its table holds. A finished sequence with no
/// handler waiting is a free slot, so it is not listed.
fn slots_body<F: ForwardPass>(engine: &Engine<F>, router: &Router) -> String {
    let mut ids: Vec<u64> = router
        .routes
        .lock()
        .map(|routes| routes.keys().copied().collect())
        .unwrap_or_default();
    ids.sort_unstable();
    let kv = engine.kv();
    let block_bytes = kv.config().block_bytes();
    let mut slots = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(sequence) = engine.sequence(id) else {
            continue;
        };
        let blocks = kv.table(id).map_or(0, |table| table.len() as u64);
        slots.push(format!(
            r#"{{"id":{id},"phase":{},"processed":{},"kv_blocks":{blocks},"kv_bytes":{}}}"#,
            quote(sequence.state().as_str()),
            sequence.processed(),
            blocks.saturating_mul(block_bytes)
        ));
    }
    format!(r#"{{"slots":[{}]}}"#, slots.join(","))
}
/// A `/v1/embeddings` failure: a bad caller body, or a forward pass that could not run.
///
/// The two map to different statuses for the same reason the token routes keep them apart: a
/// caller can fix a bad `input`, but cannot fix a backend that failed mid-pass.
#[derive(Debug)]
enum EmbeddingError {
    Request(String),
    Forward(ViperaError),
}

impl EmbeddingError {
    fn respond(&self, stream: &mut dyn Transport) -> std::io::Result<u16> {
        match self {
            Self::Request(message) => respond_error(stream, 400, "invalid_request", message),
            Self::Forward(error) => match error {
                // An id outside the vocabulary is the caller's mistake; everything else is the
                // backend failing and must not leak its message.
                ViperaError::Unsupported { .. } | ViperaError::InvalidArgument { .. } => {
                    respond_error(stream, 422, "invalid_request", &error.to_string())
                }
                _ => respond_error(stream, 500, "server_error", "embedding forward pass failed"),
            },
        }
    }
}

/// Parse `input` as one string or an array of strings. `model` is accepted as a string but the
/// response always reports the model this process loaded, which is the one that computed the pass.
fn embedding_inputs(body: &[u8]) -> Result<Vec<String>, EmbeddingError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| EmbeddingError::Request("body is not UTF-8".to_owned()))?;
    let json = Json::parse(text).map_err(EmbeddingError::Request)?;
    if let Some(model) = json.get("model")
        && model.as_str().is_none()
    {
        return Err(EmbeddingError::Request(
            "\"model\" must be a string".to_owned(),
        ));
    }
    let input = json
        .get("input")
        .ok_or_else(|| EmbeddingError::Request("\"input\" is required".to_owned()))?;
    let texts = match input {
        Json::String(value) => vec![value.clone()],
        Json::Array(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| EmbeddingError::Request("input[] must be a string".to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(EmbeddingError::Request(
                "\"input\" must be a string or an array of strings".to_owned(),
            ));
        }
    };
    if texts.is_empty() {
        return Err(EmbeddingError::Request(
            "\"input\" must not be an empty array".to_owned(),
        ));
    }
    Ok(texts)
}

/// L2-normalise one hidden-state row into a JSON array. A non-finite hidden state is refused:
/// `NaN` and `inf` are not JSON and would break clients parsing the response.
fn embedding_vector(hidden: &[f32]) -> Result<String, EmbeddingError> {
    if hidden.is_empty() {
        return Err(EmbeddingError::Forward(ViperaError::internal(
            "the forward pass returned an empty hidden state",
        )));
    }
    let mut sum = 0.0_f32;
    for &value in hidden {
        if !value.is_finite() {
            return Err(EmbeddingError::Forward(ViperaError::internal(
                "the forward pass returned a non-finite hidden state",
            )));
        }
        sum += value * value;
    }
    let norm = sum.sqrt();
    let values: Vec<String> = hidden
        .iter()
        .map(|value| {
            let scaled = if norm > 0.0 { *value / norm } else { *value };
            format!("{scaled}")
        })
        .collect();
    Ok(format!("[{}]", values.join(",")))
}

/// The OpenAI embedding envelope, with one entry per input in request order.
fn embeddings_json(model: &str, vectors: &[String], prompt_tokens: usize) -> String {
    let data: Vec<String> = vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            format!(r#"{{"object":"embedding","index":{index},"embedding":{vector}}}"#)
        })
        .collect();
    format!(
        r#"{{"object":"list","data":[{}],"model":{},"usage":{{"prompt_tokens":{prompt_tokens},"total_tokens":{prompt_tokens}}}}}"#,
        data.join(","),
        quote(model)
    )
}

fn embeddings_body(served: &Served, body: &[u8]) -> Result<String, EmbeddingError> {
    let texts = embedding_inputs(body)?;
    let mut encoded = Vec::with_capacity(texts.len());
    for text in &texts {
        let ids = served
            .tokenizer
            .encode(text)
            .map_err(EmbeddingError::Forward)?;
        if ids.is_empty() {
            return Err(EmbeddingError::Request(
                "each input must encode to at least one token".to_owned(),
            ));
        }
        encoded.push(ids);
    }
    let prompt_tokens: usize = encoded.iter().map(Vec::len).sum();
    let mut engine = served.engine.lock().map_err(|_| {
        EmbeddingError::Forward(ViperaError::internal("the engine lock was poisoned"))
    })?;
    let forward = engine.forward_mut();
    let mut vectors = Vec::with_capacity(encoded.len());
    for ids in &encoded {
        let hidden = forward.embeddings(ids).map_err(EmbeddingError::Forward)?;
        vectors.push(embedding_vector(&hidden)?);
    }
    Ok(embeddings_json(&served.model, &vectors, prompt_tokens))
}

fn embeddings(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
) -> std::io::Result<u16> {
    match embeddings_body(served, &request.body) {
        Ok(body) => {
            respond(stream, 200, "OK", "application/json", &body)?;
            Ok(200)
        }
        Err(error) => error.respond(stream),
    }
}

/// A token-route failure: either the caller sent the wrong shape, or the model's tokenizer refused
/// a value. Keeping the two apart is what lets the HTTP layer answer `400` and `422` differently.
#[derive(Debug)]
enum TokenRouteError {
    Request(String),
    Tokenizer(ViperaError),
}

impl TokenRouteError {
    fn respond(&self, stream: &mut dyn Transport) -> std::io::Result<u16> {
        match self {
            Self::Request(message) => respond_error(stream, 400, "invalid_request", message),
            Self::Tokenizer(error) => match error {
                // An id outside the vocabulary or text the model cannot encode is the caller's
                // mistake. Everything else means the tokenizer itself is broken.
                ViperaError::Unsupported { .. } | ViperaError::InvalidArgument { .. } => {
                    respond_error(stream, 422, "invalid_request", &error.to_string())
                }
                _ => respond_error(stream, 500, "server_error", "tokenizer failed"),
            },
        }
    }
}

fn respond_token_route(
    stream: &mut dyn Transport,
    result: Result<String, TokenRouteError>,
) -> std::io::Result<u16> {
    match result {
        Ok(body) => {
            respond(stream, 200, "OK", "application/json", &body)?;
            Ok(200)
        }
        Err(error) => error.respond(stream),
    }
}

/// Parse one strict JSON object body. Malformed UTF-8 and extra trailing data are refused by the
/// same rule as the chat routes: never guess what a caller meant.
fn token_request_json(body: &[u8]) -> Result<Json, TokenRouteError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| TokenRouteError::Request("body is not UTF-8".to_owned()))?;
    Json::parse(text).map_err(TokenRouteError::Request)
}

fn token_request_text(body: &[u8]) -> Result<String, TokenRouteError> {
    let json = token_request_json(body)?;
    json.get("text")
        .and_then(Json::as_str)
        .map(str::to_owned)
        .ok_or_else(|| TokenRouteError::Request("\"text\" must be a string".to_owned()))
}

fn token_request_ids(body: &[u8]) -> Result<Vec<u32>, TokenRouteError> {
    let json = token_request_json(body)?;
    let items = json
        .get("ids")
        .and_then(Json::as_array)
        .ok_or_else(|| TokenRouteError::Request("\"ids\" must be an array".to_owned()))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            item.as_u32().ok_or_else(|| {
                TokenRouteError::Request(format!(
                    "ids[{index}] must be an integer in 0..={}",
                    u32::MAX
                ))
            })
        })
        .collect()
}

/// The shape both token routes return. `tokens` are the model's vocabulary pieces (byte-fallback
/// pieces appear as their `<0xNN>` labels), `ids` are the token ids, and `text` is the visible string.
fn token_response(
    tokenizer: &Tokenizer,
    ids: &[u32],
    text: &str,
) -> Result<String, TokenRouteError> {
    let mut pieces = Vec::with_capacity(ids.len());
    for &id in ids {
        let piece = tokenizer.vocab().piece(id).ok_or_else(|| {
            TokenRouteError::Tokenizer(ViperaError::internal(format!(
                "token id {id} has no vocabulary piece"
            )))
        })?;
        pieces.push(quote(piece));
    }
    let numbers: Vec<String> = ids.iter().map(u32::to_string).collect();
    Ok(format!(
        r#"{{"text":{},"tokens":[{}],"ids":[{}]}}"#,
        quote(text),
        pieces.join(","),
        numbers.join(",")
    ))
}

fn tokenize_body(tokenizer: &Tokenizer, body: &[u8]) -> Result<String, TokenRouteError> {
    let text = token_request_text(body)?;
    let ids = tokenizer
        .encode(&text)
        .map_err(TokenRouteError::Tokenizer)?;
    token_response(tokenizer, &ids, &text)
}

fn detokenize_body(tokenizer: &Tokenizer, body: &[u8]) -> Result<String, TokenRouteError> {
    let ids = token_request_ids(body)?;
    let text = tokenizer.decode(&ids).map_err(TokenRouteError::Tokenizer)?;
    token_response(tokenizer, &ids, &text)
}

fn tokenize(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
) -> std::io::Result<u16> {
    respond_token_route(stream, tokenize_body(&served.tokenizer, &request.body))
}

fn detokenize(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
) -> std::io::Result<u16> {
    respond_token_route(stream, detokenize_body(&served.tokenizer, &request.body))
}

fn endpoint_name(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions" => "chat_completions",
        "/v1/completions" => "completions",
        "/v1/embeddings" => "embeddings",
        "/api/chat" => "ollama_chat",
        "/api/generate" => "ollama_generate",
        "/v1/generate" => "kobold_generate",
        "/v1/responses" | "/responses" => "responses",
        "/tokenize" => "tokenize",
        "/detokenize" => "detokenize",
        "/slots" => "slots",
        "/v1/models" => "models",
        "/metrics" => "metrics",
        "/health" => "health",
        "/ready" => "ready",
        _ => "other",
    }
}

#[derive(Default)]
pub(crate) struct Metrics {
    requests: BTreeMap<(String, u16), u64>,
    tokens: u64,
    duration: Histogram,
    first_token: Histogram,
    oom_events: u64,
    prompt_tokens: u64,
    prompt_micros: u64,
    decode_tokens: u64,
    decode_micros: u64,
}

/// Tokens per second from the two measured totals. No samples means no rate, not a guessed one.
fn rate(tokens: u64, micros: u64) -> f64 {
    if micros == 0 {
        0.0
    } else {
        tokens as f64 * 1_000_000.0 / micros as f64
    }
}

impl Metrics {
    pub(crate) fn record(&mut self, endpoint: &str, status: u16, seconds: f64) {
        *self
            .requests
            .entry((endpoint.to_owned(), status))
            .or_insert(0) += 1;
        self.duration.observe(seconds);
    }

    pub(crate) fn time_to_first_token(&mut self, seconds: f64) {
        self.first_token.observe(seconds);
    }

    pub(crate) fn tokens_generated(&mut self, count: u64) {
        self.tokens += count;
    }

    pub(crate) fn record_oom(&mut self) {
        self.oom_events += 1;
    }

    /// Charge one step's wall time to the phase it worked on. Steps whose batch mixed prefill and
    /// decode are not charged to either, so a rate never includes another phase's forward pass.
    fn record_step(
        &mut self,
        phase: Option<StepPhase>,
        prompt_tokens: u64,
        decode_tokens: u64,
        elapsed: Duration,
    ) {
        let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        match phase {
            Some(StepPhase::Prompt) => {
                self.prompt_tokens += prompt_tokens;
                self.prompt_micros = self.prompt_micros.saturating_add(micros);
            }
            Some(StepPhase::Decode) => {
                self.decode_tokens += decode_tokens;
                self.decode_micros = self.decode_micros.saturating_add(micros);
            }
            None => {}
        }
    }

    fn render(&self, kv_blocks: u64) -> String {
        let mut out = String::new();
        for ((endpoint, status), count) in &self.requests {
            out.push_str(&format!(
                "vipera_requests_total{{endpoint=\"{endpoint}\",status=\"{status}\"}} {count}\n"
            ));
        }
        out.push_str(&format!("vipera_tokens_generated_total {}\n", self.tokens));
        self.duration
            .render("vipera_request_duration_seconds", &mut out);
        self.first_token
            .render("vipera_time_to_first_token_seconds", &mut out);
        out.push_str(&format!("vipera_kv_blocks_in_use {kv_blocks}\n"));
        out.push_str(&format!(
            "vipera_prompt_tokens_total {}\n",
            self.prompt_tokens
        ));
        out.push_str(&format!(
            "vipera_decode_tokens_total {}\n",
            self.decode_tokens
        ));
        out.push_str(&format!(
            "vipera_prompt_seconds_total {:.6}\n",
            self.prompt_micros as f64 / 1_000_000.0
        ));
        out.push_str(&format!(
            "vipera_decode_seconds_total {:.6}\n",
            self.decode_micros as f64 / 1_000_000.0
        ));
        out.push_str(&format!(
            "vipera_prompt_tokens_per_second {:.3}\n",
            rate(self.prompt_tokens, self.prompt_micros)
        ));
        out.push_str(&format!(
            "vipera_decode_tokens_per_second {:.3}\n",
            rate(self.decode_tokens, self.decode_micros)
        ));
        out.push_str(&format!("vipera_oom_events_total {}\n", self.oom_events));
        out
    }
}

#[derive(Default)]
struct Histogram {
    buckets: [u64; BUCKETS.len()],
    sum: f64,
    count: u64,
}

const BUCKETS: [f64; 10] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

impl Histogram {
    fn observe(&mut self, seconds: f64) {
        for (slot, bound) in self.buckets.iter_mut().zip(BUCKETS) {
            if seconds <= bound {
                *slot += 1;
            }
        }
        self.sum += seconds;
        self.count += 1;
    }

    fn render(&self, name: &str, out: &mut String) {
        for (count, bound) in self.buckets.iter().zip(BUCKETS) {
            out.push_str(&format!("{name}_bucket{{le=\"{bound}\"}} {count}\n"));
        }
        out.push_str(&format!(
            "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_sum {}\n{name}_count {}\n",
            self.count, self.sum, self.count
        ));
    }
}

/// A foreign protocol reduced to two translations around the handler that already exists.
///
/// The request is reshaped into an OpenAI body and handed to [`chat`] or [`completions`]; the JSON
/// reply is reshaped back into the protocol's wire shape. No engine, sampler or scheduler code is
/// duplicated. Adapters are deliberately single-shot and expose the first choice only: `stream` is
/// normalised to `false` because an SSE frame is not a protocol JSON object.
struct Adapter {
    request: fn(&Json) -> Result<(&'static str, String), String>,
    response: fn(&str) -> Result<String, String>,
}

const OLLAMA_CHAT: Adapter = Adapter {
    request: ollama_chat_request,
    response: ollama_chat_response,
};

const OLLAMA_GENERATE: Adapter = Adapter {
    request: ollama_generate_request,
    response: ollama_generate_response,
};

const KOBOLD_GENERATE: Adapter = Adapter {
    request: kobold_request,
    response: kobold_response,
};

const RESPONSES: Adapter = Adapter {
    request: responses_request,
    response: responses_response,
};

/// Captures what a handler writes so an adapter can reshape the reply before it reaches the socket.
///
/// The handlers only read `half_closed()` from a transport (default `false`), never `read()`, so a
/// write-only sink is enough to run them to completion without a client.
#[derive(Default)]
struct Captured {
    written: Vec<u8>,
}

impl std::io::Read for Captured {
    fn read(&mut self, _out: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

impl std::io::Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.written.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Transport for Captured {}

/// Copy the `model` name through, when the protocol sent one. An absent model means the served one.
fn push_model(request: &Json, fields: &mut Vec<(String, Json)>) {
    if let Some(model) = request.get("model").and_then(Json::as_str) {
        fields.push(("model".to_owned(), Json::String(model.to_owned())));
    }
}

fn push_number(value: Option<f64>, to: &str, fields: &mut Vec<(String, Json)>) {
    if let Some(value) = value
        && value.is_finite()
    {
        fields.push((to.to_owned(), Json::Number(value)));
    }
}

fn push_u32(value: Option<u32>, to: &str, fields: &mut Vec<(String, Json)>) {
    if let Some(value) = value {
        fields.push((to.to_owned(), Json::Number(f64::from(value))));
    }
}

fn at<'a>(request: &'a Json, outer: &str, key: &str) -> Option<&'a Json> {
    request.get(outer).and_then(|object| object.get(key))
}

fn number(value: Option<&Json>) -> Option<f64> {
    value.and_then(Json::as_f64)
}

fn integer(value: Option<&Json>) -> Option<u32> {
    value.and_then(Json::as_u32)
}

/// Stop sequences are the one shape the protocols agree on; only the field name changes.
fn push_stop(request: &Json, from: &str, fields: &mut Vec<(String, Json)>) {
    if let Some(stop) = request.get(from)
        && matches!(stop, Json::String(_) | Json::Array(_))
    {
        fields.push(("stop".to_owned(), stop.clone()));
    }
}

/// Ollama's `options` object holds the knobs the OpenAI handler reads at the top level.
fn ollama_options(request: &Json, fields: &mut Vec<(String, Json)>) {
    push_u32(
        integer(at(request, "options", "num_predict")),
        "max_tokens",
        fields,
    );
    push_u32(integer(at(request, "options", "top_k")), "top_k", fields);
    push_u32(integer(at(request, "options", "seed")), "seed", fields);
    push_number(
        number(at(request, "options", "temperature")),
        "temperature",
        fields,
    );
    push_number(number(at(request, "options", "top_p")), "top_p", fields);
    push_number(
        number(at(request, "options", "repeat_penalty")),
        "repetition_penalty",
        fields,
    );
    push_number(
        number(at(request, "options", "presence_penalty")),
        "presence_penalty",
        fields,
    );
    push_number(
        number(at(request, "options", "frequency_penalty")),
        "frequency_penalty",
        fields,
    );
}

fn ollama_chat_request(request: &Json) -> Result<(&'static str, String), String> {
    let messages = request
        .get("messages")
        .and_then(Json::as_array)
        .ok_or_else(|| "Ollama chat needs a messages array".to_owned())?;
    if messages.is_empty() {
        return Err("Ollama chat needs a non-empty messages array".to_owned());
    }
    let mut fields = Vec::new();
    push_model(request, &mut fields);
    fields.push(("messages".to_owned(), Json::Array(messages.to_vec())));
    fields.push(("stream".to_owned(), Json::Bool(false)));
    ollama_options(request, &mut fields);
    push_stop(request, "stop", &mut fields);
    Ok(("/v1/chat/completions", stringify(&Json::Object(fields))))
}

fn ollama_generate_request(request: &Json) -> Result<(&'static str, String), String> {
    let prompt = request
        .get("prompt")
        .and_then(Json::as_str)
        .ok_or_else(|| "Ollama generate needs a prompt string".to_owned())?;
    let system = request.get("system").and_then(Json::as_str).unwrap_or("");
    // `/v1/completions` has no template slot for `system`, so a prefix is the faithful mapping.
    let prompt = if system.is_empty() {
        prompt.to_owned()
    } else {
        format!("{system}\n\n{prompt}")
    };
    let mut fields = vec![("prompt".to_owned(), Json::String(prompt))];
    push_model(request, &mut fields);
    fields.push(("stream".to_owned(), Json::Bool(false)));
    ollama_options(request, &mut fields);
    push_stop(request, "stop", &mut fields);
    Ok(("/v1/completions", stringify(&Json::Object(fields))))
}

fn kobold_request(request: &Json) -> Result<(&'static str, String), String> {
    let prompt = request
        .get("prompt")
        .and_then(Json::as_str)
        .ok_or_else(|| "KoboldAI generate needs a prompt string".to_owned())?;
    let mut fields = vec![("prompt".to_owned(), Json::String(prompt.to_owned()))];
    push_model(request, &mut fields);
    fields.push(("stream".to_owned(), Json::Bool(false)));
    push_u32(
        integer(request.get("max_length")),
        "max_tokens",
        &mut fields,
    );
    push_number(
        number(request.get("temperature")),
        "temperature",
        &mut fields,
    );
    push_number(number(request.get("top_p")), "top_p", &mut fields);
    push_u32(integer(request.get("top_k")), "top_k", &mut fields);
    push_number(
        number(request.get("repetition_penalty")),
        "repetition_penalty",
        &mut fields,
    );
    push_stop(request, "stop_sequence", &mut fields);
    Ok(("/v1/completions", stringify(&Json::Object(fields))))
}

/// Responses input content is a string or a list of typed text parts; chat takes plain text.
fn responses_content(item: &Json) -> Result<String, String> {
    match item.get("content") {
        Some(Json::String(text)) => Ok(text.clone()),
        Some(Json::Array(parts)) => Ok(parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Json::as_str))
            .collect()),
        _ => Err("each input message needs string content".to_owned()),
    }
}

fn responses_message(role: &str, content: String) -> Json {
    Json::Object(vec![
        ("role".to_owned(), Json::String(role.to_owned())),
        ("content".to_owned(), Json::String(content)),
    ])
}

fn responses_request(request: &Json) -> Result<(&'static str, String), String> {
    let mut messages = Vec::new();
    if let Some(instructions) = request.get("instructions").and_then(Json::as_str)
        && !instructions.is_empty()
    {
        messages.push(responses_message("system", instructions.to_owned()));
    }
    match request.get("input") {
        Some(Json::String(text)) => messages.push(responses_message("user", text.clone())),
        Some(Json::Array(items)) => {
            for item in items {
                let role = match item.get("role").and_then(Json::as_str) {
                    Some("user") => "user",
                    Some("assistant") => "assistant",
                    // Responses calls the system prompt "developer"; chat calls it "system".
                    Some("developer") | Some("system") => "system",
                    other => return Err(format!("unsupported input role {other:?}")),
                };
                messages.push(responses_message(role, responses_content(item)?));
            }
        }
        _ => return Err("input must be a string or an array of messages".to_owned()),
    }
    if messages.is_empty() {
        return Err("input must not be empty".to_owned());
    }
    let mut fields = Vec::new();
    push_model(request, &mut fields);
    fields.push(("messages".to_owned(), Json::Array(messages)));
    fields.push(("stream".to_owned(), Json::Bool(false)));
    push_u32(
        integer(request.get("max_output_tokens")),
        "max_tokens",
        &mut fields,
    );
    push_number(
        number(request.get("temperature")),
        "temperature",
        &mut fields,
    );
    push_number(number(request.get("top_p")), "top_p", &mut fields);
    Ok(("/v1/chat/completions", stringify(&Json::Object(fields))))
}

fn openai_json(body: &str) -> Result<Json, String> {
    Json::parse(body).map_err(|error| format!("the handler replied with invalid JSON: {error}"))
}

fn first_choice(body: &Json) -> Option<&Json> {
    body.get("choices")
        .and_then(Json::as_array)
        .and_then(|choices| choices.first())
}

fn chat_text(body: &Json) -> String {
    first_choice(body)
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_owned()
}

fn completion_text(body: &Json) -> String {
    first_choice(body)
        .and_then(|choice| choice.get("text"))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_owned()
}

fn finish_reason_of(body: &Json) -> String {
    first_choice(body)
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Json::as_str)
        .unwrap_or("stop")
        .to_owned()
}

fn token_counts(body: &Json) -> (u32, u32) {
    let usage = body.get("usage");
    let prompt = usage
        .and_then(|usage| usage.get("prompt_tokens"))
        .and_then(Json::as_u32)
        .unwrap_or(0);
    let completion = usage
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(Json::as_u32)
        .unwrap_or(0);
    (prompt, completion)
}

fn model_of(body: &Json) -> &str {
    body.get("model").and_then(Json::as_str).unwrap_or("")
}

fn created_of(body: &Json) -> u64 {
    body.get("created").and_then(Json::as_f64).unwrap_or(0.0) as u64
}

/// Ollama's `created_at` is RFC 3339. Deriving it from the handler's `created` seconds keeps a
/// translation deterministic and testable instead of reading the clock a second time.
fn ollama_created_at(seconds: u64) -> String {
    let days = i64::try_from(seconds / 86_400).unwrap_or(i64::MAX);
    let second_of_day = seconds % 86_400;
    // Days since the epoch to a Gregorian date (Hinnant's civil-from-days), with no date crate.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    let year = year + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        second_of_day / 3600,
        (second_of_day % 3600) / 60,
        second_of_day % 60
    )
}

fn ollama_chat_response(body: &str) -> Result<String, String> {
    let parsed = openai_json(body)?;
    let (prompt, completion) = token_counts(&parsed);
    let reason = finish_reason_of(&parsed);
    let done_reason = if reason == "length" { "length" } else { "stop" };
    Ok(format!(
        r#"{{"model":{},"created_at":{},"message":{{"role":"assistant","content":{}}},"done":true,"done_reason":{},"prompt_eval_count":{prompt},"eval_count":{completion}}}"#,
        quote(model_of(&parsed)),
        quote(&ollama_created_at(created_of(&parsed))),
        quote(&chat_text(&parsed)),
        quote(done_reason)
    ))
}

fn ollama_generate_response(body: &str) -> Result<String, String> {
    let parsed = openai_json(body)?;
    let (prompt, completion) = token_counts(&parsed);
    let reason = finish_reason_of(&parsed);
    let done_reason = if reason == "length" { "length" } else { "stop" };
    Ok(format!(
        r#"{{"model":{},"created_at":{},"response":{},"done":true,"done_reason":{},"prompt_eval_count":{prompt},"eval_count":{completion}}}"#,
        quote(model_of(&parsed)),
        quote(&ollama_created_at(created_of(&parsed))),
        quote(&completion_text(&parsed)),
        quote(done_reason)
    ))
}

fn kobold_response(body: &str) -> Result<String, String> {
    let parsed = openai_json(body)?;
    Ok(format!(
        r#"{{"results":[{{"text":{}}}]}}"#,
        quote(&completion_text(&parsed))
    ))
}

fn responses_response(body: &str) -> Result<String, String> {
    let parsed = openai_json(body)?;
    let (input, output) = token_counts(&parsed);
    let status = if finish_reason_of(&parsed) == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let id = parsed.get("id").and_then(Json::as_str).unwrap_or("");
    let message_id = format!("msg_{id}");
    Ok(format!(
        r#"{{"id":{},"object":"response","created_at":{},"status":{},"model":{},"output":[{{"id":{},"type":"message","role":"assistant","status":"completed","content":[{{"type":"output_text","text":{},"annotations":[]}}]}}],"usage":{{"input_tokens":{input},"output_tokens":{output},"total_tokens":{}}}}}"#,
        quote(id),
        created_of(&parsed),
        quote(status),
        quote(model_of(&parsed)),
        quote(&message_id),
        quote(&chat_text(&parsed)),
        input + output
    ))
}

/// Run one foreign request through the existing handler and translate its reply back.
fn adapted(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
    started: Instant,
    adapter: Adapter,
) -> std::io::Result<u16> {
    let parsed = match std::str::from_utf8(&request.body) {
        Ok(text) => match Json::parse(text) {
            Ok(value) => value,
            Err(message) => return respond_error(stream, 400, "invalid_request", &message),
        },
        Err(_) => {
            return respond_error(stream, 400, "invalid_request", "body is not UTF-8");
        }
    };
    let (path, body) = match (adapter.request)(&parsed) {
        Ok(translated) => translated,
        Err(message) => return respond_error(stream, 400, "invalid_request", &message),
    };
    let translated = Request {
        method: request.method.clone(),
        path: path.to_owned(),
        headers: request.headers.clone(),
        body: body.into_bytes(),
    };
    let mut sink = Captured::default();
    let status = if path == "/v1/chat/completions" {
        chat(served, &mut sink, &translated, started)?
    } else {
        completions(served, &mut sink, &translated, started)?
    };
    if status != 200 {
        // The handler's error envelope is already correct; pass it through unchanged.
        stream.write_all(&sink.written)?;
        stream.flush()?;
        return Ok(status);
    }
    let captured = String::from_utf8_lossy(&sink.written);
    let body = captured
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap_or(captured.as_ref());
    match (adapter.response)(body) {
        Ok(shaped) => {
            respond(stream, 200, "OK", "application/json", &shaped)?;
            Ok(200)
        }
        Err(message) => respond_error(stream, 500, "server_error", &message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vipera_runtime::pipeline::ForwardContext;

    fn request_with_bearer(value: Option<&str>) -> Request {
        Request {
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            headers: value
                .map(|value| vec![("authorization".to_owned(), value.to_owned())])
                .unwrap_or_default(),
            body: Vec::new(),
        }
    }

    #[test]
    fn an_unauthenticated_bearer_cannot_choose_its_rate_limit_bucket() {
        // No --api-key: every request is the same peer, and a bearer string it made up must not
        // buy a fresh bucket (which is both a bypass and unbounded memory).
        let request = request_with_bearer(Some("Bearer make-believe"));
        assert_eq!(rate_limit_client(None, &request, "127.0.0.1"), "127.0.0.1");
    }

    #[test]
    fn an_authenticated_key_is_the_rate_limit_identity() {
        let request = request_with_bearer(Some("Bearer sk-local"));
        assert_eq!(
            rate_limit_client(Some("sk-local"), &request, "127.0.0.1"),
            "sk-local"
        );
    }

    #[test]
    fn the_rate_limiter_keeps_its_bucket_map_bounded() {
        let limiter = RateLimiter::new(60);
        let start = Instant::now();
        for index in 0..(MAX_BUCKETS + 16) {
            let client = format!("peer-{index}");
            assert!(limiter.allow_at(&client, start).is_ok());
        }
        let buckets = limiter.buckets.lock().expect("bucket map").len();
        assert!(
            buckets <= MAX_BUCKETS,
            "{buckets} buckets is over the {MAX_BUCKETS} cap"
        );
        assert!(
            limiter.allow_at("the-newest-client", start).is_ok(),
            "a new client still gets its own bucket"
        );
    }

    #[test]
    fn a_file_larger_than_ram_is_refused_before_it_is_read() {
        let error = check_file_fits(15 << 30, 15 << 30).expect_err("15 GB does not fit in 15 GB");
        assert!(error.to_string().contains("RAM"), "{error}");
        assert!(check_file_fits(1 << 30, 15 << 30).is_ok());
    }

    #[test]
    fn an_infeasible_placement_is_refused_with_the_planner_reason() {
        let mut hardware = SystemProbe::new().profile();
        hardware.devices.clear();
        hardware.ram_total_bytes = 1 << 30;
        let shape = vipera_core::ModelShape {
            n_layer: 28,
            n_embd: 1536,
            n_head: 12,
            n_head_kv: 2,
            max_context: Some(4096),
            weights_bytes: 4 << 30,
            non_layer_bytes: 0,
        };
        let placement = vipera_core::plan_shape("test-model", &hardware, &shape, &plan_request())
            .expect("plan");
        assert!(!placement.feasible, "4 GB of weights cannot fit in 1 GB");
        let error = check_placement(&placement).expect_err("infeasible placement must be refused");
        assert!(error.to_string().contains("host memory"), "{error}");
    }

    fn plan_request() -> PlanRequest {
        PlanRequest {
            ctx: 2048,
            kv_type: KvCacheType::F16,
            batch_size: 1,
            window: None,
        }
    }

    #[test]
    fn a_connection_budget_refuses_once_it_is_full_and_frees_on_drop() {
        let budget = Arc::new(ConnectionBudget::new(2));
        let first = budget.try_acquire().expect("first connection");
        let second = budget.try_acquire().expect("second connection");
        assert!(budget.try_acquire().is_none(), "the third must be refused");
        drop(first);
        assert!(
            budget.try_acquire().is_some(),
            "a closed connection frees its slot"
        );
        drop(second);
    }

    #[test]
    fn the_access_log_is_on_unless_it_is_turned_off() {
        assert!(access_log_enabled_for(None), "unset means on");
        for off in ["0", "false", "OFF", "no", " 0 "] {
            assert!(!access_log_enabled_for(Some(off)), "{off:?} turns it off");
        }
        for on in ["1", "true", "yes", ""] {
            assert!(access_log_enabled_for(Some(on)), "{on:?} leaves it on");
        }
    }

    #[test]
    fn the_default_budget_is_six_hundred_requests_a_minute() {
        assert_eq!(DEFAULT_RATE_LIMIT, 600);
    }

    #[test]
    fn embedding_inputs_accept_one_string_and_an_array_of_strings() {
        assert_eq!(
            embedding_inputs(r#"{"input":"Xin chào"}"#.as_bytes()).expect("one string"),
            vec!["Xin chào".to_owned()]
        );
        assert_eq!(
            embedding_inputs(br#"{"input":["a","b"],"model":"ignored"}"#).expect("array"),
            vec!["a".to_owned(), "b".to_owned()]
        );
    }

    #[test]
    fn embedding_inputs_refuse_wrong_shapes_and_trailing_data() {
        let bodies: [&[u8]; 7] = [
            br#"{}"#,
            br#"{"input":42}"#,
            br#"{"input":["a",7]}"#,
            br#"{"input":[]}"#,
            br#"{"input":"a"} trailing"#,
            br#"{"input":"a","model":7}"#,
            &[0xff],
        ];
        for body in bodies {
            let error = embedding_inputs(body).expect_err("bad embeddings body");
            assert!(matches!(error, EmbeddingError::Request(_)), "{error:?}");
        }
    }

    #[test]
    fn embedding_vector_is_l2_normalised_and_refuses_non_finite_values() {
        assert_eq!(embedding_vector(&[3.0, 4.0]).expect("3-4-5"), "[0.6,0.8]");
        assert_eq!(
            embedding_vector(&[0.0, 0.0]).expect("zero vector"),
            "[0,0]",
            "a zero row stays zero instead of dividing by zero"
        );
        assert_eq!(
            Json::parse(&embedding_vector(&[1.0, -2.0, 0.5]).expect("finite"))
                .expect("JSON")
                .as_array()
                .expect("array")
                .len(),
            3,
            "every hidden value is emitted"
        );
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                embedding_vector(&[1.0, value]).is_err(),
                "{value} is not JSON"
            );
        }
        assert!(
            embedding_vector(&[]).is_err(),
            "no hidden state is a backend error"
        );
    }

    #[test]
    fn embeddings_json_has_the_openai_shape_and_request_order() {
        let body = embeddings_json("test-model", &["[0.6,0.8]".to_owned(), "[1]".to_owned()], 9);
        let parsed = Json::parse(&body).expect("response JSON");
        assert_eq!(parsed.get("object").and_then(Json::as_str), Some("list"));
        assert_eq!(
            parsed.get("model").and_then(Json::as_str),
            Some("test-model")
        );
        let usage = parsed.get("usage").expect("usage");
        assert_eq!(usage.get("prompt_tokens").and_then(Json::as_f64), Some(9.0));
        assert_eq!(usage.get("total_tokens").and_then(Json::as_f64), Some(9.0));
        let data = parsed.get("data").and_then(Json::as_array).expect("data");
        assert_eq!(data.len(), 2);
        for (index, item) in data.iter().enumerate() {
            assert_eq!(item.get("object").and_then(Json::as_str), Some("embedding"));
            assert_eq!(item.get("index").and_then(Json::as_f64), Some(index as f64));
            assert!(
                item.get("embedding")
                    .and_then(Json::as_array)
                    .is_some_and(|vector| !vector.is_empty()),
                "entry {index} carries a vector"
            );
        }
        assert_eq!(
            data[0]
                .get("embedding")
                .and_then(Json::as_array)
                .expect("first vector")
                .len(),
            2,
            "first input keeps its own vector"
        );
        assert_eq!(
            data[1]
                .get("embedding")
                .and_then(Json::as_array)
                .expect("second vector")
                .len(),
            1,
            "second input keeps its own vector"
        );
    }

    #[test]
    fn the_embeddings_route_has_its_own_metrics_name() {
        assert_eq!(endpoint_name("/v1/embeddings"), "embeddings");
    }

    #[test]
    fn a_zero_flag_turns_the_budget_off_and_a_positive_one_sets_it() {
        assert_eq!(
            budget_from_flag(0),
            None,
            "zero is the documented off switch"
        );
        assert_eq!(budget_from_flag(5), Some(5));
        assert_eq!(budget_from_flag(600), Some(600));
    }

    #[test]
    fn rate_limiter_allows_burst_then_refills() {
        let limiter = RateLimiter::new(60);
        let start = Instant::now();
        for _ in 0..60 {
            assert!(limiter.allow_at("alice", start).is_ok());
        }
        let retry = limiter
            .allow_at("alice", start)
            .expect_err("61st must be limited");
        assert!(retry >= 1);
        assert!(
            limiter.allow_at("bob", start).is_ok(),
            "other client unaffected"
        );
        assert!(
            limiter
                .allow_at("alice", start + std::time::Duration::from_secs(61))
                .is_ok()
        );
    }

    fn token_step(sequence: u64) -> vipera_runtime::engine::StepToken {
        vipera_runtime::engine::StepToken {
            sequence,
            token: 5,
            logprob: None,
            top_logprobs: Vec::new(),
        }
    }

    fn empty_report(tokens: Vec<vipera_runtime::engine::StepToken>) -> StepReport {
        StepReport {
            tokens,
            finished: Vec::new(),
            failed: Vec::new(),
        }
    }

    #[test]
    fn a_full_streaming_queue_cancels_the_turn_on_full() {
        // Bounded queue + `try_send`: a handler that is not draining does not grow memory; the
        // scheduler drops the route and is told to cancel the sequence.
        let router = Router::new();
        let (sender, _receiver) = mpsc::sync_channel::<Event>(1);
        router.register(7, sender.clone(), true);
        sender
            .try_send(Event::Failed("filler".to_owned()))
            .expect("fill");
        let cancel = router.dispatch(empty_report(vec![token_step(7)]), &[]);
        assert_eq!(cancel, vec![7], "a full queue cancels the turn");
        assert!(
            router.routes.lock().expect("routes").is_empty(),
            "route dropped"
        );
    }

    #[test]
    fn non_streaming_routes_are_not_fed_tokens() {
        // A non-streaming handler reads only the terminal event; per-token sends would fill a
        // bounded queue and cancel every long turn.
        let router = Router::new();
        let (sender, receiver) = mpsc::sync_channel::<Event>(EVENT_QUEUE_CAPACITY);
        router.register(9, sender, false);
        let steps: Vec<_> = (0..EVENT_QUEUE_CAPACITY + 4)
            .map(|_| token_step(9))
            .collect();
        let cancel = router.dispatch(empty_report(steps), &[]);
        assert!(cancel.is_empty(), "no tokens, no cancel-on-full");
        assert!(
            receiver.try_recv().is_err(),
            "nothing queued for a non-streaming route"
        );
        assert_eq!(
            router.routes.lock().expect("routes").len(),
            1,
            "route intact"
        );
    }

    #[test]
    fn histograms_expose_the_prometheus_shape() {
        let mut histogram = Histogram::default();
        histogram.observe(0.2);
        let mut out = String::new();
        histogram.render("vipera_request_duration_seconds", &mut out);
        assert!(out.contains("vipera_request_duration_seconds_bucket{le=\"0.25\"} 1"));
        assert!(out.contains("vipera_request_duration_seconds_bucket{le=\"+Inf\"} 1"));
        assert!(out.contains("vipera_request_duration_seconds_count 1"));
    }

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    /// A GGUF with one byte-fallback token per byte, so every UTF-8 string has an exact encoding.
    /// Built here instead of taking a dependency on the conformance fixture builder.
    fn byte_tokenizer() -> Tokenizer {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensors
        bytes.extend_from_slice(&2u64.to_le_bytes()); // metadata keys

        push_string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&8u32.to_le_bytes()); // string elements
        bytes.extend_from_slice(&256u64.to_le_bytes());
        for byte in u8::MIN..=u8::MAX {
            push_string(&mut bytes, &format!("<0x{byte:02X}>"));
        }

        push_string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&5u32.to_le_bytes()); // i32 elements
        bytes.extend_from_slice(&256u64.to_le_bytes());
        for _ in u8::MIN..=u8::MAX {
            bytes.extend_from_slice(&6i32.to_le_bytes()); // TokenType::Byte
        }

        let file = GgufFile::parse(&bytes).expect("fixture GGUF");
        Tokenizer::from_gguf(&file).expect("fixture tokenizer")
    }

    fn ids_in(body: &str) -> Vec<u32> {
        Json::parse(body)
            .expect("response JSON")
            .get("ids")
            .and_then(Json::as_array)
            .expect("ids array")
            .iter()
            .map(|value| value.as_u32().expect("u32 id"))
            .collect()
    }

    #[test]
    fn unicode_text_round_trips_through_the_token_routes() {
        // Byte-fallback vocabulary: no sentencepiece marker or control token, so decode is exact.
        let tokenizer = byte_tokenizer();
        for text in [
            "Xin chào Việt Nam",
            "😀✨🚀",
            "你好世界 日本語 한국어",
            "Tiếng Việt 😀 你好 — ok",
            "",
        ] {
            let body = format!(r#"{{"text":{}}}"#, quote(text));
            let encoded = tokenize_body(&tokenizer, body.as_bytes()).expect("tokenize");
            let ids = ids_in(&encoded);
            let decode_body = format!(
                r#"{{"ids":[{}]}}"#,
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
            );
            let decoded = detokenize_body(&tokenizer, decode_body.as_bytes()).expect("detokenize");
            let parsed = Json::parse(&decoded).expect("response JSON");
            assert_eq!(
                parsed.get("text").and_then(Json::as_str),
                Some(text),
                "round trip for {text:?}"
            );
            let pieces = parsed
                .get("tokens")
                .and_then(Json::as_array)
                .expect("tokens");
            assert_eq!(pieces.len(), ids.len(), "one vocabulary piece per id");
            assert!(
                pieces.iter().all(|piece| piece.as_str().is_some()),
                "tokens are strings"
            );
        }
    }

    #[test]
    fn tokenize_refuses_bodies_without_a_text_string() {
        let tokenizer = byte_tokenizer();
        let bodies: [&[u8]; 4] = [
            br#"{"ids":[1]}"#,
            br#"{"text":42}"#,
            br#"{"text":"a"} trailing"#,
            &[0xff],
        ];
        for body in bodies {
            let error = tokenize_body(&tokenizer, body).expect_err("bad text body");
            assert!(matches!(error, TokenRouteError::Request(_)), "{error:?}");
        }
    }

    #[test]
    fn detokenize_refuses_ids_that_are_not_u32_integers() {
        let tokenizer = byte_tokenizer();
        let bodies: [&[u8]; 6] = [
            br#"{"ids":[1.5]}"#,
            br#"{"ids":[-1]}"#,
            br#"{"ids":["1"]}"#,
            br#"{"ids":[null]}"#,
            br#"{"ids":[4294967296]}"#,
            br#"{"text":"hi"}"#,
        ];
        for body in bodies {
            let error = detokenize_body(&tokenizer, body).expect_err("bad ids body");
            assert!(matches!(error, TokenRouteError::Request(_)), "{error:?}");
        }
    }

    #[test]
    fn an_id_outside_the_vocabulary_is_a_tokenizer_error() {
        let tokenizer = byte_tokenizer();
        let error = detokenize_body(&tokenizer, br#"{"ids":[9999]}"#)
            .expect_err("9999 is outside a 256-piece vocabulary");
        match error {
            TokenRouteError::Tokenizer(ViperaError::Unsupported { message }) => {
                assert!(message.contains("outside the vocabulary"), "{message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn token_route_errors_map_to_typed_http_responses() {
        let cases: [(TokenRouteError, &str, &str); 3] = [
            (
                TokenRouteError::Request("bad body".to_owned()),
                "HTTP/1.1 400",
                "invalid_request",
            ),
            (
                TokenRouteError::Tokenizer(ViperaError::unsupported("no byte token")),
                "HTTP/1.1 422",
                "invalid_request",
            ),
            (
                TokenRouteError::Tokenizer(ViperaError::internal("broken")),
                "HTTP/1.1 500",
                "server_error",
            ),
        ];
        for (error, status, code) in cases {
            let mut captured = Captured::default();
            let returned = error.respond(&mut captured).expect("respond");
            let response = String::from_utf8(captured.written).expect("ASCII response");
            assert!(response.starts_with(status), "{response}");
            let expected_code = format!("\"code\":\"{code}\"");
            assert!(response.contains(expected_code.as_str()), "{response}");
            assert_eq!(
                returned.to_string(),
                status.rsplit(' ').next().unwrap_or("")
            );
        }
    }

    #[test]
    fn embedding_errors_map_to_typed_http_responses() {
        let cases: [(EmbeddingError, &str, &str); 2] = [
            (
                EmbeddingError::Request("bad input".to_owned()),
                "HTTP/1.1 400",
                "invalid_request",
            ),
            (
                EmbeddingError::Forward(ViperaError::internal("broken")),
                "HTTP/1.1 500",
                "server_error",
            ),
        ];
        for (error, status, code) in cases {
            let mut captured = Captured::default();
            let returned = error.respond(&mut captured).expect("respond");
            let response = String::from_utf8(captured.written).expect("ASCII response");
            assert!(response.starts_with(status), "{response}");
            let expected_code = format!("\"code\":\"{code}\"");
            assert!(response.contains(expected_code.as_str()), "{response}");
            assert_eq!(
                returned.to_string(),
                status.rsplit(' ').next().unwrap_or("")
            );
        }
    }

    #[test]
    fn token_routes_have_their_own_metrics_names() {
        assert_eq!(endpoint_name("/tokenize"), "tokenize");
        assert_eq!(endpoint_name("/detokenize"), "detokenize");
    }

    #[test]
    fn metrics_render_real_oom_and_phase_throughput() {
        let mut metrics = Metrics::default();
        metrics.record_oom();
        metrics.record_step(Some(StepPhase::Prompt), 128, 0, Duration::from_millis(2));
        metrics.record_step(Some(StepPhase::Decode), 0, 4, Duration::from_millis(4));
        // A mixed batch must not be charged to either phase.
        metrics.record_step(None, 999, 999, Duration::from_secs(1));
        let body = metrics.render(3);
        assert!(body.contains("vipera_oom_events_total 1\n"), "{body}");
        assert!(body.contains("vipera_prompt_tokens_total 128\n"), "{body}");
        assert!(body.contains("vipera_decode_tokens_total 4\n"), "{body}");
        assert!(
            body.contains("vipera_prompt_seconds_total 0.002000\n"),
            "{body}"
        );
        assert!(
            body.contains("vipera_decode_seconds_total 0.004000\n"),
            "{body}"
        );
        assert!(
            body.contains("vipera_prompt_tokens_per_second 64000.000\n"),
            "{body}"
        );
        assert!(
            body.contains("vipera_decode_tokens_per_second 1000.000\n"),
            "{body}"
        );
    }

    #[test]
    fn an_infeasible_step_failure_increments_oom_only_for_allocation_errors() {
        let router = Router::new();
        let (sender, receiver) = mpsc::sync_channel::<Event>(1);
        router.register(7, sender, true);
        let metrics = Mutex::new(Metrics::default());
        record_step_failure(
            &router,
            &metrics,
            &ViperaError::invalid_argument("a prompt needs at least one token"),
        );
        assert!(
            metrics
                .lock()
                .expect("metrics")
                .render(0)
                .contains("vipera_oom_events_total 0\n")
        );
        assert!(
            matches!(receiver.try_recv(), Ok(Event::Failed(_))),
            "every failed step still tells its handler"
        );
        record_step_failure(
            &router,
            &metrics,
            &ViperaError::infeasible("KV cache is full: 8 blocks in use, 9 needed for sequence 7"),
        );
        let body = metrics.lock().expect("metrics").render(0);
        assert!(body.contains("vipera_oom_events_total 1\n"), "{body}");
    }

    #[test]
    fn a_reported_kv_refusal_increments_oom_once_per_sequence() {
        let metrics = Mutex::new(Metrics::default());
        let oom =
            ViperaError::infeasible("KV cache is full: 8 blocks in use, 9 needed for sequence 7")
                .to_string();
        let failed = vec![
            (7, oom.clone()),
            (9, oom),
            (
                11,
                "infeasible placement: a 99999 token prompt needs 6250 KV blocks".to_owned(),
            ),
        ];
        record_failed_ooms(&metrics, &failed);
        let body = metrics.lock().expect("metrics").render(0);
        assert!(body.contains("vipera_oom_events_total 2\n"), "{body}");
    }

    /// A forward pass that needs no model: it only has to answer for the token ids the fake engine
    /// asks about, so `/slots` can be checked without loading a GGUF.
    struct SlotForward;

    impl ForwardPass for SlotForward {
        fn logits(&mut self, _context: &mut ForwardContext<'_>) -> Result<Vec<f32>, ViperaError> {
            Ok(vec![0.0, 1.0])
        }
    }

    #[test]
    fn step_work_charges_prefill_and_sample_to_their_own_phase() {
        let cache = KvCache::new(KvConfig::new(1, 4, 8).expect("config")).expect("cache");
        let mut engine = Engine::new(cache, SlotForward, EngineConfig::default());
        let id = engine.admit(&[1, 2, 3, 4, 5], 2).expect("admit");
        let router = Router::new();
        let (sender, _receiver) = mpsc::sync_channel::<Event>(EVENT_QUEUE_CAPACITY);
        router.register(id, sender, true);

        let before = step_before(&engine, &router);
        engine.enqueue(id).expect("enqueue");
        engine.step().expect("prefill");
        let (phase, prompt, decode, _) = step_work(&engine, &before, 0, Duration::from_millis(1));
        assert_eq!(phase, Some(StepPhase::Prompt));
        assert_eq!(prompt, 5, "the whole prompt went through the forward pass");
        assert_eq!(decode, 0);

        let before = step_before(&engine, &router);
        engine.step().expect("sample");
        let (phase, prompt, decode, _) = step_work(&engine, &before, 1, Duration::from_millis(1));
        assert_eq!(phase, Some(StepPhase::Decode));
        assert_eq!(prompt, 0, "sampling does not compute prompt tokens");
        assert_eq!(decode, 1);
    }

    #[test]
    fn slots_report_live_sequence_phase_and_kv_usage() {
        let cache = KvCache::new(KvConfig::new(1, 4, 8).expect("config")).expect("cache");
        let mut engine = Engine::new(cache, SlotForward, EngineConfig::default());
        let id = engine.admit(&[1, 2, 3, 4, 5], 2).expect("admit");
        let router = Router::new();
        let (sender, _receiver) = mpsc::sync_channel::<Event>(EVENT_QUEUE_CAPACITY);
        router.register(id, sender, true);

        let admitted = slots_body(&engine, &router);
        assert!(
            admitted.contains(&format!(
                r#"{{"id":{id},"phase":"admitted","processed":0,"kv_blocks":0,"kv_bytes":0}}"#
            )),
            "{admitted}"
        );

        engine.enqueue(id).expect("enqueue");
        // `Engine::step` draws for turns whose logits it just computed in the same step, so after
        // this one step the sequence is live in decode with one token drawn. A second step would
        // compute that token and draw the last one of the two-token budget, ending the turn.
        engine.step().expect("prefill and first draw");
        let body = slots_body(&engine, &router);
        assert!(
            body.contains(&format!(r#""id":{id},"phase":"decode""#)),
            "{body}"
        );
        assert!(body.contains("\"processed\":5"), "{body}");
        assert!(body.contains("\"kv_blocks\":2"), "{body}");
        assert!(body.contains("\"kv_bytes\":8"), "{body}");
        assert_eq!(endpoint_name("/slots"), "slots");
    }

    const CHAT_REPLY: &str = r#"{"id":"chatcmpl-abc","object":"chat.completion","created":0,"model":"local","choices":[{"index":0,"message":{"role":"assistant","content":"Xin chào"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#;
    const TEXT_REPLY: &str = r#"{"id":"cmpl-abc","object":"text_completion","created":0,"model":"local","choices":[{"index":0,"text":"hello","finish_reason":"length"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}"#;

    #[test]
    fn ollama_chat_adapts_options_and_reply_shape() {
        let body = Json::parse(
            r#"{"model":"local","messages":[{"role":"user","content":"hi"}],"stream":true,"options":{"temperature":0.25,"num_predict":12,"top_k":40},"stop":["END"]}"#,
        )
        .expect("Ollama payload");
        let (path, translated) = ollama_chat_request(&body).expect("translated request");
        assert_eq!(path, "/v1/chat/completions");
        let out = Json::parse(&translated).expect("translated JSON");
        assert_eq!(out.get("stream").and_then(Json::as_bool), Some(false));
        assert_eq!(out.get("temperature").and_then(Json::as_f64), Some(0.25));
        assert_eq!(out.get("max_tokens").and_then(Json::as_u32), Some(12));
        assert_eq!(out.get("top_k").and_then(Json::as_u32), Some(40));
        assert_eq!(
            out.get("messages")
                .and_then(Json::as_array)
                .map(|messages| messages.len()),
            Some(1)
        );
        assert!(out.get("stop").is_some(), "stop survived the translation");

        let shaped = ollama_chat_response(CHAT_REPLY).expect("shaped reply");
        let reply = Json::parse(&shaped).expect("reply JSON");
        assert_eq!(
            reply.get("created_at").and_then(Json::as_str),
            Some("1970-01-01T00:00:00Z")
        );
        assert_eq!(reply.get("done").and_then(Json::as_bool), Some(true));
        assert_eq!(
            reply.get("done_reason").and_then(Json::as_str),
            Some("stop")
        );
        assert_eq!(
            reply.get("prompt_eval_count").and_then(Json::as_u32),
            Some(7)
        );
        assert_eq!(reply.get("eval_count").and_then(Json::as_u32), Some(3));
        let message = reply.get("message").expect("message");
        assert_eq!(
            message.get("role").and_then(Json::as_str),
            Some("assistant")
        );
        assert_eq!(
            message.get("content").and_then(Json::as_str),
            Some("Xin chào")
        );
    }

    #[test]
    fn ollama_generate_maps_system_prefix_and_text_reply() {
        let body = Json::parse(
            r#"{"model":"local","prompt":"continue","system":"be brief","stream":true,"options":{"num_predict":5},"stop":"END"}"#,
        )
        .expect("Ollama payload");
        let (path, translated) = ollama_generate_request(&body).expect("translated request");
        assert_eq!(path, "/v1/completions");
        let out = Json::parse(&translated).expect("translated JSON");
        assert_eq!(
            out.get("prompt").and_then(Json::as_str),
            Some("be brief\n\ncontinue")
        );
        assert_eq!(out.get("max_tokens").and_then(Json::as_u32), Some(5));
        assert_eq!(out.get("stream").and_then(Json::as_bool), Some(false));

        let shaped = ollama_generate_response(TEXT_REPLY).expect("shaped reply");
        let reply = Json::parse(&shaped).expect("reply JSON");
        assert_eq!(reply.get("response").and_then(Json::as_str), Some("hello"));
        assert_eq!(reply.get("done").and_then(Json::as_bool), Some(true));
        assert_eq!(
            reply.get("done_reason").and_then(Json::as_str),
            Some("length")
        );
        assert_eq!(
            reply.get("prompt_eval_count").and_then(Json::as_u32),
            Some(4)
        );
    }

    #[test]
    fn koboldai_generate_maps_max_length_and_results_shape() {
        let body = Json::parse(
            r#"{"prompt":"once","max_length":9,"temperature":0.4,"top_k":20,"stop_sequence":"END"}"#,
        )
        .expect("KoboldAI payload");
        let (path, translated) = kobold_request(&body).expect("translated request");
        assert_eq!(path, "/v1/completions");
        let out = Json::parse(&translated).expect("translated JSON");
        assert_eq!(out.get("max_tokens").and_then(Json::as_u32), Some(9));
        assert_eq!(out.get("temperature").and_then(Json::as_f64), Some(0.4));
        assert_eq!(out.get("top_k").and_then(Json::as_u32), Some(20));
        assert_eq!(out.get("stop").and_then(Json::as_str), Some("END"));

        let shaped = kobold_response(TEXT_REPLY).expect("shaped reply");
        let reply = Json::parse(&shaped).expect("reply JSON");
        let results = reply
            .get("results")
            .and_then(Json::as_array)
            .expect("results");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].get("text").and_then(Json::as_str), Some("hello"));
    }

    #[test]
    fn responses_aliases_share_one_adapter_and_shape() {
        for raw in [
            r#"{"model":"local","input":"hello","instructions":"be brief","max_output_tokens":11,"temperature":0.3}"#,
            r#"{"model":"local","input":[{"role":"developer","content":"be brief"},{"role":"user","content":[{"type":"input_text","text":"hello"}]}],"max_output_tokens":11}"#,
        ] {
            let body = Json::parse(raw).expect("Responses payload");
            let (path, translated) = responses_request(&body).expect("translated request");
            assert_eq!(path, "/v1/chat/completions");
            let out = Json::parse(&translated).expect("translated JSON");
            assert_eq!(out.get("max_tokens").and_then(Json::as_u32), Some(11));
            let messages = out
                .get("messages")
                .and_then(Json::as_array)
                .expect("messages");
            assert!(
                messages
                    .iter()
                    .any(|m| m.get("role").and_then(Json::as_str) == Some("system")),
                "developer/instructions became a system message"
            );
            assert!(
                messages
                    .iter()
                    .any(|m| m.get("content").and_then(Json::as_str) == Some("hello")),
                "input text survived both content shapes"
            );
        }
        assert_eq!(endpoint_name("/v1/responses"), endpoint_name("/responses"));

        let shaped = responses_response(CHAT_REPLY).expect("shaped reply");
        let reply = Json::parse(&shaped).expect("reply JSON");
        assert_eq!(reply.get("object").and_then(Json::as_str), Some("response"));
        assert_eq!(
            reply.get("status").and_then(Json::as_str),
            Some("completed")
        );
        let output = reply
            .get("output")
            .and_then(Json::as_array)
            .expect("output");
        let content = output[0]
            .get("content")
            .and_then(Json::as_array)
            .expect("content");
        assert_eq!(
            content[0].get("type").and_then(Json::as_str),
            Some("output_text")
        );
        assert_eq!(
            content[0].get("text").and_then(Json::as_str),
            Some("Xin chào")
        );
        let usage = reply.get("usage").expect("usage");
        assert_eq!(usage.get("input_tokens").and_then(Json::as_u32), Some(7));
        assert_eq!(usage.get("output_tokens").and_then(Json::as_u32), Some(3));
    }

    #[test]
    fn adapters_refuse_malformed_payloads_before_any_engine_call() {
        for (translate, raw) in [
            (
                ollama_chat_request as fn(&Json) -> Result<(&'static str, String), String>,
                r#"{}"#,
            ),
            (ollama_generate_request, r#"{}"#),
            (kobold_request, r#"{}"#),
            (responses_request, r#"{"input":[]}"#),
        ] {
            let body = Json::parse(raw).expect("payload");
            assert!(translate(&body).is_err(), "{raw} must be refused");
        }
    }

    #[test]
    fn ollama_created_at_formats_a_real_date() {
        assert_eq!(ollama_created_at(0), "1970-01-01T00:00:00Z");
        assert_eq!(ollama_created_at(86_400 + 3_723), "1970-01-02T01:02:03Z");
    }
}
