//! What a repeated prompt costs: two requests that share a prompt, one engine with the prefix
//! cache on and one with it off.
//!
//! These tests assert that a copied prefix produces the tokens a computed prefix produces for
//! every KV type, and that `set_prefix_cache` changes behavior, so they are not skipped for being
//! measurements. They are `#[ignore]`d only because a debug build cannot prefill 480 tokens in a
//! usable time: the gate runs them in release with
//! `--ignored`, and without a model they print the reason and return — unless
//! `VIPERA_REQUIRE_MODEL` is set, when a missing model is a hard failure — the way the other
//! model-dependent tests here do. With a model, the printed time and `processed` columns show the
//! reuse as well as checking it:
//!
//!   VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
//!   cargo test -p vipera-backend-cpu --release --test prefix_cache -- --ignored --nocapture

use std::path::PathBuf;
use std::time::Instant;

use vipera_backend_cpu::CpuBackend;
use vipera_core::gguf::GgufFile;
use vipera_core::planner::KvCacheType;
use vipera_runtime::engine::{Engine, EngineConfig};
use vipera_runtime::kv::{DEFAULT_TOKENS_PER_BLOCK, KvCache, KvConfig};

fn model_path() -> Option<PathBuf> {
    let found = if let Some(path) = std::env::var_os("VIPERA_TEST_MODEL") {
        let path = PathBuf::from(path);
        path.exists().then_some(path)
    } else {
        let home = std::env::var_os("HOME");
        home.map(|home| {
            PathBuf::from(home).join(".vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
        })
        .filter(|path| path.exists())
    };
    if found.is_none() && require_model() {
        panic!(
            "VIPERA_REQUIRE_MODEL is set but no model was found; set VIPERA_TEST_MODEL to a GGUF, \
             or place one at ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        );
    }
    found
}

/// CI sets `VIPERA_REQUIRE_MODEL=1`: a missing model is a failure, not a printed skip. Unset,
/// empty, `0`, `false`, `no` or `off` keeps the local printed-skip behavior.
fn require_model() -> bool {
    match std::env::var("VIPERA_REQUIRE_MODEL") {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        ),
        Err(_) => false,
    }
}

fn engine(path: &PathBuf, cache: bool, kv_type: KvCacheType) -> Engine<CpuBackend> {
    let bytes = std::fs::read(path).expect("model bytes");
    let file = GgufFile::parse(&bytes).expect("gguf");
    let backend = CpuBackend::from_bytes(bytes, &file).expect("backend");
    let bytes_per_token = backend
        .config()
        .kv_bytes_per_token_for(kv_type)
        .expect("kv bytes per token");
    let context = 2048;
    let kv = KvCache::new(
        KvConfig::from_bytes(
            context * bytes_per_token,
            bytes_per_token,
            DEFAULT_TOKENS_PER_BLOCK,
        )
        .expect("kv config"),
    )
    .expect("kv cache");
    let mut engine = Engine::new(
        kv,
        backend,
        EngineConfig {
            recent_window: 128,
            max_batch: 1,
            speculative: true,
            ..EngineConfig::default()
        },
    );
    engine.set_prefix_cache(cache);
    engine
}

/// One request of `shared` + `tail` prompt tokens: how long it took, how many tokens it really
/// computed, and what it produced.
struct Measured {
    ms: f64,
    processed: u64,
    reused: usize,
    tokens: Vec<u32>,
}

fn request(
    engine: &mut Engine<CpuBackend>,
    shared: &[u32],
    tail: &[u32],
    max_new: u32,
) -> Measured {
    let mut prompt = shared.to_vec();
    prompt.extend_from_slice(tail);
    let id = engine.admit(&prompt, max_new).expect("admit");
    let started = Instant::now();
    let generation = engine.generate(id).expect("generate");
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    engine.release(id).expect("release");
    Measured {
        ms,
        processed: generation.processed_tokens,
        reused: generation.reused_tokens,
        tokens: generation.tokens,
    }
}

#[test]
#[ignore = "prefill is a release-mode measurement; the gate runs it with --ignored --release"]
fn prefix_cache_reuses_a_shared_prompt() {
    let Some(path) = model_path() else {
        eprintln!("no model: set VIPERA_TEST_MODEL");
        return;
    };
    // 480 tokens that are a plausible shared system prompt plus 4 that differ.
    let shared: Vec<u32> = (0..480u32).map(|i| 1000 + (i * 37) % 20_000).collect();
    let tail = [11u32, 22, 33, 44];

    let mut produced = Vec::new();
    let mut quick = Vec::new();
    for cache in [false, true] {
        let mut engine = engine(&path, cache, KvCacheType::F16);
        // Request one seeds the KV (parked when the cache is on); its time is not measured.
        request(&mut engine, &shared, &[500, 501, 502, 503], 1);
        // One generated token keeps the measurement to the prompt pass plus a single decode.
        let measured = request(&mut engine, &shared, &tail, 1);
        println!(
            "prefix cache {:<3}: {:>8.1} ms, processed {:>4} tokens, reused {:>4}",
            if cache { "on" } else { "off" },
            measured.ms,
            measured.processed,
            measured.reused,
        );
        assert_eq!(
            measured.reused,
            if cache { shared.len() } else { 0 },
            "prefix cache {}: the repeated prompt must reuse exactly the shared prefix",
            if cache { "on" } else { "off" }
        );
        quick.push(measured);
        // A turn that generates: the copied prefix must give the tokens a computed one gives.
        produced.push(request(&mut engine, &shared, &tail, 12).tokens);
    }
    assert_eq!(
        produced[0], produced[1],
        "a copied prefix must not change the tokens"
    );
    assert!(
        quick[1].processed < quick[0].processed,
        "cache on must compute fewer tokens: off {} vs on {}",
        quick[0].processed,
        quick[1].processed
    );
    println!(
        "twelve tokens from a copied prefix are the ones a computed prefix gives: {:?}",
        produced[1]
    );
}

/// The cache is a byte copy of another request's KV, so it is only sound if a position's stored
/// KV depends on the token and the position and not on the chunk it arrived in. F16 KV stores the
/// row as computed; Q8_0 and Q4_0 quantize it, so this asks the same question of each type.
fn supported(path: &PathBuf, kv_type: KvCacheType) -> bool {
    let bytes = std::fs::read(path).expect("model bytes");
    let file = GgufFile::parse(&bytes).expect("gguf");
    let backend = CpuBackend::from_bytes(bytes, &file).expect("backend");
    backend.config().kv_bytes_per_token_for(kv_type).is_some()
}
#[test]
#[ignore = "prefill is a release-mode measurement; the gate runs it with --ignored --release"]
fn prefix_cache_gives_the_same_tokens_for_every_kv_type() {
    let Some(path) = model_path() else {
        eprintln!("no model: set VIPERA_TEST_MODEL");
        return;
    };
    let shared: Vec<u32> = (0..480u32).map(|i| 1000 + (i * 37) % 20_000).collect();
    let tail = [11u32, 22, 33, 44];

    for kv_type in [KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0] {
        if !supported(&path, kv_type) {
            println!("{kv_type:?} KV: this backend cannot store it, skipped");
            continue;
        }
        let mut produced = Vec::new();
        for cache in [false, true] {
            let mut engine = engine(&path, cache, kv_type);
            request(&mut engine, &shared, &[500, 501, 502, 503], 1);
            produced.push(request(&mut engine, &shared, &tail, 12));
        }
        assert_eq!(
            produced[0].reused, 0,
            "{kv_type:?}: with the cache off no prefix may be reused"
        );
        assert_eq!(
            produced[1].reused,
            shared.len(),
            "{kv_type:?}: the whole shared prefix must be reused"
        );
        assert!(
            produced[1].processed < produced[0].processed,
            "{kv_type:?}: cache on must compute fewer tokens: off {} vs on {}",
            produced[0].processed,
            produced[1].processed
        );
        assert_eq!(
            produced[0].tokens, produced[1].tokens,
            "{kv_type:?}: a copied prefix changed the tokens"
        );
        println!(
            "{kv_type:?} KV: reused {:>3}, tokens {:?}",
            produced[1].reused, produced[1].tokens
        );
    }
}

/// `set_prefix_cache` must change behavior, not just a field: a donor is reused only while the
/// cache is on, and turning it off frees what was parked. A setter that did nothing would leave
/// one of these three requests reusing the wrong prefix.
#[test]
#[ignore = "prefill is a release-mode measurement; the gate runs it with --ignored --release"]
fn set_prefix_cache_changes_whether_a_prefix_is_reused() {
    let Some(path) = model_path() else {
        eprintln!("no model: set VIPERA_TEST_MODEL");
        return;
    };
    // Two blocks of shared tokens, with tails that cannot extend the common prefix.
    let shared: Vec<u32> = (0..32u32).map(|i| 1000 + i).collect();
    let tail = [11u32, 22, 33, 44];

    let mut engine = engine(&path, false, KvCacheType::F16);
    request(&mut engine, &shared, &[500, 501, 502, 503], 1);
    let cold = request(&mut engine, &shared, &tail, 1);
    assert_eq!(cold.reused, 0, "cache off: no prefix may be reused");

    engine.set_prefix_cache(true);
    request(&mut engine, &shared, &[600, 601, 602, 603], 1);
    let warm = request(&mut engine, &shared, &tail, 1);
    assert_eq!(
        warm.reused,
        shared.len(),
        "cache on: the shared prefix must be reused"
    );

    engine.set_prefix_cache(false);
    let cold_again = request(&mut engine, &shared, &tail, 1);
    assert_eq!(
        cold_again.reused, 0,
        "turning the cache off must free the parked donor"
    );
}
