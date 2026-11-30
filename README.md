# vipera.rs

[![ci](https://github.com/vipera-iso/vipera.rs/actions/workflows/ci.yml/badge.svg)](https://github.com/vipera-iso/vipera.rs/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
![engine dependencies](https://img.shields.io/badge/engine%20dependencies-0-brightgreen.svg)
![msrv](https://img.shields.io/badge/rustc-1.99-blue.svg)

A CPU-first inference engine for GGUF models, written in Rust. It parses the file, plans memory,
tokenizes, samples, generates, and serves an OpenAI-compatible chat endpoint. No third-party crates
in the engine itself: the workspace's two dependencies sit outside it and are recorded rather than
quietly assumed — `rustls` for TLS in `vipera serve` (`EXC-002`), `cudarc` for the CUDA backend
(`EXC-006`) — in [`CONSTRAINTS.md`](CONSTRAINTS.md).

## Recent wins

| Direction | Mechanism | Switch | Numbers (see [`docs/benchmarks.md`](docs/benchmarks.md)) |
|---|---|---|---|
| H1 — tile-GEMM attention, **the default since 2026-11-28** (attention −47% at ~4k) | Two AVX-512 GEMMs over a 32×64 tile instead of a dot per key, and single entries take the tile too, so the reduction order is chunk-invariant | **on**; `VIPERA_ATTN_GEMM=0` or `VIPERA_ATTN_QBLOCK=0` restores the per-entry path | merged #65; attention 22–23% → 16% of a ~4k chunk, chunk ~641 → ~622 ms (ledger "q-block default on — 2026-11-28") |
| Tile attention, cheaper per row (bit-identical) | Query heads of a KV head in one GEMM for narrow tiles, AVX-512 V decode and a register-transposed K decode, 4x2 GEMM blocks, vector softmax max | always on | one thread, Xeon VM: decode row 3.0-3.4x faster (still 1.1-1.3x the old serial kernel), 128-row chunk at 4k history −33%; same output hash as before (ledger "Attention tile at depth — 2026-11-30"; not yet run on the i5 or end to end) |
| Decode attention over KV blocks | The history cut into 1024-position blocks at fixed offsets, a row's attention the in-order merge of one softmax state per block; few-row passes over 2048+ positions run the blocks on the physical cores | always on | bits independent of chunk size and worker count (tests), within 1e-5 of the unsplit walk, one block = old bits; multi-core gain **not measured** (1-vCPU box), model 2-2.7x per layer at 4096 (ledger "KV blocks") |
| H2 — RefineKV port (decode attention ≈ neutral on this machine) | Top-N per head in `attention_streaming_heads` | `VIPERA_KV_REFINEKV` | ledger "H2: RefineKV port — 2026-11-24", branch `perf/kv-refinekv` |
| H3 — DisSparse port (prefill, neutral on this machine) | Top-N rows per query entry in `attend_rows_sparse` | `VIPERA_PREFILL_SPARSE` | ledger "H3: DisSparse port — 2026-11-24" |
| H4 — TriAttention phase 1 (fused prefill skip, measurement pending) | Skip prefill tiles below threshold in `attend_rows_shared` | `VIPERA_TRIATTENTION` | ledger "H4: TriAttention phase-1 — 2026-11-24", branch `perf/attn-triattention` |
| 8x8 decode repack (A1) | `block_q4_Kx8` decode row-kernel path, `vpdpbusd` | `VIPERA_Q4K8` | step −34.8%, decode +53% (Pha 1b) |
| W1a tiled-band activation | Per-256 activation scales (`VIPERA_TILED_A`, opt-in) | `VIPERA_TILED_A` | the 0.58x prefill of 2026-11-25 was a re-quantize per worker call; 2026-11-29 it costs ~4% of a chunk instead of 75%, and stays off for the numeric policy (ADR-005) |

## Where it stands

One laptop, not a claim about yours: i5-11300H (4 cores, 8 threads), `VIPERA_THREADS=8`,
Qwen2.5-1.5B Q4_K_M, f16 KV, against llama.cpp `e574a17` (build 466), CPU only, same threads and
model. Every row is a dated section in [`docs/benchmarks.md`](docs/benchmarks.md), including the ones
that lost.

| | vipera | llama.cpp, same machine | vipera / llama.cpp |
|---|---:|---:|---:|
| prefill, 128 tokens | 233 tok/s | 229 | 1.01x |
| prefill, 512 tokens | 221 tok/s | 222 | 0.99x |
| prefill, 1024 tokens | 203 tok/s | 210 | 0.97x |
| prefill, 4096 tokens | 145 tok/s | 166 | 0.87x |
| decode, shallow | 29.5 tok/s (33.9 ms/step) | 37.2 | 0.79x |
| decode, 4k of history | 24.2 tok/s | 25.3 | 0.96x |
| decode, 32k of history, window 2048 | 28.0 tok/s (35.8 ms/step) | not measured | — (6.8 tok/s with the full history) |
| KV held for a windowed 32k run | 61 MB | not measured | — (896 MB with the full history) |

Decode baseline recorded via CLI, 2026-11-24 (`vipera generate` reports `tokens_per_second` in
its `--json` output): two runs of `vipera generate
~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf --prompt "The capital of France is"
--max-tokens 32 --json` → 25.90 / 26.01, mean ≈ **26.0 tok/s** (avx512-vnni, this machine).

Prefill is level at 128 and 512 tokens (1.01x and 0.99x), 3% behind at 1024 and **13% behind at
4096**; decode is **21% behind** at shallow depth. Those five rows (128 through shallow decode) were
measured in one session on 2026-11-24, vipera from its own chunk/step clock and llama.cpp from
`llama-bench`, so they are comparable; the 4k and 32k rows are older.
An earlier version of this table had prefill level at 4096 and decode at parity: those vipera figures
came from summing `PROFILE` running averages, which undercounts by ~11% (the ledger's measurement
note and its "corrected method" section explain it), and the claim is withdrawn. Prefill cost is not
batch width: the matvecs cost the same per chunk at 4k as at 1k, while attention grows with the
history, from 6% of the first chunk to 41% of a 4k one.

Against the hardware rather than another engine: the Q4_K and Q6_K kernels stream weights at
29–30 GB/s (68–70% of the 43 GB/s this machine can read at all), and the output projection reaches
84% of it.

### Repacking the weights, and what it is worth

llama.cpp's prefill is measured here at 217–227 tok/s (512 tokens), against an engine that measured 172 in that session and 221 in the 2026-11-24 re-measurement, and ik_llama.cpp at 268.7 / 199.4
tok/s at 512 / 4096 tokens against 209.6 / 140.3.

- **Ubatch is not it.** Running ik_llama.cpp at `-ub 128`, 256 and 512 moves it by 3–8%, not 15–20%.
- **The per-dot broadcast is not it either.** The tiled kernel spends one `vpbroadcastd` and one
  scratch load per `vpdpbusd`, where ik_llama.cpp reads a packed `__m512i` of weights and broadcasts
  the activation instead. Both microkernels for the same 16×16 tile were timed against each other
  (`repacked_gemm_form_against_the_broadcast_form`): 496–507 GFLOPS broadcast, 366–508 repacked, a
  median of +0.3%, and the one −26% run was a load spike.

What is left of that idea is the **unpack**, which the ledger already priced at 8.8% of the Q4_K
phase: splitting the nibbles, unpacking twelve header bytes and converting four f16 values per
row-block on every call. A tensor repacked at load removes that work, at 2.2× the bytes (i8 codes
plus two f32 per sub-block, 320 against 144), so it is a trade the engine has not taken: it buys at
most 5–6% of a prefill chunk and costs 2.2× the model's resident weights. Both numbers are in
[`CONSTRAINTS.md`](CONSTRAINTS.md) under `Rejected` with the way they were measured.

## Quick start

Requires stable Rust (edition 2024, toolchain pinned by `rust-toolchain.toml`). No system libraries,
no network, no GPU.

```bash
cargo build --release

# Look at exactly what a model will cost before loading it
./target/release/vipera model-info model.gguf
./target/release/vipera plan      model.gguf --ctx 4096 --kv-type q8_0
./target/release/vipera verify    model.gguf --ctx 4096

# Generate, and serve
./target/release/vipera generate  model.gguf --prompt "The capital of France is" --max-tokens 12 --temperature 0
./target/release/vipera serve     model.gguf --port 8080 --api-key sk-local
```

```bash
curl -s localhost:8080/v1/chat/completions \
  -H 'authorization: Bearer sk-local' -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

## What works today

- **GGUF** v3 parsing: metadata, tensor directory, quantized blocks (Q4_K, Q6_K, Q8_0, F32).
- **Memory planning** before load, and `verify` to compare the prediction with what the model
  actually costs.
- **Tokenizer** from the model's own vocabulary, with chat templates and generation prompts.
- **Sampling**: greedy, temperature, top-k, top-p, min-p, repetition, presence and frequency
  penalties, per-token `logit_bias`, seeded RNG.
- **Generation** on the CPU, with a KV cache in `f16` or `q8_0`, streamed to stdout token by token.
- **RoPE scaling** (linear and YaRN, from the model's `rope.scaling.*` metadata): a model
  extended past its training length rotates the way llama.cpp rotates it; a model without the
  keys is bit-identical to before. CPU only (the CUDA backend refuses such a model). Held to the
  ggml formula in unit tests and to llama.cpp's logits on a file whose metadata was set to YaRN
  (same argmax at 64 and 6001 tokens, ledger 2026-11-24); not yet run on a model trained with YaRN.
- **Long context**: an optional sliding window (`VIPERA_ATTN_WINDOW`, 0 by default) over the first
  `sinks` tokens plus the last `window` positions, which keeps a decode step flat at depth, and a
  ring KV that holds only the blocks that window can reach (61 MB at 32k instead of 896 MB). It is
  lossy and opt-in: the model cannot see the middle of its history.
- **Prompt-lookup speculation** (on for greedy turns; `VIPERA_SPECULATIVE=0` disables): verifies a
  longest-match n-gram draft in one weight read, growing the draft while it lands, and keeps the
  token stream bit-identical; measured 1.6–1.7× on repetitive prompts and 1.02–1.05× on quoted text.
  A turn only speculates when it is the only one decoding, so concurrent requests keep sharing
  weight reads through the batch.
- **Prefix cache** (off; `VIPERA_PREFIX_CACHE=1` or `Engine::set_prefix_cache(true)` turns it on): a
  request that finishes normally keeps the KV of its prompt, and a later request copies the longest
  prompt prefix it shares with one, at least a block long, instead of computing it. Kept blocks are
  given back to any allocation that needs them, so they never cause a refusal; at most 32 prompts
  are kept. Only prompt positions are offered, never tokens a request generated.
- **HTTP server** (`vipera serve`): `POST /v1/chat/completions` and `POST /v1/completions`
  (streaming SSE and non-streaming), request `stop` sequences, streamed usage
  (`stream_options.include_usage`), token logprobs with top alternatives, up to four `n` choices on
  the non-streaming path, `response_format: json_object`/`json_schema` validation, `GET /v1/models`,
  `/health`, `/ready`, `/metrics`, `/slots`, `/tokenize`, `/detokenize` and `POST /v1/embeddings`.
  See [`docs/openapi.yaml`](docs/openapi.yaml) and [`docs/http-api.md`](docs/http-api.md) for the
  full contract and copy-paste curl examples. Bearer auth, error envelopes, and a per-key (or per-peer)
  request budget (600/min by default, `--rate-limit N`, `--rate-limit 0` turns it off). `--tls-cert`/`--tls-key`
  serve HTTPS and re-read the files when they change; a build with `--features acme` can order and
  renew the certificate itself (`--acme-domain`, HTTP-01). Every request writes one JSON line to stderr
  (`{"event":"request","peer":…,"method":…,"path":…,"status":…,"micros":…}`, the same shape
  `vipera generate` prints), and `VIPERA_ACCESS_LOG=0` silences it.
- **CUDA generation** (`--features cuda`, `generate --backend cuda`): the same `ForwardPass` on one
  device, Q4_K/Q6_K weights and `f16` KV, one request at a time. Prefill is one position per weight
  read and the speculative draft is off; `--kv-type q8_0` and `VIPERA_ATTN_WINDOW` are refused with
  the reason instead of being ignored.
- **AVX2 and VNNI quantized kernels** (Q4_K, Q6_K), selected at runtime and checked against the
  scalar reference. `vipera profile` prints the level the engine will use (`cpu_simd`: `avx512-vnni`,
  `vnni256`, `avx2`, `neon` or `scalar`), so a mixed fleet can see which host fell back.
- **Tiled attention** (on by default since 2026-11-28; `VIPERA_ATTN_GEMM=0` or
  `VIPERA_ATTN_QBLOCK=0` restores the per-entry path): a `32×64` tile serves a block of queries from
  one decode of the K/V rows and both GEMMs, and single entries take the same path, so a position's
  logits no longer depend on how many tokens share its chunk (`logits_each_matches_single_passes`).
  At ~4k tokens that is −47% attention and ~3% of a chunk; it regroups the softmax sums, so it is
  within rounding of the per-entry path but not bit-identical.
- **8x8 repacked decode** (Q4_K, `VIPERA_Q4K8`, opt-in — `=1` turns it on): the decode row-kernel
  path packs 8 rows as the ggml `block_q4_Kx8` and dots with `vpdpbusd`. It changes the activation
  granularity. The weights are now repacked once at load time (2026-11-26), which removed the
  0.49x per-call cost, but the kernel still measures 0.90-0.93x the row kernel on decode, so it
  stays opt-in.
- **W1a tiled-band activation** (`VIPERA_TILED_A`, opt-in — `=1` turns it on): the prefill tiled band reads one
  scale per 256-value block (`TiledActivation`, `fill_rows_batch`) plus 16 raw-`x` sums per block.
  The 0.58x prefill of 2026-11-25 was the activation being quantized again inside every worker call —
  fixed on 2026-11-29 (built once per activation, AVX2 quantizer), which leaves it at ~+4% of a chunk
  on 708- and 3,499-token prompts. It stays opt-in for the numeric policy, not for speed.
- **Prefill-sparse attention** (`VIPERA_PREFILL_SPARSE`, default off) and **RefineKV**
  (`VIPERA_KV_REFINEKV`, default off) — the two experiments in the "Recent wins" table.

## How the repo is held to its numbers

This is the part that decides whether a change lands, and it is the reason the tables above are
trustworthy:

- **A gate, not an opinion.** Every change passes `cargo fmt --all --check`,
  `cargo clippy --workspace --all-targets --locked -- -D warnings`, and `cargo test --workspace
  --locked`; CI runs the same on every push.
- **A ledger.** A performance change ships with a before and after in [`docs/benchmarks.md`](docs/benchmarks.md).
  A change that cannot show a number is reverted, a change that measures neutral is reverted too,
  and the number is written down first so nobody builds the same dead end twice.
- **A written bar.** [`CONSTRAINTS.md`](CONSTRAINTS.md) is the quality floor, with every exception
  (a dependency, a toolchain) carrying an owner and an expiry instead of being assumed.
- **Exactness where it is promised.** The f16 attention kernel is checked bit for bit against
  decoding the layer first (`streaming_attention_is_bit_identical_to_decoding_the_layer_first`), so
  a faster path that changes the last bits cannot land by accident.

## Layout

```text
Cargo.toml                    workspace: 10 library crates, 1 binary
crates/
  vipera-errors/              error type and exit-code mapping
  vipera-traits/              the interfaces a backend and an algorithm implement
  vipera-core/                GGUF reader, hardware probe, memory planner
  vipera-conformance/         the suite every backend must pass
  vipera-tokenizer/           vocabulary, BPE, chat rendering
  vipera-sampler/             RNG and sampling policies
  vipera-runtime/             pipeline, sequences, KV cache, engine
  vipera-backend-cpu/         quantized kernels, scalar reference, AVX2
  vipera-backend-gpu/         CUDA backend behind the same `ForwardPass` (one device, f16 KV)
  vipera-server/              HTTP server and JSON, behind `vipera serve`
bins/vipera/                  the `vipera` command (argument parsing only)
scripts/                      parity checks against llama.cpp
specs/001-vipera-rs-engine/   spec, plan, tasks, CLI and HTTP contracts
docs/design/                  ADRs and the performance specification
docs/benchmarks.md            the measurement ledger, losing experiments included
docs/benchmarks/              the surveys the plan was written from
```

## Documentation

| Where | What |
|---|---|
| [`specs/001-vipera-rs-engine/`](specs/001-vipera-rs-engine/) | specification, plan, CLI and HTTP contracts, session checkpoints |
| [`docs/design/`](docs/design/) | ADR-001 (the ggml Q4_K bind), ADR-002 (weight mapping), continuous batching, the performance spec |
| [`docs/benchmarks.md`](docs/benchmarks.md) | every experiment with a number: what won, what measured neutral, what would have to be true for a proposal to work |
| [`docs/benchmarks/`](docs/benchmarks/) | the CPU-algorithm survey and the llama.cpp gap report, and how to add a measurement |
| [`CONSTRAINTS.md`](CONSTRAINTS.md) | the quality bar the gate enforces, with each exception recorded rather than assumed |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | the gate, commit conventions, and what a performance claim has to carry |
| [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | how people are expected to behave here, and where to report it when they are not |
| [`SECURITY.md`](SECURITY.md) | what to report privately, and what is out of scope |

## Limitations

- **GPU**: `vipera-backend-gpu` implements `ForwardPass` on one CUDA device with `f16` KV, and
  `cargo test -p vipera-backend-gpu` holds it to the CPU backend through the runtime's KV buffer
  (passing on a GTX 1650: same argmax at both checkpoints, cosine 0.9997). `generate --backend cuda`
  reaches it, but only when the binary is built with `--features cuda`; a normal build is CPU only
  and refuses the flag by name. No Metal or Vulkan backend, no batched (prefill) kernel (device
  prefill is one position per weight read), no sliding window (a ring table is refused), no
  speculative draft (it reads through `logits_range`, which the device backend does not implement),
  and `verify` reports host memory only.
- **Prefill and decode against llama.cpp**: measured in one session on 2026-11-24 (vipera's own
  chunk/step clocks, `llama-bench` for the reference), prefill is level at 128 and 512 tokens
  (1.01x, 0.99x), 0.97x at 1024 and **0.87x at 4096**; decode at shallow depth is **0.79x**
  (29.5 vs 37.2 tok/s, 33.9 vs 26.9 ms/step). An earlier table reported both as level; its vipera
  numbers summed `PROFILE` running averages, which undercounts by ~11%, and that claim is withdrawn.
  The 4096 residual is attention growing with the history (6% of the first chunk at 1k, 41% of a 4k
  chunk) rather than batch width. The decode gap is the **Q6_K output projection**: 11.7 of the
  33.9 ms/step at 16.3 GB/s, against 31.6 GB/s for the Q4_K tensors and ~35 GB/s inferred for
  llama.cpp's same projection; `origin/main` and this branch measure the same step (33.1 vs 33.3 ms),
  so it is not a regression from this branch (ledger, 2026-11-24).
- **Algorithm registry**: pipeline stages exist, but the algorithm crates are not written, so the
  planner has a single CPU path to choose from.
- **Server**: TLS needs a certificate. An ACME client exists but is not in the default build:
  compile with `--features acme` and pass `--acme-domain` (plus optional `--acme-contact`,
  `--acme-directory`, `--acme-http-address`) to order and renew it over HTTP-01, writing the files
  `--tls-cert`/`--tls-key` name; without the feature those flags do not exist and you issue or renew
  out of band. Rate limiting is on by default (600/min per key, or per peer without a key;
  `--rate-limit N` changes it, `--rate-limit 0` turns it off), and a request whose plan does not fit
  in memory is refused rather than served.
- **Parity checks**: the continuation test compares against a usage recording of llama.cpp checked
  into `bins/vipera/tests/fixtures`, so it runs on a machine with only the model; point
  `LLAMA_SERVER` at a `llama-server` binary to compare against a live one instead.
- **Hardware floor**: the AVX-512 VNNI kernels are the fast path, and a CPU without them is
  correct but slower. Measured 2026-11-24 on the reference machine (wall clock, interleaved, same
  binary), the AVX2-only arm (`VIPERA_NO_VNNI=1`, `pmaddubsw`) ran prefill at **29.4 vs 142.6 tok/s**
  (4096 tokens; 32.3 vs 204.8 at 512) and decode at **21.0 vs 31.0 tok/s** — a 4.9–6.3× prefill gap
  and −32% decode. The tiled layout is over half of it: with VNNI but `VIPERA_TILED=0`, prefill
  measured 44.9 tok/s. That arm also runs a 32-token prompt chunk instead of 128 (`prefill_chunk`,
  `VIPERA_PREFILL_CHUNK` overrides it), measured 9% faster there and 15% slower on the tiled arm,
  and a 256-bit band that ports the tiled layout to `ymm` (`vpmaddubsw`, `VIPERA_TILED_AVX2=0` to
  turn it off): 92.6 tok/s at 512 and 79.5 at 4096, 2.9× and 2.6× the row kernel, which brings the
  gap to the 512-bit tile down from 4.9× to 1.8× at 4096.
  Greedy output is identical across the levels on a short prompt (32 tokens), but
  a long prefill sums in a different order, so a token can differ at temperature 0; the same build
  on the same machine is deterministic. Ledger: `docs/benchmarks.md`, 2026-11-24.
- **Tiled attention is not bit-identical**: the default path regroups the softmax sums, within
  ~1e-7 of the per-entry kernel on the test shapes, and on a real model that is enough to flip a
  greedy token (a 40-token probe reads `1000 times` on the per-entry path and `100 times,` on the
  tiled one). ADR-004 measured **+0.086% NLL over five texts** for that regrouping; re-measured on a
  reproducible five-text set when the default was flipped, it is **+0.049%** (4 of 5 texts worse,
  ledger 2026-11-28). The default accepts that price; `VIPERA_ATTN_GEMM=0` is the bit-stable path.
- **Activation precision**: Q4_K activations are multiplied as `i8` by default, so outputs agree
  with the `f32` path on the checked prompts but are not bit-identical to it; `VIPERA_Q4K_F32=1`
  runs Q4_K with `f32` activations, and its greedy continuation on the checked prompt is pinned by
  `bins/vipera/tests/fixtures/q4k_f32_continuation.json`.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first: the gate, the commit convention, and what a
performance claim has to carry. Work on a branch, merge through a pull request, and treat the CI
run for the merge commit as the confirmation. [`CONSTRAINTS.md`](CONSTRAINTS.md) is the bar the
review holds the change to. By participating you agree to the
[code of conduct](CODE_OF_CONDUCT.md).

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](LICENSE-MIT))

at your option, matching the `MIT OR Apache-2.0` declaration in `Cargo.toml`.
