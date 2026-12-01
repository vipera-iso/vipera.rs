# Benchmarks

The measurement ledger. Every performance claim in this repository points at a dated section below,
and the experiments that lost stay in it: a dead end that is written down is a dead end nobody builds
twice.

## The machine these numbers come from

Unless a section says otherwise: Intel i5-11300H (4 cores, 8 threads, AVX2, F16C, AVX-512 VNNI but
double-pumped), 2×DDR4-3200, Linux, the toolchain pinned by `rust-toolchain.toml`, Qwen2.5-1.5B-Instruct
Q4_K_M, `VIPERA_THREADS=8`, f16 KV cache. The measured DRAM ceiling on this box is 43 GB/s, and that
number is what most of the percentages below are relative to.

Two habits the numbers depend on:

- **Quote ratios, not milliseconds.** Absolute times here move by ~20% between runs because the
  session's own tooling holds a core; two arms measured back to back do not move by more than a point
  or two.
- **Compare the arms inside one process** when a change only moves scheduling, a cache hint or an
  address. The recipe is "How to measure a switch on this machine" below, and
  [`benchmarks/README.md`](benchmarks/README.md) indexes the rest of this directory.

## Template

Run on each hardware configuration, and record the model and the thread count with the result:

```bash
vipera profile --json
vipera plan model.gguf --ctx 4096 --json
vipera verify model.gguf --ctx 4096 --json
```

Record: CPU model, physical cores and `VIPERA_THREADS`; OS and `rustc --version`; the GGUF (arch,
quant, size); the llama.cpp build when comparing; and the exact command that produced the timing. A
number without those is not reproducible and does not settle an argument.

## DRAM ceiling — i5-11300H, 4 cores / 8 threads, 2×DDR4

Measured 2026-11-13, because "the Q4_K/Q6_K loops are memory-bound" was being argued instead of
checked. Method: official STREAM 5.10 (McCalpin) compiled with `gcc -O3 -march=native -fopenmp`,
`STREAM_ARRAY_SIZE=32000000` (256 MB per array, 768 MB working set, against 8 MiB L3), `NTIMES=10`;
plus a read-only kernel over 400 MB of `uint64` with four independent accumulators (a single
accumulator measures add latency, not bandwidth — the first attempt read 30 GB/s for that reason).
Best of 10 passes, `OMP_PROC_BIND=close`, two runs per thread count.

| Kernel | Streams | 4 threads | 8 threads |
|---|---|---|---|
| Copy | 1 read, 1 write | 39.7 GB/s | 38.8 GB/s |
| Scale | 1 read, 1 write | 27.2 GB/s | 29.6 GB/s |
| Add | 2 reads, 1 write | 30.3 GB/s | 31.2 GB/s |
| Triad | 2 reads, 1 write | 29.6 GB/s | 30.5 GB/s |
| read-only | 1 read | 42.8 GB/s | 41.7 GB/s |

Reading:

- **SMT buys nothing on a bandwidth stream.** 8 threads is within noise of 4, and on Copy it is
  slightly worse. Only the core count matters here.
- **Practical read ceiling ≈ 43 GB/s** on this machine, against 51.2 GB/s theoretical for DDR4-3200
  dual channel (≈84%). Triad's 30 GB/s is lower because it mixes writes and pays read-for-ownership
  — the wrong ceiling to quote for a weight stream.
- **A decode token reads 0.980 GB**, not the 1.117 GB file size: the tensor table is 1.111 GB and
  `token_embd.weight` is 125 MB (Q4_K), which decode never touches. At the 43 GB/s read ceiling the
  floor is **22.8 ms/token ≈ 44 tok/s**.
- Against that floor: vipera at 4 threads 34.0 ms/step = **28.8 GB/s (67%)**, at 8 threads 31.3 ms =
  **31.3 GB/s (73%)**; llama.cpp 39.04 tok/s (4 threads) = **38.3 GB/s (89%)**. So the loops are
  memory-bound, but vipera is not *at* the wall. The gap to llama.cpp is 1.34x at equal thread
  count, and the levers that were tried and measured negative are listed under "Decode headroom"
  below — it is not prefetch.

## llama.cpp CPU baseline — same machine, same model

Measured 2026-11-13 to replace the second-hand `pp128 256 / tg64 34.7` in `HANDOFF.md`, which does
not reproduce here. Upstream `ggml-org/llama.cpp` build **5676dfb** (0.9.0-dev), cloned fresh; the
local `vipera.cpp` fork does not compile at 49e1485 (`k_scale_lane_idx undeclared` in
`ggml/src/ggml-cpu/arch/x86/quants.c`).

Build: `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_AVX512=ON -DGGML_NATIVE=ON
-DGGML_OPENMP=ON -DGGML_VULKAN=OFF`, then `--target llama-bench`. Model:
`qwen2.5-1.5b-q4km.gguf` (1.04 GiB, Q4_K_M). Command: `llama-bench -m <model> -p 128 -n 64 -t <T>
-r 3 -ngl 0`.

| threads | pp128 (t/s) | tg64 (t/s) |
|---|---|---|
| 8 | 209.06 ± 0.62 | 37.13 ± 0.46 |
| 4 | 211.26 ± 1.05 | **39.04 ± 0.03** |

vipera on the same run of measurements: `pp128` 44.4–45.0 t/s, `tg` at ctx 32 28.1–32.0 t/s
(4 threads 34.0 ms/step, 8 threads 31.3 ms/step).

Verdict: **prefill gap 4.6x** (209.06 / 45.0), **decode gap 1.16–1.34x** depending on thread count.
At equal 4 threads llama.cpp streams 38.3 GB/s (89% of the read ceiling) against vipera's 28.8 GB/s
(67%).

**Measurement caveat:** the governor is `powersave` and cannot be changed without root, so core
frequency swings between 0.7 and 3.8 GHz; repeated runs of the same binary differ by up to 15%
(31.3–36.3 ms/step for identical settings). Single samples are not comparable — use best-of-N or
median, and compare within one session.

## Decode headroom — what does not work

Both ideas in the obvious list were already implemented and measured on this machine, and both lost:

- **Software prefetch of weight rows** (`_MM_HINT_T0`, four rows ahead): 31.5 GB/s against **40.3
  GB/s** without the hint, on a 200 MB Q4_K tensor at eight threads. The hardware streamer already
  runs ahead of the loop, and the hint evicts the activation block the kernel rereads every row.
  Removed; the comment in `quant.rs` keeps the number.
- **Two rows in flight (row blocking)**: 0% at every thread count — the loop is bound by instruction
  throughput, not load latency, so overlapping rows buys nothing. Recorded in `fill_rows_batch`.


**Grouping the projections did not help (2026-11-13).** `wq`/`wk`/`wv` share one activation, as do
`wg`/`wu`; grouping them turned seven dispatches a layer into five. Bit-identical, and 24 interleaved
32-token runs gave a paired `group / base` median of **0.999** on `compute` micros (min 0.927, max
1.097) — no effect. One dispatch is 8.4 us and the whole non-dot remainder of a step is 0.90 ms of 40,
so two dispatches a layer were never going to show. Reverted; full record in
`docs/design/continuous-batching.md`.

## Head-to-head after the activation-quantization change — 2026-11-14

llama.cpp build **9183a55**, cloned fresh and built with `cmake -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`
(the `/tmp/llamacpp` checkout used for 2026-11-13 was gone), model `qwen2.5-1.5b-q4km.gguf`, all at 8
threads. `llama-bench -m <model> -p 128 -n 64 -r 3 -t 8` and `-p 512 -n 0 -r 3`.

| | vipera | llama.cpp | gap |
|---|---|---|---|
| pp128 (t/s) | 159.6 | 199.67 ± 1.48 | 1.25x |
| pp512 (t/s) | 123.9 | 200.39 ± 2.38 | 1.62x |
| decode (ms/step) | 32.6 at ctx 32 | 28.4 at ctx 128+ (`tg64` 35.26 ± 0.08 t/s) | 1.15x |

For reference, the pre-change column of the same session: pp128 115.5, pp512 96.2, decode 34.5. The
one-pass activation quantizer moved all three; the prefill gap against llama.cpp shrank from 1.72x to
1.25x at `pp128` but stays 1.62x at `pp512`, where four 128-token chunks pay four passes over the
weights.

### The repacked 8x8 Q4_K GEMM would not help — measured

Before porting ggml's `block_q4_Kx8` GEMM into the prefill path, both kernels were timed on the shape
the ADR-001 prototype uses (8960 weight rows x 1536 cols x 128 activation rows), one thread, same
session:

| kernel | time | GFLOPS |
|---|---|---|
| ggml `ggml_gemm_q4_K_8x8_q8_K` on repacked weights (`vipera-ggml` shim) | 20.7 ms | **170.0** |
| vipera `q4k_matvec_tiled_range` (AVX-512 VNNI tiled, no repack) | 17.74 ms | **198.6** |
| vipera, same kernel, 8 threads | 4.54 ms | 776 |

The existing kernel is 17% ahead of the repacked one at equal thread count and scales to 776 GFLOPS
over eight threads, so the integration has no headroom to win: it would add a load-time repack of
~625 MB of weights and an FFI/C toolchain for at best nothing. Not integrated. The earlier "8-row
layout first" recommendation in `docs/benchmarks/beating-llamacpp.md` was based on kernel-quality
work measured on other CPUs; on this one the layout is a loss.

Where a prefill chunk's time actually goes (`VIPERA_PROFILE_STEP=1`, 128-token chunk): q4k **59%**,
q6k **17%**, attention **11%**, norm 2%, rest 11%. With Q4_K already at 59% of the chunk and 776
GFLOPS in the kernel, the remaining prefill gap is not in the Q4_K matmul.

### Q4_K block scales via F16C — evaluated, not shipped

The patch replaces the branchy `f16_to_f32` widening of `d` and `dmin` with one `vcvtph2ps` per block
in `q4k_dot`, `q4k_dot_batch`, `q4k_dot_batch_vnni` and `q4k_dot_vnni` (and, in the version measured
here, in `q4k_matvec_tiled_range` too). With the patch applied, the widened exhaustive test — which the
patch also tightens from "both are NaN" to `to_bits` equality — passes over all 65536 patterns, so the
instruction is bit-identical to the software conversion.

Paired runs, old and new binaries alternating inside one session (`win_vs_llama`,
`prefill_vs_decode`, three pairs):

| | before (ms) | after (ms) |
|---|---|---|
| pp64 chunked | 370.1 / 386.0 / 395.1 | 387.0 / 392.2 / 396.1 |
| pp128 chunked | 766.7 / 763.5 / 784.3 | 778.3 / 789.9 / 791.1 |
| pp512 chunked | 4079 / 4130 / 4177 | 4106 / 4138 / 4149 |
| decode ctx 32, ms/step | 31.9 / 32.2 / 32.6 | 32.6 / 33.1 / 32.8 |

The direction is slightly *negative* in every column, which is this machine's frequency noise rather
than a real loss, but it is certainly not a win. The compute-bound microbench (`q4k_dot_throughput`,
8960x1536 single thread, L3-resident, best-of-rounds over 20 invocations per build) agrees: 0.985 ms
before against 0.971 ms after, identical medians at 0.970.

Why it cannot matter here: the conversion is paid twice per 144-byte block, about ten instructions
each, so removing it entirely is bounded by ~1.1M instructions out of ~400M cycles in a decode pass at
eight threads (**≤0.3%**), and by ~0.02% of a prefill chunk, where the tiled kernel reads the scales
once per 32-row window instead of once per row per half. At eight threads the Q4_K kernel is
bandwidth-bound anyway (33.0 GB/s against a 42.8 GB/s read ceiling), so ALU work in the block prologue
is free.

Cost: `available()` gains an F16C requirement, so an AVX2-without-F16C CPU would lose every vector
kernel (attention, quantize, Q6_K) to save this. Not shipped; these numbers are here if a compute-bound
target (single thread, small batch) ever makes 0.3% worth the gate.

**The Q4_K kernel is not where the 65% goes (2026-11-13).** Per-shape table from
`VIPERA_PROFILE_STEP=1` (8 threads, `--ctx 128`, 20 tokens):

| shape | bytes/pass | ms/pass | GB/s |
|---|---|---|---|
| Q4_K 8960x1536 (`wg`, `wu`) | 431 MB | 13.15 | **33.0** |
| Q4_K 1536x1536 (`wq`, `wo`) | 37 MB | 3.98 | **18.7** |
| Q4_K 1536x8960 | 36 MB | 3.91 | 27.7 |
| Q4_K 256x1536 (`wk`) | 6 MB | 1.65 | **5.6** |
| Q6_K 1536x8960 (`wd`) | 355 MB | 5.51 | 28.7 |
| Q6_K 151936x1536 (`output`) | 103 MB | 5.17 | 37.1 |
| Q6_K 256x1536 (`wv`) | 6 MB | 0.59 | 7.6 |

The kernel itself is at 38.2 GB/s on a flat 63 MB buffer at 4 threads (12.1 at one), against 42.8 for
STREAM, and the shape carrying 87% of the Q4_K bytes already runs at 33.0 in the step. The loss is the
small shapes: 9% of the bytes, 25% of the Q4_K time, and it is DRAM latency rather than bandwidth
(0.22 MB = 55 pages). Running sub-0.5 MB tensors on the calling thread made it worse — q4k median
23.10 -> 23.37 ms, q6k 11.36 -> 11.80 over five runs — because one thread exposes the latency the pool
hides. Reverted.

What the thread curve says instead (decode ctx 32, same session):

| threads | ms/step | tok/s | GB/s |
|---|---|---|---|
| 1 | 97.7 | 10.2 | 10.0 |
| 2 | 56.4 | 17.7 | 17.4 |
| 4 | 34.0 | 29.4 | 28.8 |
| 8 | 31.3 | 32.0 | 31.3 |

The first thread already reaches ~10 GB/s, which is what one core gets from this memory subsystem
(STREAM read-only at 4 threads is 42.8 GB/s, i.e. 10.7 per thread). Going 1 → 4 threads scales 2.9x
instead of 4x, so the loss is in how the four streams share the memory system while also running the
per-block integer work — not in a missing prefetch and not in row latency.

### `silu_mul` was the whole "rest" bucket, and it vectorises at 2.4x — 2026-11-14

The chunk profile had an 11% `rest` bucket nobody had opened. Instrumenting it per chunk (b128,
Qwen2.5-1.5B Q4_K_M, one thread, temporary counters since reverted) put every millisecond of it
somewhere:

| part | ms per 128-token chunk | share of rest |
|---|---|---|
| `silu_mul` (28 layers x 128 x 8960) | 67–69 | 76% |
| rope + `kv.write` | ~16 | 18% |
| residual adds | 3.4 | 4% |
| bias adds | 1.7 | 2% |
| embedding gather | 0.05 | 0% |

So the bucket was one function: SwiGLU's `up * silu(gate)`, 32.1M elements per chunk, run scalar.
It is now AVX2 with `_mm256_div_ps` feeding the same exp polynomial the scalar code uses, and the
same operation order — the point was to not move the logits, so the vector path is bit-identical,
not merely close:

- `simd::tests::silu_mul_matches_the_scalar_one_bit_for_bit` compares `f32::to_bits` over -200..200
  in 1/256 steps, 200k random bit patterns, the specials (±0, denormal, ±inf, NaN) and tails that
  are not a multiple of 8.
- Microbench (`silu_mul_cost`, 11.0M elements, single thread, three runs each): scalar 22.66 / 21.44
  / 20.33 ms, AVX2 9.41 / 9.26 / 8.38 ms. **2.4x**, not 8x — 11M x 4 bytes x 2 arrays is 88 MB
  touched, so the kernel is DRAM-bound at this size, and the floor is the bytes.

End to end, measured as the share of the chunk rather than in tok/s, because this session ran at
load average 5 on 4 cores and wall clock moved ±25% between runs. The rest bucket inside a chunk,
same machine, alternating binaries:

| run | rest, scalar | rest, AVX2 |
|---|---|---|
| a | 114.31 ms (10%) | 55.79 ms (5%) |
| b | 104.34 ms (10%) | 39.02 ms (6%) |

The share is frequency-independent, so it survives the noise the absolute times do not: rest halves,
about 55 ms off a 1.0 s chunk. The `exp` helper also saturated `whole as i32` before adding the
exponent bias, so inputs beyond 2^22 wrapped to an exponent field of 0 and returned 0 instead of inf;
the vector path hit that in testing and both paths now clamp first.

### Where a prefill chunk's time goes, and what the kernel does inside it — 2026-11-14

A 128-token chunk on this machine splits as q4k 63%, q6k 17%, attention 12%, norm 2%, rest 6%. The
question that matters is whether the Q4_K phase is slow because of the kernel or because of the
bookkeeping around it, so both were timed separately with temporary counters (since reverted):

| quantity | measured |
|---|---|
| Q4_K batched products, whole call | 607 GFLOPS |
| ... the tiled kernel call alone | 786 GFLOPS |
| ... building the activation it reads | 830 ms against 6065 ms of kernel |
| the same kernel standalone, 8 threads | 776 GFLOPS |

The kernel in the model runs at the rate it runs at on its own, so there is no hidden overhead to
recover inside the Q4_K phase: 75% of a chunk is kernel work already at its measured ceiling, and the
gap to llama.cpp at the same prompt length (641 ms per chunk against 780) is not in this phase.

### Reusing one prepared activation across projections — measured, not shipped

`q`, `k` and `v` read the same normalised vector, and `gate` and `up` another, yet each product
rebuilt the activation: a copy of 128x1536 f32, its 32-value sums, and the `i8` rounding. Built once
per group instead — `prepare_batch` plus `matvec_pooled_batch_prepared` — the prefill chunk should
have dropped by the 32 ms per chunk that four saved preparations per layer come to, on a
`prepare_batch` measured at 0.29 ms per 128x1536 batch (1.5 ns/value, of which 0.08 ms is the
rounding and 0.20 ms the copy and sums).

It did not. Six alternating pairs, best of each: `pp128` 754.3 ms before, 758.1 ms after; `pp512`
4095 ms before, 4117 ms after. The medians lean the other way (782.5 -> 762.0 ms on `pp128`), which
is the size of the noise here, so the honest reading is "no measurable change" — and the isolated
microbench overstates what the copy costs inside the model, where the same buffers are recycled by
the allocator and stay in cache. Reverted: an API split with no measured payoff is not worth its
surface. What would move this properly is one allocation for the whole batch instead of 128 per
call, which the standalone number says is worth at most 20 ms of a 780 ms chunk anyway.

### Head-to-head, llama.cpp rebuilt for the same window — 2026-11-14

llama.cpp `9183a552e` rebuilt here (`GGML_NATIVE=ON`, Release) and run minutes apart from the engine,
so the two columns see the same load and the same clock. `llama-bench -r 3` for the reference,
best of two `prefill_vs_decode` runs for the engine.

| test | llama.cpp, 4 threads | vipera, 8 threads | ratio |
|---|---|---|---|
| pp128 | 199.18 ± 0.77 tok/s | 167.7 tok/s (763.2 ms) | 0.84 |
| pp512 | 194.18 ± 1.12 tok/s | 128.2 tok/s (3993 ms) | 0.66 |
| tg64 | 38.69 ± 0.07 tok/s | 30.3 tok/s (33.0 ms/step) | 0.78 |

Two things the table does not show. `llama-bench` runs a 512-token prompt as one pass, while the
engine spreads it over four 128-token chunks, which is why its `pp512` falls from 199 to 194 tok/s
and ours from 168 to 128: per 128 tokens llama needs 641 ms and the engine 763 ms at short context,
and the gap widens only because the engine's later chunks pay for a longer attention window. On
decode, llama reads the 1.117 GB of weights in 25.9 ms (43.2 GB/s, 97% of the 44.7 GB/s ceiling
measured in section 1); the engine reads them in 33.0 ms (33.8 GB/s, 76%).

### Attention in a prompt chunk: one worker per position — shipped, 2026-11-14

A chunk ran its matvecs on the pool and its attention on the caller, one entry at a time: at `pp512`
that was 66-75 ms of a 576-615 ms chunk (11-12%), and it was the part of the chunk that grew with
context. The rows of a chunk are independent, and so are the writes each produces, so the work now
goes to `min(VIPERA_THREADS, entries)` workers, each with its own scratch, in one `thread::scope` per
layer. Nothing about the arithmetic changed: every row does the same sums in the same order as a lone
`attend` call.

Measured with `prefill_vs_decode`, three runs each side, minutes apart, best of each:

| quantity | before | after |
|---|---|---|
| attention, chunk of `pp512` | 66.1 / 70.9 / 74.9 ms | 30.8 / 32.3 / 33.8 ms |
| chunk wall time | 575.8 / 596.6 / 614.9 ms | 555.7 / 574.6 / 590.6 ms |
| `pp512` | 4140 ms, 123.8 tok/s | 3188 ms, 160.6 tok/s |
| `pp128` | 757.9 ms, 168.9 tok/s | 707.0 ms, 181.0 tok/s |
| `pp64` | 375.3 ms, 170.5 tok/s | 360.0 ms, 177.8 tok/s |
| decode, ctx 32 | 31.7 ms/step | 31.5 ms/step |

The end-to-end gain at 512 is larger than the 35 ms the chunk profile gives back, which is what the
old chunk-by-chunk lines looked like under a different split; the wall-clock column is the one to
quote. Chunk speedup over token-by-token prefill went from 4.75x to 6.31x.

Bit-identity was checked against the pre-change build on a 512-token prompt: the logits hash over the
whole vocabulary is `e9bf2869cdfc7212` on both, and a three-step decode after it hashes to
`af6c31d79d0e4777` on both. The in-tree `logits_each_matches_single_passes` still passes with the
model set.

What was measured and rejected: splitting one entry's **heads** instead, which is the only way to
spread a decode step's attention, made decode at ctx 1024 slower (45.3 -> 48.7 ms/step) because each
worker decodes the same KV rows again and eight spawns per layer cost more than twelve heads divide.
Attention is therefore split by entry only, and a lone decode step keeps the serial kernel.

### One KV decode shared by the whole chunk — measured, not shipped

Every entry of a chunk decodes its own copy of the layer to `f32` (the streaming arm twice over), so
a 128-token chunk reads each row of the same history about 128 times, and the entries' histories are
prefixes of one another: one `load_layer` of the chunk's longest history could serve all of them, at
`2 * positions * width` f32 of buffer (16 MB of ceiling was chosen for a 4096-token history).

Built, hashed against the previous build (identical: `e9bf2869cdfc7212` for `pp512`, and the decode
steps after it unchanged at `af6c31d79d0e4777`), then measured: attention per chunk 30.8 / 32.3 /
33.8 ms before, 28.5 / 30.4 / 31.8 ms after, `pp512` 3188 ms against 3214-3259 ms. The saving is
about 2 ms of a 580 ms chunk, which is the noise here, and the reason is visible in the sizes: at
512 positions a layer's K/V is 256 KB per half and stays in L2, so decoding it again costs nearly
nothing. Reverted rather than shipped as a second code path with no measured payoff.

### Why the Q6_K kernel reads 34 GB/s where a plain read gets 44 — 2026-11-14

Same 191 MB Q6_K buffer, same 8 threads: `matvec` 34.4-38.0 GB/s, a byte-sum over the same buffer
44.2 GB/s. The buffer, the thread count and the read pattern are identical, so the difference is
inside the kernel. Throughput against working-set size, which separates the kernel's own ceiling
(data in L2) from the DRAM rate, `VIPERA_THREADS=1` and 8:

| Q6_K working set | 1 thread | 8 threads |
|---|---|---|
| 0.65 MB (L2) | 11.3 GB/s | 7.5 |
| 5.2 MB (L2/L3) | 10.8 | 24.9 |
| 191 MB (DRAM) | 9.6 | 38.0 |

One core tops out at ~11 GB/s whether the data is in L2 or streaming from DRAM, and the DRAM figure
is 85% of that ceiling: this kernel is bound by its own instructions per byte, not by memory. Eight
threads on four cores buy little because both siblings share the same execution ports, which is why
the 4-core model lands well under the 44 GB/s a plain read reaches. The gap to llama.cpp is therefore
a leaner 6-bit unpack, not traffic.

What was tried: the trick that worked for Q4_K, one `hsum` per row instead of one per block, with the
block scale folded into the lane scale. Per core it does help — 0.65 MB 11.3 -> 12.6 GB/s, 191 MB 9.6
-> 10.7, +11% — but in the model nothing moves: `q6k` per chunk 109.2 / 110.1 ms before and 109.2 /
113.5 after, decode 32.3 -> 33.1 ms/step. It also reorders float adds, which would have needed the
`VIPERA_EXACT_DOT` escape hatch as a second kernel. Reverted; the measurement is the result.

### A leaner Q6_K unpack: 39% faster per core, invisible end to end — 2026-11-14

The Q6_K decode kernel rebuilt its scales from scalars for every 32-value run and computed the
6-bit bias with a second `maddubs`. Both can go: build the block's eight scales once as a vector,
spread a run's pair with one `permutevar8x32_ps` and one broadcast of the activation scale, and let
`vpdpbusd` do the four products and the bias subtraction in two instructions. The integer sums and
the float associations are unchanged, so the kernel is bit-identical to the AVX2 one (checked: the
`pp512` logits hash `e9bf2869cdfc7212` and the three-step decode `05437e1e5c745384` are the same on
both builds).

Throughput of the kernel, same buffers as the section above:

| Q6_K working set | before | after |
|---|---|---|
| 0.65 MB (L2), 1 thread | 11.3 GB/s | 15.7 (+39%) |
| 5.2 MB, 1 thread | 10.8 | 15.2 |
| 191 MB (DRAM), 1 thread | 9.6 | 12.4 |
| 191 MB (DRAM), 8 threads | 38.0 | 41.8 (+10%) |

End to end: decode `q6k` 10.0-11.2 ms per step before and 10.0-11.2 after, step 33.3 / 33.2 / 34.7 ms
against 32.3 / 33.2 / 33.5, `pp512` 3161-3295 ms against 3259-3279 (prefill uses the batched Q6_K
kernel, which this did not touch). Reverted: a second kernel with no measured payoff.

The number that matters from the exercise is the gap it exposes. In a decode step the Q6_K phase reads
253 MB and takes 10.2 ms — 27 GB/s — while the same kernel over the same shapes standalone reaches
41.8 GB/s. At 41.8 that phase would be 6.1 ms, so ~4 ms of a 33 ms token is spent outside the kernel:
the per-layer Q6_K calls are 0.32 MB and 1.9 MB, and the 197 `matvec` calls of a step are where that
time goes. That is the next thing to measure, not the kernel.

### Is SMT worth it for the q4k phase? — measured, yes

Same chunk (`pp512`, third chunk), `VIPERA_THREADS` 4 against 8, two runs each:

| phase | 4 threads | 8 threads |
|---|---|---|
| q4k | 499.7 / 527.4 ms | 415.8 / 419.9 ms |
| q6k | 128.4 / 130.8 ms | 115.1 / 115.2 ms |
| attention | 41.1 / 42.0 ms | 34.9 / 35.1 ms |
| chunk | 720.3 / 751.5 ms | 621.3 / 625.3 ms |
| `pp512` | 3880 / 3936 ms (132 / 130 tok/s) | 3259 / 3279 ms (157 / 156 tok/s) |

Prefill is compute-heavy enough that the sibling threads pay for themselves (q4k 1.21x, chunk 1.19x),
so the default of using every logical CPU is right for a prompt chunk even though the same choice buys
only 9% on a decode step, where the work is bandwidth-bound.

### A polling window between pool dispatches: measured, slower — 2026-11-14

The old `pool_dispatch_cost` was measuring the wrong thing. It timed an 8-row product through
`matvec_pooled`, and `thread_budget` gives a product that small one thread, so no worker was ever
woken: what it timed was building the activation. The replacement hands the thread count straight to
`fill_batch`, builds the activation outside the loop, and inserts a spin gap between products to stand
in for the rope, norms and attention a decode step does between two of its 197 products.

What one product costs the caller then, 64 rows, 8 participants:

| work between two products | per product |
|---|---|
| none | 8.8 us |
| 30 us | 8.9 us |
| 300 us | 37.2 us |

So a dispatch whose workers have gone idle costs 28 us more than one they are still around for, and
197 of those is 5.5 ms of a 33 ms token. That is the size of the headroom behind the Q6_K kernel gap
above, and it is a wake-up cost, not arithmetic.

The obvious fix — let workers poll their queue for `VIPERA_SPIN_US` out of the last 45 us of the gap
— moved the dispatch bench the right way (40.3 us at no polling against 9.0 us with a 200 us window)
and the model the wrong way:

| `VIPERA_SPIN_US` | decode ctx32 | `pp512` |
|---|---|---|
| 0 (blocking) | 33.0 / 33.6 ms | 3142 / 3207 ms (163.0 / 159.7 tok/s) |
| 50 | 37.5 / 37.0 | 3258 / 3273 (157.1 / 156.4) |
| 200 | 40.0 / 37.8 | 3360 / 3376 (152.4 / 151.7) |
| 500 | 37.8 / 41.7 | 3476 / 3497 (147.3 / 146.4) |

At 4 threads, 0 against 200 us is inside this machine's noise (42.2 / 33.7 against 31.3 / 33.1). The
loss is contention, not the idea: eight workers polling hold their logical CPUs against the four
physical ones, and the sibling threads that made prefill 1.21x faster lose as much as the wake-up
saves. Reverted, including the window plumbing. The corrected bench stays, because a benchmark that
measures the wrong thing is worse than none.

### Correcting the last section: that 28 us is a C-state, not a wake — 2026-11-14

The dispatch bench above sleeps between products, and a benchmark that sleeps measures the laptop's
power management as much as the pool. Repeated with the gap spent spinning on the calling thread
instead, one 1536x1536 Q4_K product at 8 participants:

| work between two products | sleeping | busy |
|---|---|---|
| none | 26.9 us | 28.6 us |
| 30 us | 27.1 | 28.4 |
| 167 us | 28.5 | 28.5 |
| 300 us | 70.0 | 61.0 |

Flat to 167 us in both cases, and only past ~200 us does the cost jump — that is the core reaching a
deeper idle state, and no amount of polling in the pool fixes it. A decode step averages 167 us per
dispatch, so the 5.5 ms of "headroom" claimed above does not exist: the 28 us at a warm dispatch is
the work (1.33 MB at ~47 GB/s while the buffer is in L3), not overhead.

What that leaves is honest but dull: decode reads ~1.0 GB per token in 33 ms, 30 GB/s against the
41.8 GB/s this machine reaches on a streaming read, and the shorter products cannot saturate DRAM
however they are split — the 0.22 MB ones are 8 KB per worker at 8 participants and are already
faster that way than on one core, and the 7.7 MB ones run at 43-61 GB/s.

### Splitting small products across fewer workers: reverted

The corollary looked obvious: if a dispatch that a single core finishes in 20 us costs 28 us, do not
wake eight workers for it. `thread_budget` got a floor of 2M multiply-adds per worker, so a 1536x1536
product (2.4M) went to one participant and the 8960-column ones to six. Decode went from 33.0 / 33.6
ms to 40.5 / 40.7 ms and the q4k phase from 19.8 to 28.1-29.6 ms — worse by a third, and by more than
the wake it saved. One core reads 1.33 MB in ~120 us; eight read it in ~28 us, of which the wake is
nothing at this gap. Reverted.

(Halfway through this round the machine picked up external load — `freebuff` at ~115% CPU, load
average 3.1 — which slowed every configuration by about 20% and made the 5/6/7/8-thread decode
comparison inconclusive. The two results above were taken back to back before that drift, and the
A/B ones are within one process.)

## Re-measure 2026-11-15 — the 2026-11-14 gap does not reproduce

Same machine, same model (`qwen2.5-1.5b-instruct-q4_k_m.gguf`), 8 threads, governor still `powersave`.
This section exists because the 1.62x `pp512` gap above is quoted as the reason to widen the prefill
chunk, and on this build it is no longer there.

Commands:

```bash
VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf VIPERA_THREADS=8 \
  cargo test -p vipera-backend-cpu --release --test win_vs_llama prefill_vs_decode -- --ignored --nocapture

# CPU-only llama.cpp binary on this disk (the fork, not upstream): backend CPU, build 49e1485.
./vipera.cpp/build-clang/bin/llama-bench -m ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -p 128,512 -n 64 -t 8 -r 3 -ngl 0
```

| test | vipera, run 1 | vipera, run 2 | llama.cpp fork 49e1485 (CPU) | ratio (vipera / fork) |
|---|---|---|---|---|
| pp64 | 181.9 | 196.6 | — | — |
| pp128 | 179.0 | 194.2 | 149.88 ± 1.13 | 1.19–1.30 |
| pp512 | 169.9 | 174.7 | 153.09 ± 1.98 | 1.11–1.14 |
| decode ctx 32 | 33.9 (29.5 ms) | 35.0 (28.6 ms) | 38.65 ± 0.26 (`tg64`) | 0.88–0.91 |

What this says:

- **The prefill lever is nearly exhausted at the chunk width the engine already uses.** `pp128` is one
  128-token chunk and `pp512` is four of them, so the four-pass weight traffic costs only 5-10%
  (179 → 170, 194 → 175), not the 1.6x the 2026-11-14 table implies. Widening the chunk to 512 has a
  ceiling of roughly 10% here; it is not the missing 4.6x.
- **Against upstream 9183a55** (the numbers earlier in this file, not re-runnable on this disk) the
  picture is pp128 ≈ parity (194.2 vs 199.67), `pp512` ~11% behind (174.7 vs 200.39), decode ≈ parity
  (35.0 vs 35.26). The comparison above is against the fork, which is a different binary from the
  upstream build used earlier; do not mix the two columns.
- **Decode is the remaining gap to the fork** (about 10%), and it is the kernel, not the chunking.
  See the Q6_K section above: the phase reads 27 GB/s inside the model against 41.8 GB/s standalone.

Run-to-run spread on this box is 8-15% (governor), so the two vipera columns are the honest unit of
comparison — one sample against one llama-bench line is not.

### Two Q6_K blocks per `zmm`: 22-26% at the kernel, nothing end to end — 2026-11-15

llama.cpp PR #27590 puts two K-quant blocks in the two 256-bit halves of one `zmm` (Q6_K/`Q8_K` dot
1.44x, `PP512` +16.7%, `TG` unchanged there). Built here as a prototype: block `b` in the low half and
`b + 1` in the high half, one `maddubs`/`madd` pair for both, and each block's eight lanes still go
through the old `hsum` in block order, so the result is bit-identical to `q6k_dot_q8` (checked with
`to_bits` over 12 random rows).

Kernel, `ffn_down` shape (8960 rows x 1536 cols, one thread, best of three each, same session):

| working set | 256-bit | two blocks per `zmm` |
|---|---|---|
| 10 MB | 10.82 GB/s | 13.66 (+26%) |
| 182 MB | 10.37 GB/s | 12.68 (+22%) |

End to end, `prefill_vs_decode`, three alternating pairs with the kernel behind `VIPERA_Q6K_ZMM`:

| | pair 1 | pair 2 | pair 3 | median |
|---|---|---|---|---|
| decode ms/step, off | 28.0 | 30.0 | 28.9 | 28.9 |
| decode ms/step, on | 28.6 | 28.7 | 29.4 | 28.7 |
| `pp128` tok/s, off | 190.3 | 185.3 | 183.6 | 185.3 |
| `pp128` tok/s, on | 185.6 | 187.9 | 184.7 | 185.6 |

The 0.2 ms difference is inside this machine's noise (the same configuration moves 28.0-30.0), and
`pp128` is flat because prefill uses the tiled Q6_K kernel. Why a 22% kernel does not reach the step:
in the model the Q6_K calls are 0.32 MB and 1.9 MB spread over 197 `matvec`s at eight threads, where
the phase is shared bandwidth and per-call work, not one thread's instruction count — the same reason
the `hsum`-per-row and leaner-unpack experiments above came back neutral. **Removed** (the gate and
the prototype), numbers kept here so it is not rebuilt a third time.

What would move decode instead: fewer calls or less traffic, not a narrower instruction stream. The
`BatchScratch` logits buffer (`MAX_BATCH * vocab`, 78 MB at `MAX_BATCH = 128`) is the kind of thing to
fix before another kernel is written.

## Against a clean upstream llama.cpp, e574a17 — 2026-11-15

The section above compares against `vipera.cpp/build-clang`, and that binary understates the gap:
its prefill path is 30-35% below a clean upstream build of the same date (`pp128` 147.2 against 225.3,
`pp512` 156.6 against 224.3), so a comparison against it credits the engine with prefill it does not
have. Built here instead:

```bash
# upstream, newest at the time of measuring, CPU only, no local patches
git clone --depth 400 https://github.com/ggml-org/llama.cpp llama-latest
cd llama-latest && cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build -j8 --target llama-bench

llama-latest/build/bin/llama-bench -m ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -p 128,512 -n 64 -t 8 -r 3 -ngl 0
```

Median of three paired rounds, 8 threads, same model, `e574a17` (build 466):

| workload | vipera | llama.cpp e574a17 | ratio |
|---|---|---|---|
| pp128 | 186 (182–193) | 217 (216–222) | 0.86 |
| pp512 | 171 (169–174) | 217 (216–223) | 0.79 |
| pp512, same `ubatch` 128 | 171 | 208 | 0.82 |
| decode, depth 0 | 34.3 tok/s (29.1 ms) | 37.5 (26.6 ms) | 0.91 |
| decode, depth 256 | 32.8 (30.5 ms) | 35.6 (28.1 ms) | 0.92 |
| decode, depth 1024 | 24.9 (40.1 ms) | 33.4 (29.9 ms) | 0.75 |

What the three columns separate:

- **The prefill gap is kernel work, not batch width.** Sweeping upstream's `-ub` on `pp512` gives
  207.6 (128), 209.5 (256), 215.6 (512): widening the batch buys 4%, and at the engine's own width
  of 128 it still loses 18%. Upstream repacks Q4_K at load into an interleaved blocked layout
  (`ggml/src/ggml-cpu/repack.cpp`, `tiled/tiled-kernel.cpp`) and its inner loop reads packed nibbles
  contiguously; the engine unpacks a 256-column slab per 32-row window from the GGUF layout in
  `simd::q4k_matvec_tiled_range`. The tiling itself is load-bearing here — `VIPERA_TILED=0` drops
  `pp512` from 168 to 49.7 tok/s — so the remaining 18% is the unpack and the strided row reads, not
  a missing tile.
- **Decode loses little until context arrives, then loses a quarter.** Upstream's own depth curve
  (`-d`) is 37.58 → 35.63 → 33.42 → 30.07 tok/s at depth 0/256/1024/2048, i.e. attention costs
  1.95 ms at 256 and 4.16 ms at 1024. The engine's curve over the same depths is 34.3 → 32.8 → 24.9,
  i.e. 1.4 ms at 256 and 10.8 ms at 1024 — 2.6x upstream's attention cost. `model::attention_heads`
  walks one `(head, position)` at a time: a `dot_f32`, a scalar `exp`, and an `axpy_f32` per
  position, with `PARALLEL_ATTENTION_MIN = 4096` score lanes leaving everything below ~342 positions
  on one thread. Upstream uses a flash-attention-style kernel over F16 KV.
- **The old upstream column was low.** `9183a55` at 199.67/200.39/35.26 and the fork's 149.88/153.09
  are both under a clean build of their own date: upstream `45b6604` (2026-11-06), the fork's base
  date, measures 225.3/224.3/37.8 here. So the honest summary to date is **−14% `pp128`, −21%
  `pp512`, −9% decode, −25% at 1k context**, not "parity except a 10% decode gap".

Spread on this box is 8-15% between windows (a `powersave` governor on 4 cores/8 threads, plus other
load), so single lines are not comparable across sections; the paired tables are.

### On-demand pool chunks: no change — 2026-11-15

A patch replaced the fixed row split with chunks claimed from an atomic counter, on the theory that
a decode product waits on a worker that has not left its idle state yet. Measured at the locus it
targets, `pool_dispatch_cost`, best of 200 dispatches:

| rows | fixed, 0 µs gap | on demand x4, 0 µs gap | fixed, 100 µs gap | on demand x4, 100 µs gap |
|---|---|---|---|---|
| 256 | 9.7 µs | 11.2 µs | 12.0 µs | 12.0 µs |
| 1536 | 27.1 | 27.9 | 28.3 | 29.1 |
| 8960 | 132.1 | 131.6 | 125.4 | 126.6 |

End to end, two alternating pairs: decode 28.9/28.9 ms off against 29.1/29.2 ms on. The tail the
patch removes is not there at 256 rows — the product is bound by the rows it has, not by the last
worker to wake — and the counter costs slightly more than it saves. **Reverted**; it also needed a
`#[allow(clippy::too_many_arguments)]`, which `CONSTRAINTS.md` does not allow.

### Four positions per attention value pass: bit-exact, no faster — 2026-11-15

The value pass calls `axpy_f32` once per `(head, position)`, and each call reads and writes the
`head_dim` output buffer — 512 B in and 512 B out, 344k times per token at depth 1024 (12 heads x
1024 positions x 28 layers). Grouping four positions into one pass looks like a 2.4x cut in that
traffic: one load and one store per four positions instead of four each.

Implemented as `simd::axpy4_f32`, adding the four products to the running vector one at a time in
position order (grouping the four sums first rounds 1 ULP differently and broke the two
bit-identical attention tests). A/B at depth 1024, three alternating pairs behind `VIPERA_ATTN4`:

| | pair 1 | pair 2 | pair 3 | median |
|---|---|---|---|---|
| 1024 ms/step, four axpy per position | 43.4 | 43.9 | 42.8 | 43.4 |
| 1024 ms/step, four positions per pass | 44.0 | 44.1 | 42.6 | 44.0 |

Neutral. The output buffer is 512 B and stays in L1, so moving it was never the cost: the pass is
multiply-add throughput plus the V row loads, and the same number of those is paid either way.
**Reverted.** The attention gap to upstream at this depth stays at ~2.6x (`4.16 ms` against
`10.8 ms`), and closing it needs the flash-attention shape — online softmax over a block of
positions with the scaling folded in — not a wider accumulation of the same work.

### The ggml repacked GEMM is slower than the tiled Rust kernel — 2026-11-15

ADR-001 rested on one premise: the prefill gap is *kernel quality*, and the way to buy ggml's
repacked `block_q4_Kx8` GEMM is a C++ bind. That premise had never been measured at the kernel
level — the ADR compares whole-engine tok/s. So: same shapes (8960x1536 and 1536x8960), same
batch (128 activations), same thread count (1), alternating pairs in one window, synthetic Q4_K
weights in both. ggml is the `vipera-ggml` prototype, compiled for `avx512vnni` from
`llama-latest`, calling `ggml_gemm_q4_K_8x8_q8_K` on repacked weights and `ggml_quantize_mat_q8_K_4x8`
activations; the Rust side is `simd::q4k_matvec_tiled_range` behind the new
`q4k_tiled_batch128_throughput` bench.

| Kernel, 1 thread, B=128 | 8960x1536 | 1536x8960 |
|---|---|---|
| Rust tiled, `q4k_matvec_tiled_range` | **154.1 / 152.5 / 153.7 GFLOPS** (median 153.7) | **173.3 / 174.4 / 175.6** (median 174.4) |
| ggml repacked, `ggml_gemm_q4_K_8x8_q8_K` | 125.1 / 125.5 / 124.8 (median 125.1) | 128.8 / 128.5 / 128.9 (median 128.8) |

The Rust kernel is **23% faster** on the gate shape and **35%** faster on the 35-block projection
shape. Binding ggml's GEMM would make prefill slower, not faster, before a single line of seam
code is written: the 2-4 dev-month cost stays unpaid and so does the second toolchain. **ADR-001
implementation is closed**; the policy exception (EXC-001) stays until its expiry for the Q6_K
question only.

Two things this also says:

- The 18% prefill gap to llama.cpp (171 against 209 tok/s pp512) is **not** the Q4_K GEMM kernel.
  llama.cpp's kernel is the slower one per thread, so its win comes from elsewhere in the pass —
  the streaming/residency behaviour of the real 0.98 GB weight sweep, or its threading, not the
  microkernel. That is the next hypothesis to test, and this harness is where to test it.
- Both figures are L3-resident (7.7 MB matrix), so they price the microkernel, not the stream. The
  gap between 154 GFLOPS here and the ~42 GFLOPS/thread prefill actually sustains end to end is
  the real headroom, and it lives outside the inner loop.

### Where the "27% of kernel rate" went: SMT, not the tile and not the stream — 2026-11-15

Follow-up on the last paragraph above. Three candidates, three measurements, all single thread
unless stated, on the 6-block gate shape (8960x1536).

**(a) The activation tile.** `q4k_matvec_tiled_range` builds `act`/`dxs`/`sumt` per thread:
`blocks * halves * 64 * 16 * 4` bytes = **192 KB at B=128** (not the 786 KB first reported to the
user — that multiplied by 16 twice), 1.5 MB across eight threads. Sweep (`q4k_tiled_batch_sweep`):

| B | act tile | ms | GFLOPS |
|---|---|---|---|
| 16 | 24 KB | 6.3 / 6.5 | 70.1 / 68.0 |
| 32 | 48 KB | 6.2 / 6.3 | 143.1 / 140.7 |
| 64 | 96 KB | 13.5 / 13.1 | 130.9 / 134.9 |
| 128 | 192 KB | 27.8 / 26.7 | 126.8 / 132.0 |

No residency cliff: 32 is the best point (143) and 128 costs ~8% against it, which is the reuse
trade-off, not a spill. The tile is not the limiter.

**(b) The stream.** `q4k_tiled_streaming_throughput` runs the kernel over 127 copies of the shape —
0.98 GB, the weight bytes one prefill chunk reads — B=128, one thread:
**3000 / 3044 ms, 147.0–149.2 GFLOPS, 0.32–0.33 GB/s.** The rate *rises* against the L3-resident
figure (127–132 in the same window). Streaming from RAM is free here: 256 FLOP per weight byte
means the kernel never gets near the 43 GB/s ceiling.

**(c) The pool.** End to end, pp512 chunked, alternating 4 and 8 threads:

| | run 1 | run 2 |
|---|---|---|
| 4 threads | 105.8 tok/s | 95.3 tok/s |
| 8 threads | 99.9 tok/s | 95.8 tok/s |

Four threads equal eight: on this 4C/8T part the second hyperthread of a core buys nothing in
prefill. That is the whole explanation for the 27%: one thread alone gets a full core (126–154
GFLOPS), and a prefill thread shares its core's execution units, so per-thread rate halves. Eight
threads x ~66 GFLOPS is the four-core ceiling, not headroom.

**Consequence.** Prefill on this CPU is within a few percent of the core-limited ceiling, so the
18% gap to llama.cpp cannot be closed by making this kernel wider: at 209 tok/s and ~3.05 GFLOP
per token upstream would need ~159 GFLOPS/core, which is already at our single-thread kernel rate.
Any further prefill work has to reduce work or threads, not tighten the loop. Tile split, cache
blocking and more threads are all closed by the above.

### Prompt chunk size 128 against 64 and 32: within noise — 2026-11-15

With the tile sweep showing 143 GFLOPS at B=32 against 127-132 at B=128, the prompt chunk was made
a named constant and swept end to end (pp512, chunked, 4 threads):

| chunk | samples (tok/s) |
|---|---|
| 128 | 134.5, 146.3 |
| 64 | 138.8, 138.6 |
| 32 | 129.1 |

The kernel's B=32 advantage does not survive the pass: four times as many chunks means four times
the weight sweeps, and that costs more than the tile saves. 64 against 128 flips order between
runs, so both stay inside this machine's noise. **Constant reverted**, chunking stays at
`MAX_BATCH`.

### Pool on-demand chunking: neutral at the kernel and neutral end to end — 2026-11-15

Hypothesis: `fill_batch` hands each thread a fixed slice per product, so a product finishes only
when the slowest-woken worker finishes its slice; llama.cpp instead takes chunks from an atomic
counter on demand. The patch under test (`0001-pool-on-demand-chunks.patch`, from the external
contributor) adds `Split::Dynamic { per_participant }`, defaults off, `VIPERA_POOL_CHUNKS=N`
enables N chunks per participant for B<8 only, so the tiled prefill path is untouched. Every
product stayed bit-identical to the sequential kernel in their suite (288 tests, 2 more than
baseline).

Dispatch cost, 8 participants, same binary (`quant::tests::pool_dispatch_cost`):

| rows | between products | fixed | on demand x4 |
|---|---|---|---|
| 256 | 0 us | 9.4 us | 11.2 us |
| 256 | 100 us | 13.2 us | 13.1 us |
| 1536 | 0 us | 29.2 us | 29.3 us |
| 1536 | 100 us | 31.4 us | 31.5 us |
| 8960 | 0 us | 136.2 us | 134.5 us |
| 8960 | 100 us | 144.9 us | 134.8 us |

Decode end to end, pp32 decode, 8 threads, interleaved in one binary:

| run | fixed | on demand x4 |
|---|---|---|
| 1 (cold weights) | 45.0 ms/step | 33.6 ms/step |
| 2 | 33.8 ms/step | 33.7 ms/step |

The two columns are the same to within 0.3%, and the kernel-level comparison is flat at every
shape. The wake-up tail this was meant to remove is not visible on this part, which matches the
earlier finding that the sleep-window cost attributed to wake-ups was really a core C-state. **The
patch is not carried**: revert, as the contributor asked for a neutral result.

Worth recording for whoever picks this up: a 256-row product is 9.4 us at eight threads, so the
twelve small products of a decode step (wk/wv 256 rows, wq/wo 1536 rows, x28 layers) are ~0.3 ms
of a 33.8 ms step. Even a perfect tail fix there is worth under 1%, which is why the end-to-end
number cannot move: the 25% of Q4_K time in those products is real work, not dispatch overhead.

### Prefix cache: 2791 ms of prompt work becomes 61 ms, with the same tokens — 2026-11-16

The contributor's `0001-prefix-cache-park-and-copy.patch` keeps a finished request's prompt KV
parked (LRU, at most 32 prompts, given back to any allocation that needs the blocks) and copies
the longest shared prompt prefix into a later request instead of computing it. Off by default
(`VIPERA_PREFIX_CACHE=1` or `Engine::set_prefix_cache(true)`), because it changes what a request
computes.

Measured on Qwen2.5-1.5B Q4_K_M with `tests/prefix_cache.rs`: a 480-token shared prompt plus four
tokens that differ, one generated token, same engine handling both requests.

| | ms | processed | reused |
|---|---|---|---|
| cache off | 2790.7 | 484 | 0 |
| cache on | 61.0 | 4 | 480 |

46x on that request, and the twelve-token continuation of the warm request is identical to the
cold one (`[11, 220, 16, 15, ...]`), so the copied KV is the KV the prompt pass would have written
there — including the case where the donor's prefix was computed in 128-token chunks and the copy
covers all but four tokens.

Every workspace test passes (runtime engine tests 48 -> 64). Not a kernel change, so nothing here
touches the prefill ceiling above: it removes prompt work rather than speeding it up, which is why
it is the only change in this batch that moves a number by more than a few percent.

### Prefix cache through the HTTP server, eight at once — 2026-11-16

`vipera serve` (its `max_batch` is 4), one seed request to park a 480-token prompt, then eight
concurrent requests that share it and differ only in their four-token question. Non-streaming, so
`time_total` is the whole request; two rounds, cache off against on, with `--ctx 8192`:

| round | cache off | cache on |
|---|---|---|
| 1 | 33.83 s wall (per request 33.78) | 1.15 s wall (per request 0.95-1.11) |
| 2 | 34.81 s wall (per request 34.52-34.77) | 1.17 s wall (per request 0.88-1.12) |

29x on the wall clock of the burst, and the text of all eight answers is identical between the two
modes.

The cache does not shrink KV demand, which is the operational catch: at `--ctx 2048` the same
burst took 16.70 s against 7.34 s with the cache on (2.3x instead of 29x), because eight sequences
of ~500 tokens no longer fit the 2048-token budget, so later requests find the donor evicted and
fall back to computing. That is arithmetic, not a measured decomposition — but it is enough to say
the knob belongs with a context large enough to hold the concurrent prompts plus one parked copy.

### A copied prefix is the same on Q8_0 KV as on F16 — 2026-11-16

`prefix_cache_gives_the_same_tokens_for_every_kv_type`: 480 shared tokens plus a four-token tail,
twelve generated tokens, cache off against cache on, per KV type. F16 and Q8_0 both reuse 480 and
return identical tokens. Q4_0 is not carried by this backend at all (`KvLayout::of` returns `None`,
so planning refuses it before any of this matters), so it is reported as skipped rather than
passing.

### Attention decode at depth 1024: read f16 in place, then split the heads — 2026-11-16

Baseline in this window: 44.4 ms/step, attention+KV 12.8-14.1 ms (the quiet-machine figure is
10.8, so only ratios below are worth reading).

**In place, no row buffer.** `simd::dot_f16_f32` / `axpy_f16_f32` convert inside the loop with
F16C and keep `dot_f32_avx2`'s two-accumulator reduction, so they are bit-identical to decoding
the row and calling the f32 kernels (new test `f16_rows_give_the_same_bits_as_decoded_ones` checks
`.to_bits()` over 1..256 values). Alone it is neutral: 13.4 against 13.2 ms, alternating, same
binary. The row buffer was never the cost — 176 MFLOP per token of score and weighted sum is.

**Heads across the pool.** That arithmetic picture is what makes the head split worth retrying:
this split was measured and reverted earlier (45.3 -> 48.7 ms) because with a decoded row every
worker decoded all 1024 rows again. Reading rows in place, a worker repeats only arithmetic, which
is the thing there is too much of. One entry with `>= PARALLEL_ATTENTION_MIN` score lanes now
sends its 12 heads to `min(threads, heads)` workers, each with its own scratch and output slice:

| | attention+KV | step |
|---|---|---|
| split off | 15.0, 15.2, 15.0, 15.4, 14.5, 13.0, 11.5 (median 15.0) | median 46.9 |
| split on | 11.0, 11.2, 11.3, 12.0, 13.0, 13.1, 15.0 (median 12.0) | median 44.6 |

20% off attention and ~5% off the step in that window, with the same bits: a head's arithmetic and
its order do not depend on which worker holds it, and every attention test still compares bit for
bit against the decoded oracle. Measured again later on cores the agent was not using, it is 29%
off attention and 4% off the step — see the section below, which supersedes these samples.

**Not the 5 ms target.** Attention is arithmetic-bound at roughly 13-15 GFLOPS of one core here;
the next step is a blocked, head-major score pass (Q x K^T as a small GEMM with the positions
vectorized instead of one 128-wide dot per position), which needs FMA and therefore gives up bit
equality with the buffered oracle. That is a tolerance policy for attention, not a kernel detail,
so it is not taken here.

Knobs for a same-binary A/B: `VIPERA_INPLACE_KV=0` and `VIPERA_ATTN_HEAD_SPLIT=0`.

### Where a depth-1024 attention layer's time is not: the arithmetic — 2026-11-16

`simd::tests::attention_phase_cost` times one layer's two phases at their own shape (1024
positions x 12 heads x 128 values, f16 rows, L1-hot): **score 0.13 ms, weighted sum 0.11 ms,
0.24 ms together**. Twenty-eight layers of that is 6.7 ms, against the 12-15 ms an attention step
actually takes at ctx 1024 in the same window.

So a blocked, position-vectorised score pass (Q x K^T as a small GEMM) cannot pay for itself here:
it would shorten 0.13 ms of a layer and add a transpose of every K row, and the transpose has to be
built from a row layout where consecutive positions are `bytes_per_token` apart (28 KB on this
model). The same arithmetic says the head split was the right lever, and that the remaining cost is
the strided walk, not the loop.

### The head split and the prefetch, measured on cores the agent is not using — 2026-11-16

The earlier samples for both were taken while this session's own harness held a core (100% of one
logical CPU), so load average never fell below ~1.6 and the samples spanned 6.2-15.0 ms. Rather than
wait for an idle machine that cannot exist while the agent runs, the benchmark was pinned to the
three physical cores the agent is not on (`taskset -c 2-7`, six threads) and the two switches were
alternated in one binary, three rounds each:

| | attention+KV | median | step | median |
|---|---|---|---|---|
| head split off | 10.6, 11.6, 12.1 | 11.6 | 44.0, 45.6, 45.6 | 45.6 |
| head split on | 7.7, 8.2, 9.1 | 8.2 | 42.2, 43.7, 43.7 | 43.7 |
| prefetch off | 9.4, 9.5, 9.3 | 9.4 | 44.1, 43.6, 44.2 | 44.1 |
| prefetch on | 8.6, 9.0, 10.5 | 9.0 | 43.5, 43.8, 45.2 | 43.8 |

**Head split: confirmed, and better than the loaded window suggested** — 29% off attention (11.6
to 8.2 ms) and 4% off the step. Kept.

**Prefetch: 4% off attention, nothing at the step boundary** (44.1 against 43.8 is inside the
spread), and one of the three rounds regressed. That does not clear the bar the other changes were
held to, so it is **reverted**: `simd::prefetch` and the two calls in `model.rs` are gone, and the
`VIPERA_ATTN_PREFETCH` switch with them. `simd::prefetch_ahead` stays where it was, in the matvec
kernels, where it has a measurement behind it.

Method note for the next measurement here: `taskset -c 2-7` plus `VIPERA_THREADS=6` is what makes
this repeatable. Without it the same binaries spread by 2x.

### Prefix cache: the KV headroom a burst needs — 2026-11-16

Same burst as above (seed parks a 480-token prompt, eight concurrent requests share it), one round
per context size:

| `--ctx` | cache off | cache on | gain |
|---|---|---|---|
| 2048 | 16.70 s | 7.34 s | 2.3x |
| 4096 | 37.05 s | 4.64 s | 7.9x |
| 8192 | 33.83 s | 1.15 s | 29x |
| 16384 | 37.17 s | 1.25 s | 28x |

At 4096 the eight requests split into two groups (1.39 s and 4.5 s): the first four copy the
parked prompt, then the cache fills and the rest recompute. The threshold is arithmetic — the
budget has to hold the concurrent prompted sequences plus the parked copy, so ~8 x 500 tokens plus
one prompt needs 8192 and has nothing to spare at 4096. Past that the gain is flat, so 8192 is the
size to recommend for this burst shape.

### A transposed K layout with a block GEMM score pass: 4.6x slower — 2026-11-16

The remaining cost of a depth-1024 attention step is the strided walk over KV rows (each K row is
512 bytes, consecutive positions are `bytes_per_token` = 28 KB apart), so the proposal was to store
K as `[dim][position]` per block, which makes positions contiguous for a dimension and lets the
score pass become Q x K^T with the reduction vertical instead of one horizontal sum per position.

Before changing the cache format, the pair was prototyped in `simd::tests::transposed_k_scores`
over the real shape (1024 positions x 12 heads x 128 dims, f16 rows), on a separate branch:

| score pass | ms |
|---|---|
| per-position dots (today) | 0.14 |
| block GEMM of 64 positions, transposed K given | 0.37 (0.67 with the transpose counted) |
| transpose alone | 0.27-0.33 |

Both produce the same scores on the same data (largest gap 0.000). The block GEMM is 2.6x slower
even when the transpose is free, and 4.6x slower when it is not. The reason is loads: the GEMM
reads one 32-byte vector of `kt` per FMA, and re-reads the whole block once per head, while the
per-position dot reads a contiguous 128-value row that is already in L1 and reduces it with two
accumulators.

**Verdict: the format change is not carried.** It would cost a change to the KV format, the write
path, `load_layer`, prefix-cache copies and every KV test, to make the already-cheap phase slower.
The score pass is 0.14 ms of a 12 ms attention step, so even making it free would leave ~4 ms of
the step untouched: whatever is left is the walk and the weighted sum, not the scoring.

The prototype stays as an ignored bench, so the next person does not have to rebuild it to find
the same answer.

### Layer-major KV inside a block: 27% off the walk at depth 1024 — 2026-11-16

The previous entry established that what is left of a depth-1024 attention step is the walk, not the
arithmetic. The walk is strided because a token owns every layer: K rows are 512 bytes, and
consecutive positions are `bytes_per_token` = 28 KB apart, so one layer of a 16-token block is 16
rows scattered across 448 KB.

Before touching the format, the same bytes were re-ordered *inside* a block — layer-major, every
layer's rows for the whole block together — behind `VIPERA_KV_LAYER_MAJOR=1`. The block table, the
block size and the row encoding are unchanged; only the addresses move, so the two arms read the
same values in the same order and must compute the same bits.

Measured by `kv_row_order_at_1024` (28 layers x 1024 positions, f16, `tokens_per_block` = 16, best
of five per arm, both arms in one process, pinned to cores 2-7 with `VIPERA_THREADS=6`):

| run | token-major | layer-major | gain |
|---|---|---|---|
| 1 | 15.22 ms | 11.10 ms | -27% |
| 2 | 15.62 ms | 11.12 ms | -29% |
| 3 | 15.21 ms | 12.50 ms | -18% |

Per layer that is 0.543 ms to 0.396 ms. The bench asserts the two arms' outputs are equal bit for
bit before it prints anything, so the gain is locality and nothing else.

Exactness through the model, not just the bench: `vipera generate` with the switch off and on gave
identical token ids on (a) a 920-token prompt at f16 and (b) a 1534-token prompt at `q8_0` (34-byte
rows, six blocks), greedy, same seed.

**Verdict: worth keeping, not yet worth making default.** A 1024-deep step spends ~8-12 ms in
attention and KV, so 27% of that is 2-3 ms of a ~44 ms step (5-7%). The end-to-end decode bench
cannot resolve 3 ms on this machine — its noise floor is +-10 ms even at 32 positions, where the two
orders read exactly the same bytes — so the win is measured where it happens and nowhere else. The
switch stays, off by default, until a quieter machine can confirm the step.

### Settled in one process: head split 36%, prefetch nothing — 2026-11-16

Every earlier sample of these two switches compared two processes, and this machine is never idle:
`freebuff` holds a full logical CPU for the length of a session, and the load average has not gone
below 3.5. Comparing two runs therefore compared two different amounts of interference, which is
why the same switch came out as 20% once and 29% later.

The fix is not a quieter machine but a tighter experiment: `attention_combinations` builds the
KV once, then times both arms **in the same process on the same bytes**, four sweeps per arm with
the sweep direction alternating so no arm holds a systematically warmer position, best sample per
arm. It asserts all arms produce identical output before printing, so the flags can only be moving
time. Pinned to cores 2-7 with `VIPERA_THREADS=6`.

| run | split off | split on | gain |
|---|---|---|---|
| 1 | 14.93 ms | 9.76 ms | -35% |
| 2 | 14.48 ms | 9.52 ms | -34% |
| 3 | 14.91 ms | 9.58 ms | -36% |

28 layers x 1024 positions, f16, `tokens_per_block` = 16. Per layer 0.533 ms to 0.342 ms. The
arithmetic does not depend on which worker holds a head, and the output comparison in the bench says
so.

**Head split: 34-36%, not 20%.** Two independent methods now agree (this one and the cross-process
`taskset` run that gave 29%), so the number to quote is roughly a third of the attention walk at
depth 1024, worth ~3 ms of a ~44 ms step.

**Prefetch: nothing worth keeping.** Restored behind the switch and measured in the same harness:

| | prefetch off | prefetch on |
|---|---|---|
| split off | 14.44 ms | 13.81 ms (-4%) |
| split on | 9.47 ms | 9.59 ms (+1%) |

It helps the single-threaded walk by 4% and is a wash once the heads are split — which is the
configuration that ships. So it is not the 10% it was once credited with: that number came from
comparing runs, not from the switch. It is removed again, and the bench that measured it stays as
an ignored test so the next attempt starts from the same table.

Method note for the next switch: compare arms inside one process wherever the switch only changes
scheduling or adds a hint. Cross-process A/B on this machine cannot resolve anything smaller than
~10 ms.

### How to measure a switch on this machine

Every failure in this ledger's history of the two attention switches had the same shape: two runs
compared, one arm landing in a quieter moment than the other, and a switch credited with whatever
the machine happened to be doing. The machine is never quiet here (`freebuff` holds a core for the
length of a session, load average 3.5-5.8), so the recipe is:

1. **Build the input once**, in the test, and use the same bytes for every arm. No model load, no
   prefill: the thing being changed is the loop, not the loader.
2. **Time every arm in one process**, in sweeps, with the sweep direction alternating, and keep the
   best sample per arm. Two sweeps warm, two measured is enough.
3. **Assert the arms compute the same output before printing**, and make it fail the test if they
   do not. A switch that changes a bit is not a performance switch, and a bench that cannot tell is
   measuring the wrong thing.
4. **Pin** (`taskset -c 2-7 VIPERA_THREADS=6`) so the pool gets whole physical cores.
5. Quote the **ratio**, not the milliseconds: the same 2x2 table moves by ~20% run to run in
   absolute terms and by 1-2 points in ratio.

`attention_combinations` is that recipe for both attention switches at once, and
`kv_row_order_at_1024` is the same idea for one.

### The two attention switches combined, at 1024 and 4096 — 2026-11-16

`attention_combinations` crosses the KV row order with the head split, both arms in one process,
28 layers, f16, `tokens_per_block` = 16. Two runs, best per arm:

| depth | arm | run 1 | run 2 | vs baseline |
|---|---|---|---|---|
| 1024 | token-major, split off | 15.31 ms | 14.20 ms | — |
| 1024 | token-major, split on | 9.80 ms | 9.19 ms | -35% |
| 1024 | layer-major, split off | 10.56 ms | 10.23 ms | -28% |
| 1024 | layer-major, split on | 7.70 ms | 7.81 ms | -46% |
| 4096 | token-major, split off | 68.66 ms | 68.53 ms | — |
| 4096 | token-major, split on | 48.91 ms | 49.10 ms | -29% |
| 4096 | layer-major, split off | 45.13 ms | 44.03 ms | -34% |
| 4096 | layer-major, split on | 28.16 ms | 26.68 ms | -59% |

**The head split holds at 4096** (-28%, against -35% at 1024): splitting twelve heads over six
workers buys the same quarter-to-third of the walk at four times the depth, so it is a property of
the work distribution and not of the buffer fitting in L3.

**The two gains roughly add, and at 4096 they add better than the parts predict.** At 1024 the
combined arm is -46%, where independent gains of 35% and 30% would give -54%: slightly under, which
is what two changes competing for the same memory bandwidth looks like. At 4096 it is -59% against
-54% predicted: the layer-major walk turns 4096 scattered rows into 256 contiguous 8 KB runs, and
once the rows arrive in runs the six workers stop fighting over the same lines, so the split gets
cheaper at the same time.

For a 1024-deep step that is ~7-8 ms off the ~44 ms step; for 4096 it is ~40 ms off a step that was
spending most of its time in the walk. Two switches, neither changing a bit.

### Layer-major becomes the default — 2026-11-16

Two things stood between the prototype and making it the default: it had to not cost anything on
the write path, and the combined gain had to hold deep enough to matter.

**Write path, prefill batch 128** (`kv_write_batch_at_128`, 128 tokens x 28 layers x 10 passes per
sample, best of two samples, both orders in one process):

| run | token-major | layer-major |
|---|---|---|
| 1 | 2.71 ms | 2.70 ms |
| 2 | 2.71 ms | 2.65 ms |
| 3 | 2.66 ms | 2.78 ms |

Equal within noise: 0.75 us per token-layer either way. A 128-token chunk writes its KV in 2.7 ms
against a prefill of roughly a second, so the write path is 0.3% either way and the row order does
not move it.

**Combined gain at three depths** (`attention_combinations`, two runs, best per arm):

| depth | token/split-off | token/split-on | layer/split-off | layer/split-on |
|---|---|---|---|---|
| 1024 | 14.19 / 14.48 ms | -30% | -27% | **-45%** |
| 4096 | 69.95 / 75.00 ms | -29% | -38% | **-58%** |
| 8192 | 148.60 / 151.23 ms | -37% | -36% | **-60%** |

The two switches stay additive as depth grows (independent 37% and 36% predict -60%), so there is
no saturation point to work around: the walk is still the cost at 8192 and both changes still cut
it.

**Exactness with the switch unset**, i.e. the new default: `vipera generate` reproduces the same
token ids recorded for layer-major earlier — 920-token prompt at f16, 1534-token prompt at `q8_0`,
greedy, same seeds.

So `VIPERA_KV_LAYER_MAJOR` now defaults on, and `=0` keeps the token-major walk for an A/B. The
format is unchanged: same blocks, same block size, same row encoding, same block table, same prefix
cache copies (whole-block `copy_within`, order-agnostic).

### A Zig kernel for the Q4_K prefill matmul: 1.5%, inside noise — 2026-11-12

Prefill is the only compute-bound loop left in the backend, so the experiment replaced the Rust
tiled Q4_K matmul with a Zig kernel, compiled by `build.rs` when a Zig compiler is on `PATH`,
entered only after an AVX2/FMA check at run time, with the Rust tiled path as the fallback.

Qwen2.5-1.5B Q4_K_M, 457-token prompt, greedy, four runs alternating:

| arm | prefill |
|---|---|
| Rust tiled | 6692 / 6759 ms |
| Zig kernel | 6564 / 6689 ms |

~1.5%, which is inside run-to-run noise. Token ids identical. The same source at `x86-64-v4`
(512-bit) measured 14% slower, consistent with this machine's earlier finding that wider vectors
lose to downclocking.

The arithmetic says why there was nothing to win: 1.42 TFLOP over ~5.6 s is ~250 GFLOPS against
this i5's AVX2 peak of ~282, so the kernel was already at ~89% of the ceiling and the headroom it
was chasing was ~1%. What is left is not the kernel but the 197 `matvec` calls a step makes — the
dispatch and C-state sections above.

**Not carried, and not pushed as a PR.** Three reasons: it is neutral by its own measurement and
this repository reverts neutral work; it cannot be built or tested on this machine (no `zig`), and
`ci.yml` does not install Zig either, so the kernel would be compiled by nobody and tested
nowhere; and dead code behind a `cfg` no build sets is exactly the kind of thing that rots.

The numbers are recorded from commit `673da58` on the dropped branch `feat/zig-prefill`, so the
next person does not spend a day rebuilding it to learn the same thing.
### Per-layer attention head split: workers capped at physical cores — 2026-11-17

The split spawns and joins its workers once per layer, 28 times a token. A patch proposed capping
that count, so the spawn was measured first (`scoped_spawn_cost`, 300 scopes per sample, best of
seven, empty worker bodies):

| workers | us/scope | x28 layers |
|---|---|---|
| 1 | 16.5 | 0.46 ms |
| 2 | 25.1 | 0.70 ms |
| 3 | 31.2 | 0.87 ms |
| 4 | 37.7 | 1.06 ms |
| 6 | 52.9 | 1.48 ms |
| 8 | 68.2 | 1.91 ms |

So 8 workers pay 1.91 ms a token in spawn alone at ctx 1024, against a ~32 ms decode step. That is
real, but smaller than the arithmetic the split takes off. The arms below are `attention_combinations`
on the 4-core/8-thread i5-11300H: layer-major, f16, 28 layers, `tokens_per_block` 16, every arm in
one process on the same bytes, unpinned at the default 8 logical threads, best per arm. Both columns
are the same five sweeps, with both arms present in each.

| depth | 8 workers | 4 workers (physical cores) | change |
|---|---|---|---|
| 1024 | 7.74-9.16 ms | 7.55-7.73 ms | -2% to -16%, 4 wins all five |
| 4096 | 27.10-32.81 ms | 25.49-27.80 ms | -3% to -20%, 4 wins all five |
| 8192 | 52.68-58.68 ms | 52.40-56.28 ms | -9% to +6%, mixed (3 of 5) |

Reading:

- **The mechanism is SMT contention, not spawn.** The spawn delta between 4 and 8 workers is 0.85 ms
  a token; the difference at 4096 is 1.5-6.7 ms. Four workers put one thread on each physical core;
  eight put siblings on the same cores, and this walk is compute-bound, which is the opposite of the
  memory-bound matvecs where 8 threads measured better than 4.
- **3 workers are within noise of 4**, sometimes a point or two ahead because the session's own
  tooling holds a core. The rule is physical cores, not a constant fitted to this laptop.
- **`VIPERA_THREADS=6` is capped to 4 too, and measured equal or better than 6** in the same harness
  (1024: 6.78-6.95 vs 7.01-7.10 ms; 4096: 25.88-28.20 vs 27.13-28.29; 8192 mixed). An explicit
  `VIPERA_ATTN_WORKERS=N` still raises the cap for a measurement.

The output is unchanged by construction and the harness asserts it: the arms differ only in which
worker computes which head.

**End to end the cap does not resolve.** `decode_attention_scaling` at ctx 1024, three alternating
runs per arm across two processes (default 4 workers vs `VIPERA_ATTN_WORKERS=8`, same binary):
41.7 / 41.4 / 42.2 ms per step against 41.5 / 42.1 / 43.1 ms, medians 41.7 and 42.1, spread ±1 ms.
`decode_arm_switch` then timed both arms on the same hundred decode steps in one process, five
times: arm medians 43.55 vs 43.75, 43.69 vs 43.27, 43.59 vs 44.19, 44.19 vs 44.17 and 43.83 vs 44.14
ms; paired per-round medians +0.40, -0.24, +0.12, +0.11 and -0.30 ms, eight workers slower in 54, 46,
51, 51 and 49 of 100 rounds; best steps 39.9-40.9 ms an arm. At ctx 1024 the cap is therefore neutral end to end to within ±0.4 ms on a 43 ms
step — the 0.2-1 ms the attention walk gains is below what this machine resolves, so the cap's case
rests on the walk and on the spawn accounting above, not on a decode number. The in-process harness
is the ignored `decode_arm_switch` lib bench; it forces both arms on the same steps and needs
`VIPERA_TEST_MODEL`.

**Reusing one worker team across the 28 layers is not expressible safely here.** Such a team would
outlive a layer, so it would have to hold the KV buffer for the whole pass, while `kv.write` needs
it `&mut` between layers; `pool.rs` gets away with the same shape only because the weights it
borrows are immutable for the pass. Copying the KV rows a worker needs per layer costs far more
than the 1.91 ms of spawns, and `unsafe` is forbidden outside `simd.rs`.

**So the calling thread takes one head range.** The split used to spawn `workers` threads and leave
the caller waiting; it now spawns `workers - 1` and computes the last part itself, so the same cores
are busy with one fewer thread created and joined per layer (6.5 us a layer at four workers, 0.18 ms
a token, from the spawn table). `attention_combinations`, layer-major, f16, 28 layers, one arm per
build, three runs of each binary alternating on the same machine:

| depth | before | after | change |
|---|---|---|---|
| 1024 | 7.69 ms | 6.97 ms | -9%, ahead in 3/3 pairs |
| 4096 | 25.42 ms | 24.81 ms | -2.4%, ahead in 3/3 pairs |
| 8192 | 53.84 ms | 51.23 ms | -4.8%, ahead in 2/3 pairs |

Medians of three runs. A single sweep spreads ±5%, so only the direction is worth quoting: every
depth moved the same way, by about the size of the spawn the change removes. The output is still
bit-identical, and the harness asserts it: the split decides which thread computes a head, never
what a head computes.

**This is the only thread creation left in a decode token.** The six matvecs a layer runs and the
output projection share one `Pool` scoped to the whole pass, created once and reused across the 28
layers; `quant::matvec`'s own scoped spawn is not on this path. What remains is the attention split:
28 scopes a token, 31-38 us each from the spawn table above, so 0.87-1.06 ms of a 43 ms step.

A base-plus-offset KV layout does not remove it. Tried: the compiler refuses the shape whatever the
addressing looks like, because the obstacle is a lifetime and not an offset — a read view of the
storage held by a pass-long worker is borrowed for the whole scope, and the next layer's `kv.write`
needs the same storage `&mut`:

```text
error[E0502]: cannot borrow `storage` as mutable because it is also borrowed as immutable
   |     let read = KvRead { storage: &storage };
   |                                      -------- immutable borrow occurs here
   |     scope.spawn(move || { let _ = read.storage.len(); });
   |     storage[0] = 1;
   |     ^^^^^^^ mutable borrow occurs here
```

The safe shapes are a lock shared with the team (`RwLock` around the storage, one lock pair a layer,
and the buffer would have to stop arriving as the runtime's `&mut [u8]`) or running the layer loop
inside the team so it owns the storage. Both can buy at most the 0.87 ms of spawn, because the split
itself is worth much more and stays either way: layer-major, split off against four workers, three
runs, 10.3 -> 7.2 ms at 1024, 43.6 -> 27.3 at 4096 and 86.0 -> 51.1 at 8192. Two percent of a step is
not worth moving KV ownership out of the runtime, so the spawn stays per layer.

**At long history the cap is not a measured win.** The same sweep at 4096 and 8192, two runs, four
workers against eight: 27.17 vs 25.83 and 27.46 vs 25.68 ms at 4096 (eight ahead by 5-6%), 52.13 vs
51.07 and 50.11 vs 52.13 ms at 8192 (the sign flips between runs). Only 1024 reproduces the cap's
advantage across runs, so at longer contexts the case for four workers is the oversubscription one —
half the spawns and no sibling threads fighting for the same cores on a machine that is never idle —
not a measured gain.

### Attention split bookkeeping off the heap — 2026-11-17

The single-entry (decode) and small multi-entry head/entry splits built `Vec`s for slots, handles and
results once per layer/call. Both now keep that bookkeeping in fixed stack arrays when the split fits
(≤ 16 workers/parts), so the hot decode path allocates no per-layer split vectors. `clear_forced_
switches` also now resets the forced worker cap, which a bench could otherwise leak across
measurements in one process.

Measured on the same busy 4-core/8-thread machine, layer-major split, 4 workers,
`attention_combinations`: before 7.33 / 26.12 / 54.72 ms at 1024 / 4096 / 8192 (one run); after
7.51-8.00 / 27.03-28.15 / 57.25-61.96 ms across three runs. The spread is larger than the change and
dominated by machine load, so no speedup is claimed — this is a structural cleanup of per-layer
churn, not a measured win. Correctness is unchanged (the same tests and the attention harness still
match bit for bit).

### KV-chunk parallel decode — 2026-11-17

Single-entry (decode) attention can also be parallelized by splitting the KV history into contiguous
position chunks. Each worker walks its chunk once: the K row yields every head's score, then the V row
is folded into a running `(max, sum_exp, weighted_v)` with an online-softmax update (one `exp` per head
per position, and a rescale of the accumulator only when a score raises the running maximum). The
caller merges the partials in increasing chunk order and takes the last chunk itself, so `workers - 1`
threads are spawned — the same cost model as the head split (~sub-ms per 28-layer token). The ranged
row-walk means each worker reads only its own chunk.

Unlike the head split, the merge groups floating-point sums differently from the serial kernel, so the
result is not bit-identical (~1e-7 max-abs on the 12q/2kv/hd128 decode shape) while mathematically
equivalent. That is the same trade the tiled prefill path makes, so the KV chunk is on by default and
`VIPERA_ATTN_KV_SPLIT=0` restores the bit-exact serial/head-split path; exact-dot mode always skips it
and the bit-exact streaming/buffered contracts are unchanged.

Integrated component measurement, one layer (f16 KV, layer-major, 4 workers, i5-11300H 4C/8T, busy),
median of 30 rounds, three runs, vs the serial single-entry path:

| positions | serial | KV-chunk ×4 | speedup | max-abs diff |
|---:|---:|---:|---:|---:|
| 1024 | 0.36 ms | 0.18 ms | ~2.0× | 8.9e-8 |
| 4096 | 1.41 ms | 0.55 ms | ~2.6× | 8.4e-8 |
| 8192 | 2.96 ms | 1.02 ms | ~2.9× | 7.6e-8 |

An earlier two-pass variant — a max pass over K, then a weighted-V pass over a per-worker
`heads × chunk_positions` score buffer — measured 0.25 / 0.48 / 0.93 ms on the same shape (one run
each): clearly slower at 1024, faster at 4096/8192. The fused walk ships anyway because it removes the
score buffer (`heads × chunk_positions × 4` bytes per worker, ~98 KB at 8192 with four workers) and
because it is the variant every end-to-end number below was taken with.

End-to-end decode on Qwen2.5-1.5B Q4_K_M (greedy, `decode_kv_split_switch`, 60 paired rounds with the
arm order alternating every round, 4 workers, `first_position` growing from ctx):

| ctx | head split | KV-chunk | delta | paired median | KV-chunk slower in |
|---:|---:|---:|---:|---:|---:|
| 1024 | 43.99 ms/step | 41.33 ms/step | −6.0% | −2.74 ms | 13/60 rounds |
| 4096 | 64.88 ms/step | 54.26 ms/step | −16.4% | −11.59 ms | 0/60 rounds |

It wins end-to-end at both depths, which is why it is on by default. The split stays inside one
`pool`-free scope per call; a team that lives across layers is still blocked on the KV storage
ownership, as recorded above.

The numerics are pinned by `kv_chunk_split_matches_the_serial_kernel_within_rounding`: the chunked
arm must stay within 1e-5 of the serial kernel on the decode shape, and a single worker must fall
back to the serial kernel bit-for-bit.

### Row-walk prefetch in the KV chunk — tried and reverted — 2026-11-17

The chunk walk reads two interleaved streams per position: the K row, then the V row
`layer_bytes * tokens_per_block` away. The block table restarts both streams at every block
boundary, so the walk was given explicit `prefetch_ahead` hints for the rows three positions ahead
(two cache lines each, K and V). Measured as an in-process A/B — a `PREFETCH_ROWS` toggle read by the
walk, arm order alternating, 40 paired rounds per depth, KV-chunk arm, 4 workers:

| positions | no prefetch | prefetch | delta | prefetch faster in |
|---:|---:|---:|---:|---:|
| 4096 | 0.59–0.62 ms | 0.60–0.68 ms | +2.4 … +9.5% | 16–17 / 40 rounds |
| 8192 | 1.28 ms | 1.34–1.38 ms | +4.9 … +7.1% | 17–19 / 40 rounds |

The hints cost more than they hide: at these depths a worker's stream is a few hundred kilobytes, the
hardware prefetcher already runs ahead of the dot product, and the extra address arithmetic sits on
the critical path. Reverted — no prefetch code shipped.

### A worker team across the 28 layers — still blocked — 2026-11-17

The KV chunk spawns `workers - 1` threads per attention call, once per layer and token. Spawn and join
was measured at 31–38 µs per four-thread scope, so all 28 layers cost ~0.9–1.1 ms per token: 2.4% of
the 41.33 ms/step at ctx 1024 and 1.5% of 54.26 ms/step at 4096 (numbers above). A team that lives for
the whole pass would remove that, and it stays blocked on ownership, not on effort: `thread::scope`
cannot hand a worker a `&[u8]` that lives for the pass while the layer loop needs `&mut` on the same
buffer for the next layer's KV append (E0502), and `unsafe` is forbidden outside `simd.rs`. Unblocking
it means a read-only KV view separate from the write handle, with the buffer owned by the pass and
handed to workers through an `RwLock` (readers during a layer, the writer between layers) or copied
per layer — a storage redesign that the ~2% ceiling does not pay for today.

Keeping a team hot across layers (the "single spawn scope budget" this work asked for) was measured
and does not pay. A spin-wait handoff to three workers already in `thread::scope` is 0.2 µs, which
would drop the 28-scope cost from ~1.06 ms to ~0.01 ms, but those three cores then compete with the
matvec pool between attention calls: on the `8960 × 1536` Q4_K shape (`thread_budget` 8, 4C/8T,
release, 20 calls) a parked baseline ran 0.16 ms/call while the same call with three cores spinning
ran 0.26 ms/call, +61%. Parking the team between layers instead of spinning removes the contention but
costs roughly what a scope does (~36 µs per dispatch in `pool_dispatch_cost`), so it cannot beat the
37.9 µs scope it would replace. The ownership blocker is unchanged, and the contention/cost numbers
close the remaining gap: there is no safe, non-regressing way to keep attention workers alive across
the 28 layers on this machine.

### Prefill at 1024 and 4096 prompt tokens — 2026-11-17

Measured on the same rig (i5-11300H 4C/8T, release, `~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf`,
f16 KV) with `VIPERA_PROFILE_STEP=1`. The engine prefills in 128-token chunks (`ceil(n/128)` passes);
the profiler labels the first chunk of each run `chunk` and the rest `decode`, but every pass in this
measurement is a prompt-chunk forward (attention grows with position). Best of 3 rounds at 1024, 2 at
4096:

| prefill | time | throughput | chunks |
|---|---|---|---|
| 1024 | 7276.5 ms | 140.7 tok/s | 8 × 128 |
| 4096 | 50534.4 ms | 81.1 tok/s | 32 × 128 |

Phase split per 128-token chunk (ms and share of that chunk):

| chunk (position) | q4k | q6k | attention | norm | rest | total |
|---|---|---|---|---|---|---|
| first (0–127) | 482 ms (67%) | 128 ms (18%) | 42 ms (6%) | 14 ms (2%) | 52 ms (7%) | 718 ms |
| mid 1k (~896–1023) | 507 ms (54%) | 136 ms (14%) | 230 ms (24%) | 15 ms (2%) | 54 ms (6%) | 941 ms |
| late 4k (~3968–4095) | 527 ms (36%) | 138 ms (10%) | 710 ms (49%) | 16 ms (1%) | 56 ms (4%) | 1447 ms |

**Bottleneck.** The matmul work per chunk is flat with prompt length (q4k+q6k ~610–665 ms, the weight
read done once per 128 tokens) while attention grows with the history it scans: 42 ms (6%) at the start,
~230 ms (24%) by the end of 1k, and ~710 ms (49%) by the end of 4k, overtaking q4k as the largest phase.
Prefill throughput therefore falls with prompt length (141 → 81 tok/s from 1k to 4k) because total
attention scales as O(n²) over the prompt. The next lever at 4k prefill is attention, not the matmuls:
cutting matmul cost helps every chunk equally, but the late chunks that dominate a 4k prompt are now
attention-bound (and the decode-time KV-chunk kernel is the one that would have to carry a batched
prefill form).

### Head-to-head against the llama.cpp fork, same model and threads — 2026-11-18

Asked to settle "which one wins" with a run rather than a reading. Both engines: Qwen2.5-1.5B-Instruct
Q4_K_M (`~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf`), 8 threads, `powersave` governor, two
passes interleaved (llama.cpp, vipera, llama.cpp, vipera) because the frequency noise on this machine
is larger than several of the differences below.

- llama.cpp: `vipera.cpp/build-clang/bin/llama-bench -p 64,128,512 -n 64,128 -t 8 -r 3`, build
  49e1485 (24), CPU backend, AVX-512 + VNNI.
- vipera: `cargo test -p vipera-backend-cpu --release --test win_vs_llama -- --ignored --nocapture
  prefill_vs_decode` with `VIPERA_THREADS=8`; `pp` is the chunked `run_positions` path, decode is a
  step at ctx 32 (KV pre-filled), which matches the average depth of a 64-token `tg` run. Both use
  an f16 KV cache, and neither count includes tokenizer or sampler time.

| test | pass | llama.cpp tok/s | vipera tok/s | vipera / llama.cpp |
|---|---|---:|---:|---:|
| pp64 | 1 | 93.3 ± 6.3 | 153.3 | 1.64x |
| pp64 | 2 | 128.9 ± 1.4 | 187.5 | 1.45x |
| pp128 | 1 | 114.0 ± 9.4 | 185.6 | 1.63x |
| pp128 | 2 | 140.3 ± 4.0 | 183.3 | 1.31x |
| pp512 | 1 | 147.3 ± 4.6 | 167.7 | 1.14x |
| pp512 | 2 | 141.8 ± 1.5 | 166.8 | 1.18x |
| tg64/tg128 | 1 | 36.6 / 31.9 | 33.7 | 0.92x / 1.06x |
| tg64/tg128 | 2 | 38.2 / 38.7 | 34.0 | 0.89x / 0.88x |

**Result.** Prefill goes to vipera in both passes at every prompt length: the widest margin is the
shortest prompt (1.45–1.64x at 64 tokens) and it narrows to 1.14–1.18x at 512, consistent with
llama.cpp amortising its per-call overhead better but not closing the kernel gap. Decode is a loss or
a wash: vipera is 8–12% behind `tg64`, and against `tg128` it is 6% ahead in one pass and 12% behind in
the other — the pass-to-pass spread (llama's own `tg128` moved 31.9 → 38.7 tok/s) is as large as the
difference, so the honest reading is "llama.cpp decodes slightly faster, within a wide noise band".

This confirms the 2026-11-15 finding on a second day: the engine is not 4.6x behind; it leads prefill
and trails decode by roughly 10%.

### Long-prompt prefill against llama.cpp: vipera wins 1k, loses 4k — 2026-11-18

Same rig, model, 8 threads and interleaved passes as the head-to-head above; `llama-bench -p
1024,4096 -t 8 -r 3` against a new ignored test `prefill_long_prompt` in
`crates/vipera-backend-cpu/tests/win_vs_llama.rs` (batch path only; `timed_best` does one warm-up and
returns the fastest round, so the KV is already allotted).

| prefill | pass | llama.cpp tok/s | vipera tok/s | vipera / llama.cpp |
|---|---|---:|---:|---:|
| 1024 | 1 | 142.7 ± 0.6 | 153.3 | 1.07x |
| 1024 | 2 | 138.8 ± 0.2 | 147.1 | 1.06x |
| 4096 | 1 | 118.6 ± 0.3 | 87.8 | 0.74x |
| 4096 | 2 | 116.5 ± 0.2 | 85.2 | 0.73x |

llama.cpp loses only 18% from 1k to 4k (142.7 → 118.6); vipera loses 40% (153.3 → 87.8). The crossover
is between 1k and 4k, and it lines up with the phase split measured 2026-11-17: vipera's attention is
6% of the first chunk, 24% by the end of 1k, 49% by the end of 4k, while its matmul cost per chunk is
flat. llama.cpp's prompt processing does not degrade like that, which points at the batched attention
path (the decode-time KV-chunk kernel has no batched prefill form yet) rather than at the Q4_K/Q6_K
matvecs — those are the same at 4k as at 1k and are where vipera's 1k lead comes from.

Consequence for the "which wins" question: vipera leads prefill up to roughly 1k tokens and loses it
at 4k; decode is llama.cpp by ~10%. Attention at depth is the single biggest gap in the engine.

### Lean pass: 77.8 MB less scratch, 59 s → 9.5 s builds — 2026-11-18

Two findings from `REVIEW_vipera_rs_2026-11-15.md` (5 and 10) were still open; both are closed here.

**Scratch.** `BatchScratch` allocated `MAX_BATCH * vocab` logits rows at load — 77.8 MB for Qwen2.5
(128 x 151,936 x 4 B) — while chunked prefill already asks `run_batch` for the last row only
(`only_last`). Only `logits_batch` (serving) and `logits_range` (speculative verify) want every row,
so that buffer now starts empty and grows on first use. Verified: `logits_each_matches_single_passes`
and the new `a_batch_that_splits_across_kernel_widths_matches_every_sequence_run_alone` pass, and
`vipera verify` reports the same measured host bytes (2,081,792,000) because the untouched
`vec![0.0; ...]` was never faulted in on the single-sequence path — the saving is address space
(and RSS if a batch call ever grows it), not resident pages of a plain generate run.

**Build.** `run_batch` instantiated `run_batch_n` for all 128 widths. The widths are now 1..=8 (a
decode batch is never larger here) plus the multiples of 8 up to `MAX_BATCH`, and any other size runs
as `width + remainder` (remainder < 8, one extra weight read of at most seven tokens). `run_batch_n`
instantiations: 128 → 23.

| | before | after |
|---|---:|---:|
| `cargo build -p vipera-backend-cpu --release`, after touching `model.rs` | 59.37 s | 9.52 s |
| `libvipera_backend_cpu-*.rlib` | 25,284,014 B | 5,421,870 B |

Prefill and decode throughput are unmoved, as expected: every measured length splits into supported
widths (64 = 64, 512 = 4x128). `prefill_vs_decode` after the change: pp64 188.4, pp128 188.1,
pp512 167.6 tok/s, decode ctx 32 33.9 tok/s, against 187.5 / 183.3 / 166.8 / 34.0 before.
The new split test asserts a batch of 10 (8 + 2) is bit-identical to ten single-sequence steps.

**Decode, tried and rejected.** Two hypotheses for the ~10% decode gap against llama.cpp, both
measured and both dropped:

- *Small shapes are dispatch-bound.* Profile shows `Q4_K 1536x1536` at 21.5 GB/s and
  `Q4_K 256x1536` at 5.7 GB/s, 16% of a step. Making the worker count proportional to work
  (`thread_budget` returning `product / PARALLEL_MIN_PRODUCT`) sent the 256-row shape to one worker
  and left it at 39 us a call (was 36), i.e. it is small, not sync-bound. Decode: 33.8 / 34.3 tok/s
  against 33.7-34.0 unchanged. Reverted.
- *Huge pages.* Not a lever here: `/sys/kernel/mm/transparent_hugepage/enabled` is `always`, so the
  weights already sit in huge pages.

Where a decode step actually goes at ctx 32 (8 threads, 29.5 ms): q4k 64%, q6k 33%, attention 0%,
norm 0.5%, rest 2%. The per-shape table gives 35.6 GB/s for the dominant `8960x1536` Q4_K read and
36.4 GB/s for the Q6_K output projection, against the 41.7 GB/s read ceiling. llama.cpp's 38.3 GB/s
sits between the two. So the remaining gap is the streaming efficiency of the Q4_K/Q6_K row reads,
not dispatch, prefetch, blocking or scale conversion — all of which are already recorded above as
measured negatives.

### An attention crew that lives across the pass — measured, then reverted — 2026-11-18

The 2026-11-17 entry above left one shape of the idea open: keep attention workers alive for the whole
forward pass, with the KV buffer behind an `RwLock` (readers during a layer, writer between layers) so
the layer loop can still append. It was built and measured (`Crew`, `CrewJob`, `CrewReply`,
`DecodeAttention`, gated on `VIPERA_ATTN_CREW`), and then removed again: the numbers below say it does
not pay, and the storage redesign it needs (KV behind a lock, `KvGeometry`, `attend_read`) is not worth
carrying for a switch that never wins. The measurements stay here so the idea is not re-litigated.

Three tests pinned it while it existed: a crew of any size computes what one thread computes, a crew
reads what the pass wrote between two layers, and a layer that fails leaves the worker usable. The
first two failed on first landing at 450 positions, because the reference was `attend_read`, which on
this tree takes the approximate KV-chunk path once the history passes `STREAMING_MIN_POSITIONS`
(`kv_split` is on by default), while the crew runs the exact per-head kernel. Comparing against
`attend_entry` over all heads — the same arithmetic the crew splits — made them bit-identical, which
is what the test meant by "what one thread computes".

Kernel, `VIPERA_THREADS=8`, release, one layer, 12 heads, 64 head_dim:

| positions | one thread | per-layer threads | crew | crew / per-layer |
|---:|---:|---:|---:|---:|
| 512 | 0.169 ms | 0.118 ms | 0.091 ms | **1.30x** |
| 1024 | 0.368 ms | 0.182 ms | 0.191 ms | 0.96x |
| 2048 | 0.712 ms | 0.444 ms | 0.364 ms | **1.22x** |
| 4096 | 1.397 ms | 0.559 ms | 0.679 ms | 0.82x |

End to end (`what_a_decode_step_spends_on_attention`, two interleaved rounds each, ms/step):

| ctx | crew off | crew on |
|---:|---:|---:|
| 32 | 34.0, 30.1 | 31.9, 29.5 |
| 256 | 32.1, 32.3 | 31.5, 33.0 |
| 1024 | 35.4, 34.5 | 35.5, 36.9 |

Verdict: **the crew moves the kernel but not the step.** At ctx 32 attention is 0% of a step, so
nothing there can show; at 1024 the crew costs 1–2 ms instead of saving any, and the two rounds on
each side overlap. This is the same conclusion as the 2026-11-17 entry, now measured through the
storage redesign it named as the unblocker: a live team removes the ~1 ms of scopes, but attention is
1.4 ms of a 35 ms step at ctx 1024, and the workers that stay parked contend with the matvec pool —
the 2% ceiling was real. Output is byte-identical on a 12-token greedy run (`"The capital of France
is"` → ` Paris. The capital of Italy is Rome. The capital of`) with the switch on and off.

One numeric side effect of that design, noted because it would have mattered had the crew won: with
the crew on, attention no longer takes the approximate KV-chunk path even when `VIPERA_ATTN_KV_SPLIT`
is set, so the step was slightly *more* exact than the default, not merely faster — a second reason not
to make it the default path.

### Where a long context actually goes — 2026-11-18

Asked to find an algorithm that keeps tok/s up as the context grows, so the first step was measuring
the curve instead of assuming it is KV bandwidth. `decode_attention_scaling` extended to 2048 and 4096
and to both KV layouts (`VIPERA_THREADS=8`, release, Qwen2.5-1.5B Q4_K_M, f16 vs q8_0 KV, best of 3
steps per length, `attention+KV` is the step minus the ctx-32 step):

| ctx | F16 ms/step | F16 tok/s | F16 attention | Q8_0 ms/step | Q8_0 tok/s | Q8_0 attention |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 27.9 | 35.8 | 0.0 ms | 29.7 | 33.6 | 0.0 ms |
| 256 | 31.5 | 31.7 | 3.6 ms (11%) | 31.7 | 31.5 | 2.0 ms (6%) |
| 1024 | 34.1 | 29.3 | 6.2 ms (18%) | 34.3 | 29.1 | 4.6 ms (13%) |
| 2048 | 36.6 | 27.3 | 8.6 ms (24%) | 38.1 | 26.2 | 8.4 ms (22%) |
| 4096 | 44.1 | 22.7 | 16.2 ms (37%) | 48.5 | 20.6 | 18.8 ms (39%) |

Two readings that change the plan:

- **Quantising the KV cache does not buy throughput.** It halves the bytes and loses end to end
  (4096: 48.5 vs 44.1 ms), because the attention pass is not bandwidth-bound at these lengths: 117.4 MB
  of K and V are read per token at 4096, which is **2.8 ms at the 41.7 GB/s ceiling**, against the
  **16.2 ms** measured. q8_0 keeps its place as the lever that fits more context in RAM, not as a
  speed lever.
- **Attention is bound by kernel efficiency, by a large factor.** 16.2 ms per token at 4096 is ~5.8x
  its traffic floor and ~5% of the machine's f32 FMA peak (0.35 GFLOP of score+value work in 16.2 ms
  is 21.7 GFLOP/s against ~380 GFLOP/s peak). The streaming kernel scores one 64-wide dot per (head,
  position) and walks the history twice, so it runs latency, not arithmetic.

The algorithm with headroom is therefore the one that raises arithmetic intensity and reads KV once:
**tiled attention with an online softmax** (flash-attention's shape, scalar/AVX2, no `unsafe`). Score a
tile of keys against all of a layer's heads while the tile sits in L1, keep the running max and
normaliser per head, and fold the value accumulation into the same walk instead of a second pass. At
decode the tile is the key dimension: 64 K rows (16 KB, L1-resident) scored against all 12 heads into a
196 KB score tile that is consumed by the fused softmax/value step while it is still in L2, instead of
196 KB per head written and re-read. At prefill the same tile is scored against a 128-query block,
which is where the 4096-token prefill loses to llama.cpp today (attention 49% of the late chunk).

Expected ceiling, from the measured split rather than a guess: attention at 4096 would have to fall
from 16.2 ms to ~4-5 ms to reach 2-3x, which puts the step at ~32 ms (31 tok/s) instead of 44.1 ms
(22.7). Below ~2 ms the weights dominate and the step stops caring about context.

Rejected before writing code, for the record: KV quantisation as a speed lever (measured above);
attention sinks / sliding windows / eviction (they change the tokens, and they only pay once the kernel
is efficient — at 16.2 ms the kernel is the problem, not the window); more threads (the split already
caps at physical cores and the 2026-11-17 entries measured the contention).

### A single-pass online-softmax decode kernel — tried and reverted — 2026-11-18

The entry above named "read KV once with a running softmax" as the lever. It was built
(`attention_online_heads`: 64-position tiles of K/V read in place from an f16 cache, scored against
every head, folded into a running max, normaliser and weighted V sum; `VIPERA_ATTN_ONLINE`), checked
against the two-pass kernel at 1, 37, 64, 65, 300 and 1024 positions (max deviation 8.2e-8), and
measured. It does not pay:

| positions | two pass ms/layer | online ms/layer | ratio |
|---:|---:|---:|---:|
| 512 | 0.13 | 0.12 | 1.08x |
| 1024 | 0.27 | 0.25 | 1.05x |
| 2048 | 0.51 | 0.48 | 1.07x |
| 4096 | 0.96 | 1.01 | 0.95x |

End to end (`decode_attention_scaling`, two runs interleaved, ms/step): 4096 44.4 offline vs 46.0
online; 1024 42.0 vs 36.1, which is the same run-to-run spread the whole file warns about, not a win.
Reverted; the kernel and its switch are gone.

**What this rules out, and the correction.** The second walk over the history is not what costs: fusing
it away moves nothing, so the score pass is essentially the whole 16.2 ms at 4096. That pass spends
~20 ns per (head, position), about four times the 64-wide f16 dot it performs, which puts the cost in
per-score overhead (reduction and dispatch), not in traffic and not in the extra pass. A tiled kernel
only helps if the tile is blocked over *queries* as well — 128 prefill queries against one K tile, where
the K rows are loaded once for 128 reductions — which is the prefill shape and not the decode shape. So
for decode, the remaining lever is a blocked score pass over several heads at once, and the 2-3x this
section hoped for is not available from fusing the value pass.

### Query-blocked prefill attention — tried and reverted — 2026-11-18

A prefill chunk is `B` consecutive positions of one sequence, so every entry scans almost the same
keys, and `attend_entry` walks those rows once per entry. The block kernel scored a 64-row key tile
against all `B` entries (8 at a time) and every head from one visit, with a running softmax per entry,
so each key slice fed eight dots instead of one. It was checked against the per-entry kernel at every
entry of a run (max deviation 1e-4 at 300-307 positions) and measured on the 1024/4096 prompt
(`prefill_long_prompt`, 8 threads, two interleaved passes each):

| prefill | block off | block on |
|---:|---:|---:|
| 1024 | 143.9 / 133.5 tok/s | 132.2 / 130.6 tok/s |
| 4096 | 77.3 / 75.8 tok/s | 77.7 / 77.0 tok/s |

No change at 4096 and slightly worse at 1024: the reuse saves bookkeeping, but the work that decides
the time is inside the kernel, where nothing is reused. Reverted.

**Why, with the split measured.** [`attention_cost_per_position`] separates the score dots from the
rest at the same shape and count: at 1024 positions the two-pass attention is 0.55 ms and the dots
alone 0.20 ms, so **36% is dot, ~64% is exp, max and the V axpy** — the value pass and the softmax,
which every query needs for its own row and which no tiling removes. So for prefill at 4k, exact
attention is priced by its arithmetic, not by its addressing, and the remaining lever is a wider
kernel (AVX-512 f32/f16 dot and axpy) rather than a better loop shape. That lever changes the
reduction order: the tests that pin the f16 dot to the decode-then-dot oracle bit for bit would have to
become tolerance checks, so it is a separate decision, not a cleanup.

### How much context fits in RAM, and what it costs — 2026-11-18

Qwen2.5-1.5B Q4_K_M declares `context_limit: 32768`, so on this model the context ceiling is the
model's training length, not memory. Per position the cache holds `2 * layers * kv_heads * head_dim`
values (28 x 2 x 2 x 128 = 14,336), stored as f16 (2 B) or q8_0 (34 B per 32 values, and 256 is a
multiple of 32):

| ctx | f16 KV | q8_0 KV | host total, f16 | host total, q8_0 |
|---:|---:|---:|---:|---:|
| 4096 | 117.4 MB | 62.4 MB | 1.25 GB | 1.19 GB |
| 8192 | 234.9 MB | 124.8 MB | — | — |
| 16384 | 469.8 MB | 249.6 MB | — | — |
| 32768 | 939.5 MB | 499.1 MB | 2.09 GB | 1.64 GB |

Measured, not planned: `vipera verify --ctx 32768 --kv-type <t> --cpu` reports `kv_cache_bytes`
939,524,096 (f16) and 499,122,176 (q8_0), `predicted_host_bytes` 2,050,894,336 / 1,610,492,416 against
`measured_host_bytes` 2,081,525,760 / 1,641,201,664 (+1.5% / +1.9%). Weights are 1,111,370,240 B.
On this machine (15.8 GB, ~10.9 GB available) a q8_0 instance at the full 32,768 context is 1.6 GB, so
about six fit before anything swaps; f16 fits about five.

RAM does not become the limit at this model's size: 10 GB of q8_0 cache is 690k positions, twenty times
the model's maximum. It becomes one for larger models and long contexts, and q8_0's value is exactly
halving that term — not speed, as the decode numbers below show.

**The tok/s cost of depth** (`decode_attention_scaling`, 8 threads, ms/step and tok/s, best of 3;
`attention+KV` is the step minus the ctx-32 step):

| ctx | q8_0 ms/step | q8_0 tok/s | q8_0 attention | f16 ms/step | f16 tok/s |
|---:|---:|---:|---:|---:|---:|
| 32 | 38.5 | 26.0 | 0.0 | 42.2 | 23.7 |
| 1024 | 45.7 | 21.9 | 7.3 ms | 44.7 | 22.4 |
| 2048 | 52.8 | 18.9 | 14.4 ms | 50.7 | 19.7 |
| 4096 | 61.5 | 16.3 | 23.1 ms | 60.6 | 16.5 |
| 8192 | 82.6 | **12.1** | 44.1 ms | 81.7 | 12.2 |
| 16384 | *~127* | *~7.9* | *~88 ms* | — | — |
| 32768 | *~215* | *~4.7* | *~176 ms* | — | — |

Up to 8192 is measured; 16384 and 32768 are extrapolated from the measured 5.5 ms per 1024 positions
(prefilling a 32k prompt at this engine's prefill speed takes close to an hour, so it was not run).
q8_0 is 0.1 tok/s *slower* than f16 at 8192 and its attention is 4.6 ms more expensive: the cache is
half the bytes but each row is dequantised, so on this kernel the trade is memory for a little speed,
never speed.

**Correction to the entry above.** That entry quoted "58.7 MB of K and V per token at 4096, which is
1.4 ms at the 41.7 GB/s ceiling" -- it counted one 128-value K row per layer instead of K and V of a
256-value key/value width. The correct figure is 117.4 MB and 2.8 ms, so attention at 4096 is 5.8x its
traffic floor rather than 11x. The conclusion does not change (16.2 ms is still far above any traffic
floor, and the score pass is still the cost), but the ratio was wrong and is fixed here.

### A sliding window makes large-context decode flat — 2026-11-18

Every exact kernel tried above (online-softmax fusion, query blocking) left the step cost growing with
context, because the arithmetic per token is O(positions) and nothing loop-shaped removes it. So the
lever that actually keeps tok/s up at depth is to stop reading the middle of the history: attention
over the first `sinks` tokens (StreamingLLM's stabiliser) plus the last `window` positions, one softmax
over that union, one weighted sum of V. `VIPERA_ATTN_WINDOW=<positions>`, `VIPERA_ATTN_SINKS=<n>`
(default 4), off unless set.

Measured with `decode_cost_at_depth_without_prefill`: the KV cache is sized for the context and left at
zero, which is a legal f16 row, so a decode step can be timed at 32k without paying for a 32k prefill
(that prefill takes close to an hour). 8 threads, ms/step and tok/s:

| ctx | full history | window 4096 | window 2048 | window 1024 |
|---:|---:|---:|---:|---:|
| 4096 | 55.8 ms (17.9) | 63.7 ms (15.7) | 54.0 ms (18.5) | 46.5 ms (21.5) |
| 8192 | 73.7 ms (13.6) | 66.0 ms (15.2) | 51.7 ms (19.3) | 48.4 ms (20.7) |
| 16384 | 104.5 ms (9.6) | 65.2 ms (15.3) | 50.4 ms (19.8) | 46.5 ms (21.5) |
| 32768 | 183.7 ms (5.4) | 64.6 ms (15.5) | 52.0 ms (19.2) | 44.6 ms (22.4) |

At the model's full 32,768-token context that is **5.4 to 19.2 tok/s** depending on the window, and the
step stops caring about depth: window 2048 ranges 50.4-54.0 ms from 4k to 32k, against 55.8-183.7 ms
for the full history. At 4096 or less the window is not applied at all (nothing to drop), which is why
the 4096 row is flat and slightly worse for 4096: the window path does the same work with one more
control branch.

The kernel is `attention_window_heads`: it collects the kept positions' scores side by side, runs one
softmax, then one weighted sum of V — exactly full causal attention over a history whose middle was
dropped, and pinned by `the_window_kernel_matches_attention_over_the_positions_it_keeps` against a
reference that sums the same positions by hand (1e-5). One integration detail that was needed for it to
bite at all: the decode path at depth takes the KV-chunk split, which scans the whole history, so that
branch stands aside when a window is set and the head split runs instead.

**This is lossy and opt-in.** The model cannot see the middle of its history: a task that needs a fact
from the start of a long prompt needs `sinks` large enough to hold it, or the window large enough to
cover it. 2048-4096 is the range where the step is flat and most of a conversation is still visible;
the default stays the full history.

### The window kernel was splitting the work the wrong way — 2026-11-18

With `VIPERA_ATTN_WINDOW=2048` at 32k the step was 44.4 ms, and the profile put **13.4 ms of it
(28%) in attention** — for a history the window had already cut to 2048 positions, while the
full-history chunked kernel spent 63.2 ms on 16384 positions, i.e. 3.9 µs/position against the
window kernel's 6.1. Same work, same KV, 1.6x worse per position, so the kernel was the problem.

`attention_window_heads` partitioned by head: eight workers, each walking every kept row, so the four
query heads that share a KV head read the same K row four times over (2 KB of reads per 512-byte
row), and the scores went into a `heads x kept` array that was then walked twice, once for K and
once for V. The chunked full-history kernel instead partitions positions, reads each row once for
every head, and folds K and V into a running `(max, sum, weighted_v)` in one traversal.

`attention_window_chunked_heads` is that shape with the window's kept ranges: a chunk is a slice of
the kept-index space `[0, sinks + window)`, which may step over the dropped middle, and the workers
merge in increasing chunk order. Measured at 32k, 8 threads, ms/step and tok/s:

| window | two-pass window kernel | chunked window kernel | attention ms |
|---|---|---|---|
| 1024 | 42.8 (23.4) | 42.8 (23.4) | 7.45 -> 5.36 |
| 2048 | 44.4 (22.5) | **40.0 (25.0)** | 13.42 -> 9.63 |
| 4096 | 57.0 (17.5) | **47.9 (20.9)** | 26.24 -> 19.83 |

11% on the step at 2048 and 16% at 4096 — the wider the window the more KV reads the head split was
duplicating, which is why 4096 gains most. 1024's step did not move because attention there is only
5.4 ms of a 43 ms step already dominated by the weight stream (21.0 ms of q4k plus 11.9 of q6k,
against a 26 ms floor for 1.117 GB at the 43 GB/s read ceiling).

`exact_dot` mode keeps the two-pass kernel, which is the summation-order reference; the chunked
kernel groups the floating-point sums by chunk and differs by rounding (~1e-7). Both are checked
against a hand-summed reference over the kept positions at 1, 3 and 8 workers
(`the_window_kernel_matches_attention_over_the_positions_it_keeps`, 1e-5 for the two-pass kernel and
1e-4 for the chunked one), and greedy output on a short prompt is unchanged by the switch.

What this leaves: at 32k with a 2048 window the step is 40 ms, of which 32.5 ms is the weight stream
at 34 GB/s — 79% of the 43 GB/s read ceiling. Attention is 9.6 ms; the rest is under a millisecond.
So on this hardware the remaining large-context lever is bytes per token (or tokens per weight pass,
which speculative decoding already does), not the context length.

### A ring cache: a windowed 32k run holds 61 MB of KV, not 896 MB — 2026-11-18

The window made the *step* flat but not the *cache*: `KvConfig` still sized the KV by
`ctx x bytes_per_token`, so `--ctx 32768` reserved 939,524,096 bytes of f16 KV while the kernel could
only ever read the sinks and the last 2048 positions. Two thirds of that is reserve that no step can
touch, and on a 16 GB box it is most of what stands between a 32k context and a second model.

`KvConfig::ring` keeps a pinned block for the sinks and a ring of
`ceil((window + PREFILL_HEADROOM + tpb) / tpb) + 1` blocks for the window. The block table does the
rest: a slot that has been overwritten points its entry at the same physical block as the position
that overwrote it, so **no kernel or `KvRead` change was needed** — the window kernel already only
reads `[0, sinks)` and `[last - window, last)`, and those slots are never the ones a write is about
to reuse. `KvConfig::for_run` chooses the ring only when `ctx > window + sinks + PREFILL_HEADROOM`;
a small context would otherwise pay for a ring that holds everything anyway.

`vipera verify --ctx 32768 --cpu`, same model, window off and on:

| | kv blocks | kv_cache_bytes | predicted host | measured host |
|---|---|---|---|---|
| full history | 2048 | 939,524,096 | 2,050,894,336 | 2,081,591,296 (+1.50%) |
| `VIPERA_ATTN_WINDOW=2048` | 139 | **63,766,528** | 1,174,792,704 | 1,205,768,192 (+2.64%) |

14.7x less KV, and `plan` accounts for it without a second formula (`PlanRequest.window` feeds
`ModelShape::window_kv_bytes`, deliberately an upper bound: it assumes a 16-token block and adds two
blocks of slack).

What it costs at the step, 32k, `VIPERA_ATTN_WINDOW=2048`, 8 threads, best of 3, both tables in the
same run (`decode_cost_at_depth_with_ring_cache`):

| table | KV held | ms/step | tok/s |
|---|---|---|---|
| linear (2049 blocks) | 896.4 MB | 34.8 | 28.8 |
| ring (139 blocks) | **60.4 MB** | 35.3 | 28.3 |

The 1.4% is inside this box's 8-15% window-to-window spread, and the work is identical by
construction: same kept positions, same rows, one table lookup either way. Correctness is pinned in
two places — `the_window_kernel_reads_a_ring_table_like_a_linear_one` runs the window kernel over a
ring table and over a full one and requires the same output (1e-5), and greedy generation at
`VIPERA_ATTN_WINDOW=16` (a window smaller than the output, so the middle really is evicted) produces
the same 40 tokens from a ring cache and from a full table read through the same window.

A ring cannot park blocks for a prefix cache (`park` and `copy_from_parked` refuse it; the prefix
cache turns itself off when a window is set), and `release` sorts and dedups so aliased table entries
free each physical block exactly once. Both are covered in `kv.rs` along with the slot count and the
refusal to address past the context.

### Speculative decoding at 32k with the ring cache — loses, and does not reproduce — 2026-11-18

The remaining 32.5 ms of a windowed 32k step is the weight stream, so the obvious lever is more tokens
per weight pass: prompt-lookup speculation. Measured with a real prefill (32,768 tokens of a ten-token
period, 173 tok/s, into a ring cache — the prefill itself works, so a chunk reading a window it is
still writing is fine), 8 threads, `VIPERA_ATTN_WINDOW=2048`, 32 tokens out:

| draft | ms for 32 tokens | tok/s | speedup | passes | drafts accepted |
|---|---|---|---|---|---|
| plain | 1350 | 23.7 | — | 32 | — |
| n=1 k=1 | 1621.2 | 19.7 | 0.83x | 31 | 1/11 |
| n=1 k=2 | 1755.0 | 18.2 | 0.77x | 31 | 1/19 |
| n=1 k=3 | 1868.5 | 17.1 | 0.72x | 31 | 1/26 |
| n=2 k=2 | 1440.8 | 22.2 | 0.94x | 32 | 0/4 |
| n=2 k=4 | 1551.8 | 20.6 | 0.87x | 32 | 0/8 |

**It does not go past 25 tok/s; it goes backwards.** Two reasons, and the second one is the real
result:

- **The acceptance rate is ~zero on this prompt.** A ten-token period makes the last-occurrence draft
  almost always wrong after the prefill: 1 of 11 for `n=1 k=1`, 0 of 4 for `n=2`. One rejected draft
  still costs a 2-token pass (50 ms against 41.6), so every round pays more for one token. This is
  prompt-dependent by construction and says nothing about a draft model, which is not implemented.
- **The verify pass is not bit-identical to plain decoding at depth.** `a_verify_pass_matches_a_
  single_token_pass` compares `logits_each` row 0 against `logits` for the same token, same KV: at
  depth 1024 it differs by 1.9, at 4096 by 9.3, and the argmax flips in the window-off case. With
  `VIPERA_THREADS=1` it is exactly 0, and it reproduces identically run to run at 8 threads, so it is
  a summation-order difference in the batched kernels, not a race. It is not the window and not the
  ring: it reproduces with the window off, and with a ring of the window's size it is if anything
  smaller (7.8 vs 9.3 at 4096).

So speculation at a deep context has no measured win here and cannot yet be claimed as token-exact;
the blocked piece is that `run_batch_n`'s "entry `e`'s logits are bit-identical to `logits`" does not
hold with more than one thread. Fixing that (one reduction order for batched and single passes) is
the prerequisite for revisiting a draft model, which is the version that would actually pay: this
n-gram drafter is out of ideas after 32k tokens of context.

### `ffn_down` is 27% of a chunk because it is 29% of the MACs — 2026-11-22

The backlog carried "down 1536×8960 costs 26% more per call than the same MAC" and a guessed chunk
ceiling of 2.2%. The probe below is right and the reading of it was wrong, in a way worth recording
because it sent an afternoon after a deficit that does not exist.

Skipping the down product entirely (throwaway probe, `VIPERA_SKIP_DOWN`) takes chunk 4 of a 524-token
prompt from **994 ms to 762 ms (−23%)**, and q6k from 176 ms to 21 ms; 3/3 pairs. That number stands.
What it means is not "down is slow": per layer `ffn_down` is 1536×8960 of ~46.8M MACs, i.e. **29% of
the arithmetic**, and it costs **27.6%** of the chunk. The share and the arithmetic agree.

The table that first appeared here reported gate at "7.2 GB/s" and down at "1.0 GB/s" for the same
tensor bytes. That was the `bytes/call` column multiplied by the thread count for the gate row and
not for the down rows — the b128 `GB/s` column of the `SHAPE` table divides by a whole-pass total, so
it is ~0 and means nothing. Per shape, 16 chunk passes of a 2953-token prompt, 8 threads:

| shape | calls/pass | ms/pass | ms/call | bytes/call | GB/s | GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K 8960×1536 (gate+up) | 896 | 438.25 | 7.826 | 7.74 MB | 0.99 | 450 |
| Q6_K 1536×8960 (down, half the layers) | 224 | 156.08 | 11.149 | 11.29 MB | 1.01 | 316 |
| Q4_K 1536×8960 (down, other half) | 224 | 119.71 | 8.551 | 7.74 MB | 0.91 | 412 |
| Q4_K 1536×1536 (wo) | 896 | 102.54 | 1.831 | 1.33 MB | 0.73 | 330 |
| Q4_K 256×1536 (q/k/v slices) | 672 | 28.80 | 0.686 | 221 KB | 0.32 | 147 |
| Q6_K 151936×1536 (output, b1) | 16 | 8.46 | 8.462 | 191.4 MB | 22.6 | — |

Read per MAC, gate is 0.569 ns, Q4_K down 0.621 (9% worse), Q6_K down 0.810 (42% worse but 46% more
bytes, so per byte at parity). Nothing here is a 7x deficit, and the 22.6 GB/s of the output
projection is not a target the FFN can be held to: at `B=1` that product is one read of 191 MB and
bandwidth-bound, while a `B=128` chunk product is 3.5 GFLOP against 7.7 MB and compute-bound.

Three measurements close the question rather than the theory:

- `q4k_tiled_batch128_throughput`, single thread, same bytes and same block count: 8960×1536 is
  24.2 ms (145 GFLOPS) and 1536×8960 is 21.6 ms (163 GFLOPS). The down orientation is the faster one.
- `prefill_product_breakdown` (`pool.rs`), whole product at 1/4/8 threads: 23.4 / 8.7 / 7.8 ms for
the gate shape and 23.4 / 8.8 / 7.8 ms for down. Four threads equal eight — this box has four
physical cores and a `B=128` FFN product is ALU-bound, so no bandwidth argument applies.
- Skipping the Q6_K six-bit unpack entirely (throwaway probe, `VIPERA_Q6K_NO_UNPACK`) changes that
  product by **0.01 ms** (11.149 → 11.159). The scalar unpack is free; vectorising it would buy
  nothing, and the 42%-per-MAC gap is bytes, not unpack instructions.

So the lever left is the instruction sequence itself, for every `B=128` product at once: 145 GFLOPS
single-threaded against a zdpbusd issue roof of ~224 GFLOPS (one 64-MAC instruction per two cycles at
3.5 GHz) is 64% of roof. That is IDEA-007, not a down fix.

### The tiled kernel pays a load per `dpbusd`, and 32 registers is the wall — 2026-11-22

IDEA-007 says the `B=128` tiled kernel sits at 64% of its `dpbusd` issue roof and guesses the gap is
the float epilogue. Three throwaway probes (all removed) split that gap instead, on
`q4k_tiled_batch128_throughput`, single thread, 8960×1536 and 1536×8960:

| probe | 8960×1536 | 1536×8960 |
|---|---:|---:|
| baseline | 25.7 ms / 137.1 GFLOPS | 22.6 ms / 155.6 GFLOPS |
| weight broadcast replaced by a constant | 19.9 / 177.4 (+29%) | 14.5 / 243.0 (+56%) |
| float epilogue replaced by one `add` (`cvt` kept) | 19.4 / 181.9 (+33%) | 16.0 / 220.5 (+42%) |
| both | 12.8 / 274.4 (+100%) | 10.0 / 353.3 (+127%) |
| same words read from a buffer written once, outside the loop | 23.2 / 151.9 (+11%) | 20.9 / 168.3 (+8%) |

So the kernel is not `dpbusd`-bound at all: dropping the per-row weight broadcast and dropping the
required `scale·dx` / `min·sum` arithmetic each buy ~a third, and together they double it. The last
row separates the two reasons the broadcast is expensive: a store-forwarding stall (the unpack writes
32-byte chunks and the dot reads 4-byte words out of them) is only ~10%; the other ~28% is load-port
pressure, because there is **one broadcast load per `dpbusd`**.

Counting the loads per row per 256-column block: 64 activation loads (shared by the band's 8 rows) +
512 weight broadcasts = 576 loads for 512 `dpbusd`. The obvious restructure — swap the loops so the
half is innermost and one broadcast feeds all 8 halves — just moves the cost: 512 weight broadcasts
become 512 activation loads. Reusing *both* dimensions needs `rows × halves` accumulators, and
`B = 128` means 8 halves: 4 rows × 8 halves is 32 `zmm` before `facc`, `codes` and the broadcast, i.e.
more than the ISA has. So the largest variant that fits is 2 rows × 4 halves (16 registers), which
cuts the loads per row from 576 to 384.

That variant was then written, proven and measured, and it buys nothing. It lived behind
`VIPERA_Q4K_ROW2`, and `the_two_row_path_is_bit_identical_to_the_eight_row_one` pinned it byte for
byte on four shapes, including an odd row count and a partial 32-row window — every `(row, half)`
keeps its `s`-then-`g` order and its single `buf` add, so the switch was all the fallback needed:

| arm | 8960×1536, 1T | 1536×8960, 1T | chunk 4, 5 interleaved pairs |
|---|---:|---:|---:|
| eight rows by one half (default) | 151.7 / 152.6 GFLOPS | 175.6 / 176.9 GFLOPS | median 800.59 ms |
| two rows by four halves | 152.3 / 150.3 GFLOPS | 169.9 / 168.7 GFLOPS | median 786.81 ms (−1.7%, 4 of 5 pairs) |

−1.7% is under the 3% gate and the change is ~100 dense lines, so it was removed rather than kept
behind the switch. Nine interleaved pairs on a quieter box (load 1.04) then failed to reproduce it
at all: 791.65 ms median off against 792.87 ms on, +0.15%, five of nine pairs either way, median
paired difference +0.89 ms. The 1.7% was noise, which is what a five-pair result just above the
machine's run-to-run spread will sometimes be — the reason the gate asks for ratios and repeats, not
for one good afternoon.

Scale folded into the activation scales would have cut one multiply out of the epilogue without
changing the loop, but it cannot be bit-identical: `(cvt·scale)·dx` and `cvt·(dx·scale)` round
twice in a different order. It also saves nothing — `dxs` depends on the block and the half, so
building `dx·scale` costs exactly the multiply it removes. The useful part is what the two arms say together: **cutting a third of the loads
changes nothing**, so the load ports were never the binding constraint. What the
`VIPERA_PROBE_NO_WEIGHT` arm was buying is the hoist — with the broadcast replaced by a constant the
compiler keeps one `set1` per group instead of eight, one per row, and the loop gets shorter, which
is not the same thing as sparing the load ports.

The first version of the variant, with a runtime half index into `acc[row][half]`, came out **21%
slower** (121 against 153 GFLOPS): a dynamically indexed array of `__m512` is a stack slot, so every
`dpbusd` reloaded its accumulator. Writing the four halves out by hand is what brought it to parity,
and it is the reason an inner loop like this should never index its accumulators at run time.

Clean baseline for the rows above, same binary and model, commit `35f265f`: chunk 4 median
**800.59 ms** (5 runs, load 1.85), q4k 70%, q6k 18%, attention 10%; per-shape table from a
2953-token prompt at `B=128`: gate+up 8.07 ms/call, Q6_K down 11.46, Q4_K down 8.91, wo 1.95. Twenty
minutes earlier, with no code change, the same command gave 985–1043 ms — that is the machine, and
the reason every row above is a ratio.

### The epilogue is worth 5% of a chunk, at the cost of the arithmetic — 2026-11-22

The probes above put the tiled kernel's epilogue at +33% (8960×1536) and +42% (1536×8960) when it
is removed entirely, and that arithmetic is required: `sum over s of (cvt(acc_s)·scale_s·dx_s -
sum_s·min_s)`. The patch under discussion folds it into four vector ops instead of six,
`fma(cvt(acc)·dxv, scale, facc)` then `fnmadd(sumv, min, ..)`, and it delivers:

| arm | 8960×1536, 1T | 1536×8960, 1T | chunk 4, 5 interleaved pairs |
|---|---:|---:|---:|
| multiply-then-add (default) | 153.4 / 149.5 GFLOPS | 165.2 / 173.2 GFLOPS | median 785.16 ms |
| fused epilogue (`VIPERA_Q4K_FMA_EPI=1`) | 165.1 / 167.4 (+8.6%) | 193.4 / 189.3 (+12%) | median 746.04 ms (−5.0%, 5 of 5 pairs) |

That is the largest measured chunk gain since the tiled kernel landed, and it is **not** a perf
change: the fused form rounds once where the two multiplies round twice. Sixteen greedy tokens from
the 524-token prompt come out different between the arms (49 vs 69 bytes of text), so this moves
output, not just the last bit of an intermediate. It is therefore behind a switch that defaults off,
with the numbers recorded here; flipping the default needs an ADR and a quality comparison (fixed
prompts, and preferably perplexity against the exact path), not a benchmark row. `q4k_tiled_range_matches_batch_vnni`
still passes on the fused arm — tolerance parity with the row kernel is unchanged, which is why this
is a policy decision rather than a correctness bug. The decision to keep it opt-in, and the quality
measurements behind that decision, are in `docs/design/ADR-003-fused-prefill-epilogue.md`.

### Q6_K's epilogue is worth a sixth as much, and the fill has nothing to give — 2026-11-22

The Q4_K fold has an obvious symmetric form in `q6k_matvec_tiled_range`, and the kernel does get
faster; the chunk does not follow, because Q6_K is 18% of a chunk and only part of that is epilogue.

| arm | Q6_K tiled, 8960x1536, B=128, 1T (`bench_q6k_tiled`) | chunk 4, 5 interleaved pairs |
|---|---:|---:|
| multiply-then-add (default) | 22.92 / 23.14 / 22.36 ms/pass | median 665.85 ms |
| fused epilogue | 21.38 / 21.40 / 21.24 ms/pass (**-6.7%**, 3/3) | median 660.96 ms (**-0.73%**, 4/5) |

-0.73% is under the 3% gate, and the change costs the same bits the Q4_K one does, so the arm was
removed and only the measurement kept. Q4_K's epilogue is six ops of a `dpbusd`-and-scale loop over
625 MB of weights; Q6_K's is five ops over a block that also unpacks 2 bits per value from a second
array, and its four `dpbusd` per 16 values already amortise the epilogue across more work.

One measurement trap came out of this: reading the switch with `std::env::var_os` once per row
instead of once per call made the *same* kernel 20× slower (22 ms → 398 ms per pass), and because
that cost lands on both arms, only the paired ratio looked sane. Hoist an env read out of every loop
that repeats it, and treat a 20× outlier as a bug in the harness before reading anything into it.

**The activation-tile fill has no headroom either.** `SharedTile::fill_entries` writes 4 bytes per
(group, entry); the 16×16 transpose does the same bytes in 64-byte stores. Single-threaded, 35
blocks × 128 entries: **0.29-0.33 ms copying against 0.24 ms transposing** (1.2-1.4×, bytes compared
identical, `shared_tile_fill_vs_transpose`). That looks like a win until it is put in context: prep
plus tile build is **0.24 ms of a 4.95 ms product** with 8 threads (`prefill_product_breakdown`), so
faster fill can move a *product* by well under 1%, and a chunk only by that share of its products.
Worse, the transpose needs all 16 entries of a half in one task, and the fill is parallelised **per
entry** — with B=16 there is exactly one half, so the transposed form would serialise the fill for
the batch size that has the least work to hide it. Not ported: the ceiling is below the gate and the
restructure would slow the common case.

### `vipera score`, and what the fused epilogue costs in perplexity — 2026-11-22

A prefill kernel that changes rounding cannot be judged by tokens alone when two builds disagree:
the question is whether the text becomes less likely, and that needs a number. `vipera score
<model.gguf> [--text TEXT]... [--text-file PATH]... [--ctx N] [--json]` prints the log-likelihood,
mean NLL and perplexity this build assigns to each text and then to the corpus as a whole. Every flag
may be repeated and each text gets its own KV cache, so a corpus is several independent documents;
the summary is token-weighted, not the mean of the per-text means. It sends each text through the
prefill path in chunks of 64 tokens and reads every position's row with `ForwardPass::logits_range`,
so nothing is sampled and the prefill kernel is what is measured. Two runs of the same arm produce
the same digits.

Five texts cut from these docs, both arms, mean NLL per token:

| text | tokens | default | fused epilogue | Δ |
|---|---:|---:|---:|---:|
| popcount / rays | 986 | 2.826631 | 2.823378 | −0.00325 |
| gate and up shapes | 1697 | 3.084673 | 3.083967 | −0.00071 |
| the ggml bind | 2444 | 2.637364 | 2.639467 | +0.00210 |
| ADR-001 opening | 1492 | 3.324126 | 3.324727 | +0.00060 |
| ADR-003 §2 | 1494 | 3.581916 | 3.582051 | +0.00014 |

Mean **−0.000224 nats/token (−0.007%)**, two texts better and three worse, none off by more than
0.003 nats. At this resolution the measurement cannot separate the arms, which rules out "the fused
form makes text clearly less likely" and does not prove the two are interchangeable. Together with
the row-kernel error in §2.4 of ADR-003, it is the evidence that keeps that ADR's opt-in default a
policy choice about changed output rather than about arithmetic quality.

### Attention is 10% of a short chunk and 30% of a deep one, and one switch is now over the gate — 2026-11-22

Attention used to be 3% of a prefill chunk. The dots got faster and attention did not, so it is now
**10%** of chunk 4 of the 524-token prompt (median 66.25 ms of 649.71) and **29-30%** at 2.9k tokens
(245-257 ms of 828-858) — it grows with the history, which nothing else in a chunk does.

The cost is the history walk per query row: a chunk of ~105 positions calls attention once per layer
with one row per position, and every row reads every K and V row. At ~370 positions that is
105 rows × 28 layers × 2 KV heads × 370 positions × 128 values × 2 bytes × 2 (K and V) ≈ **1.1 GB** of
KV reads for the chunk, against 0.9 GB of weights — at 66 ms that is ~17 GB/s, so it is neither at
the memory ceiling (42.8 GB/s) nor at the arithmetic one.

`VIPERA_ATTN_QBLOCK=1` is the existing answer to exactly that: one history walk feeds four queries,
cutting the row traffic fourfold. It is implemented, tested and off by default with the note that it
"does not pay for itself end to end yet". Five interleaved pairs, chunk 4:

| arm | attention | chunk 4 |
|---|---:|---:|
| default | 66.25 ms median (64.19-69.42) | 649.71 ms median |
| `VIPERA_ATTN_QBLOCK=1` | 47.77 ms median (47.21-49.27), **-27.9%** | 629.16 ms median, **-3.2%**, 5/5 pairs |

So it is over the 3% gate now, and the reason is not that the kernel changed: the slice it cuts grew
from 3% to 10% while it stayed still. A fourfold cut in row traffic buying only 28% of the attention
time also says the walk is no longer purely memory-bound once rows are shared — that part is measured,
the explanation is not.

At depth it gets **worse, not better**, which is the opposite of what the 30% share suggests. Chunk 24
of the 2953-token prompt (~2.4k positions), three pairs: attention 254.07 ms to 236.43 ms (**−6.9%**),
chunk 854.45 ms to 847.02 ms (**−0.87%**). Four times less row traffic buys a seventh of what it buys
at 370 positions, so at depth the per-row arithmetic — scores, `exp`, the weighted sum — is what the
kernel is spending its time on, not the reads. That is measured as two points, not as a curve.

`docs/design/ADR-004-attn-qblock-default.md` takes the decision from here: the switch stays opt-in,
because the same five-text `score` run puts mean NLL **up 0.086% with all five texts worse**
(+0.003184, +0.000206, +0.001230, +0.003898, +0.004763 nats/token), and the win is smallest exactly
where a chunk costs the most.

It is still not bit-identical (it regroups the softmax sums, as the position-chunked kernel and
`VIPERA_ATTN_GQA_SHARE` already do by default), and this time the change is visible: `vipera score`
puts mean NLL at **+0.11%** (2.826631 to 2.829815) on the 986-token text and **+0.05%** on the
2444-token one, both in the direction of *less* likely text, and 16 greedy tokens from the 524-token
prompt come out different. That is a decision with a cost on both sides — 3.2% of a chunk against a
small likelihood regression — so the default is unchanged here and the numbers are waiting for an
owner's call.

### Prompt-lookup at short context — wins on repeats, and a fallback for prose — 2026-11-22

The engine already ships prompt-lookup (`VIPERA_SPECULATIVE`), so this was a measurement, not a new
feature. 8 threads, `--ctx 1024`, 48 greedy tokens, seed 1; the token ids came out identical in
every pair:

| prompt | plain tok/s | speculative tok/s | ratio |
|---|---:|---:|---:|
| 520-token chat prompt | 11.34 | 13.52 | 1.19x |
| copy-heavy ("repeat this line three times") | 27.11 | 33.86 | 1.25x |
| poem, no repetition | 29.02 | 27.67 | 0.95x |

So the 32k result above is not the whole story: at short context the verify pass is cheap and repeats
pay. The poem case is the cost of a draft that exists and is wrong — a lost 5%.

`SPEC_MISS_LIMIT` in `vipera-runtime` now counts consecutive zero-accept verify passes and, at five
(`draft_cap` has already shrunk to 2 by then), falls back to plain decoding for the rest of the turn.
Re-run on a loaded box (load average 17, all three prompts 5x slower, so read ratios only): poem
**3.74 plain vs 3.72 speculative** (neutral), chat 1.86 vs 2.83 and copy 3.43 vs 5.35 (still ahead),
token ids unchanged. The 32k caveat — the verify pass is not bit-identical at 8 threads, and the
drafter has nothing to find that deep — still stands.

### The window kernel paid per-head call overhead, and the weight stream is not bit-limited — 2026-11-18

With the ring cache in place, a 32k step with a 2048 window profiles as: **q4k 19.2 ms (48%), q6k
11.1 ms (28%), attention 9.0 ms (23%), rest 0.7 ms (2%)** — 40 ms, 25.2 tok/s. Two things to test
from there.

**Lower-bit weights do not apply where they look like they do.** The kernel-level rates, from
`kernel_gbps_fused_q4k_q6k` on this box:

| tensor | type | MB/call | ms/call | GB/s |
|---|---|---|---|---|
| ffn_gate | Q4_K | 7.7 | 0.3 | 30.42 |
| wq | Q4_K | 1.3 | 0.1 | 13.11 |
| ffn_down | Q6_K | 11.3 | 0.4 | 29.02 |
| output | Q6_K | 191.4 | 6.4 | 30.05 |

Q4_K and Q6_K stream at the same rate (30 GB/s), so bytes map straight to time and requantizing the
Q6_K tensors (`ffn_down`, `output`, 507 MB) down to Q4_K would save ~160 MB ≈ **5 ms** — but those
are exactly the tensors the Q4_K_M mix keeps at six bits because they tolerate four worst; the layers
that tolerate fewer bits are the ones already at Q4_K, and going below needs a Q3_K/Q2_K kernel this
engine does not have. Not pursued: a naive requantization would spend accuracy on the sensitive half.
The real weight-stream finding is that both kernels sit at **30 GB/s against a 43 GB/s read ceiling**,
i.e. the q4k kernel's own unpack and reduction are the binding constraint, not the format's size.

**Attention was paying a call per head per row.** `q4k_dot` and friends are cheap, but
`attention_window_chunked_heads` called `dot_f16_f32` and `axpy_f16_f32` once per head per row — 24
calls per (layer, position), 1.4M per step — and each call re-runs an `OnceLock` load, two
`is_x86_feature_detected!` checks and a fresh loop setup for a 64-value dot. `dot_f16_f32_heads` and
`axpy_f16_f32_heads` in `simd.rs` hoist all of that to one check per KV head and run the six query
heads that share its row back to back; the per-head arithmetic is unchanged, so the scores are
bit-identical. Measured at 32k, 8 threads, `VIPERA_ATTN_WINDOW=2048`:

| | attention | ms/step | tok/s |
|---|---|---|---|
| per-head calls | 9.0–9.2 | 39.6 | 25.2 |
| one call per KV head | **7.85** | **36.9** | **27.1** |

7.4% off the step, 1.2 ms of the 9.0, and the per-position output is unchanged (greedy text at
`VIPERA_ATTN_WINDOW=16`, which evicts the middle of the history, is byte-for-byte what it was). The
remaining gap is not call overhead: 57 MB of KV per step at 7.85 ms is 7.4 GB/s, so what is left is
the strided row walk itself, which is the next thing to measure rather than guess at.

Scaling check, since a flat 32k step invites the question of whether more threads help: 2 threads 64.7
ms, 4 threads 44.8, 6 threads 40.8, 8 threads 37.4 (before the change). 8 is the ceiling on this
4-core/8-thread box, so the thread count is not leaving anything on the table.

**Inside the attention kernel, two changes, one discarded.** After batching the heads the kernel was
still 7.85 ms for 57 MB of KV, so the question was whether it waits on memory or on arithmetic. A
serial run answered it: 20.9 ms single-threaded is 17 GFLOP/s, which is a two-accumulator mul+add dot
at its dependency-chain limit, not a bandwidth figure. So:

- **Software prefetch of the next rows: no gain, reverted.** `for_each_row_range` reads one K row and
  one V row per position out of a 28,672-byte token, so the hardware prefetcher does stop at the
  first gap; asking for the next two rows' lines by hand changed attention from 7.75 to 7.74 ms. The
  out-of-order window was already covering the two loads per position, and the chain was the limit.
- **Interleave the heads of one KV head: kept.** One pass over the row, converted once, multiplied
  into one accumulator pair per head — six independent chains instead of one, and one row load per
  group instead of one per head, with a fused multiply-add in place of mul+add. The fused rounding
  moves the window kernel's scores in the last bit relative to `dot_f16_f32`, which is why only this
  batched path takes it: the two-pass window kernel and `VIPERA_EXACT_DOT` stay the reference, and
  the kernel/tolerance tests still pass.

At 32k, 8 threads, `VIPERA_ATTN_WINDOW=2048`:

| attention kernel | attention | median ms/step | tok/s |
|---|---|---|---|
| per-head calls | 9.0 | 39.6 | 25.2 |
| one call per KV head | 7.85 | 36.9 | 27.1 |
| interleaved heads + FMA | **6.3** | 36.3 | **27.6** |

30% off attention over the three versions, but only 4% off the step, and that is the honest headline:
**attention is no longer where the time is.** q4k is 19.0 ms (52%) of a 36.3 ms step and q6k 10.9
(29%), against the 30–36 GB/s that the two kernels themselves reach on a 191 MB tensor (35.9 GB/s at
8 threads, i.e. 84% of the 43 GB/s ceiling). Everything left on this hardware is in the q4k stream.
Greedy text is unchanged by all of it: `VIPERA_ATTN_WINDOW=16` (window smaller than the output, so the
history's middle is really evicted) gives the same 40 tokens as before.

### Prefill is attention-bound, and the same batching pays there — 2026-11-18

A 4096-token prefill profiled at **attention 49%, q4k 36%, q6k 10%** — the mirror image of decode, and
the reason prefill was the last big number left: 50.1 s for 4096 tokens, 81.8 tok/s, against
llama.cpp's 217 on pp512. The earlier note here said the prefill lever would be "a wider kernel, and
that changes the reduction order, so the tests that pin the f16 dot to the decode-then-dot oracle
would have to become tolerance checks". It does not have to: the interleaved kernel takes a `fused`
flag, and with it off it does the same multiply and the same add `dot_f16_f32_avx2` does, so
`streaming_attention_is_bit_identical_to_decoding_the_layer_first` still holds bit for bit —
`VIPERA_EXACT_DOT=1` and the unfused path agree exactly, as before.

`dot_f16_f32_heads_exact` / `axpy_f16_f32_heads_exact` are now what the streaming kernel (prefill's hot
path) calls when every head is wanted and the KV is f16 in place, which is what a prefill chunk always
asks for. One row load and one feature check per KV head instead of one per head, six independent
chains per row:

| | before | after |
|---|---|---|
| pp1024 | 143.9 / 133.5 tok/s | **154.6** |
| pp4096 | 81.8 (50.1 s) | **95.7** (42.8 s) |
| attention in a 4096-token chunk, last pass | 683.9–695.9 ms | **503.4–512.3 ms** |

16% on pp4096 and 26% off the attention phase, with prefill now 42% q4k, 41% attention, 12% q6k
instead of half attention. Decode at 32k with the window is unmoved (median 36.1 ms, 27.7 tok/s, three
runs), as it should be: this path is the streaming kernel, and a windowed decode does not take it.

### A 512-bit VNNI Q4_K matvec for decode — measured, not kept — 2026-11-18

The largest remaining term is the q4k stream (42–52% of both a prefill chunk and a 32k decode step),
so the obvious move is the AVX-512 VNNI form the prefill path already has. The engine has one:
`q4k_matvec_tiled_range`, which scores 32 weight rows against one activation tile per pass. It is
gated to `B >= 16` because this CPU double-pumps AVX-512 and a sixteen-entry tile wastes fifteen lanes
for one row.

Re-measured at the shape a decode step actually runs, on a synthetic Q4_K tensor of `ffn_gate`'s size
(8960x1536, one activation, single thread, best of four), now that the row kernel has changed underneath:

| kernel | GB/s |
|---|---:|
| row kernel (VNNI-256, `fill_rows`) | **11.47** |
| 512-bit VNNI tile at B=1 | 2.80 |

4.1x slower, which is the double-pumping arithmetic rather than a bug: on this core every 512-bit
integer op is two 256-bit uops, so the wider form saves no issue slots, and a 1-row tile fills 1 of
16 lanes. A row-shaped 512-bit kernel would not waste lanes, but it still pays two uops per
instruction and two extra inserts per row (the low and high nibble planes of two adjacent 32-value
runs are not contiguous in the activation vector), so the ceiling it could reach is the 256-bit one.

So the answer to "write a 512-bit q4k matvec" is the measurement, not a patch: it does not improve
decode, and prefill already takes the 512-bit path where it does pay (B=128). The measurement is kept
as `a_512_bit_decode_row_is_measured_against_the_row_kernel` so the next person gets the number in a
minute rather than in a rewrite.

### Prefill attention in three parts: the V sum was the expensive one — 2026-11-18

After the head batching, prefill's attention was 41% of a 4096-token chunk, and the profile could not
say which of its three passes to attack: the score dots, the softmax's `exp`, and the weighted sum of
V all hide behind one "attention" line. Timed separately on one 2048-position history, one thread, f16
KV read in place, at this model's shape (12 heads, 2 KV heads, 128 values per head) — `prefill_attention_parts`
in `model.rs`, which needs no model file:

| part | ms per history |
|---|---:|
| score dots, `dot_f16_f32_heads_exact` | 0.20 |
| softmax: `exp` and the sum | 0.06 |
| V sum, `axpy_f16_f32_heads_exact` once per position | 0.16 |

The same pass timed with the row walk inside the loop reads 0.28 ms, because the walk's block lookup
and stride step cost as much as the arithmetic at this size: the kernel, not the traversal, is what a
change should be measured against.

The V sum is the largest term, and most of what it moved was its own accumulator: six output rows of
128 floats loaded and stored once per position, against one 512-byte V row. Holding those rows in
registers for eight positions and touching them once per block
(`axpy_f16_f32_heads_exact_block` called from `sum_v_block`) removes 7/8 of that traffic. Per element
the arithmetic is unchanged — the same multiply, then the same add, in increasing position order — so
the result is bit-identical to the per-row kernel, and
`streaming_attention_is_bit_identical_to_decoding_the_layer_first` still passes unchanged.

| | before | after |
|---|---:|---:|
| V sum per 2048-position history | 0.16 ms | **0.13 ms** |
| pp4096 | 95.7 tok/s | **99.7, 100.1** (41.1, 40.9 s) |
| pp1024 | 154.6 tok/s | 153.9 |
| decode 32k, window 2048 | 36.1 ms median | 35.1–35.7 ms |

4% on pp4096 and nothing anywhere else, which is roughly what 0.03 ms of 0.39 ms of attention in a
4k chunk predicts. Run twice back to back at 99.7 and 100.1 tok/s against a 95.7 baseline from the same
command and environment, so the 4% is the change and not the machine. A sixteen-position block measures 0.12 ms against 0.13 and was not taken: that is
the run-to-run spread, and it costs register pressure on any core with a narrower register file.

Where this leaves the pass: 3.1M values in 0.13 ms is 24 G values/s on one core, at a load, a convert,
a multiply, an add and a store per eight values, so it is at the instruction limit and there is little
left in it. The remaining term is `exp` (0.06 ms), and every way to shorten it — a polynomial, a
vectorized approximation — changes the last bits of the softmax, which is exactly what the
bit-identity test exists to forbid. That trade is not taken without an explicit decision to drop the
exact path; the number is here so the decision can be made with the cost in front of it.

### The whole engine re-measured against upstream llama.cpp: prefill is a loss at every length — 2026-11-19

Asked to re-run the comparison now that the batched prefill attention and the blocked V sum have landed,
and to correct the README if the numbers moved. They moved, and the first thing they corrected was the
reference build.

The llama.cpp column the README carried came from `vipera.cpp/build-clang`, the fork's build `49e1485`
(24) of 2026-11-05. Re-run in this session, that binary still measures **143.6 / 150.0 / 115.6 tok/s**
on `pp128 / 512 / 4096`. Upstream `e574a17` (466), the newest on this disk, measures **205–230 /
217–227 / 159–168** on the same box. Every "1.3–1.6x ahead" line the README had, and the conclusion
"vipera leads prefill up to roughly 1k" in the two 2026-11-18 head-to-head sections above, came from the
slower binary. Against the project's own newest build the direction is the other way at every length.

Method, one session, one machine (`powersave`, other tooling down): Qwen2.5-1.5B-Instruct Q4_K_M,
`VIPERA_THREADS=8`, f16 KV both sides, two interleaved passes (llama, vipera, llama, vipera) with the
vipera tests run one at a time. Prefill on the llama side is the default `n_ubatch` (512) — the arm
that flatters llama.cpp — with a matched-width arm below.

```bash
M=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
llama-latest/build/bin/llama-bench -m $M -p 128,512,1024,4096 -n 0 -t 8 -r 3 -ngl 0
llama-latest/build/bin/llama-bench -m $M -p 0 -n 128 -t 8 -r 3 -ngl 0
llama-latest/build/bin/llama-bench -m $M -p 0 -n 128 -d 4096 -t 8 -r 3 -ngl 0
VIPERA_THREADS=8 VIPERA_TEST_MODEL=$M cargo test --release -p vipera-backend-cpu \
  --test win_vs_llama -- --ignored --nocapture prefill_vs_decode
VIPERA_THREADS=8 VIPERA_TEST_MODEL=$M cargo test --release -p vipera-backend-cpu \
  --test win_vs_llama -- --ignored --nocapture prefill_long_prompt
```

| workload | pass | llama.cpp `e574a17` | vipera | vipera / llama.cpp |
|---|---|---:|---:|---:|
| pp128 | 1 | 204.7 ± 22.7 | 188.1 | 0.92x |
| pp128 | 2 | 230.3 ± 2.0 | 188.3 | 0.82x |
| pp512 | 1 | 216.7 ± 1.9 | 172.0 | 0.79x |
| pp512 | 2 | 226.9 ± 0.9 | 172.0 | 0.76x |
| pp1024 | 1 | 203.7 ± 0.7 | 164.0 | 0.81x |
| pp1024 | 2 | 211.5 ± 5.0 | 164.0 | 0.78x |
| pp4096 | 1 | 159.3 ± 1.9 | 104.7 | 0.66x |
| pp4096 | 2 | 168.1 ± 0.9 | 104.7 | 0.62x |
| tg128, depth 0 | 1 | 33.9 ± 0.6 | 34.6 | 1.02x |
| tg128, depth 0 | 2 | 36.7 ± 0.9 | 34.6 | 0.94x |
| tg128, depth 4096, full history | 1 | 25.3 ± 0.2 | 24.2 | 0.96x |

The engine's `pp4096` reads 104.7 here against 99.7–100.1 in yesterday's section on the same binary:
that is the machine (other tooling down today), not a change. The ratio measured in one session is the
number to compare, which is why both arms are paired above.

The engine's own prefill batch width is 128, so llama.cpp was also run at `-ub 128`: **215.6 / 203.2 /
189.7 / 138.7** for 128 / 512 / 1024 / 4096, i.e. vipera is 0.87x, 0.85x, 0.86x and 0.75x of a
same-width llama.cpp. Matching the width closes about half of the 4k gap (61% → 33%) and none of the story:
llama.cpp is 15–18% ahead at short and medium prompts and 33% ahead at 4k even then.

The gap widens with length on both sides, and faster on ours: from 128 to 4096 llama.cpp loses 36%
(215.6 → 138.7 at matched width) and vipera loses 44% (188.3 → 104.7). That is the same
signature the 2026-11-18 three-part measurement found from the inside — prefill attention is 41% of a
4k chunk and only 6% of the first one — and it says the next lever is still attention, not the Q4_K
stream: the matvecs cost the same per chunk at 4k as at 1k, while attention grows with the history.

Decode is level, as it has been for four sessions: 0.94–1.02x at depth 0 and 0.96x at 4k of history.

Full-history decode on the engine, from the same state-fabricating test (`decode_cost_at_depth_without_prefill`,
no window): 24.2 tok/s at 4k, 18.3 at 8k, 11.5 at 16k, **6.8 at 32k** (147.2 ms/step). With
`VIPERA_ATTN_WINDOW=2048` that 32k step is 35.8 ms, **28.0 tok/s**.

Two numbers in the 2026-11-18 ring-cache section sit away from these: 183.7 ms full history and
52.0 ms with the 2048 window at 32k, against 147.2 and 35.8 today. Both were real runs, so this is
recorded as unresolved rather than reconciled — a 45% swing on the windowed step is not clock noise.
The ratios inside one session are what the table above uses. llama.cpp above 4k depth was not measured
here either: a `-d 32768` arm prefills 32k tokens per repetition, so three repetitions would spend ten
minutes of prefill to time 128 decode steps.

**Reading.** Prefill: llama.cpp wins, by 9–22% at 128 tokens, 26–32% at 512, 24–29% at 1024 and 52–61%
at 4096. Decode: a wash. Long context: the engine's only lead is the one it buys with the window, which
is lossy and opt-in. The README now says that, and quotes `e574a17` rather than the fork build.

## Prompt-chunk rotary, and two dead ends — 2026-11-19

Setup as above: `VIPERA_THREADS=8`, Qwen2.5-1.5B Q4_K_M, one session, arms back to back.

**The waste.** `rope` was called once per layer per tensor, and each call rebuilt the position's
angles: 64 `powf` plus 64 `sin_cos` per call, 56 calls per position, for values that depend only on
the position. It also computed the `inv_freq` table and never read it. A new measurement test
(`norm_phase_cost`, `--ignored`) prices the two parts of the profile's `Norm` phase for one 128-token
chunk on one thread:

| per 128-token chunk | before | after |
|---|---:|---:|
| rotary, one table built per call (as before) | 10.27 ms | 9.48 ms |
| rotary, one table per position reused by all 28 layers | — | 3.76 ms |
| `rms_norm` (unchanged) | 11.83 ms | 11.83 ms |

The chunk pass now builds `RopeAngles` per position before the first layer and rotates Q and K from
it. The phase split of the same run says the work moved: `rest` per 128-token chunk went from
**48.9–50.1 ms to 43.3–44.2 ms** (−5.8 ms, −12%), while `q4k`, `q6k`, `attention` and `norm` sat
where they were. `pp1024` was 6399.1 ms (160.0 tok/s) after and 6407.0 ms (159.8 tok/s) before —
inside this machine's run-to-run spread, so the end-to-end claim is only "no slower"; the 0.9% of a
chunk the phase table removes cannot be resolved by a whole-model number here. The rotary arithmetic
itself is untouched, element by element, so no logit moved: `batch.rs`'s bit-for-bit
batched-versus-alone checks pass.

`rms_norm`'s 11.8 ms is the other half of the `Norm` phase and it is latency, not throughput: the
sum is a serial `f32` chain (1536 dependent adds, ~4 cycles each) that cannot be reassociated without
changing the logits, so it is left alone and recorded here.

**Dead end 1: walk K/V once per chunk.** Attention currently decodes the same K/V rows once per
query row. Sharing the walk across a whole 128-row chunk was implemented bit-exactly
(`a_joint_chunk_walk_is_bit_identical_to_attending_each_row_alone` passed for f16 and Q8_0, contiguous
and gapped positions) and measured **153.1 tok/s at 1k and 88.3 at 4k against 165.7 / 106.1** — 8% and
17% slower. The score matrix of 16 rows per worker is 3 MB and leaves L2, which the per-entry path's
196 KB does not. Reverted in full. A sharing group of 4 rows (≈768 KB, still inside L2) is the
untried version of this idea.

**Dead end 2: fewer prefetch hints in the tiled Q4_K kernel.** The tiled kernel issues three
`prefetch_ahead` per row per block, ~19% of the inner loop's uops. Cutting them to one measured
6581.1 ms / 40119.0 ms for 1k / 4k against 6407.0 / 39517.3 — no worse inside the spread, and no
better. The hints stay.

### Four-accumulator rms_norm: 3.1x on the norm, 0.3 on the logits — reverted — 2026-11-19

`rms_norm`'s sum is one dependent chain of 1536 `f32` adds, so each add waits for the one before it.
Four independent accumulators, combined pairwise at the end, break the chain without changing the
values being summed. Measured with `norm_phase_cost` on one thread, per 128-token chunk:

| per 128-token chunk | ms |
|---|---:|
| `rms_norm`, serial chain | 12.25 |
| `rms_norm`, four accumulators | 3.95 |

In the real pass (`VIPERA_PROFILE_STEP=1`, 8 threads, `prefill_vs_decode`) the profile's `norm` line
per 128-token prompt chunk goes from **7.51–7.76 ms to 2.49–2.52 ms** (−67%), with `q4k`, `q6k`,
`attention` and `rest` unchanged. That is ~5 ms of a ~600 ms chunk, about 0.8%.

**What it costs.** Logits for a fixed 96-token prompt plus 12 forced decode steps (so both builds
stay on the same token path), 13 vectors of 151,936 values:

| step | max abs | mean abs | same argmax | same top-5 |
|---|---:|---:|---|---|
| prefill | 0.37 | 0.061 | yes | 5/5 |
| decode 1–12 | 0.27–0.60 | 0.047–0.101 | yes, 12/12 | 12/13 |

The greedy stream is the same and the argmax never moves on these 13 steps, but the numbers are not
"last bits": a 1e-6 relative change in a norm surfaces as ~0.1 in a logit. Something downstream
amplifies it — the per-block i8 activation quantization is the likely mechanism (a last-bit change in
one activation flips its quantized value by a whole 1/127 step), plus 28 layers of residual
propagation. That is a hypothesis, not a measurement.

**Verdict: reverted.** The tolerance class this repository has recorded for an approximate path is
~1e-7 (`VIPERA_ATTN_KV_SPLIT`, a merge of partial softmaxes, opt-in). 0.1 mean-abs is five orders of
magnitude past it and would be a change to the model's answers, not a rounding detail — a policy
decision of the same kind as the KV split, made deliberately and behind a switch, not an
optimization slipped into the default path. The end-to-end arms agree that nothing is on the table
anyway: `pp1024` 7584.8 ms four-lane against 7728.3 ms serial, `pp4096` 47983.2 against 46059.1 —
the machine slowed by ~20% during this window (the same test read 6407.0 / 39517.3 ms earlier in the
session), and the chunk totals moved with it between arms, so neither direction is attributable while
the `norm` line is.

### Four rows sharing one K/V walk: the L2 budget was not the only problem — 2026-11-19

The idea, stated properly this time: a causal prompt chunk's rows all read the same cache, and each
row reads a *prefix* of what the next one reads, so four adjacent rows can decode and load each K and
V row once and use it for all four. Four rows of 12 heads at a 4k history is a 786 KB score buffer,
against 196 KB for one row and 3 MB for the sixteen-row version that lost 8–17% earlier the same day,
so this was the version the earlier attempt should have been.

It is bit-identical, and that was checked before any timing: the same per-head dot, the same softmax
in increasing position order, one position at a time into each output element. A test compared four
rows of lengths 61/48/33/17 (stopping on either side of 16-token block boundaries, blocks out of
logical order) against attending each row alone, on both row orders and both layers, and the output
bits matched. It was reverted after the measurement, so the test is not in the tree either.

Prefill, 8 threads, `prefill_long_prompt`, arms interleaved in one binary (`VIPERA_ATTN_ROW_GROUPS`):

| | pp1024 | pp4096 |
|---|---:|---:|
| one row per walk | **6865.7, 6957.1 ms** (149.1, 147.2 tok/s) | **42469.2, 42759.9 ms** (96.4, 95.8 tok/s) |
| four rows per walk | 7354.2, 7392.9 ms (139.2, 138.5 tok/s) | 50968.2, 48609.9 ms (80.4, 84.3 tok/s) |

So: 7% slower at 1k and 14–19% slower at 4k, against a 786 KB buffer that was supposed to fit. The
measurement refutes the model I had for the sixteen-row loss — 3 MB of scores spilling L2 would give a
loss that shrinks with the buffer, and 786 KB loses as much. What the grouped kernel actually does
differently is two walks of the group's longest prefix (one for the dots, one for the V sum) instead of
one walk per row, so the group reads `4 x longest` rows where four separate rows read
`sum(lengths) ≈ 4 x longest - 6` — the saving is real but it is ~6 rows in 16,000. Against that it
pays four predicate tests per (position, row) in both walks, four live score streams, and a working
set that is now a whole group wide, which is the part the per-row kernel keeps narrow on purpose.

The honest summary of the whole line of attack, after two attempts: at this shape the K/V row walk is
~0.08 ms of a 0.39 ms row at a 2048-position history, one fifth of attention, and attention is under a
tenth of a prompt chunk at 1k. The best a perfectly shared walk can return is a few percent of pp4096,
and both measured attempts paid more for the sharing than the walk was worth.

### Query heads of one key head share each K and V row in streaming attention — opt-in, 2026-11-19

`VIPERA_ATTN_GQA_SHARE=1` (off by default) makes `attention_streaming_heads` treat the query heads of
one key head as a group. Pass 1 scores a K row against the whole group with `simd::dot_f16_group`: the
row is converted from f16 once per sixteen values and feeds up to four heads from the same registers,
where the per-head kernel converts and loads it once per head. Pass 2 folds V rows with
`simd::axpy_f16_group`: sixteen positions at a time, one conversion per value vector for up to eight
heads, the output accumulators held in registers across the sixteen positions instead of loaded and
stored per head and position. Every element still accumulates in increasing position order. The
KV-chunk decode kernel takes the same switch, sixteen positions per block (`fold_chunk_block`), one
rescale per block instead of one per new maximum. Only `f16` rows read in place take it; `q8_0`, the
sequential `VIPERA_EXACT_DOT=1` path, and groups larger than 16 keep the per-head kernels unchanged.

**It is not bit-identical.** Fused multiply-add and the regrouped sums round differently from the
per-head kernel, within a few ulps of the sum of absolute terms. That is why it is a switch and not the
default.

Correctness is pinned by four tests: `group_scores_stay_within_rounding_of_the_exact_sum` and
`group_fold_stays_within_rounding_of_the_exact_sum` (kernels against the exact `f64` sum),
`shared_group_attention_matches_the_per_head_kernel_within_rounding` (whole streaming kernel, group
sizes 1/3/6/7, head ranges that cut a group, positions around the 16-row blocks, shuffled block table;
`q8_0` stays bit-equal) and `shared_kv_chunk_matches_the_serial_kernel_within_rounding` (KV-chunk
kernel, 2/3/4 workers).

**Measured on the i5-11300H, not on the AVX-512 sandbox these numbers were first taken on**, so the
ratios are lower than that draft reported: this machine's per-head kernel is not the same baseline.
Single thread, arms interleaved, best of 7, f16 KV, shuffled block table, 12 query heads over 2 key
heads of 128.

| layer-level, single entry | per-head | shared | ratio |
|---|---|---|---|
| 256 positions | 0.060 ms | 0.044 ms | 1.36x |
| 1024 | 0.242 ms | 0.181 ms | 1.33x |
| 4096 | 1.005 ms | 0.782 ms | 1.29x |

| KV-chunk decode, 4 workers | per-head | shared | ratio |
|---|---|---|---|
| 1024 positions | 0.171 ms | 0.095 ms | 1.80x |
| 4096 | 0.585 ms | 0.274 ms | 2.14x |
| 8192 | 1.209 ms | 0.558 ms | 2.17x |

At kernel level (`attention_group_throughput`, head dim 128) the score pass is 2.0–2.4x and the value
pass 2.3–3.1x for groups of 3 to 7 — the kernels themselves behave as intended; the layer-level ratio
is what is left after the softmax, the row walk and memory.

**End to end, one binary, 901-token prompt, `VIPERA_PROFILE_STEP=1`:**

| | per-head | shared |
|---|---|---|
| prefill chunk 6 (attention) | 110.8 ms | 95.7 ms (1.16x) |
| prefill chunk 7 | 125.4 ms | 108.4 ms (1.16x) |
| prefill chunk 8 | 111.8 ms | 96.5 ms (1.16x) |
| three chunks, compute total | 841.8 / 856.3 / 760.2 ms | 822.5 / 837.6 / 743.2 ms (~2%) |
| decode at ~900 positions (attention) | 6.4 / 11.2 / 9.4 ms | 4.7 / 9.0 / 7.7 ms (1.2–1.4x) |
| decode step total | 42.5 / 71.5 / 60.7 ms | 41.2 / 66.6 / 59.0 ms |

Attention is 11–16% of a decode step and 13% of a prefill chunk at this prompt length on this machine,
so a 1.2–1.4x faster attention is about 3% of a decode step and about 2% of a prefill chunk — not the
20% an earlier projection implied, which assumed attention was half the chunk on a 4k prompt and a
sandbox baseline. On this hardware the switch is a small, honest win, and it stays off by default
because it is not bit-identical to the kernel the golden numbers were recorded with.

### The softmax exponent in eight lanes — opt-in, 2026-11-19

`VIPERA_FAST_SOFTMAX=1` (off by default) replaces the softmax pass's `f32::exp` calls with
`simd::exp_sum_shifted`: the subtract, the exponent and the sum run eight values at a time through the
same degree-five polynomial and exponent-byte trick that `model::exp` uses for the SwiGLU sigmoid, so
a lane writes the scalar polynomial's bits exactly (`exp_sum_shifted_matches_the_scalar_exp_bit_for_bit`,
lengths 0/1/7/8/9/15/16/17/31/33/1024 against the scalar loop, plus a random sweep and the special
values). All four softmax sites take it: the streaming kernel's per-head pass, the simple short-context
pass, and the KV-chunk kernel's sixteen-position block.

**The measurement that started this does not support the premise.** `f32::exp` costs 2.5 ns on this
machine (not the 4.5 ns the `model::exp` docstring records), and the scalar polynomial is *slower* at
4.4 ns — libm's `expf` wins scalar. Vectorising it is where the win is, and the pass it sits in is
12% of a 4096-position attention layer, not the majority: the two dot passes are ~80%.

**It is not bit-identical, and the error is bigger than the docstring claimed.** Measured against
libm over `[-40, 5]`, the polynomial's worst relative error is **1.9e-6** (about sixteen `f32` ulps),
not the "<1e-7" the comment claimed; below -40 it grows to 3.5e-6 in the denormal tail, where the
value is under 1e-17 and contributes nothing. `the_polynomial_exp_stays_within_a_quarter_ppm_of_libm`
pins both bands.

Measured on the i5-11300H, one process per arm, arms interleaved inside the run, best of 7, single
thread, f16 KV, shuffled block table, 12 heads over 2 key heads of 128:

| streaming layer, 1024 positions | fast off | fast on | |
|---|---|---|---|
| per-head kernel | 0.239–0.245 ms | 0.209–0.213 ms | 1.14x |
| shared kernel (`VIPERA_ATTN_GQA_SHARE=1`) | 0.181–0.185 ms | 0.152–0.153 ms | 1.19x |

| streaming layer, 4096 positions | fast off | fast on | |
|---|---|---|---|
| per-head kernel | 1.003–1.026 ms | 0.887–0.919 ms | 1.11–1.13x |
| shared kernel | 0.773–0.799 ms | 0.666–0.681 ms | 1.15–1.18x |

| KV-chunk decode, 4 workers, shared kernel | fast off | fast on | |
|---|---|---|---|
| 4096 positions | 0.271 ms | 0.240 ms | 1.13x |
| 8192 positions | 0.557 ms | 0.489 ms | 1.14x |

End to end, one binary, 901-token prompt, `VIPERA_PROFILE_STEP=1`, two runs: prefill attention
96.5/109.6/123.9/110.3 ms -> 90.6/102.5/115.0/102.0 ms (1.06–1.08x), chunk compute 815/833/849/753 ms
-> 810/825/838/744 ms (~1%); decode attention at ~900 positions 6.3/8.9 ms -> 6.1/8.1 ms.

So a softmax that is 12% of the layer, made ~2x cheaper per value, is worth a tenth of the layer and
about 1% of a prefill chunk. Off by default: it is not the libm bits, and no golden-token run has been
made with it on.

### Where a 4k prefill chunk goes, and what the two dot passes will and will not give — 2026-11-19

**The 4k A/B asked for.** 4001-token prompt, `--ctx 4096`, 32 chunks of 128, one run per arm,
`VIPERA_PROFILE_STEP=1`, i5-11300H:

| arm | prefill | attention | share of chunk |
|---|---|---|---|
| baseline | 31.75 s | 8753 ms | **27.6%** |
| `VIPERA_ATTN_GQA_SHARE=1` | 30.68 s | 7164 ms | 23.4% |
| `VIPERA_FAST_SOFTMAX=1` | 32.18 s | 8122 ms | 25.2% |
| both | 30.17 s | 6322 ms | 21.0% |
| both, after the score-kernel change below | 29.85 s | 6002 ms | 20.1% |

So at 4k attention is a quarter to a third of a prefill chunk, not the majority — the matmuls are.
The two switches together buy ~5% of the chunk wall clock at this length, and more of the attention
itself (1.46x).

**The split inside a layer.** With the fold pass short-circuited, the score pass plus softmax is 65%
of a 4096-position streaming layer and the value fold 35%. At kernel level (`attention_group_throughput`,
group 6, 128-wide, per position) the score pass is 28.7 ns and the fold 19.7 ns for the same 768
multiply-adds, so the score pass is the odd one out: it re-reads the six query rows from L1 for every
K row (96 unaligned 32-byte loads per position) where the fold keeps its accumulators in registers
across sixteen positions.

**What did not work.** A sixteen-lane AVX-512 version of both kernels is **1.6x slower** (4096-position
layer 0.773 -> 1.246 ms): this compiler's stdarch has no `_mm512_fmadd_ps`, so the fused multiply-add
becomes a separate multiply and add, and the wider path gives back the rest in frequency. Reverted.

**What did.** Six heads in one `score_block_single` call with one accumulator each — the group a 12/2
layer has, so its K row is converted once instead of once per four-head block — while groups of four
and fewer keep the two-accumulator kernel that fills the registers better. Score kernel per position:
28.7 -> 25.5–26.2 ns (1.10–1.13x); the 4096-position shared layer 0.80 -> 0.77 ms (1.04x, medians of
three runs); a 4k prefill with both switches 30.17 -> 29.85 s.

**Not attempted here, and the honest next lever:** the streaming pass takes the whole position walk on
one thread per layer. Splitting that walk across the existing attention workers — the KV-chunk decode
kernel already does it — is worth far more than another instruction of the dot kernels.

### The two attention switches are now the default — 2026-11-19

`VIPERA_ATTN_GQA_SHARE` and `VIPERA_FAST_SOFTMAX` both defaulted off while their numbers were taken,
because neither is bit-identical to the kernels that came before: the first regroups each head's sum,
the second evaluates the exponent with a polynomial that agrees with libm to 1.9e-6 relative. Both
have been measured, both hold their accuracy tests, so they are on unless the variable says `0`.

Default binary, 4001-token prompt, `--ctx 4096`:

| | prefill | attention | share of chunk |
|---|---|---|---|
| switches off (`=0`) | 33.3–34.1 s | 9243–9452 ms | 27.7% |
| defaults | 30.3–30.7 s | 6153–6186 ms | 20.0–20.4% |

Decode at 4k, median of three steps after the first: attention 30.2 -> 18.1 ms, step 79.0 -> 67.8 ms.
The machine was noisier than the prefill runs (the same arm read 46–79 ms across runs), so the step
figure is the weaker of the two; the attention figure is the one to trust.

The tests that pinned "the streaming kernel equals the buffered kernel bit for bit" now pin it for the
per-head kernel with sharing passed explicitly (`streaming_with(false, ...)`); through `attend`, which
takes the default, they hold the two within 1e-5 of the largest magnitude, like the shared-kernel test
next to them. The one-worker KV-chunk fallback still has to be bit-identical, and it takes its switch
from the same place the caller does.

### Where a 4k prefill chunk's q4k time goes, and llama.cpp on the same model — 2026-11-19

**The chunk.** Profile of one 128-token chunk at the end of a 4001-token prompt (`--ctx 4096`,
`VIPERA_PROFILE_STEP=1`, i5-11300H, 8 threads), 1045 ms:

| phase | ms | share |
|---|---|---|
| Q4_K products | 507 | 48% |
| attention | 328 | 31% |
| Q6_K products | 153 | 15% |
| rest (rope, adds, copies) | 43 | 4% |
| RMS norm | 15 | 1% |

**Inside the 660 ms of products**, by tensor shape (ms per chunk, `SHAPES` in the profile):

| tensor | format | calls | ms | share of products |
|---|---|---|---|---|
| FFN gate + up, 8960x1536 | Q4_K | 56 | 292 | 44% |
| FFN down, 1536x8960 | Q6_K (14 layers) + Q4_K (14) | 28 | 137 + 112 | 38% |
| attention q + o, 1536x1536 | Q4_K | 56 | 75 | 11% |
| attention k + v, 256x1536 | Q4_K + Q6_K | 56 | 23 + 8 | 5% |
| lm_head, 151936x1536 | Q6_K | 1 | 6 | 1% |

So the feed-forward block is 82% of the prefill's matrix work and the attention projections 16%,
which is why chunked prefill (one weight read for 128 activations) is worth what it is.

**It is compute-bound, not bandwidth-bound.** A chunk reads the 1.04 GiB of weights once for 128
tokens: 1.12 GB in 0.66 s is 1.7 GB/s, and the same matrices are 228 GMAC in that time, 345 GMAC/s.
Whatever is left is the dequantisation and activation quantisation inside the kernel, not DRAM.

**The same model against llama.cpp**, built from source on this machine
(`cmake -DGGML_NATIVE=ON`, build 4db8b76, `-t 8`), both with the same 4010-token prompt:

| | prefill | decode at ~4k |
|---|---|---|
| vipera (defaults) | 134–137 tok/s | 13.4–13.6 tok/s (73–75 ms/step) |
| llama.cpp `llama-cli` | 146–151 tok/s | 23.0–23.7 tok/s (42–43 ms/step) |
| llama-bench, `pp4096` / `tg @ d4096` | 138–142 tok/s | 21.4–22.7 tok/s |

Prefill is within 10% and slightly behind. Decode at depth is 1.7x behind, and the profile says where:
a decode step reads the same 1.04 GiB for one token, which at 73 ms is 15 GB/s where llama.cpp's 43 ms
is 26 GB/s. The matvec at batch 1 — not attention, which is 27 ms of the 73 — is the gap.

**A caveat on this host, and it is not small.** `intel_pstate` runs in `powersave` and is not ours to
change (no root): during a decode burst the clock reads 0.8–1.4 GHz, and one 25-token run drifted
64 → 120 ms/step while the prompt before it ran at 3.2 GHz. Decode figures here are only comparable
between arms measured back to back in the same session, which is how every number above was taken.
The prefill figures are steady because eight busy threads hold the clock up.

**Repeatable measurement:** `scripts/bench-4k.sh` runs a 4k prompt twice per attention-switch arm and
prints prefill, the attention share of it, decode, and llama-bench's own numbers when
`LLAMA_BENCH=/path/to/llama-bench` is set.

### The sliding-window kernels share K/V rows too — 2026-11-19

`VIPERA_ATTN_GQA_SHARE` only reached the full-history kernels. A run with `VIPERA_ATTN_WINDOW` set —
the one configuration where decode cost stops growing with depth, and so the one where decode
attention matters most — went through `attention_window_heads` and
`attention_window_chunked_heads`, which had no shared arm and read each K and V row once per query
head. Both take the switch now. The two-pass window kernel scores each kept K row against a key
head's whole group in one `simd::dot_f16_group` call and folds the kept V rows sixteen at a time
through `fold_value_block` (`positions` became `stride`, with the score slot passed explicitly, so
the kept positions stay numbered `[0, kept)` across the gap the dropped middle leaves). The chunked
window kernel, which is what a decode step runs, folds each chunk through `fold_chunk_block`, the
same block online-softmax the full-history KV-chunk kernel uses.

Both remain within rounding of their per-head arms rather than bit-identical, and `q8_0` rows, the
sequential `VIPERA_EXACT_DOT=1` path and groups over 16 heads keep the per-head kernels bit for bit:
`shared_window_matches_the_per_head_kernel_within_rounding` holds them to 1e-5 across group sizes
1/3/6/7, head ranges that cut a group, kept-position counts of 12/19/20/21/44 that straddle the
sixteen-row blocks, and 2/3/4 workers, and checks the `q8_0` arm for equality.

The end-to-end A/B the section above describes is runnable again — `decode_gqa_share_switch` and
`prefill_gqa_share_switch` force the switch per call (`force_share`) instead of reading the
environment, so one process times both arms. Qwen2.5-1.5B Q4_K_M, i5-11300H, 8 threads, arms
interleaved, decode with the KV chunk and four workers on in both arms:

| | per-head | shared |
|---|---|---|
| decode, ctx 1024 | 39.15 ms/step | 37.47 ms/step (-4.3%, slower in 18/60 rounds) |
| decode, ctx 4096 | 51.21 ms/step | 43.07 ms/step (-15.9%, slower in 1/60) |
| decode, ctx 4096, `VIPERA_ATTN_WINDOW=2048` | 42.40 ms/step | 39.31 ms/step (-7.3%) |
| prefill 1024, best of 3 | 164.8 tok/s | 171.4 tok/s (+4.0%) |
| prefill 4096, best of 2 | 112.4 tok/s | 125.7 tok/s (+11.8%) |

The `VIPERA_ATTN_WINDOW=2048` row is the chunked window kernel (ctx 4096 is past the window plus
sinks); the ctx 1024 row of that run is still the full-history kernel, since the window only applies
once the history outgrows it. That is the end-to-end gain for the window path specifically: 3.1 ms
of a 42.4 ms step.

The same pairs on Qwen2.5-7B Q4_K_M, where the step is bandwidth-bound and attention is a smaller
share, so the ratio shrinks with the model:

| | per-head | shared |
|---|---|---|
| decode, ctx 1024 | 136.26 ms/step | 132.20 ms/step (-3.0%) |
| decode, ctx 4096 | 166.22 ms/step | 147.76 ms/step (-11.1%, slower in 0/60 rounds) |
| prefill 1024, best of 3 | 42.7 tok/s | 43.1 tok/s (+1.0%) |
| prefill 4096, best of 2 | 32.2 tok/s | 34.5 tok/s (+6.5%) |

The 14B GGUF on this machine is Hermes 4 14B, which is `qwen3`. The CPU backend reads that layout
too now — `qwen3` blocks differ from `qwen2` by per-head q/k RMSNorm before RoPE, no attention
biases, and a head width that comes from `attention.key_length` — so the same pair was taken on it
(Hermes 4 14B Q4_K_M, 40 layers, 40 heads / 8 KV heads, head width 128, 40k context):

| | per-head | shared |
|---|---|---|
| decode, ctx 1024 | 254.29 ms/step | 246.79 ms/step (-3.0%, slower in 13/60 rounds) |
| decode, ctx 4096 | 320.07 ms/step | 274.72 ms/step (-14.2%, slower in 0/60 rounds) |
| prefill 1024, best of 3 | 22.0 tok/s | 22.0 tok/s (+0.3% time) |
| prefill 4096, best of 2 | 15.9 tok/s | 16.7 tok/s (-5.2% time) |

At 4k the 14B decode step saves 45 ms, the largest absolute saving of the three models, and it is
the same ratio as the 7B because the step is bandwidth-bound for both. The 1024 prefill is a wash
(46.4 s against 46.6 s, inside run-to-run noise at this size) and the 4096 one gains 5%.

The qwen3 path is held to llama.cpp's logits rather than to its prose: `scripts/logits-dump.sh`
runs one fixed token sequence through llama.cpp (no sampling, no chat template) and
`crates/vipera-backend-cpu/tests/logits_reference.rs` runs the same ids through this backend. On the
14B file the argmax is the same token (19846), the top eight are the same set, and the worst of the
top sixteen moves 0.25 logits against a top of 22.6 — the rank flips start where neighbouring rows
sit 0.05 apart, inside the accumulation noise of two different f32 orders. Coherent greedy text
from the first token is a weaker signal than that and is not what the check rests on.

```bash
cargo test --release -p vipera-backend-cpu --lib decode_gqa_share_switch  -- --ignored --nocapture
cargo test --release -p vipera-backend-cpu --lib prefill_gqa_share_switch -- --ignored --nocapture
VIPERA_ATTN_WINDOW=2048 cargo test --release -p vipera-backend-cpu --lib decode_gqa_share_switch -- --ignored --nocapture
# the 14B rows: point the measurement at the qwen3 file
VIPERA_TEST_MODEL=~/.vipera/models/hermes4-14b-q4km.gguf \
  cargo test --release -p vipera-backend-cpu --lib decode_gqa_share_switch -- --ignored --nocapture
```

### The GPU attention kernel shares K rows across a head group too — opt-in, 2026-11-20

The CPU sharing numbers above had no GPU counterpart: `vipera-backend-gpu` had one attention kernel,
one block per query head, and every head of a group read the same `positions * head_dim` of K and V.
At 4k positions on a 40-head/8-KV-head model that is ~168 MB of cache traffic per layer for ~33 MB
of distinct rows, and a 4 MB L2 holds neither side of that.

`attention_decode_shared` (in `layer.cu`) puts one block per *KV* head instead: the block's first
`head_dim` threads stage the K row in shared memory, all five heads of the group score it from
there, and the group's warps read each V row with the same index, so L1 serves one row where the
per-head kernel read five. Each block owns `group * head_dim` = 640 threads. The softmax weights are
the only thing that leaves the block — `group * positions` floats do not fit in shared memory at long
contexts (80 KB at 4096) — so they go to a per-layer scratch buffer of `heads * max_positions` on
the device. 80 KB of traffic against the MBs the shares save.

The arm is behind `VIPERA_GPU_ATTN_SHARE=on` (or `layer::force_shared(Some(true))` for a paired run)
and defaults off: every earlier GPU number was taken with the per-head kernel. Shapes without a
group, without whole-warps-per-head, or with `group * head_dim` over 1024 keep the per-head kernel.

Correctness: `shared_attention_matches_the_per_head_kernel` holds the two arms to 1e-5 of the output
magnitude at 1, 7, 64 and 511 positions on Qwen3-14B's attention shape, and both against a CPU
reference — worst difference 6e-8, which is rounding, not an arm.

The A/B (`attention_arms_at_long_context`, arms interleaved inside every round, 20 rounds after
three warm launches, GTX 1650, Qwen3-14B attention shape, synthetic rows so a GGUF quantizer is not
in front of the kernel):

| positions | per-head | shared | time change |
|---|---|---|---|
| 512 | 0.535 ms | 0.507 ms | -5.2% |
| 1024 | 1.061 ms | 1.006 ms | -5.2% |
| 2048 | 2.116 ms | 2.006 ms | -5.2% |
| 4096 | 3.651 ms | 3.355 ms | -8.1% |

Honest reading: this is the sharing working and it is not the win the traffic math promises. The K
reads that go away are ~64 MB at 4096, which at this card's ~200 GB/s is ~0.3 ms — exactly what was
measured. The rest of the 3.4 ms is not bandwidth: the per-position loop carries two
`__syncthreads()` and the V pass is a serial dependent add, so the kernel runs at a fraction of the
card's bandwidth and moving fewer bytes barely moves it. One block per KV head is also 8 blocks
across 14 SMs, i.e. six idle. Making this pay needs the split-positions attention the decode path
does not have yet (flash-decoding style: blocks over position chunks, then a combine pass), not a
better sharing kernel.

End to end the switch is invisible at the lengths this backend is exercised at: the 1.5B model's
23.6 ms/token with `VIPERA_GPU_ATTN_SHARE=on` lands inside run-to-run noise, because attention is
under a millisecond of that step.

```bash
cargo test -p vipera-backend-gpu --release --test attention_shared -- --ignored --nocapture
VIPERA_GPU_ATTN_SHARE=on cargo test -p vipera-backend-gpu --release --test model_gpu -- --ignored --nocapture
```

### Split the history across blocks: the GPU attention kernel cut along positions — 2026-11-20

The section above ended on a lead: the shared kernel's 4k time (3.36 ms) was not its bandwidth
(0.3 ms of saving from the K rows it stopped re-reading), it was latency — eight blocks on a
fourteen-SM card, and two `__syncthreads()` per position on a 4096-long loop. The fix is the one
flash-decoding uses: cut the history, not the heads.

`attention_split` runs one block per (KV head, chunk of 128 positions): it stages K rows in shared
memory, scores the whole group against them, and writes an unnormalised partial — the chunk's max,
its softmax denominator, and `sum(exp(score - max) * v)` per dimension. `attention_combine` folds
the chunks with the online-softmax identity (one block per head, one thread per dimension). Scores
stay in shared memory, so the shared kernel's global score scratch disappears. Chunk length was
swept at 64/128/256/512: 64 and 128 tie at 4096 (1.92 ms), 512 loses at 2048 (1.19 against 1.00),
so 128 is what ships.

The arm is on by default from 512 positions up (`VIPERA_GPU_ATTN_SPLIT=off` pins the older arms;
`force_split` does it per call). Parity holds where it did for the shared arm:
`split_attention_matches_the_per_head_kernel` covers 1/7/255/256/257/511/512/513/1023/1024 positions
— chunk edges, thread edges and the empty tail past 1020 — to 6e-8, and
`the_split_arm_preserves_a_real_layer` runs a real Qwen2.5-1.5B block for 700 positions twice, once
per arm: worst 1.43e-6 on values up to 4.7.

Three arms, same rows, arms interleaved inside every round, 20 rounds after warming all three
(GTX 1650; synthetic K/V so no quantizer is in front of the kernel):

| shape | positions | per-head | shared | split |
|---|---|---|---|---|
| qwen3-14b, 40/8 heads | 512 | 0.537 ms | 0.509 (-5.4%) | **0.380 (-29.2%)** |
| | 1024 | 1.061 ms | 1.006 (-5.2%) | **0.627 (-40.9%)** |
| | 2048 | 2.116 ms | 2.006 (-5.2%) | **1.241 (-41.3%)** |
| | 4096 | 3.549 ms | 3.275 (-7.7%) | **1.923 (-45.8%, 1.8x)** |
| qwen2.5-1.5b, 12/2 heads | 512 | 0.332 ms | 0.412 (**+24.1%**) | **0.116 (-65.1%)** |
| | 1024 | 0.884 ms | 0.885 (-0.1%) | **0.226 (-74.4%)** |
| | 2048 | 1.753 ms | 1.763 (+0.6%) | **0.339 (-80.7%)** |
| | 4096 | 3.504 ms | 3.546 (+1.2%) | **0.579 (-83.5%, 6.0x)** |

The 1.5B row is the one that matters for this card, and it also corrects the section above: with two
KV heads the shared arm is *not* worth taking at all — it is 2 blocks where the per-head kernel is
12 — so the sharing that helped a 40/8 model is a loss on the model this machine actually serves.
The split arm is not: at 4k it is 6x, because 2 KV heads × 32 chunks is 64 blocks instead of 2.

End to end on one real Qwen2.5-1.5B layer (`the_split_arm_preserves_a_real_layer`, step 680–699 of a
700-position history, per arm, not interleaved — the card throttles under a sustained loop, and this
is the honest label rather than a claim of a paired number): **1.195 ms/step per-head against
0.795 ms split, −34% of the layer step**. Attention is the part that grows with depth, so the
saving grows with it; the matvecs do not change.

```bash
cargo test -p vipera-backend-gpu --release --test attention_shared -- --ignored --nocapture
cargo test -p vipera-backend-gpu --release --test layer_gpu the_split_arm -- --ignored --nocapture
```

### Building a batched product's activations on the calling thread: 58 ms of a chunk — opt-in pool, 2026-11-20

`matvec_pooled_batch` builds the owned activations of a product (copy, group sums, Q8 quantiser) on
the calling thread, one entry after another, before it wakes any worker, so every worker is idle for
that time. A prefill chunk makes 196 such products (per layer: q/k/v at width 1536, o at 1536,
gate and up at 1536, down at 8960 — 168 products at 1536 and 28 at 8960), and the profile's Q4_K and
Q6_K phases include it, because the stamp wraps the whole call. `bench_activation_prep`, 128
entries, one thread, best of 5, two runs:

| width | `OwnedActivation::new` | of which group sums | quantiser | copy |
|---|---|---|---|---|
| 1536 | 0.163–0.165 ms | 0.045–0.047 | 0.109 | 0.014–0.015 |
| 8960 | 1.094–1.099 ms | 0.291–0.304 | 0.595–0.617 | 0.208–0.213 |

That is 168 x 0.165 + 28 x 1.1 = **~58 ms per chunk** of calling-thread time with the workers waiting:
5.5% of the 1045 ms 4k chunk and 8% of the 718 ms first chunk, at this sandbox's speed (a 1-vCPU
AVX-512 Xeon, not the i5-11300H).

`VIPERA_PARALLEL_PREP=1` (off by default) has the pool's workers build them: the calling thread copies
the entries into buffers (a worker cannot borrow its stack), hands each participant a run of entries
and keeps the last run, and each worker finishes its buffers in place (`OwnedActivation::from_buffer`).
It applies from 16 entries up, so a decode step or a short draft never pays a wake-up for it. **The
result is bit-identical**, entry for entry, to the serial build, because the same sums and the same
quantiser run on the same values (`prepared_activations_are_bit_identical_to_the_serial_ones`: Q4_K,
Q6_K and F32, batches of 1, 2, 7, 16, 32 and 33 entries, widths 32/96/1536, groups of zeros and of
negative zeros, worker counts 0/3/7). A worker that is gone or panics does not hang or half-fill the
batch: its run is built on the caller, or the call returns an error, as `fill_batch` does for rows.

**What was and was not measured.** On this 1-vCPU host the pool cannot add parallelism, so
`pool_prep_cost` only bounds the overhead: calling thread against pool 0.99x and 0.98x at one
participant, 0.98x and 1.03x at four time-sliced ones (1536 and 8960 wide), i.e. no cost for taking
the path. The gain is a parallel one and has to be measured on the rig: if eight participants split
the 0.9 ms of work at 8960, the product's preparation falls from about 1.1 ms to about 0.2 (copy)
+ 0.11 + a wake-up, and from 0.165 to about 0.065 at 1536, which over 196 products is roughly 40 ms
of a chunk, 4–6% — a projection, not a result. Prior polling and on-demand experiments in this file
found wake-ups costing what they saved on this part, so it is off until it is measured:

```bash
for v in 0 1; do VIPERA_PARALLEL_PREP=$v VIPERA_PROFILE_STEP=1 <the 4k prefill run>; done
cargo test -p vipera-backend-cpu --release --lib pool_prep_cost -- --ignored --nocapture
```

**What this entry also found, not changed.** The tiled kernels build their activation tile inside
every call on every thread (`bench_tiled_q4k_vs_q6k_shapes`, B = 128, one thread, row count 0 so the
call is the tile alone): 0.03–0.06 ms at width 1536 and 0.37–0.47 ms at 8960, for both Q4_K and Q6_K.
A down projection gives each of eight threads 192 rows, about 2.4 ms of kernel work at the single-thread
rate, so the duplicated tile is ~16% of that call and ~21 ms of CPU per thread per chunk in total.
Sharing one tile across the participants is the next lever of this kind, and unlike the preparation it
needs a barrier. And the two prefill kernels, single thread, 128 entries: gate/up 8960x1536 Q4_K
77.3 GMAC/s against Q6_K 54.6 (1.42x), down 1536x8960 Q4_K 94.8 against Q6_K 83.8 (1.13x) — the
Q6_K layers are only the FFN down and attention v, so the gap is worth about 16 ms of a chunk, not the
whole of the Q6_K phase's 15%.

### A chunk's attention with one walk per four queries: 7.7% of the phase, off by default — 2026-11-20

A prompt chunk calls `attend_entries` once per layer with one query row per position, and every row
walks the whole history. At 4093 positions that is 128 passes over the same K and V rows per layer,
~11 GB of reads for one 128-token chunk, against 37 GFLOP of dots and value multiply-adds that no
sharing can remove. The rows are identical and the positions are consecutive, so
`attend_rows_shared` walks the history once per block of four queries, and each query folds the same
sixteen gathered rows with `fold_chunk_block`, the kernel the position-chunked path already uses.
An entry sees positions below its own, so the rows past that are a prefix of the block it skips.

i5-11300H, `VIPERA_THREADS=8`, Qwen2.5-1.5B Q4_K_M, f16 KV, 4093-token prompt, 32 chunks, one run
per arm back to back, attention ms per chunk:

| chunk | 26 | 27 | 28 | 29 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|
| per entry (today) | 362.6 | 375.8 | 390.4 | 405.3 | 420.2 | 434.0 | 445.1 |
| one walk per four | 336.3 | 349.6 | 360.8 | 373.5 | 386.5 | 398.2 | 410.6 |
| | 7.3% | 7.0% | 7.6% | 7.8% | 8.0% | 8.2% | 7.7% |

**The end-to-end number is not quoted as a win.** Chunk totals moved 1289.9 -> 1272.6 ms at the
last chunk, ~1.3%, but the second arm's Q4_K rose 602 -> 615 ms with nothing about it changed: the
box ran hotter, and that is larger than the delta. Attention at 34% of a 4k chunk bought back about
2.7% of the chunk, inside this ledger's 8-15% window spread.

**What the sharing can and cannot reach.** It removes the row traffic and leaves the arithmetic:
every (query, position) pair still pays 12 dots and 12 value multiply-adds of 128 values each. That
is why eight queries per block measures the same as four (304.9/317.3/331.1/326.3 ms at chunks
24-27) and why the gain stops at 7-8% rather than approaching the 4x the traffic falls by. Attention
here is bound by its own multiply-adds, not by memory.

**What the first attempt got wrong, since it is the obvious shape.** Folding one position at a time
kept four `heads x head_dim` accumulators hot and touched each of them once per position: 677.5 ms
of chunk 24 against 324.6 for the per-entry kernel, twice as slow with three quarters of the rows
gone. The V fold (`fold_chunk_block`, sixteen positions per call) is what makes the accumulator
traffic stop mattering, so the row blocking is load-bearing and the query blocking is the 7%.

Off by default (`VIPERA_ATTN_QBLOCK=1` turns it on) because it regroups the softmax sums - within
rounding, ~1e-7, of the per-entry kernel, the same policy as the position-chunked kernel - and 2.7%
of a chunk at 4k does not buy a change in a chunk's bits. What would keep it: a workload where
attention is a much larger share (a longer context than this one, or the sliding window on, where
attention is already split by position), or a machine whose f16 dot runs closer to peak than this
one's, where the row traffic is a larger fraction of the phase.

```bash
VIPERA_ATTN_QBLOCK=0 VIPERA_PROFILE_STEP=1 <the 4k prefill run>   # per entry
VIPERA_ATTN_QBLOCK=1 VIPERA_PROFILE_STEP=1 <the 4k prefill run>   # one walk per four
cargo test -p vipera-backend-cpu --release --lib qblock_attention_matches -- --nocapture
```

The kernel is held to the per-entry one by `qblock_attention_matches_the_per_entry_kernel_within_rounding`
(9 entries, 260+ positions, a causal tail where the queries of one block see different histories).

**Where the prefill gap actually is, measured in the same run.** A 4k chunk is 1288 ms: Q4_K 47-50%
(602 ms), Q6_K 14-15% (181 ms), attention 34%, the rest under 5%. 128 tokens in 1288 ms is 99 tok/s,
against the 159-168 tok/s this ledger's llama.cpp rows record for `pp4096` on this rig: 0.59-0.62x.
Even a free attention pass would leave 0.8x, so this kernel is not the prefill's problem.

**What the remaining 0.62x is not.** "The ggml repacked GEMM is slower than the tiled Rust kernel"
(2026-11-15) already answered the obvious reading: llama.cpp's Q4_K microkernel is *slower* per thread
than this engine's, four cores are within a few percent of what they can deliver for it, and "any
further prefill work has to reduce work or threads, not tighten the loop". So the gap is not a kernel
to port and not a loop to widen. What is left, untested, is work: this chunk multiplies every weight
once per token for 128 tokens, and llama.cpp's `pp4096` advantage has to come from doing less of it
per token - chunking, residency, or a batched path this engine does not have. That is a design
question, not a constant.

**Axis, because the names collide.** K and V rows are already shared across a head group by default
(`9abfa5e`, `a31d5ee`). This kernel shares them across *queries* instead - a different axis, which is
why it is a second kernel and why its gain (7.7%) is smaller than the traffic it removes.
## Four-row decode restructure — 2026-11-21 (rejected: 1.17x slower on re-measure)

Hypothesis: four consecutive Q4_K/Q6_K rows in one loop body give four independent DRAM streams and
load the activation bytes once per group, so decode should rise from 29 GB/s toward 38.

Method: one binary, `VIPERA_ROW_KERNEL=0` (one-row) against `=1` (four-row, switch on the new
`fill_four_rows`), arms alternating direction across rounds so neither arm always runs on the warmer
cache. Per run: median of the first ten decode steps, `VIPERA_THREADS=8`, fixed prompt,
`--temperature 0`, `VIPERA_PROFILE_STEP=1`. Absolute step time moved 33.8 → 38 ms between sessions
(the machine is never quiet here), so only the ratio is meaningful.

The first pass over this patch reported the arms as level (1.009x). Re-measured after rebuilding the
same source, with the order reversed in half the rounds, it does not reproduce:

| arm | median step (4 rounds) | q4k | q6k | vs one-row |
|---|---|---|---|---|
| one-row | 36.93 / 38.27 / 39.35 / 39.46 ms | 24.0–25.2 ms | 12.4–13.9 ms | 1.000 |
| four-row | 43.55 / 44.37 / 44.52 / 44.68 ms | 25.5–26.4 ms | 17.3–18.1 ms | **1.17x slower** |

The regression is concentrated in Q6_K (+34%), which is the kernel the codegen gate already showed
spilling: 27 stores and 17 loads of `ymm` through `%rsp` per call. Q4_K pays about 6%. The token
stream is still identical — 64 greedy tokens, `sha256` equal on both arms — so this is a speed
result, not a correctness one.

Codegen, `tools`-free check on the monomorphized sections:

- `q4k_dot_4rows_vnni`: 848 instructions, 3756 B, **zmm 0, zero vector traffic through `%rsp`**,
  32 `vpdpbusd` (8 × 4 rows), 36 `vfmadd`, 43 branches (8 inlined `f16_to_f32` × 5 + 3 loop).
- `q6k_dot_4rows_q8`: 765 instructions, 3303 B, zmm 0, `vpmaddubsw` 20, but **27 stores / 17 loads of
  `ymm` through `%rsp`**. `q6k_dot_4rows_q8` is `target_feature("avx2")`, i.e. 16 vector registers;
  four rows of (accumulator + `qh` + temps) do not fit. Zeroing that needs an `avx512vl` variant
  (32 registers) or two rows at a time, both of which change what is being measured.
- Replacing the twelve per-block scalar `f16_to_f32` calls with `vcvtph2ps` (bit-identical: the
  exhaustive 65536-pattern test already proves the two agree) cut branches to 2 and 3, but introduced
  17/6 and 23/13 stack traffic and measured 2.4% slower. Reverted.

Verdict: **row blocking loses on this loop**, and the earlier neutral label was measurement noise on
this machine. The four-row kernels and the `VIPERA_ROW_KERNEL` switch are removed from the tree; the
one-row loop stays the only decode kernel. The stack traffic above is the mechanism, not a mystery:
four rows do not fit in the 16 vector registers an `avx2` function gets, so the Q6_K arm loads and
stores its accumulators every run.

Lesson for the next hypothesis: `q4_k` is 61% of decode and streams at ~30 GB/s against a 43 GB/s
read ceiling, so the gap is not per-row scheduling. It is either the byte stream itself (layout and
prefetch distance, both already measured negative) or the balance of `q6_k`'s 36% — measure before
writing another loop.

## Parallel activation prep on the rig — 2026-11-21 (neutral, stays opt-in)

Hypothesis from the 2026-11-20 entry above: building a product's activations on the pool's workers
should recover part of the ~58 ms per 4k chunk that `matvec_pooled_batch` spends preparing them on the
calling thread, worth 4–6% of a chunk once the workers are real.

Method: the switch already existed (`VIPERA_PARALLEL_PREP`, default off). Same release binary, same
model and prompt set, `VIPERA_THREADS=8`, `prefill_vs_decode` from `win_vs_llama`; arms run back to
back in alternating order because the machine's absolute rate moved 157 → 180 tok/s between windows.
Threshold fixed before measuring: **pp512 ≥3% faster, with pp128 not regressing**.

| arm | pp512 (tok/s) | pp128 (tok/s) | decode ctx 32 (ms/step) |
|---|---|---|---|
| off | 172.1 / 174.9 / 170.1 (median 172.1) | 180.2 / 183.8 / 175.3 | 29.5–29.9 |
| on | 180.3 / 176.4 / 176.6 / 173.8 (median 176.5) | 188.8 / 184.1 / 182.3 / 179.2 | 29.8–30.4 |

Paired in measurement order: +4.8%, +2.5%, +1.0%, +2.2% → median **+2.4%** on pp512. pp128 is level
(+4.8%, +2.2%, −0.8%, +2.2%, median +2.2%) and decode does not move. That is below the 3% gate and the
projection was optimistic; the switch stays off by default and no default changes.

Reading: the work is real but small on this part. 196 products x 0.165 ms at 1536 is 32 ms of a
1.0 s chunk, and only the preparation moves — the copy still runs on the caller for 16+ entries, and
the workers' wake-up is paid per product. The 8960-wide `down` products (1.1 ms each) are where the
remaining gain would be, but they are 28 of 196 calls and a fifth of the prep time, so the ceiling is
of the same order as the noise.

## Sharing the prefill activation tile across threads — 2026-11-21 (closed by measurement: 1.3% ceiling)

Hypothesis from the entry above: `fill_rows_batch` hands every worker its own row range, and each one
enters `q4k_matvec_tiled_range`, which builds the batch-wide activation tile (`act`/`dxs`/`sumt`, 192 KB
at B=128 and 1536 wide, 1.1 MB at 8960) before it touches a weight byte. Eight threads therefore build
the same tile eight times per product. Building it once on the caller and lending it to the workers
would remove seven of those eight copies without needing a barrier, since the tile is read-only.

Measured before writing that plumbing, because the ceiling is what decides whether it is worth it.
`bench_tiled_q4k_vs_q6k_shapes`, B=128, release, one thread, `rows 0` so the call is the tile alone
(best of three, 2026-11-21):

| shape | q4k tile | q6k tile |
|---|---|---|
| 8960x1536 (gate/up) | 0.03 ms | 0.03 ms |
| 1536x8960 (down) | 0.17 ms | 0.21 ms |

A Qwen2.5-1.5B layer is q, k, o, gate/up at 1536 wide on Q4_K (4 x 0.03), v at 1536 wide on Q6_K
(0.03) and down at 8960 wide on Q6_K (0.21): **0.33 ms per thread per layer, ~9 ms per 128-token chunk
per thread**. That chunk takes ~0.73 s at the 176 tok/s pp512 measured in the entry above, so removing
seven copies of the tile is worth **~1.3% of a chunk at most**, and less in practice: the remaining copy
is built on the calling thread while the workers wait for their jobs, and the workers' own share is
only 9 ms of a ~90 ms slice each.

That is below the 3% gate this session pre-registered for prefill work, and below the 2-5% spread this
box shows between identical arms (see the parallel-prep table), so no implementation is recorded: an
unmeasurable change cannot be reported as a win, and the plumbing (a borrowed tile through `Job`'s
lifetimes in `pool.rs`) is not free. The 2026-11-15 sweep already said the same thing from the other
side — B=32 beats B=128 by ~8% because the tile is a reuse/latency trade, not a residency cliff.

What would change the verdict: a batch wider than 128 (the tile grows linearly with B, the chunk does
not), a machine with more cores than this 4C/8T part (the copies scale with threads), or a shape whose
`cols` is large enough for the 0.17-0.21 ms tile to matter against its row count. Until one of those
holds, the tile stays rebuilt per thread.

## Where a prefill chunk's last 8% goes — 2026-11-21

`VIPERA_PROFILE_STEP` named five phases and lumped everything else into `rest`. On a 128-token chunk
that remainder was 6% (41 ms) with no way to say what it was, so the profiler now splits it into
`proj` (the bias adds and per-head Q/K norms after the projections), `rope`, `kv_write` and `elem`
(the residual adds and the gated FFN product). Same run, same rig as the entry above
(i5-11300H, 8 threads, `qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~128-token chunk):

| phase | ms/chunk | share |
|---|---|---|
| q4k | 442-508 | 65-66% |
| q6k | 137-160 | 20-21% |
| attention | 39-61 | 5-8% |
| **elem** | **28-33** | **4%** |
| norm | 12-14 | 2% |
| rope | 3.9-4.5 | 0.6% |
| kv_write | 3.1-3.6 | 0.5% |
| proj | 1.7-2.0 | 0.3% |
| rest | 0.9-1.1 | 0.1% |

The bucket is now empty, which is the point: the phases that were hiding in it are all on the calling
thread, one element at a time, and together they are **56 ms, 7.4% of the chunk**. Decode, same build:
`elem` 1.25 ms, `norm` 0.59, `rope` 0.18, `kv_write` 0.16 of a 36 ms step — the same work, 32x smaller,
and not worth touching there.

**`silu_mul` alone does not clear the gate.** It is already the AVX2 eight-lane kernel (bit-identical to
the scalar, `silu_mul_matches_the_scalar_one_bit_for_bit`), so what is left is that it runs on one
thread: 32M `exp`+divide per chunk of a 762 ms chunk. Spread over eight scoped threads at the call site
it goes 32.4 -> 19.1 ms, i.e. **2.0% of the chunk including the ~3 ms of thread startup** the crude
version pays 56 times a chunk. Under the gate, so nothing was kept; the crude arm was reverted.

What the numbers do support is the mechanism, not the one kernel: 7.4% of a chunk is serial
elementwise work that the pool spends idle for. Moving `elem`, `norm` and `rope` onto the crew that
already exists costs one job per worker per phase (280 messages a chunk, ~0.3 ms) instead of 56 thread
starts, and 3x on 56 ms is **~4.5% of a chunk** with the chunk unchanged otherwise. That is the next
prefill lever; the tile-sharing idea closed in the entry above stays closed.

Two things this measurement does not change: q4k at 720 GFLOPS and q6k at 755 against the 776 the
kernel scored on its own are still the wall, and `rest` was never the problem — it was the label.

End to end, this costs nothing: the same build, 510 tokens in four full chunks, the chunk sum is
2.85 / 2.90 / 2.98 s, i.e. **171.8 / 176.6 / 179.8 tok/s pp512 (median 176.6)** against the 172.1 /
176.5 of the 2026-11-16 entry, and profiler on and off are the same wall clock (3.63 s for the whole
process, both arms). `scripts/bench-4k.sh` at `PROMPT=512` prints 134.8 for this prompt, which is the
script's arithmetic and not the engine: 52 sentences tokenise to 520, so there is a fifth chunk of 8
tokens that still costs 606 ms, and the script divides the sum of all five by 512.

### The crew the numbers pointed at does not survive the borrow checker — 2026-11-21

The obvious reading of 7.4% serial is "hand those phases to the pool, it is idle anyway". Written that
way it does not compile, and the reason is structural rather than a mistake in the write-up: a thread
that is started once per pass is reached through a channel, and a channel has one message type, so the
borrows inside that type get one lifetime — the pass's. `&mut batch.h` handed to such a channel has to
stay borrowed for the whole pass, and then the `matvec_batch` calls that follow cannot touch `batch.h`
at all (E0502/E0499 on the first phase that is followed by a product, `model.rs:981-997` for the norm
and `:1160` for the residual add). Starting the crew per call instead is what the 2.0% arm already
measured: it borrows fine and does not pay.

`pool.rs` says the same thing in its own doc comment, from the other direction — "handing a worker
`&mut [f32]` would make that borrow last as long as the pool, and the caller could not touch its own
output buffer afterwards" — and that is why the pool's matvec results come back as owned vectors over
a channel. Elementwise output is too big to copy: silu's 4.6 MB per layer, 28 layers, is ~14 ms a chunk
at the measured copy bandwidth, which is more than half of the 32 ms it would save.

So the crew arm is recorded as **not implementable in this workspace's safe Rust**, not as a win that
was skipped, and `elem`, `norm` and `rope` stay on the calling thread. The one route that needs no copy
is folding the transform into the preparation job that already copies each activation into a worker
buffer — but that path only runs behind `VIPERA_PARALLEL_PREP` (off by default, and the norm would be
recomputed once per product that shares it, three times for the attention projections), so it is a
different hypothesis with its own measurement before it, not this one carrying the same 4.5% ceiling.

## Ledger sweep on 2026-11-21: what still matches, what does not — 2026-11-21

Every phase this file records for a 128-token chunk, re-measured in one sitting on the same box, same
model, 8 threads. The box was shared (load average 3.5, a browser and the agent itself on 8 threads),
which is worth ~3% here — that is the size of the drift below, not a regression:

| phase | recorded | today | verdict |
|---|---|---|---|
| chunk total | 762-776 ms | 773-792 ms | +2% box load |
| q4k | 442-508 | 515-533 | +5%, top of the band |
| q6k | 137-160 | 154-159 | inside |
| attention | 39-61 | 38.6-41.4 (chunk 1), 55-73 (deeper) | inside |
| elem | 28-33 | 33.9-36.2 | +8%, still 4-5% |
| norm | 12-14 | 14.0-14.5 | top of the band |
| proj | 1.7-2.0 | 1.84-2.44 | top of the band |
| rope | 3.9-4.5 | 4.29-4.65 | inside |
| kv_write | 3.1-3.6 | 3.08-3.83 | inside |
| rest | 0.9-1.1 | 0.96-1.30 | inside |

Decode is the one entry that does not reproduce: the profile prints 82-92 ms for the first two steps,
while the wall clock says 18 steps on top of a 470-token prefill average **42 ms/step**, and the first
steps carry the page faults of a 1.1 GB mapping. The 36.4-38.4 ms recorded earlier came from a quieter
box and a second or third step; the number to compare against is the wall clock, and today it is 42.

### `VIPERA_PARALLEL_PREP=1` is worth 3.8% and is still off by default

Interleaved pairs (off, on), chunk 1, medians of three: **781.4 -> 751.8 ms, -3.8%**, and the same
direction in 3 of 3 pairs and in chunks 2 and 3 (813.6 -> 782.8, 709.4 -> 685.0). Prep runs 196 times a
chunk, and the pool is idle for each of them: what the switch buys is exactly the 0.16 ms (width 1536)
and 1.1 ms (width 8960) the calling thread spends turning activations into owned quantised ones.

Decode is untouched by it (`PARALLEL_PREP_MIN_BATCH` is 16, a decode step has 1 to 8 entries), and it
is bit-identical — `prepared_activations_are_bit_identical_to_the_serial_ones` checks the split, not
just the total. So the switch is a default waiting to be flipped on evidence from more than one box,
not a new kernel; it is also the only place the norm/silu fusion of the entry above could live.

### The other two levers, bounded

**Attention is the one with room left.** Its share of a chunk is 5% at depth 128 and 8% at depth ~380,
and the two switches already in the tree account for 8-17% of that (both off: 42.3 / 72.2 / 66.2 ms;
defaults: 40.1 / 64.9 / 55.1 ms). What is left is not bandwidth: the K/V a chunk of 128 queries reads
at depth 380 is 28 layers x 380 tokens x 1 KB = 10.6 MB, i.e. 0.27 ms of the 55. The arithmetic is
~8.4 GFLOP (QK^T and AV, 12 heads x 128 queries x ~380 keys x 128 dims x 2), so the kernel runs at
**~150 GFLOPS, a fifth of the 720 the Q4_K matvec reaches**. A tile-resident micro-GEMM with the
softmax fused would have to beat 150 by 2.5x to be worth the gate; that is ~4% of a chunk at the top
end and needs a new kernel, not a switch.

**`proj` has none.** 1.84-2.44 ms a chunk is **0.3%**: the bias adds and the per-head Q/K norms after
the projections are already vectorised, and even deleting them entirely would not clear the 3% gate.
NO-GO without writing anything, and the same holds for `rope` (0.6%) and `kv_write` (0.5%).

## `VIPERA_PARALLEL_PREP` on by default — 2026-11-21

Same box (i5-11300H, 8 threads, `Qwen2.5-1.5B-Instruct-Q4_K_M`), same prompt as the phase-split
ledger (24× "the quick brown fox...", 128-token chunks, ctx 1024, seed 1, `--max-tokens 20`,
`VIPERA_PROFILE_STEP=1`). Interleaved (on, off) × 3, median of chunk totals:

| chunk | on (default) | off (`VIPERA_PARALLEL_PREP=0`) | delta |
|---|---:|---:|---:|
| 1 | 721.77 ms | 774.13 ms | -6.76% |
| 2 | 757.23 ms | 797.40 ms | -5.04% |
| 3 | 664.77 ms | 695.73 ms | -4.45% |

Direction held in 3/3 pairs for every chunk. Decode (batch 1-8, below `PARALLEL_PREP_MIN_BATCH=16`)
is unchanged by construction; decode profile steps 2-4 stayed in the same noise band (on median
~97.6/105.3/89.6 ms vs off ~94.7/107.2/88.8 ms).

Change: `parallel_prep_enabled()` now defaults to on; set `VIPERA_PARALLEL_PREP=0` (or
`false`/`off`/`no`) to restore the serial activation build. Result is bit-identical either way;
`prepared_activations_are_bit_identical_to_the_serial_ones` covers the split.

## Folding the norms and the SwiGLU multiply into the preparation job — 2026-11-21

On by default (set `VIPERA_PREP_FUSION=0`/`false`/`off`/`no` to keep the transforms on the calling
thread). The chunk path used to do three passes on the calling thread between
products: `attn_norm` and `ffn_norm` (14.0-14.8 ms a chunk) and `silu_mul` (30-37 ms). Both are
elementwise and read nothing but their own inputs, and a batched product already copies each
activation into a worker's buffer — so the transform, the group sums and the quantiser now run in
that copy, on the pool, while the caller would otherwise sit on a serial pass. The norm weight
travels as an `Arc<[f32]>`, the gate rows as a shared `Arc<[f32]>` (a job travels with the pool's
lifetime, and the caller's scratch is shorter-lived than that).

Ceiling measured first, by making both passes no-ops in a throwaway build: chunk 654.5 / 674.5 /
670.6 ms against 693.1 / 733.8 / 696.8 ms, i.e. `elem` 34 -> 3.8 ms and `norm` 15.2 -> 3.0 ms. That
is ~6% of a chunk, which is what made this worth writing rather than a 1.9% norm-only fusion.

Interleaved (on, off) x3, chunk totals:

| pair | chunk 1 | chunk 2 | chunk 3 |
|---|---:|---:|---:|
| 1 | 727.48 vs 770.83 (-5.6%) | 761.74 vs 799.06 (-4.7%) | 673.56 vs 706.59 (-4.7%) |
| 2 | 745.03 vs 752.31 (-1.0%) | 780.94 vs 783.62 (-0.3%) | 689.79 vs 695.78 (-0.9%) |
| 3 | 738.62 vs 776.93 (-4.9%) | 765.11 vs 839.45 (-8.9%) | 676.65 vs 740.17 (-8.6%) |

Median pair delta **-4.7%**; chunk 1 medians 738.62 vs 770.83 ms, **-4.2%**. The spread is the box,
not the arm: pair 2 ran while the machine was busiest. What the profile says moved is exact — `norm`
14.7 -> 0.01 ms and `elem` 37.0 -> 4.9 ms, with the same 40 ms reappearing inside `q4k`/`q6k`, because
the prep the workers now do is charged to the product that owns it. The win is the caller's idle
window, not less total work, so it is bounded by how much of those 45 ms was serial on a saturated
pool.

Bit-identity: `cmp` on a 32-token `--temperature 0 --seed 1` run is clean between the arms, and
`rms_norm_in_place_is_rms_norm` (bits, 1536 values) plus
`a_fused_activation_matches_the_transform_built_serially` (values, sums and quantised activations,
both transforms, two entries) pin the two pieces the fusion moved.

Default flipped after the same-box measurement above; pair 2 shows how much a shared machine can eat
of it, so keep `VIPERA_PREP_FUSION=0` handy if a box regresses.

## The 4-query attention walk is worth 4-6% of a chunk — 2026-11-21

Behind `VIPERA_ATTN_GEMM=1` (alias of `VIPERA_ATTN_QBLOCK`). **This is not a new kernel**: the
4-query shared walk of `attend_rows_shared` with `QBLOCK=4` is already in the tree, and has been
since the position-chunked work. What it never had was a measurement at chunk depth, or a default:
the 2026-11-20 entry measured it at 4k, where it took attention from 435-445 ms to 399-411 ms of a
chunk and a chunk from 1280 to 1261-1273 ms — inside the window spread, so it stayed off.

Measured here at the depth a chat prompt actually runs (128-token chunks, ctx 1024, history 128 /
256 / 384) it is not marginal. Interleaved (on, off) x3, on `main` as it stands after #55-#57
(`VIPERA_PARALLEL_PREP` and `VIPERA_PREP_FUSION` both on):

| pair | chunk 1 | chunk 2 | chunk 3 |
|---|---:|---:|---:|
| 1 | 649.03 vs 681.21 (-4.7%) | 672.79 vs 713.98 (-5.8%) | 599.35 vs 626.94 (-4.4%) |
| 2 | 649.09 vs 672.05 (-3.4%) | 668.80 vs 707.59 (-5.5%) | 596.88 vs 622.45 (-4.1%) |
| 3 | 653.01 vs 668.51 (-2.3%) | 672.92 vs 706.39 (-4.7%) | 597.46 vs 621.25 (-3.8%) |

Median: chunk 1 **-3.4%**, chunk 2 **-5.5%**, chunk 3 **-4.1%**; 9 of 9 pairs negative. Attention
itself, medians: 22.8 / 35.6 / 38.6 ms against 42.4 / 69.1 / 59.8 ms — **-46% / -48% / -36%**.

Rate, counting the full 128-query x history matrix (the causal mask makes the kernel do about half
of it): 66.5 -> **124 GFLOPS** at depth 128, 81.7 -> **158** at 256, 141.4 -> **219** at 384. The
384-deep chunk is the one the earlier entry timed at ~150, so the kernel is now ~1.55x that, and
attention's share of a chunk falls from 6.2-10.4% to 3.5-6.4% — what remains is 23-39 ms that a
perfect kernel would have to keep finding, which is why there is no second kernel in this phase.

An earlier run of the same A/B, before #57 flipped the prep fusion on, read -4.6 / -5.7 / -4.0%: the
arms are within a point of each other, which is what the ledger's noise window predicts.

Parity: `cmp` is clean between the arms on a 32-token `--temperature 0 --seed 1` run at these
depths. That is evidence, not a guarantee: the walk regroups the softmax sums and is documented as
within rounding (~1e-7), not bit-identical, which is why it ships behind a switch rather than on by
default, same policy as the position-chunked kernel and `VIPERA_ATTN_GQA_SHARE`.

Still off by default: it changes the summation order, and that is a numeric-policy decision, not a
speed one.
## Re-measuring the query-blocked attention kernel at depth ~380 — 2026-11-22

Premise check for "a tile-resident micro-GEMM with the softmax fused". That kernel already exists:
`attend_rows_shared` behind `VIPERA_ATTN_QBLOCK`, QBLOCK = 4, which scores a block of queries against
each K row once and folds the block's V rows with `fold_chunk_block` (block online softmax). The open
question was only whether a wider tile could beat the ~150 GFLOPS attention reaches.

The box was shared while this ran (load average 3.0; chunk totals ~1020 ms against the 617 ms quiet
window at the top of this session's B0), so only same-run ratios are quoted. i5-11300H,
`taskset -c 2-7`, `VIPERA_THREADS=6`, Qwen2.5-1.5B Q4_K_M f16 KV, 520-token prompt, one run per arm
interleaved, 5 pairs, medians:

| chunk | attention off | attention on | delta | total off | total on | delta |
|---|---:|---:|---:|---:|---:|---:|
| 3 (positions 256-383) | 89.96 ms | 59.72 ms | -33.6% | 1013.46 ms | 1025.50 ms | +1.2% |
| 4 (positions 384-511) | 95.77 ms | 72.32 ms | -24.5% | 1022.07 ms | 1034.57 ms | +1.2% |

Attention falls by a quarter and the chunk does not move: Q4_K is ~70% of the chunk and its
drift between arms is larger than the ~23 ms saved. This reproduces the 2026-11-20 4k result at
shallower depth (7.7% of attention, ~1-3% of a chunk, inside noise).

Roofline for the wider kernel: for the 6-head group, `score_block_single` issues 96 FMAs (8 lanes)
plus 16 f16 conversions per key row, ~6.9 MAC/instruction against AVX2's 8, so the dot already runs
at ~85% of the f32 FMA peak. Attention's 150 GFLOPS is ~76% of that peak (~198 GFLOPS on 4 cores at
3.1 GHz); a wider micro-GEMM has at most ~1.3x on the arithmetic, ~1% of a chunk at this depth, and
cannot reach the 2.5x the 4k entry said would be needed. **NO-GO**; `VIPERA_ATTN_QBLOCK` stays off
(regroups the softmax sums, does not pay end to end).

## Prefill with 128-token chunks: where the 617 ms goes — 2026-11-22

A 2050-token prompt (205 × the quick brown fox, ctx 4096, `--max-tokens 1`, `VIPERA_THREADS=8`,
`VIPERA_PROFILE_STEP=1`) gives 16 full chunks plus a 2-token tail, so the per-shape table prints.
The box was shared (chunk 16 at 995 ms against the 617 ms quiet chunks at the top of this file), so
quote the shares and the same-run ratios, not the absolute times.

Phase split, first and last full chunks:

| chunk | total | q4k | q6k | attention |
|---|---:|---:|---:|---:|
| 1 (depth 128) | 813.8 ms | 584.7 (72%) | 160.7 (20%) | 50.8 (6%) |
| 16 (depth 2048) | 994.6 ms | 602.3 (61%) | 163.0 (16%) | 211.6 (21%) |

Per-shape table, 16 chunk passes, b128 (ms per pass and per call):

| shape | calls/pass | ms/pass | ms/call |
|---|---:|---:|---:|
| Q4_K 8960×1536 (gate+up) | 56 | 370.6 | 6.618 |
| Q6_K 1536×8960 (down, 14 layers) | 14 | 146.0 | 10.430 |
| Q4_K 1536×8960 (down, 14 layers) | 14 | 116.7 | 8.337 |
| Q4_K 1536×1536 (wq, wo) | 56 | 88.9 | 1.587 |
| Q4_K 256×1536 (wk and 14 layer v) | 42 | 26.0 | 0.618 |
| Q6_K 256×1536 (14 layer v) | 14 | 9.3 | 0.667 |
| Q6_K 151936×1536 b1 (output) | 1 | 7.6 | 7.611 (25.2 GB/s) |

The quiet-baseline q4k phase is 117 GMAC a chunk (32.6M MAC per layer-token × 28 × 128) in 441 ms,
i.e. **530 GFLOPS**. The kernel's single-thread microbench is 77.3 GMAC/s (155 GFLOPS) on the gate/up
shape, so four physical cores are worth ~620 GFLOPS and SMT adds the rest: at depth 2048, 8 threads
run a chunk in 914.8/920.0 ms against 1142.4/1166.0 at 4 threads (1.25x), so the thread count is not
the lever. In situ the product is at ~85% of the microbench ceiling; the named remainder is the
tiled kernel's activation tile, built once per call on every participant (~0.03-0.06 ms at width
1536, 0.37-0.47 ms at 8960, ~21 ms of CPU per thread per chunk ≈ 3% of a chunk), and sharing it
needs a barrier.

## One activation tile per product instead of one per participant — 2026-11-22

Built as predicted above: the tiled Q4_K/Q6_K kernels used to build the same activation tile on every
row participant (0.03-0.06 ms per call at width 1536, 0.37-0.47 ms at 8960). The activation-prep
workers now fill one `SharedTile` for the product, each worker filling the entries its run owns, and
`Pool::prepare`'s existing join is the happens-before the row workers need — no extra barrier.
`VIPERA_SHARED_TILE=0` restores the per-participant build; both paths write the same bytes.

Ceiling first, by making the build loop a no-op in a throwaway build: a 2048-token prefill's chunk 16
fell 759.2 -> 712.2 ms with q4k 452.6 -> 425.3 and q6k 125.7 -> 109.0, i.e. ~44 ms of a 770 ms chunk
(5.7%).

Measured change, 5 interleaved pairs (shared on, off), 520-token prompt, chunk 4, i5-11300H,
`VIPERA_THREADS=8`, `--max-tokens 1`:

| pair | q4k on | q4k off | q6k on | q6k off | total on | total off |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 448.51 | 463.67 | 117.36 | 128.59 | 645.34 | 670.87 |
| 2 | 451.67 | 467.36 | 122.53 | 132.10 | 656.14 | 680.14 |
| 3 | 458.03 | 476.79 | 120.30 | 130.23 | 659.68 | 687.51 |
| 4 | 457.96 | 475.79 | 120.89 | 130.99 | 660.24 | 689.48 |
| 5 | 463.57 | 477.50 | 119.05 | 131.19 | 665.78 | 692.30 |
| median | 457.96 | 475.79 | 120.30 | 130.99 | 659.68 | 687.51 |

Medians: q4k **-3.8%**, q6k **-8.2%**, chunk **-4.0%**, and the direction held in 5/5 pairs. That is
about 28 ms of a 660 ms chunk, three quarters of the 44 ms ceiling.

The rest is not the per-call allocation, which was the next candidate. `shared_tile_allocation_cost`
(ignored measurement test) times `SharedTile::new`: **16.4 us** for the 35x8 down tile and **2.4 us**
for the 6x8 width-1536 tile. A chunk makes 28 down and ~112 smaller tiles, so the whole chunk's
tile allocations are ~0.7 ms, 0.1% of it. A reuse path (taking the buffer back out of the `Arc` and
caching it on the pool) would not clear the 3% gate. It was written anyway, on request, and measured:
five interleaved pairs with `VIPERA_TILE_REUSE=1` against `=0` (shared tile on both), same prompt and
chunk, gave chunk medians **661.79 vs 664.49 ms (-0.4%)** and q4k 456.12 vs 460.58, with the
direction in 3 of 5 pairs. That is the 0.7 ms the allocation measured, inside the noise; the free
list (`Pool::take_tile`/`recycle_tile`, buffer kept across products, `SharedTile` carrying a `len`
prefix) stays because it was asked for, with the switch to turn it off. The two runs of the ceiling
probe just landed on different box loads (759 ms against the 605-634 ms quiet baseline), which is
where the apparent 16 ms gap came from.

Result is bit-identical: `a_shared_activation_tile_is_bit_identical_to_a_local_one` fills a tile in
two disjoint runs and compares the kernel's output with the local build byte for byte. Whole crate:
85 lib tests pass, `cargo clippy -p vipera-backend-cpu --all-targets -- -D warnings` clean,
`cargo fmt --all --check` clean. The box was shared (chunk 4 at ~660 ms against the 617 ms quiet
chunks earlier), so the ratios are the result.

**Two hypotheses closed by this run.** `VIPERA_ATTN_QBLOCK` at depth 2048 cuts attention
186.3→174.5 and 189.0→174.4 ms (−6.4% and −7.7%), chunk 914.2→902.6 and 916.0→898.8 ms (−1.3% and
−1.9%): the −25% seen at depth ~380 does not hold at depth, and the chunk win is under the 3% gate,
so it stays off. The 8-token tail is not expensive: a fresh 8-token chunk is 128.2 ms total (q4k
94.3) at 8 threads, and 415.4 ms at one thread. The 552 ms the 520-token B0 run showed for its
8-token fifth chunk was the shared box and depth, not the batch width. No code change at that point; prefill is at
~85% of its measured kernel ceiling, and the only lever left in the tree was the tile-sharing barrier,
which the shared-tile entry above then built.

## Quiet-box 128-token chunk baseline — 2026-11-22

The box was measured first: 4.3% CPU busy over 3 s, load average 0.35, 94.8% idle, governor
`powersave`, some cores at 3.9 GHz. Three runs of the 520-token prompt (52 × the quick brown fox,
chunk 1 = 128 tokens), `VIPERA_THREADS=8`, `--max-tokens 1`, `--ctx 1024`, seed 1. This is the
current default, i.e. with the shared activation tile on.

| chunk | total | q4k | q6k | attention | elem | proj | rope | kv_write | rest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (depth 128) | 605.63 | 440.34 (73%) | 114.28 (19%) | 39.68 (7%) | 3.34 | 1.71 | 4.26 | 3.36 | 1.16 |
| 2 (depth 256) | 625.58 | 436.38 (70%) | 112.59 (18%) | 62.80 (10%) | 3.40 | 1.73 | 4.31 | 3.41 | 1.04 |
| 3 (depth 384) | 628.00 | 438.60 (70%) | 114.33 (18%) | 60.96 (10%) | 3.38 | 1.84 | 4.40 | 3.48 | 1.00 |
| 4 (depth 512) | 633.73 | 439.77 (69%) | 114.87 (18%) | 65.05 (10%) | 3.36 | 1.77 | 4.40 | 3.48 | 0.99 |

Medians of the three runs; the spread was 598.5-640.4 on chunk 1 and 627.6-653.0 on chunk 4 (the
last run was 3-6% slow on every phase, governor ramp rather than one kernel). `norm` is 0.00
because `VIPERA_PREP_FUSION` folds it into the preparation job.

Against the 617.5 / 657.2 / 661.2 / 667.4 ms recorded at the start of this session (same prompt,
same thread count, quiet box, per-participant tiles), the current build is 1.9% / 4.8% / 5.0% / 5.1%
cheaper, which is the shared tile plus the usual run-to-run spread. Use the table above as the
quiet reference for the next prefill change; the earlier numbers belong to the old tile path.

## Idea sweep: ROW_WIN, and what the unpack is worth — 2026-11-22

Two cheap questions from `references/idea-sources.md` (skill), both answered before writing a kernel.
The box was loaded (chunk 4 at ~780 ms), so only the pairs are read.

**ROW_WIN 32 -> 64 (IDEA-004), five interleaved pairs of two binaries:** chunk medians
**783.08 -> 782.35 ms (-0.09%)**, q4k 540.22 -> 542.43 (**+0.4%**) — neutral to slightly worse, so the
window stays at 32.

**The ceiling of the whole Q4_K dequant/unpack (IDEA-001/002).** A throwaway build skipped the
per-row unpack loop (f16 scales, `q4k_scale_min`, nibble split into `wq`); the kernel then ran on a
zero weight tile, so the output is wrong and only wall-clock is read:

| pair | q4k base | q4k no-unpack | chunk base | chunk no-unpack |
|---|---:|---:|---:|---:|
| 1 | 453.70 | 428.10 | 656.47 | 627.10 |
| 2 | 464.07 | 437.76 | 671.95 | 642.99 |
| 3 | 484.12 | 428.78 | 700.29 | 627.32 |
| 4 | 510.06 | 483.36 | 737.76 | 704.16 |
| 5 | 479.91 | 438.65 | 694.41 | 644.67 |

Medians: q4k **-8.8%**, chunk **-7.4%**. That is the most a repacked Q4_K layout (IDEA-001) can win
before its own kernel changes, and it clears the 3% gate (~6% of a chunk). A VBMI-only rewrite of the
nibble split (IDEA-002) would have to take about half of that unpack to reach the gate, so it is below
IDEA-001 and only worth a microbench first. The probe was removed; no code from this entry ships.

**The nibble split measured alone.** A second throwaway build skipped only the `and`/shift/`wq`
stores and kept the scales and f16 work: q4k median **432.05 -> 425.42 ms (-1.5%)**, chunk
**627.74 -> 615.72 ms (-1.9%)**, 5/5 pairs. So a `vpermb` rewrite of the split can reach at most
~1% of a chunk (IDEA-002: closed).

**A 4.5 bpw repacked scale header does not help.** `simd::tests::bench_repacked_q4k_scale_header`
keeps the codes packed and replaces the 12 scale bytes with 8 scales + 8 mins as `u8` (148 B per
block, +2.8% bytes), then dequantizes 65k blocks both ways with the same f16 work and asserts the
results identical: GGUF **115.86 ns** per block, repacked **131.95 ns (114%)**. `q4k_scale_min`'s
bit extraction is cheaper than two u64 loads on the critical path, so the remaining ~7% of q4k is
not the header. What is left is the `wq` round trip (write 256 B per 144 B block, read it back) and
the inner loop's per-group `set1_epi32`; removing those means a GEMM that consumes packed 4-bit
codes directly (the llama.cpp 8x8 shape), not a header tweak.

**Zeroing the scratch is free.** Skipping `wq.fill(0)`, the two `scales`/`mins` loops and the
`dvec`/`dminvec` fills: q4k median 435.81 -> 436.28 ms (+0.1%), chunk 3/5 pairs worse — neutral. The
memset overlaps the `dpbusd` chain, so there is nothing there either.

**IDEA-001 closes.** The three probes divide the 8.8%: nibble split (its `and`/shift, the 128 code
bytes it loads, and the `wq` stores) 1.5%, packed scale header below zero, memset zero. What is left
is the 12-byte scale read, `q4k_scale_min`, the two f16 conversions and the sixteen `scale_f`/`min_f`
products — required arithmetic that a 4.5 bpw layout cannot remove. Precomputing those products
costs +33% weight bytes as f32 (a decode regression) or f16 precision (breaks bit-identity with the
GGUF path). No 4.5 bpw repack clears the 3% gate, so the kernel is not built; the gate bench stays as
the record of why.

**Down-projection orientation (IDEA-005), from the per-shape table:** `1536x8960` Q4_K costs 8.337 ms
per call against 6.618 ms for `8960x1536` at the same MACs, 26% more; bringing it level is worth
~2.2% of a chunk. No mechanism yet (the 5040-byte row stride and the 35-block walk are the suspects),
so it stays a diagnosis until a targeted measurement, not a kernel change.

**Speculative decode (IDEA-003)** was not built: it is a feature with its own quality gate (greedy
hash plus acceptance rate), not a kernel, and it needs a branch of its own.

### The shared tile, re-measured on the quiet box

The −4.0% above came from a box at load average ~3; this repeats the A/B on the quiet box
(6.3% CPU busy at the start, load 1.32, rising to 4.28 by the end). Five interleaved pairs, the
same 520-token prompt, chunk 4:

| pair | chunk on | chunk off | q4k on | q4k off |
|---|---:|---:|---:|---:|
| 1 | 625.87 | 665.82 | 433.05 | 459.65 |
| 2 | 634.38 | 675.07 | 440.71 | 464.75 |
| 3 | 644.74 | 678.23 | 445.74 | 469.87 |
| 4 | 656.55 | 679.75 | 456.23 | 468.37 |
| 5 | 660.56 | 687.28 | 457.99 | 476.72 |
| median | 644.74 | 678.23 | 445.74 | 468.37 |

Medians: q4k **-4.8%**, q6k 118.27 vs 128.67 (**-8.1%**), chunk **-4.9%**, direction 5/5. Both
sides drift up across the pairs as the box loads, which if anything understates the gain in the
last pairs, and every pair is read within itself. The change holds on a quiet box.

## llama.cpp `e574a17` rerun, same machine — 2026-11-23

Re-ran the upstream reference on this box because the README prefill line was questioned. Not a
paired interleaved vipera↔llama.cpp session; llama.cpp and vipera were measured separately, minutes
apart, on a `powersave` governor (CPU scaling 74%, i5-11300H, 4c/8t). Use the 2026-11-15 paired table
for the comparison the README quotes; this entry is a fresh reference point for the current box.

Machine/model:

- CPU: 11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz, 4 cores / 8 threads, governor `powersave`
- Model: `~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf` (Q4_K_M, 1.04 GiB)
- llama.cpp: `/home/user/llama-latest/build/bin/llama-bench`, `e574a17` (build 466)

llama.cpp commands and results (`-ngl 0 -t 8 -r 3`):

```bash
M=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
B=/home/user/llama-latest/build/bin/llama-bench
$B -m $M -p 128,512,1024,4096 -n 0 -t 8 -r 3 -ngl 0
$B -m $M -p 0 -n 128 -t 8 -r 3 -ngl 0
$B -m $M -p 0 -n 128 -d 4096 -t 8 -r 3 -ngl 0
```

| test | llama.cpp e574a17 |
|---|---:|
| pp128 | 230.74 ± 4.49 t/s |
| pp512 | 229.72 ± 2.23 t/s |
| pp1024 | 212.73 ± 1.96 t/s |
| pp4096 | 166.18 ± 1.90 t/s |
| tg128 | 36.57 ± 0.36 t/s |
| tg128 @ d4096 | 23.99 ± 0.58 t/s |

Vipera (current tree, `perf/prefill-attention-scores` head before this doc commit), measured by the
existing ignored harness, not interleaved with llama-bench:

```bash
VIPERA_THREADS=8 VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  cargo test --release -p vipera-backend-cpu --test win_vs_llama -- --ignored --nocapture prefill_vs_decode
VIPERA_THREADS=8 VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  cargo test --release -p vipera-backend-cpu --test win_vs_llama -- --ignored --nocapture prefill_long_prompt
```

| test | vipera (win_vs_llama harness) |
|---|---:|
| pp64 | 206.6 tok/s (309.8 ms) |
| pp128 | 215.6 tok/s (593.7 ms) |
| pp512 | 204.0 tok/s (2509.4 ms) |
| pp1024 | 190.7 tok/s (5368.5 ms) |
| pp4096 | 132.8 tok/s (30850.8 ms) |
| decode ctx32 | 34.9 tok/s (28.7 ms/step) |

Read: llama.cpp e574a17 prefill is still ahead on this snapshot (pp128 230.7 vs 215.6; pp512 229.7 vs
204.0; pp4096 166.2 vs 132.8). Decode is close (tg128 36.6 vs ctx32 34.9 tok/s, different depth).
The vipera numbers are higher than the 2026-11-15 paired README table; treat as box/variance until
reproduced with the paired interleaved protocol. No README table was changed.

## Q6_K tiled epilogue: precomputed coefficients, folded bias, no clears — 2026-11-23

Ported from `prefill-tiled-kernels.patch`, which was written against the tree before `SharedTile`
and does not apply; only the Q6_K half is kept here. The Q6_K tiled band now:

- precomputes `d * scale` per 16-value group and row (`coef`) instead of carrying `dvec[row]` and the
  signed scale separately and multiplying them in the epilogue;
- starts each group's integer accumulator at `-32 * (sum of the group's activation codes)` instead of
  running `dpbusd` from zero and correcting with `mullo` + `sub` after it. Integer addition is
  associative and exact, so the integer is the same;
- drops `wq.fill(0)`, the scale clear and `dvec.fill(0.0)` per block: every read below is inside
  rows `0..cnt`, which the unpack loop just wrote;
- runs the tail of a row window one row at a time through the same `const R` kernel (full bands stay
  `R = 8`), and adds `tiled_rows_do_not_depend_on_how_the_range_is_split`, which checks Q4_K and Q6_K
  at six split points.

**Bit-identical.** 24 greedy tokens from a fixed prompt are byte-identical between the two binaries
(`cmp`), and the arithmetic is unchanged: the bias move is integer, `coef` is the same `d * scale`
product the old epilogue formed, and the multiply order is `(cvt * dx) * coef` in both.

Measurement: Qwen2.5-1.5B Q4_K_M, f16 KV, `VIPERA_THREADS=8`, 520-token prompt (48 repetitions of
"The quick brown fox jumps over the lazy dog."), `--max-tokens 1`, `VIPERA_PROFILE_STEP=1`, chunk 4,
two release binaries run interleaved, 5 pairs in a quiet window:

| pair | q6k base | q6k new | total base | total new |
|---|---:|---:|---:|---:|
| 1 | 109.69 | 96.81 | 611.82 | 594.82 |
| 2 | 110.76 | 97.17 | 618.50 | 597.85 |
| 3 | 112.87 | 94.70 | 618.67 | 598.42 |
| 4 | 111.95 | 95.99 | 614.76 | 600.82 |
| 5 | 112.39 | 97.43 | 616.87 | 605.57 |
| median | 111.95 | 96.81 | 616.87 | 598.42 |

Medians: q6k **-13.5%**, chunk **-2.99%**, direction 5/5. Q4_K is flat (427.03 -> 426.72 ms), so the
chunk move is the q6k phase. That is at, not clearly over, the 3% gate.

Five more pairs were started and abandoned for the chunk claim: the box rose to load average 14-15
(a browser process at 145% of a core), chunk 4 went to 2.7-2.8 s, and totals in that window are not
comparable. The q6k phase still fell in 4 of those 5 pairs. A 2050-token probe in the same window
saw q6k fall 16-22% at equal load but could not give a chunk ratio.

Verdict: kept on request even though the chunk gain is under the pre-registered 3% gate, as with
`VIPERA_TILE_REUSE` (+/-0.4%); the kernel is strictly faster, bit-identical, and removes a 16-group
bias table and three per-block clears. The Q4_K half of the patch (transposed activation tile) was not
ported: the tile is now built once per product by the prep workers, so the per-participant transpose
buys nothing.
### The Q4_K tiled band loses its runtime row bound — 2026-11-23

The tiled kernel's inner loop walked `acc.iter_mut().take(band_cnt)`, and `band_cnt` is 8 for every
tensor this kernel serves: 8960, 1536 and 256 are all multiples of `ROW_WIN` (32), and the pool hands
the kernel whole windows. The assembly showed what that bound cost — one fused `cmp`+`jcc` per
`dpbusd`, 512 of them per band-block of 8 rows x 256 columns, every one predicted not taken:

```
2db1d0: vpdpbusd %zmm18,%zmm8,%zmm15
2db1d6: vpbroadcastd -0x61c(%rsi,%r13,8),%zmm8
...
2dc73e: cmp    $0x1,%r10        # per row, per group: 64 groups x 8 rows
2dc742: je     2dc7d0
```

Hypothesis written before the code: a constant row count must be worth **>= 3% of a chunk**; reject
under 3%, or on any token difference. The band body moved into `q4k_tiled_band<const N: usize>`
(`#[inline(always)]`), called as `::<BAND>` for full bands and `::<1>` for the last band of a shape
that is not a multiple of 32. No switch, no arithmetic change: same ops, same order, same state per
row.

Codegen, same gate and the same monomorphization (`simd22q4k_matvec_tiled_rangeKj80_`):

| | before | after |
|---|---:|---:|
| instructions | 2310 | 2215 |
| `cmp`/`test` | 202 | 144 |
| branches | 291 | 213 |
| vector `%rsp` store / load | 25 / 19 | 11 / 10 |
| `vpdpbusd` (static) | 64 | 72 = 64 full band + 8 one-row tail |
| gate verdict | FAIL: `zmm`, `rsp`, branches | FAIL: `zmm` only |

`zmm` stays FAIL because this kernel is 512-bit by construction (eight halves per `dpbusd`); the
`zmm = 0` rule is written for the row kernel, and this ledger already records `::<40>` at zmm=86 as
expected for this family. The branch rule passes now, and the accumulator spill the old body carried
(`vmovups %zmm1,0x300(%rsp)`) is gone.

Kernel bench, `q4k_tiled_batch128_throughput`, 1 thread, three runs per arm, medians:

| shape | before | after | |
|---|---:|---:|---:|
| 8960x1536 | 192.4 GFLOPS | 206.6 | +7.4% |
| 1536x8960 | 223.1 GFLOPS | 238.6 | +6.9% |

End to end, two binaries, 9 interleaved pairs, the same 375-token prompt, `VIPERA_THREADS=8`, box at
load 5.8 — so absolutes here are ~4x this ledger's and only the ratios are read: chunk median
**3136.83 -> 2967.32 ms (-5.4%)**, q4k **2163.19 -> 2013.70 ms (-6.9%)**, direction 9/9, per-pair
chunk ratios 0.93-0.96. A first set of five pairs on the 530-token prompt read +2.0% on the median
while three of five pairs favoured the new arm; that set is recorded as the reason the run was
repeated, not as a result.

Bit-identical: 100 prompts (20-399 words, seeds 0-4) at `--temperature 0`, 8 tokens each, `cmp`
clean between the two binaries; `q4k_tiled_range_matches_batch_vnni` and
`q4k_tiled_matches_scalar_q4k_dot_within_tolerance` pass. `qwen3_logits_match_the_reference_run`
needs a qwen3 GGUF this box does not have — **not run**.

Read: a bound that is constant for every shape the kernel serves does not belong in the loop. The
guard stream was ~a fifth of the uop stream, and removing it also removed the spill. The obvious
neighbouring idea — folding the weight broadcast into `vpdpbusd`'s memory operand — is closed by the
ISA and now sits in `CONSTRAINTS.md` §Rejected: the `m32bcst` form is the *signed* source and the
weight dword is the unsigned one.
## README prefill rows, paired on a quiet box — 2026-11-23

Re-measured the prefill rows the README quotes, in one session, so the table and the ratios come
from the same load: i5-11300H, `VIPERA_THREADS=8`, Qwen2.5-1.5B Q4_K_M f16 KV, llama.cpp `e574a17`
(build 466), CPU only. Load average 1.4 at the start. Two interleaved passes (llama, vipera, llama,
vipera), `llama-bench -p 128,512,1024,4096 -n 0 -t 8 -r 3 -ngl 0` against the engine's ignored
`prefill_vs_decode` and `prefill_long_prompt` tests.

| workload | pass | llama.cpp e574a17 | vipera | vipera / llama.cpp |
|---|---|---:|---:|---:|
| pp128 | 1 | 201.83 ± 9.48 | 195.9 | 0.97x |
| pp128 | 2 | 201.73 ± 4.51 | 193.2 | 0.96x |
| pp512 | 1 | 211.99 ± 4.92 | 187.6 | 0.89x |
| pp512 | 2 | 204.15 ± 1.63 | 184.0 | 0.90x |
| pp1024 | 1 | 207.28 ± 0.62 | 178.5 | 0.86x |
| pp1024 | 2 | 196.42 ± 1.39 | 174.6 | 0.89x |
| pp4096 | 1 | 164.09 ± 0.53 | 129.3 | 0.79x |
| pp4096 | 2 | 159.20 ± 0.44 | 127.8 | 0.80x |

Medians: vipera **194 / 186 / 177 / 129**, llama.cpp **202 / 204–212 / 196–207 / 159–164**, ratios
**0.96–0.97x / 0.89–0.90x / 0.86–0.89x / 0.79–0.80x**. The 2026-11-15 section above quoted 105 tok/s
at 4096; this session's 128-129 is the same test on the current tree (shared tile and the fused
epilogue switch have landed since), not a different measurement.

The engine is still behind at every length, but the gap is narrower than the 2026-11-15 table: 3-4%
at 128, 10-11% at 512, 11-14% at 1024, 20-21% at 4096. Ratios are same-session; absolutes sit below
the 2026-11-15 llama numbers on both sides, which is the box, not the engine.

## Prefill against llama.cpp after the Q4_K band change — 2026-11-23

The Q4_K tiled band lost its runtime row limit (`const N` band, PR #64), measured at -5.4% chunk and
-6.9% on the Q4_K phase in 9 interleaved pairs. This re-runs the vipera ↔ llama.cpp prefill
comparison on that tree, so the README rows can be checked against a tree that contains the change.

Not a quiet box: load average 3.0 at the start and 6-7 by the end, and llama.cpp's own pp128 came back
at 193.7 ± 22.4 t/s in the first round. Two llama-bench rounds and one serially-run vipera pass, so the
ratios are the only thing worth reading, and even they carry a few percent.

Machine/model:

- CPU: 11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz, 4 cores / 8 threads
- Model: `~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf` (Q4_K_M, 1.04 GiB)
- llama.cpp: `/home/user/llama-latest/build/bin/llama-bench`, `e574a17` (build 466), `-ngl 0 -t 8 -r 3`
- vipera: `perf/q4k-tiled-band-const` (`6586783`), `VIPERA_THREADS=8`, the `win_vs_llama` harness'

| test | llama.cpp R1 | llama.cpp R2 | vipera | vipera / llama (R2) |
|---|---:|---:|---:|---:|
| pp64 | — | — | 200.1 tok/s | — |
| pp128 | 193.73 ± 22.35 | 214.97 ± 4.58 | 209.6 tok/s | 0.98 |
| pp512 | 203.09 ± 3.96 | 212.09 ± 1.88 | 199.3 tok/s | 0.94 |
| pp1024 | 192.67 ± 1.26 | 198.69 ± 3.82 | 198.3 tok/s | 1.00 |
| pp4096 | 152.72 ± 0.20 | 161.99 ± 0.95 | 140.3 tok/s | 0.87 |
| decode ctx32 | — | — | 33.0 tok/s | — |

Read: today's paired ratios (0.98 / 0.94 / 1.00 / 0.87) are closer than the 2026-11-23 paired entry
above (0.93 / 0.89 / 0.90 / 0.80), but both sides of that entry lost 5-10% of absolute throughput to
the load, so this is directional, not a replacement. The change itself is measured on the skewed
side: -5.4% chunk in 9 pairs, so an expected prefill gain of that order, which is inside what the
noise here can resolve. No README table was changed.

Protocol trap, for whoever repeats this: `cargo test ... -- prefill` matches both `prefill_vs_decode`
and `prefill_long_prompt`, and cargo runs them in parallel threads. Both tests saturate the SMT halves,
so a parallel run returns roughly half throughput (74 tok/s at n=64) and looks like a regression. Pass
`--test-threads=1`.

## ik_llama.cpp on the same machine, and what its kernel actually does — 2026-11-23

Built `ikawrakow/ik_llama.cpp` at `1180df7` on this box (`-DGGML_NATIVE=ON` plus
`GGML_AVX512/VNNI/VBMI=ON`, which is what turns on the IQK quantized GEMMs; without them the build
silently falls back to AVX2) and ran it against the same GGUF, because upstream numbers on Zen 5 and
16 threads do not transfer to a 4-core Tiger Lake.

| engine | pp512 | pp4096 | notes |
|---|---:|---:|---|
| ik_llama.cpp `1180df7` | 268.7 ± 2.7 | 199.4 ± 1.9 | `-ub 512`, load 7.9 |
| ik_llama.cpp `1180df7` | 245.7 ± 3.2 | 191.6 ± 0.9 | second session, load 10.2 |
| llama.cpp `e574a17` | 202.7 ± 5.8 | 158.4 ± 1.5 | same session, same flags |
| vipera (default path) | 209.6 | 140.3 | `win_vs_llama`, serial |
| vipera (`VIPERA_ATTN_GEMM=1`) | 209.6 | ~167 (at 3.7k) | tiled attention, PR #65 |

Ubatch is not the explanation: ik at `-ub 128` still reads 237.2 pp512 / 176.7 pp4096, so the width
accounts for 3-8%, not the gap. At equal ubatch ik is 15-20% ahead of vipera on prefill and 13-19%
ahead at 4096.

**What its kernel does differently.** In `ggml/src/iqk/iqk_gemm_kquants.cpp` the 512-bit loop is

```c
p1 = _mm512_dpbusd_epi32(zero, values[0], q8.load_quants64(iy, i, 0));
p2 = _mm512_dpbusd_epi32(zero, values[1], q8.load_quants64(iy, i, 1));
```

i.e. the weight arrives as a full `__m512i` of quantized values covering several rows, and the
activation is a full vector load; there is no per-row broadcast anywhere in the hot loop. vipera's
tiled kernel does one `vpbroadcastd` from its `wq` scratch per `vpdpbusd` (64:64 in the codegen gate),
which is what the `NO_WEIGHT` probe priced in 2026-11-22: replacing that broadcast with a constant
made the kernel 29% (8960x1536) and 56% (1536x8960) faster.

So the remaining gap is not unpacking cost — that was measured at 8.8% of q4k — it is **one broadcast
and one scalar load per dot product**, and the fix upstream uses is a repacked weight layout whose
rows are already contiguous i8 vectors. That is the same family as the Q4_K 8x8 repack this ledger
rejected on 2026-11-22, but that rejection priced the *unpack* and not the *broadcast*; the two
measurements now agree on which one is worth the work.

Not attempted here: the port itself. `iqk_gemm_kquants.cpp` is 5337 lines of per-ISA variants and
`iqk_quantize.cpp` another 12492, so this needs its own branch, a load-time repack with the GGUF path
as fallback, and the usual gate. The target to beat is stated: prefill +15% at pp512, +19% at pp4096,
bit-identity not required but a greedy-text check against the current path is.
## Tiled attention: one GEMM for a query tile's scores, a second for its values — 2026-11-23

Prefill's flat cost is the weight matvec (one read of 1.1 GB per 128-token chunk, ~900 GFLOPS on this
box). What grows with prompt length is attention: 52 ms of the first chunk, 162 ms of the twelfth at
1.5k tokens, so a long prompt is where the throughput goes. At 3.7k tokens attention was 6.6 s of a
25.5 s prefill. The kernel behind `VIPERA_ATTN_GEMM`/`VIPERA_ATTN_QBLOCK` shared each K/V row across a
block of queries but still scored it a dot at a time — the row traffic went away and the arithmetic
did not, which is why it measured 7.7% off attention.

This replaces the inner loop with two tile GEMMs, the layout llama.cpp's CPU tiled flash attention
uses (`ggml/src/ggml-cpu/simd-gemm.h`, `GGML_FA_TILE_Q/KV 64`, MIT):

- a `[Q_TILE x KV_TILE]` = `[32 x 64]` score tile from one `C += A*B` per query head, with the K rows
  decoded once per tile into the `[head_dim][keys]` operand that GEMM wants;
- the online softmax over the tile (vectorized exp already existed), then the value fold as a second
  GEMM against the `[keys][head_dim]` V tile;
- the score tile is zeroed per head, because the GEMM accumulates and the previous head's weights
  were still in it.

New kernels: `simd::gemm` (4 rows x 2 vectors of 16 lanes on AVX-512, masked tail, scalar fallback),
`simd::f16_row_to_f32` and `simd::f16_row_to_f32_strided`.

Measurement: Qwen2.5-1.5B Q4_K_M, `VIPERA_THREADS=8`, two release binaries (switch off and on)
interleaved, `VIPERA_PROFILE_STEP=1`, prompt built from a repeated sentence so the token count is
stable, sums of the `PROFILE chunk` lines. Load average 3-6, so ratios only.

| prompt | test | off | on | |
|---|---:|---:|---:|---:|
| ~1.5k tokens | attention | 1455 ms | 695 ms | **-52%** (3/3) |
| ~1.5k tokens | chunks | 9426 ms | 8793 ms | -6.7% (3/3) |
| ~3.7k tokens | attention | 6637 ms | 3464 ms | **-48%** (5/5) |
| ~3.7k tokens | chunks | 25479 ms | 22170 ms | -13.0% (5/5) |

That is a 1.9x on the attention phase and 145 -> 167 tok/s of prefill at 3.7k tokens. Both totals are
medians; the pair spread is 5-6% on this box.

**Not bit-identical, and it shows.** The equivalence test (6 heads, 2 KV heads, head dim 64, causal
tail) holds to 1e-5 against the per-entry kernel, but a 40-token greedy probe reads `1000 times` on
the per-entry path and `100 times,` on this one, so the regrouping flips a near-tie token. The default
is therefore unchanged; the tiled path stays behind the switch, same policy as the position-chunked
kernel. The per-entry path is still bit-identical to the previous tree over 100 prompts (10-209 words,
seeds 0-4, greedy, 4 tokens each).

Two bugs this port found in its own new code, both worth a sentence because both were silent:

- `_mm256_store_ps` into an 8-lane stack array segfaults; the unaligned form is the one that works on
  a local.
- `out.len() / stride` undercounts the slots of a strided transpose by one for the last rows of a
  tile, which drops the final dim of those K rows and moved the answer by 0.5% with no other symptom.
  The slot count is the ceiling.
## 2026-11-23 — the Q4_K repack, measured twice and closed

Two questions, both answered on the reference box (i5-11300H, 8 threads, `taskset -c 2-7`), the model
`qwen2.5-1.5b-instruct-q4_k_m.gguf`.

### Is the per-dot broadcast the cost?

`cargo test --release -p vipera-backend-cpu --lib -- --ignored --nocapture repacked_gemm_form` times the
two microkernels for one 16x16 tile: (A) a `vpbroadcastd` of a scratch dword per `vpdpbusd`, as the tiled
kernel does, against (B) a packed 16-row weight `zmm` with the activation dword broadcast from memory.

| run | A | B |
|---|---:|---:|
| 1 | 496.3 GFLOPS | 365.9 |
| 2 | 506.6 | 508.0 |
| 3 | 500.0 | 501.7 |

Median +0.3%, and the one -26% sample was a load spike. The `NO_WEIGHT` probe that previously suggested
+29% / +56% was pricing the compiler hoisting the load out of the loop, not the broadcast.

### Is the unpack worth repacking the weights for?

Branch `perf/q4k-repack-engine` (commit `6d532a7`) implements `VIPERA_REPACK=1`: each Q4_K tensor is
repacked at load into signed codes plus premultiplied `d * scale` / `dmin * min` (320 bytes per block
against 144), and the tiled kernel runs with no nibble split, no header decode and no f16 conversion. It
is bit-identical to the tiled path (`repacked_q4k_matches_the_tiled_kernel_bit_for_bit`).

Three interleaved pairs, chunk 2 of the same 20x repeated-sentence prompt:

| pair | q4k, repack off | q4k, repack on | chunk, off | chunk, on |
|---|---:|---:|---:|---:|
| 1 | 430.99 ms | 892.08 ms | 601.86 ms | 1062.28 ms |
| 2 | 427.43 | 903.45 | 601.31 | 1078.48 |
| 3 | 438.12 | 902.88 | 621.08 | 1071.62 |

**2.08x slower.** The unpack is 8.8% of the Q4_K phase and the repack widens the weight stream 1.78x
(codes alone; 2.22x with the factors), on a kernel already reading 29-30 of the 43 GB/s this box can
reach. Trading 78% more DRAM traffic for 8.8% less CPU work loses by roughly the traffic ratio, which is
what the table shows. The path stays on that branch as the measurement; it is not for landing, and the
`VIPERA_REPACK` switch does not exist on `main`.

## 2026-11-23 — prefill batch width, the one difference ik_llama.cpp has over us

The phase shares put this on the table: at ~1.1k of prompt a 128-token chunk is 66-72% Q4_K, 17-18%
Q6_K and 7-16% attention, so attention cannot explain a 15-20% prefill gap. ik_llama.cpp runs at
`-ub 512` and loses 12% when forced to `-ub 128` (237.2 against 268.7 tok/s), which is the size of the
gap we see.

`q4k_tiled_batch_width_128_against_256` (single thread, the two ADR-001 shapes, one arm each):

| shape | B=128 | B=256 | per token |
|---|---:|---:|---:|
| 8960x1536 | 31.1 ms / 113.2 GFLOPS | 56.1 ms / 125.6 GFLOPS | -9.9% |
| 1536x8960 | 29.1 ms / 121.0 GFLOPS | 50.0 ms / 141.0 GFLOPS | -14.1% |

Absolute GFLOPS are low because the box was loaded; the ratio is the point and it matches ik's own
`-ub 128` penalty. What it costs to take: `MAX_BATCH` 128 -> 256 doubles the scratch for `x, h, q, k,
v, attn, gate, up` and the logits buffer (77.8 -> 155.6 MB at a 151,936-token vocabulary), widens the
activation tile to 392 KB at 6 blocks, and needs a `run_batch_n::<256>` instantiation. Nothing here
has been wired into the engine: only the cap (`MAX_HALVES`) and the bench exist on this branch.
### Does removing the broadcast help when the weights are streamed?

The hoisting explanation leaves one honest question: replacing the load with a constant also lets the
compiler hoist it. So measure the real fix instead. Branch `perf/q4k-repack-8x8` (uncommitted, reverted)
kept `H = 4` batch halves live per 2-row pair, so the two weight broadcasts in the inner loop feed 8 dots
instead of 2 — 75% fewer `vpbroadcastd` per `vpdpbusd`, same bytes, same accumulation order, and
bit-identical to `q4k_tiled_band` (a `to_bits` comparison over a 96x768 tensor at B=64, passing before the
variant was removed).

The variant's own bench, both arms interleaved in one process, `taskset -c 2`:

| shape | base | 2 rows x 4 halves | ratio |
|---|---:|---:|---:|
| 8960x1536 x128, 8 copies | 129.3 ms / 218.0 GFLOPS | 135.3 / 208.4 | 0.956x |
| 1536x8960 x128 | 14.0 ms / 251.9 GFLOPS | 15.0 / 234.8 | 0.932x |

Slower. Fewer broadcasts is not the win: a codes `zmm` that serves 2 rows instead of 8 costs four times as
many 64-byte loads, and the two effects land in the same place. The constant-weight probe on a 0.25 GB
stream (`bench_no_weight_probe_streaming`, kept as a test-only probe) reads 541.0 -> 359.1 ms, 1.507x, but
that is an upper bound contaminated by hoisting; the number that transfers is 0.932-0.956x. Any repack
that keeps a per-dot broadcast — which every same-byte layout must, because the packed nibbles have to be
split per row before they can be lane-separated — inherits this result.

## 2026-11-23 — where the rest of the Q4_K time is: the epilogue

With the repack closed, the remaining question is what the 68% q4k phase spends outside `vpdpbusd`.
The per (row, sub-block) epilogue is six vector ops (`cvtepi32_ps`, two muls for `(acc * scale) * dx`,
one for `sumv * min`, a sub, an add into the f32 accumulator) plus two scalar broadcasts.

`cargo test --release -p vipera-backend-cpu --lib -- --ignored --nocapture bench_epilogue_probe`
(test-only probe: same dpbusd chain, epilogue folded to one convert and one add), `taskset -c 2`,
both arms interleaved in one process:

| shape | real | epilogue folded away | |
|---|---:|---:|---:|
| 8960x1536 x128, 8 copies | 129.7 ms / 217.2 GFLOPS | 102.6 / 274.8 | 1.265x |
| 1536x8960 x128 | 13.8 ms / 255.8 GFLOPS | 10.6 / 331.1 | 1.294x |

**The epilogue is 21-23% of the kernel**, about 15% of a prefill chunk. It is also irreducible while the
result stays bit-identical: every one of those four multiplies has to round exactly where it rounds now,
so the `fused_epi` form is the only cheaper shape (6 ops + 2 broadcasts becomes 4 + 2, a quarter of the
epilogue), and it changes the tokens. That matches the +8.6% / +12% kernel and -5.0% chunk measured for
it earlier: a third of the epilogue, not all of it. Any bigger win here is a numeric-policy decision with
an ADR and a quality comparison, not a kernel change.

The other two levers are closed by the same probe on the weight side: `bench_no_weight_probe_streaming`
gives 1.507x for removing load and broadcast, and the bit-identical re-nesting that removes 75% of the
broadcasts measures 0.932-0.956x, so the loads are not what the loop is waiting on.

## 2026-11-23 — Q6_K: the epilogue is smaller, and the unpack is not the problem

The same probe run on `q6k_matvec_tiled_range`. Per (row, 16-value group) its epilogue is four ops and one
broadcast over four `dpbusd`, a worse ratio than Q4_K's, so it looked like the bigger target. It is not.
`bench_q6k_epilogue_probe` (8960x1536 x16, 8 copies, both arms interleaved):

| | real | folded away | |
|---|---:|---:|---:|
| kernel | 23.4 ms / 3.9 GB/s | 19.9 / 4.5 | 1.176x |

**17.6% of the kernel.** The suspicion that the scalar 32-iteration, four-store weight unpack was the real
cost is also wrong: `bench_q6k_unpack_probe` skips it and gets 23.3 -> 22.2 ms, **1.048x**. The compiler
already vectorises that loop; what is left is the dpbusd chain itself.

So Q6_K has 22 points less epilogue than Q4_K, and reaching it needs the same numeric-policy decision
`fused_epi` already carries — worth folding into that ADR as a second switch (+1% of a chunk), not worth a
change of its own.

## 2026-11-23 — llama.cpp's Q4_K 8-row repack, ported and measured in-tree

The last open question from the repack work: the 320 B layout measured 2.08x slower because it kept a
per-dot broadcast. Upstream's `block_q4_Kx8` (`repack.h:48`, `make_block_q4_Kx8` in `repack.cpp:3177`)
is the version that removes the broadcast itself — eight rows interleaved every eight bytes, so one
`vbroadcastss` of an activation group feeds eight rows' `vpdpbusd`. That is the "optimisation
technology" the earlier attempts were missing, so it is ported rather than reasoned about:
`crates/vipera-backend-cpu/src/q4k8_lab.rs` (test-only, no production path touched) carries
`BlockQ4Kx8` (1152 B), `pack_q4k8`, `quantize_q8k` and both the AVX2 `gemv_q4k8` and the scalar
`gemv_q4k8_generic` reference, transcribed from `arch/x86/repack.cpp:1464` and `repack.cpp:958`.

Three checks pin the port before any timing:

- `q4k8_crafted_block_dots_256` — every nibble 1, every scale 1, every min 0, `d = 1`, activation all
  ones, so the answer is exactly 256 in both kernels. The random rows only prove the kernels agree;
  this one proves each scale, min and nibble lands where the kernel reads it.
- `q4k8_gemv_matches_the_generic_reference` — SIMD against the scalar reference of the same layout,
  under 1% per row.
- `q4k8_layout_matches_the_row_kernel_within_quantization` — the 8-row layout against the production
  row kernel it would replace.

`bench_q4k8_gemv_vs_row`, both arms sharing the row split decode's pool uses, `taskset -c 0-7`,
i5-11300H (4c/8t), 3 passes, best of the passes, 45 MB tensor (8960 rows x 35 blocks, past L3):

| threads | row kernel | 8-row gemv | ratio |
|---:|---:|---:|---:|
| 1 | 4.02 ms / 11.2 GB/s | 3.01 ms / 15.0 GB/s | **1.338x** |
| 2 | 2.10 / 21.5 | 1.65 / 27.4 | **1.273x** |
| 4 | 1.20 / 37.7 | 1.12 / 40.3 | 1.070x |
| 8 | 1.54 / 29.3 | 1.46 / 31.0 | 1.056x |

A second run on the same code read 1.252x / 1.273x / 1.058x / 1.003x for those four columns. The 7.7 MB
shapes (`8960x1536`, `1536x8960`) behave the same way: 1.24-1.40x at one thread, 1.07-1.15x at eight.

**The layout is worth 1.27x at two threads and nothing at eight.** Decode runs at `max_threads()`,
which is `available_parallelism()` — 8 here — and the 8-row kernel has already saturated the bus
(40.3 GB/s at four threads against the 35.7 GB/s the whole decode step sustains): at eight threads
the two kernels read the same 45 MB through the same bus and differ by 0.3-5.6%, inside run-to-run
noise. Single-threaded the win is real and instruction-shaped — one broadcast per eight rows instead
of one per dot, and the port reaches 15.0 GB/s though it uses 32-MAC `vpdpbusd` against the row
kernel's 64-MAC `vpdpbusd`, i.e. half the arithmetic density still wins a third of the time.

So the repack stays closed: it would need a second on-disk weight layout and a loader change to buy
~5% of the q4k phase — about 3% of a decode step — and only on machines where the pool is 1-2 threads.
The earlier number that made it look attractive (ik at 272 tok/s) is not this: at eight threads the
kernel is bus-bound, and no layout that keeps the same bytes changes the bus.

## 2026-11-23 — llama.cpp repack ON vs OFF on this machine (same commit, prefill)

Before porting the GEMM half of `block_q4_Kx8` (the 300-line shuffle kernel in
`arch/x86/repack.cpp:2042`, the part the layout was built for), the cheap gate: build llama.cpp
`a8f8294c4` twice from the same source, only `GGML_CPU_REPACK` flipped, and measure prefill on the
same model.

Machine/model: i5-11300H (4c/8t, Tiger Lake, AVX-512VNNI), `powersave`, Qwen2.5-1.5B Q4_K_M,
`llama-bench -p 128,512,1024 -n 0 -t 8 -ngl 0 -r 3`, `taskset -c 0-7`.

| prompt | REPACK ON | REPACK OFF | ON / OFF |
|---|---:|---:|---:|
| pp128 | 204.53 ± 0.32 tok/s | 247.45 ± 1.80 tok/s | 0.826x |
| pp512 | 200.47 ± 1.53 tok/s | 270.29 ± 0.52 tok/s | 0.742x |
| pp1024 | 189.66 ± 0.51 tok/s | 254.86 ± 1.66 tok/s | 0.744x |

**Repack is 26-35% slower on this box.** The "optimal technology" in llama.cpp's repack is not optimal
here: the GEMM wins on machines where the shuffle kernel pays off, but on this i5-11300H the
non-repacked path is the fast one (270 tok/s at pp512, which matches the `ik` number that made the
repack look attractive earlier). Together with the gemv result above (1.27x at 1-2 threads, ~1.0x at 8),
this closes the repack direction for this machine: do not port the GEMM half, do not add the on-disk
layout, keep the lab as evidence.

## 2026-11-23 — why the repack cannot help vipera.rs: the weight feed is already one uop

The repack's whole idea is one weight load serving several rows. The disassembly of the shipping
prefill band (`q4k_matvec_tiled_range`, B=10 instantiation, `cargo test --release -p
vipera-backend-cpu --lib`, symbol `_RINvNtCs8O2dszLoaR1_18vipera_backend_cpu4simd
22q4k_matvec_tiled_rangeKj10_EB4_`) shows the kernel already gets that for free from the ISA:

```
vpbroadcastd -0x71c(%r8,%rcx,8),%zmm8     # one 4-byte weight word, straight from memory
vpdpbusd     %zmm18,%zmm8,%zmm15          # 4 values x 16 activation columns = 64 MAC
vpbroadcastd -0x61c(%r8,%rcx,8),%zmm8
vpdpbusd     %zmm18,%zmm8,%zmm14
...
```

`vpbroadcastd` with a memory operand is one uop: the load and the broadcast are the same
instruction, and the activation codes (`%zmm18`) are loaded once per four-value group and reused by
all eight rows. So one (row, group) costs **1 broadcast + 1 dpbusd = 2 uops for 64 MAC**, and a full
iteration (8 rows x 8 groups x 8 sub-blocks) is 9 memory uops + 8 `dpbusd` per 512 MAC, i.e. ~30
MAC/uop with no shuffles anywhere.

The interleaved layout has to do *more* than that: the eight rows' words are contiguous, so one
64-byte load can fetch them, but each row still needs its own 16-lane broadcast, which now costs a
lane extraction (`vpermd`/`vshufi32x4`/`vextracti32x4` + broadcast) instead of a memory-source
broadcast. That is exactly the trade llama.cpp's GEMM makes — 24 blends and permutes per sub-block
(`arch/x86/repack.cpp:2130-2200`) — and it is why `GGML_CPU_REPACK=ON` measures 0.74x of `OFF` here.

So the port is done in the sense that matters: the technology (one feed serving many rows) is present,
in the cheaper form the hardware offers, and the kernel is at 2 uops per 64 MAC. What is left of the
prefill gap is not the weight feed — it is the 21-23% epilogue (ADR-003) and the dpbusd chain itself.

## 2026-11-23 — single-thread prefill gap: phase attribution, and no llama.cpp kernel left to port

The 1.31x single-thread prefill gap (67.0 vs 87.53 tok/s, see above) was split into phases instead of
being read off the total. Everything below is one core, `taskset -c 2`, box idle.

**Clock first.** `/proc/cpuinfo` sampled every 0.6 s during a pinned single-core run of each engine:
median 4000 MHz for vipera, 4000 MHz for `llama-bench`. Both sit at the same 4.0 GHz, so the gap is
not an AVX-512 licence downclock.

**llama.cpp's dot is the narrow one.** In `build-ab-off` (REPACK=OFF), `ggml_vec_dot_q4_K_q8_K` at
`0x12a2f0` contains **zero `zmm` operands** and 26 `vpmaddubsw` — it is the AVX2 256-bit branch, one
dot per (row, token), `nrc == 1`. Per 64 MAC it issues *more* instructions than the vipera band's
`vpbroadcastd` + `vpdpbusd` pair. There is no wider or cheaper dot kernel in the fork to port; the
repack GEMM was the only candidate and it is 0.74x here.

**Where the time goes** (`VIPERA_PROFILE_STEP=1 VIPERA_THREADS=1`, prefill chunks of 128 tokens,
stable across chunks — e.g. `1409.77 ms: q4k 1113.13 (79%) q6k 224.50 (16%) attention 62.19 (4%)`):

| phase | share of chunk | GFLOPS |
|---|---:|---:|
| q4k | 79% | 202 |
| q6k | 16% | 179 |
| attention | 4% | — |
| whole prefill (n=128, 1785.8 ms) | 100% | 188 |
| llama.cpp whole prefill (87.53 tok/s) | — | 229 |

The phase rates use the model's real tensor mix, read from the GGUF header: Q4_K 1.345 G params
(756.8 MB, of which `token_embd` 233.4 M is a lookup and is not a matmul), Q6_K 431.6 M (of which
`output.weight` 233.4 M runs on one position per chunk and 14 `ffn_down` tensors, 198.2 M, run on all
of them). That is 2.62 GFLOP per token at this batch width.

**The kernel is not the loss.** `bench_prefill_band_gflops` (16384x1536 Q4_K, one core, three passes,
best) runs the shipping path in isolation:

| arm | ms | GFLOPS |
|---|---:|---:|
| tiled band B=128 (prefill width) | 29.50 | 218.4 |
| tiled band B=16 (tile minimum) | 5.39 | 149.3 |
| row kernel, 128 separate B=1 calls | 160.00 | 40.3 |

The engine's q4k phase (202) is 93% of what the same kernel does alone (218), so per-call plumbing
costs 7% of that phase. B=128 — the width `run_positions` already feeds through `run_batch_n::<128>`
— is the best of the three by a wide margin.

**The gap is the same at B=1.** Decode, one core: llama.cpp 14.54 ± 0.05 tok/s (`llama-bench -p 0
-n 32 -t 1`), vipera 10.8 (92.4 ms/step) — 1.34x, the same ratio as prefill's 1.32x. A chunk-structure
or batching explanation would have to vanish at B=1; it does not, so the difference is per-MAC and
per-byte inside the quantized kernels, not in how positions are grouped.

**What is left, priced.** Of the q4k phase, 21-23% is the scale/min epilogue (ADR-003; fusing it in the
engine is worth 1.094x on the chunk, measured, at -0.094% NLL). Of the q6k phase, 17.6% is the same
epilogue, which is 2.8% of a chunk — under the 3% gate. Everything else measured here is at parity or
better with the fork's own kernel, which leaves the epilogue decision as the only lever above the gate.

## 2026-11-23 — eight threads: the q4k phase is the kernel, not the pool

Every prefill number in the entries above was taken at one thread, so the 8-thread gap (vipera 207.6 vs
ik 268.7 tok/s at pp512) could still have been a chunking or pool effect. It is not: the phase
attribution at eight threads lands on the same per-core rate as the isolated kernel.

`VIPERA_PROFILE_STEP=1 taskset -c 0-7`, Qwen2.5-1.5B Q4_K_M, pp512 (128-token chunks):

| | |
|---|---:|
| pp512 chunked | 2465.8 ms / **207.6 tok/s** |
| chunk 10 | 458.53 ms |
| q4k | 339.37 ms (**74%**) |
| q6k | 78.57 ms (17%) |
| attention | 29.50 ms (6%) |
| rope / kv_write / elem / rest | 3.42 / 2.77 / 2.58 / 1.89 ms |

At 128 tokens a chunk multiplies 1.1116 G Q4_K matmul parameters (1.345 G minus the `token_embd`
lookup) by two FLOPs, i.e. 284.6 GFLOP, so the q4k phase runs at **838.7 GFLOPS = 209.7 GFLOPS per
physical core**. The same kernel alone on one core measures 218.4 (`bench_prefill_band_gflops`), so the
8-thread path is at **96% of its own kernel**; the 1T → 8T scaling is 202 → 209.7 per core, **4.15x on
four physical cores**. Both numbers say the pool, the chunk width, and the per-call plumbing are not
where the remaining 1.29x lives: a faster Q4_K kernel on one core is the only thing that moves it.

Two pricing consequences, used by `docs/design/repack-port-plan.md`: the epilogue is 21-23% of that
kernel (ADR-003, probe `NO_EPI`) and q4k is 74% of a chunk, so the whole epilogue ceiling is
**+6..11% chunk**, not the +15% the earlier idea sheet assumed; and the weight-load probe
(`NO_WEIGHT`, +29% / +56% on 8960x1536 and 1536x8960) overlaps with it rather than adding to it.

## 2026-11-23 — a per-256 activation scale is worth 1.24-1.36x on the band, and costs 0.3-0.7% NLL

The port analysis (`docs/design/repack-port-plan.md`) identified ik_llama.cpp's float-cheap epilogue as
the last big prize, and then found that our activation cannot use it: `QuantizedX` carries **one scale
per 32 values**, so `y_d` changes inside every 256-value block and the scale cannot be hoisted out of
the per-sub-block loop. `block_q8_K` in llama.cpp and ik carries **one scale per 256**, which is exactly
what lets them apply the weight scale in `i32` and pay one convert plus one multiply-add per block.

Two measurements price the trade-off without writing the kernel.

**Kernel ceiling.** A test-only probe (`PER_BLOCK_EPI_PROBE`, `bench_per_block_epilogue_probe`) keeps
the same `dpbusd` chain and folds the epilogue into one convert and one multiply-add per (row, block),
the shape a per-256 activation permits. One core, B=128, best of 5, two runs:

| shape | real | one op/block | gain |
|---|---|---:|---:|
| 8960x1536, 8 copies | 152.8 / 151.7 GFLOPS | 189.5 / 194.5 | **1.24x / 1.28x** |
| 1536x8960 | 168.8 / 168.9 GFLOPS | 221.9 / 229.1 | **1.31x / 1.36x** |

That matches the `NO_EPI` ceiling (21-23% of the kernel), so the restructured epilogue recovers
essentially all of it; the integer multiply per sub-block that replaces the float one costs nothing
measurable. With q4k at 74% of a chunk this is **~+14..20% chunk at 8 threads**, the largest single win
left on the table.

**Quality cost.** Coarsening the activation scale only (codes and kernels untouched: one scale per
group, repeated across the per-32 slots so every kernel stays correct) and scoring four texts with
`vipera score --ctx 5200`, one core, mean NLL over ~12k tokens:

| text | tokens | per-32 (today) | per-128 | per-256 |
|---|---:|---:|---:|---:|
| ADR-002 | 3706 | 3.0575 | 3.0675 (+0.33%) | 3.0750 (+0.57%) |
| ADR-003 | 4740 | 2.9402 | — | 2.9540 (+0.47%) |
| ADR-004 | 2994 | 2.8721 | 2.8873 (+0.53%) | 2.8849 (+0.45%) |
| CONTRIBUTING | 683 | 2.9491 | 2.9607 (+0.39%) | 2.9694 (+0.69%) |

Every text gets worse, in one direction, by 0.013-0.020 nats — four to seven times ADR-003's stated
resolution of 0.003 nats, and per-128 is not reliably gentler than per-256 (ADR-004 prefers 256), so
there is no cheap middle rung. Perplexity moves 17.67 → 17.90 on ADR-004.

Decision this hands to the owner, not to a perf PR: **+14..20% prefill for +0.3..0.7% NLL on every text**.
ADR-003 accepted a change only when no text moved more than 0.003 nats; this is 4-7x that, so it needs
an ADR of its own (numbering: ADR-005, since ADR-004 is the attention q-block default) and the owner's
call on whether prefill-only coarser activations — decode keeps per-32 either way — are acceptable.
The kernel side is ready to implement: `docs/design/repack-port-plan.md`, W-1.

## Phase 1b: 8x8 repack, wired into the decode row path — 2026-11-23

**Question:** does llama.cpp's repack layout (`block_q4_Kx8` + `ggml_gemv_q4_K_8x8_q8_K`) beat the row
kernel on this machine, on the shapes the engine actually runs?

**Lab measurement (`bench_q4k8_gemv_vs_row`, 2026-11-23):**

```
q4k8 8960x1536 t=1: row 0.77 ms (10.0 GB/s) | 8x8 0.56 ms (13.9 GB/s) | 1.380x
q4k8 8960x1536 t=8: row 0.33 ms (23.2 GB/s) | 8x8 0.32 ms (24.0 GB/s) | 1.035x
q4k8 1536x8960 t=8: row 0.68 ms (11.4 GB/s) | 8x8 0.41 ms (19.0 GB/s) | 1.668x
prefill band 16384x1536 B=128: 50.39 ms  127.8 GFLOPS
```

**Wired into the engine:** `fill_rows_q4k8` (quant.rs) — packs 8 rows per call, `quantize_q8k` (lab
port), `gemv_q4k8` (the lab kernel ported into `simd.rs`); `VIPERA_Q4K8` is **off by default**
(ADR-006), `=1` turns it on. Parity: `q4k8_wire_matches_lab_kernel_within_tolerance` — the wired
kernel matches `q4k8_lab::gemv_q4k8_generic` within `1e-3 + 1e-4·|want|`.

**Decode, `bench.sh` median (8T, Qwen2.5-1.5B-Q4_K_M, i5-11300H):**

| Metric | B0 (2026-11-23) | After (2026-11-23) | delta |
|---|---|---|---|
| step | 53.47 ms | 34.85 ms | −34.8% |
| decode tok/s | 18.7 | 28.7 | +53% |
| decode GB/s | 18.3 | 28.1 | +53% |
| q4k matvec | 33.09 ms | 21.58 ms | −34.8% |
| q6k matvec | 19.35 ms | 12.42 ms | −35.8% |

**That table is NOT usable as evidence for the repack** (added 2026-11-24): the two columns are two
different sessions, not a paired measurement, and `q6k matvec` "improved" by −35.8% while this change
touches only Q4_K — a phase whose kernel did not change cannot really improve by 35.8%, so the two
sessions ran under different conditions and the "−34.8% step" cannot be attributed to the repack. The
paired number was never run. The only number that stands is the lab one
(`bench_q4k8_gemv_vs_row`): 1.338x / 1.273x / 1.070x / **1.056x** at 1/2/4/8 threads — i.e. 1.06x at 8
threads, which is #66's conclusion and below the 3% chunk gate.

**What that means:** `repack-port-plan.md` §5 (2026-11-22) lists "do not do M1: 8x8 decode is bus-bound —
8-row gemv is 1.06x at 8 threads", and that remains the correct conclusion. The `VIPERA_Q4K8` switch
keeps the ported path but stays off by default until either (a) a paired measurement shows ≥3%
chunk/step, or (b) ADR-005 accepts per-256 activations — because `block_q8_K` changes the activation
granularity from one scale per 32 values to one per 256, an output change on every prompt. Details and
reopening conditions: `docs/design/ADR-006-q4k8-repack-default.md`.

The numerics change that came with it (2026-11-24): the 8-row group is now formed on the **absolute**
row index, and the batch path uses the same kernel for every width below `TILE_MIN_BATCH`, so a row no
longer depends on how threads are split — `a_pooled_matvec_matches_the_spawned_one` and
`a_batched_step_matches_every_sequence_run_alone` are green on both switch arms (run with `--lib`; the
`batch.rs` test needs a model and could not be re-run because the working tree at the time had W-1 in
progress).

## Phase W-1a: band activation with one scale per 256 (`VIPERA_TILED_A`, off by default) — 2026-11-24

**Price (plan `repack-port-plan.md` W-1a):** the band changes numerics (activation granularity), so it
is priced by NLL gates; on speed, the band's instruction stream is unchanged (the band reads
`dxv`/`sumv` exactly as before — only the VALUES in `dxs`/`sumt` change), and the builder grows
slightly — so an 8T chunk should be ≈ baseline.

**Wired into the engine:**
- `TiledActivation` (quant.rs): per entry × 256-block: `scale = max|x|/127`, `codes =
  round(x/scale)` (the `QuantizedX::quantize_group` definition at granularity 256), `bsums[j] = Σ raw
  x` over `[16j, 16j+16)` (the min term). **Fixed during the work:** `bsums` started as i16
  (`as i16` truncates — caught by a W1A-vs-batch test: diff 6.88 instead of ~2.6) — changed to f32.
- The band itself is unchanged: `main = acc × d×scale_s × dxv` — for W1A `dxv` is the per-256 scale
  (the same value for every sub-block of the block); `minterm = sumv × min_f` — for W1A `sumv` is
  `bsums[b*16+2s] + bsums[b*16+2s+1]` (sub-block s of the band ↔ the block's two 16-groups).
- `q4k_matvec_tiled_range_a` + `try_q4k_matvec_tiled_range_a` (simd.rs) — the old band
  `q4k_matvec_tiled_range` was refactored into the shared worker `q4k_tiled_matvec_worker`.

**Parity:** `q4k_tiled_range_a_matches_batch_within_tolerance` (simd.rs) — W1A against the batch row
kernel on the same shape; tolerance `2.0 + 0.2·|want|` — observed max diff 2.63 (W1A vs batch).

**8T chunk (`bench.sh` median of 5 pairs, VIPERA_TILED_A=1, 8T, B7 baseline 33.83 ms):**
- step: **34.72 ms (+2.6%**, inside the machine's ±3%, the band being ≈ unchanged by design).
- q4k: 21.57 ms, q6k: 12.41 ms.
- Extra W1A-path cost: `TiledActivation::new` (a quantizer per product — equivalent to the old
  `QuantizedX::new` + `x_sums`) — neutral within measurement resolution.

**Not run:** the lab band bench `bench_prefill_band_gflops` (the lab kernel is the per-32 path — W1A
never touches the lab — and the test build was broken by the missing `decode_ab.rs`; the user was asked
and the declaration kept, reported at the start of the run). The 6-text NLL set (ADR-003 ±0.5%) — it
needs the engine — not run.

**Owner decision:** stays OFF by default (numerics change → ADR-005); the `VIPERA_TILED_A` switch
exists so it can be flipped once that decision is made.

## H1: tile-GEMM attention path (`VIPERA_ATTN_GEMM`, `attend_rows_shared`) — 2026-11-24

**Giá (hypothesis):** `H1: VIPERA_ATTN_GEMM=1 recovers ≥3% of the chunk set at ~3.7k without a
decode regression. Rejection test: paired generate runs, switch off (env unset) vs on (`=1`),
median PROFILE chunk ms, generated text must be identical.`

**Change:** no new code — the path already exists and stays off by default per model.rs:3526-3541;
H1 measures it to push the decision along, without changing the default.

**Measurement (paired, `/tmp/opencode/attn_pair.sh 3690 5`, prompt_len 3690, `--max-tokens 1 --temperature 0`):**

| Batch | off (median) | on (median) | delta |
|---|---|---|---|
| 1 | 908.49 ms | 787.33 ms | −13.3% |
| 2 | 944.14 ms | 777.67 ms | −17.6% |
| **combined median** | **926.3 ms** | **782.5 ms** | **−15.5%** |

Outputs: diff empty (both arms print the same text) — recorded 2026-11-24.

**Prefill, long prompt (`scripts/bench-4k.sh`, prompt ~4001):** off 25.47 s (157.1 tok/s) vs
on 23.06 s (173.5 tok/s) → **+10.4%**. Attention is 15.4% of the chunk (the tile takes 1.6pp off it
when on).

**Decode (`bench.sh --json`, short prompt):** off step 38.38 ms / 26.1 tok/s (q4k 23.53, q6k 13.93)
vs on step 39.79 ms / 25.1 tok/s (q4k 24.28, q6k 14.31) → **+3.7% on the step**, inside noise.

**Gates:**
- Codegen: `objdump_gate.py target/release/libvipera_backend_cpu.rlib <mangled attend_rows_shared>` →
  `GATE: PASS` (zmm=0, no vector traffic to/from stack).
- B6 parity: `cargo test -p vipera-backend-cpu --lib` → 96 passed, 0 failed
  (`shared_kv_chunk/shared_window/shared_group` parity tests).


**Result:** **KEEP** (over the 3% threshold, at both batch sizes, magnitude in line with PR #65, and the
older -13% figure was real too). Note: model.rs:3537-3541 warns that it "flips a greedy token" on one
real prompt — the probe measured identical text on every arm, so that alone does not block the decision.

## H2: RefineKV port (`VIPERA_KV_REFINEKV`, `attention_streaming_heads`) — 2026-11-24

**Price (hypothesis, `/tmp/opencode/refinekv_h2.md`):** per head, top-N by score, with an automatic
budget `min(positions, max(32, positions/4))`. Threshold: attention phase ≤ −3% paired, decode step
within the +3% noise band.

**Change (`crates/vipera-backend-cpu/src/model.rs`):** pick the top-N per head after pass 1 (the
scores already exist), zero out the rest inside softmax, have pass 2 skip the positions that were not
picked (`refinekv_mask`), and drop the decode V-row when no head picked it. Switch off by default,
`VIPERA_KV_REFINEKV=1` turns it on, `VIPERA_KV_REFINEKV_N` overrides N.

**Measurement (`/tmp/opencode/decode_pair.sh`, 10 alternating runs, ctx 4096, `generate`
PROFILE decode lines; this machine was very noisy that day, ±3–4x between runs):**

| Arm | decode step median | attention median |
|---|---|---|
| off (default) | 38.60 ms | 3.57 ms |
| on (N auto = 1024) | 39.11 ms | 3.65 ms |
| off (re-run) | 133.82 ms | 13.35 ms |
| on (N auto) | 131.47 ms | 14.17 ms |
| on (N=64) | 143.25 ms | 18.37 ms |

**Verdict: NEUTRAL** — attention +1–2% inside noise; decode step ±1–9% (noise). Two other variants were
tried inside the noise: the selection costs as much as it saves here, and there is no "clear win" like H1
(13%/15%). The pass-2 saving is smaller than the cost of selection + mask scan + V-decode over almost the
whole history (for 10% of it by the auto-N design).

**Other variants raised, then dropped:** raise the budget to 150% on this machine, or drop early (an
early exit from pass 2). Do not invest more here.

**Gates:** codegen PASS; lib tests 96 passed 0 failed (switch off by default). With the switch on, 6
parity tests fail (expected — refinement is lossy by design, like `attention_window`).

## H3: DisSparse port (`VIPERA_PREFILL_SPARSE`, `attend_rows_sparse`) — 2026-11-24

**Price (hypothesis, `/tmp/opencode/h3_notes.md`):** top-N per query entry, budget
`min(positions, 128)`; threshold: prefill Δ ≥ +3% paired, decode step within ±3%.

**Change (`crates/vipera-backend-cpu/src/model.rs`):** `attend_rows_sparse` — pass 1 scores all
history per head (`dot_f16_f32`), `top_n_by_score`; pass 2 runs softmax + an `axpy_f32` V-sum over
the selected rows only. Switch off by default (`VIPERA_PREFILL_SPARSE=1` turns it on,
`VIPERA_PREFILL_SPARSE_N` overrides N).

**Measurement (`scripts/bench-4k.sh`, off vs on, alternating, on a machine as noisy as H2's —
one off run read ≈ 52 tok/s, another off run ≈ 146, and the state that produced the "on" runs cannot
explain it — the same mixed numbers H2 saw that day):**

| Arm | prefill | decode | attn |
|---|---|---|---|
| off #1 (p1) | 24.24 s (165.0 t/s) | 72.5 ms | 21.9 ms |
| off #2 (p2) | 27.43 s (145.9 t/s) | 85.0 ms | 33.8 ms |
| on #1 (p1) | 76.90 s (52.0 t/s) | 166.8 ms | 117.2 ms |
| on #2 | did not finish (one chunk) | | |

**Verdict: NEUTRAL / no evidence for +3%** — the off numbers moved as much as H2's did on the same
day, so this does not merge. Action taken: ship nothing further; per skill §4b, wait for a stable
machine (re-run when it is quieter), and drop it if it is rejected then.

**Gates (current):** codegen `attend_entries` GATE PASS; lib tests 96 passed 0 failed (switch off by
default).

**Rollback cost:** `attend_rows_sparse` is self-contained, so rollback is deleting two functions and
two call-site lines; no other path's default changes.

## H4: TriAttention phase-1 — fused prefill skip (`VIPERA_TRIATTENTION`) — 2026-11-24

**Price (`/tmp/opencode/triattention_h4.md`):** skip prefill QK tiles whose max score is below
`VIPERA_TRIATTENTION_THRESHOLD` (default 1e-2) inside `attend_rows_shared`.

**Change (`crates/vipera-backend-cpu/src/model.rs`):** `triattention_enabled` /
`triattention_threshold`; skip inside `attend_rows_shared` after the score GEMM; a `d[at] == 0.0`
guard in the epilogue. Switch off by default.

**Measurement:** this one was still being measured — the machine was throttled that day, with off
runs anywhere from 68 to 165 tok/s, so no win can be separated out. **Status: not finished, no
verdict.** H4 can be re-run when the machine is stable; to measure a "pure skip", set
`VIPERA_TRIATTENTION_THRESHOLD=0` (unconditional skip).

## Prefill re-measured, 128 / 512 / 1024 / 4096, against llama.cpp — 2026-11-24

**Why:** the README table of 2026-11-15 claimed llama.cpp was ahead at every prompt length (3–4% at
128 tokens, 20–21% at 4096). Re-measured on the machine above, same model (`qwen2.5-1.5b-instruct-q4_k_m.gguf`),
llama.cpp `e574a17` (build 466), `VIPERA_THREADS=8` and `-t 8`, f16 KV, default switches.

**Method.** The prompt is exactly `N` tokens: `"the" + " the" × (N−1)`, counted with
`vipera tokenize --json` before running (128/512/1024/4096 all exact). Prefill time is the sum of the
`PROFILE chunk` lines — the engine's own 128-token chunks — and `tok/s = N / that`:

```bash
VIPERA_THREADS=8 VIPERA_PROFILE_STEP=1 ./target/release/vipera generate \
  ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --prompt "$(python3 -c 'print("the"+" the"*4095)')" --max-tokens 1 --ctx 4096 --temperature 0
llama-bench -m ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf -p N -n 0 -r 3 -t 8
```

Four rounds per length, the order alternating (vipera first on odd rounds, llama.cpp first on even),
median reported with the range. A prose prompt (`"The quick brown fox…" × 410`, 4101 tokens) was
measured once as a check that the repeated-token prompt is not doing the work for the engine:
vipera 160.15 tok/s, llama.cpp 157.41 tok/s at `-p 4101`, same ordering as below.

| prompt tokens | vipera tok/s (range) | llama.cpp tok/s (range) | vipera / llama.cpp |
|---|---:|---:|---:|
| 128 | 225.9 (224.9–227.4) | 217.6 (215.4–221.3) | 1.04 |
| 512 | 209.8 (206.5–213.3) | 209.9 (208.5–212.3) | 1.00 |
| 1024 | 197.6 (196.3–201.1) | 197.7 (195.7–198.4) | 1.00 |
| 4096 | 162.4 (160.0–173.6) | 157.2 (156.0–157.9) | 1.03 |

**Correction 2026-11-24 (later):** the vipera numbers in this table sum the running average of the
`PROFILE` lines and are therefore ~11% high; see "Prefill/decode wall-clock against llama.cpp, same
session" below.

**Verdict (the old one, withdrawn): prefill is level with llama.cpp to +4%, not 20–21% behind.** The old 4096 figure is not
reproduced; the ratio, not the absolute tok/s, is the row that settles it.

**Machine state is the caveat.** An earlier sweep one hour before this one measured llama.cpp at
178.8 tok/s on `pp128` and vipera at 194.8, against 217.6 / 225.9 here — the same binaries, the same
commands, ~18% apart. That is the throttled state the H2–H4 sections describe, and it is why only
the within-sweep ratios are quoted and the earlier sweep is not a ledger row. Do not compare a
number from this table with a number from a table measured on a different day without re-running
both arms.

**Not attribution.** This section does not separate which change closed the gap: no single lever was
switched off against it. `VIPERA_ATTN_GEMM` (H1) is default off and therefore not the cause; the
candidates are defaults that landed between the 2026-11-15 table and today. A lever claim needs its
own A/B, in one process, per the recipe above.

**Harness check, same day.** `prefill_vs_decode` (backend called directly, whole prompt in one
`ForwardContext`) measured 218.6 tok/s at n=128 and 205.9 at n=512; `prefill_long_prompt` measured
192.8 at 1024 and **132.8 at 4096**. The 4096 number is the harness, not the engine: one 4096-token
context is slower than 32 chunks of 128 on this machine, which is why the engine-level command above
is the one quoted. Keep quoting the CLI for end-to-end prefill and the harness for kernel changes.


## RoPE scaling (linear, YaRN) from GGUF metadata — 2026-11-24

**Price:** no speed price — this is a long-context feature, not an optimisation. The only condition is
that a model which does not declare `rope.scaling.*` must take a path **bit-identical** to the old one.

**Change (`crates/vipera-backend-cpu/src/model.rs`):** `RopeScaling` (`none`/`linear`/`yarn`) read from
`{arch}.rope.scaling.{type,factor,original_context_length,attn_factor,yarn_beta_fast,yarn_beta_slow}`,
with llama.cpp's defaults (`original_context_length` falls back to `context_length`, `beta_fast = 32`,
`beta_slow = 1`, `attn_factor = 1`). The formula follows ggml's `rope_yarn` and
`ggml_rope_yarn_corr_dims`. Unknown types (for example `longrope`) are rejected by name rather than
rotated by the wrong angle; `factor <= 0` is rejected too. `RopeAngles::scaled` builds the table once
per position as before, and `RopeScaling::NONE` takes exactly the old expression. The GPU backend
rejects a model that declares scaling (it only has the plain table).

**Tests (`cargo test -p vipera-backend-cpu --lib`, 96 -> 100 passed):**
- `rope_without_scaling_is_bit_identical_to_the_original_table` — `to_bits` equal to the old expression.
- `yarn_correction_range_matches_the_published_llama2_values` — (20, 46) for head 128, base 10000, 4096.
- `linear_and_yarn_scaling_follow_the_ggml_formula` — against an independent f64 transcription, four
  configurations.
- `yarn_keeps_fast_pairs_interpolates_slow_ones_and_scales_the_magnitude`.

**Gate:** `scripts/gate.sh fmt lint test` green.

### Logits against llama.cpp — same day

**Reference file, reproducible:** Qwen2.5-1.5B Q4_K_M plus three metadata keys, with no weight touched
(tensor offsets are relative to the start of the data section, so inserting metadata only shifts where
it begins):

```bash
scripts/gguf_set_metadata.py ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  /tmp/qwen2.5-1.5b-yarn.gguf \
  qwen2.rope.scaling.type=str:yarn qwen2.rope.scaling.factor=f32:4.0 \
  qwen2.rope.scaling.original_context_length=u32:32768
# 1117320736 -> 1117320896 bytes, +3 keys; re-running produces a byte-identical file
```

llama.cpp `e574a17` (build 466) reads that same file and prints `rope scaling = yarn`, `freq_scale_train
= 0.25`, `n_ctx_orig_yarn = 32768` — both sides apply the same transform, so neither is ignoring the
metadata.

**Command:** `scripts/logits-dump.sh <file> <ids...>` for the top-16 logits of the last position (the
dumper now sets `n_ctx`/`n_batch` from the sequence length and prints `arch`), then

```bash
VIPERA_TEST_MODEL=/tmp/qwen2.5-1.5b-yarn.gguf VIPERA_REFERENCE_LOGITS=/tmp/yarn-logits.json \
  cargo test -p vipera-backend-cpu --release --test logits_reference -- --ignored scaled --nocapture
```

| sequence | argmax | max top-16 deviation | non-scaling model, same sequence |
|---|---:|---:|---:|
| 64 tokens | same (34208) | **0.357** | 0.333 |
| 6001 tokens | same (576) | **0.566** | 0.194 |

**Reading the numbers:** the argmax is the same and the top-8 are all present at both lengths, so the
ramp and the magnitude factor are right — a wrong ramp, or a missing `1 + 0.1·ln(factor)`, would change
the argmax rather than shift it by 0.3. The extra deviation against the control is table structure:
llama.cpp multiplies `theta_scale` incrementally per pair, vipera raises the base per pair; at position
6000, pair 6, the two differ by **6.7e-4 rad**, which is then amplified by `mscale = 1.1386`
(q·k ×1.30) through 28 layers. The test therefore keeps 0.3 for qwen3 and uses a separate 0.75
threshold for a scaling model at long context, the value recorded next to the test.

**GPU:** `generate --backend cuda` rejects both `yarn` and `longrope` on the GTX 1650 with a message
that names the rule; a model that declares no scaling still runs and produces the same continuation as
the CPU.

**Not verified:** this is still YaRN metadata attached to a model trained at 32768 positions, not a model
trained or converted with real YaRN, so there is no perplexity conclusion at long context; that needs a
native YaRN GGUF and `scripts/logits-dump.sh` run at that length.

## Dispatch levels and the fallback ceiling (portability on a CPU without VNNI) — 2026-11-24

**Question:** how far does the engine's "works on different hardware" claim actually go? This machine
has AVX-512 VNNI, so the fast path always runs; what is needed is what a machine without it pays, and
whether that price is the *tiled layout* or the *vector width*.

**Method.** Whole-process wall clock minus the model-load constant measured separately (`--prompt "Hi"
--max-tokens 1`): **0.56 s**, the same on both arms. Prefill 512/4096 tokens (repeated `" the"`), greedy,
`--max-tokens 1`, `VIPERA_THREADS=8`, `--ctx 4096`; decode = `(wall_64 − 0.56)/63`. The sweep alternates
direction, two runs per arm, and every arm runs on the **same binary** (see "Measurement lesson": the
first two versions of this section measured the wrong binary).

| level | flags | prefill 512 | prefill 4096 | decode |
|---|---|---:|---:|---:|
| `avx512-vnni` (tiled + dpbusd zmm) | — | **204.8** tok/s (3.05/3.08 s) | **142.6** tok/s (29.02/29.55 s) | **31.0** tok/s (32.2 ms/step) |
| `vnni256` (row kernel, dpbusd ymm) | `VIPERA_TILED=0` | — | 44.9 tok/s (91.80 s) | — |
| `avx2` + 256-bit band (default) | `VIPERA_NO_VNNI=1` | **92.6** tok/s (6.08/6.09 s) | **79.5** tok/s (51.37/54.77 s) | 21.0 tok/s (47.5 ms/step) |
| `avx2` kernel hàng | `VIPERA_NO_VNNI=1 VIPERA_TILED=0` | 31.6 tok/s (16.80/16.68 s) | 30.0 tok/s (137.00 s) | 21.0 tok/s |

Ratios (once the 256-bit band exists, last section of this file): prefill **2.21×** at 512 and **1.82×**
at 4096; decode **1.47×** (−32%). Before the band, the AVX2 arm was 6.3×/4.9×; the band cuts 2.9×/2.7×
against the row kernel. Dropping the tile (still with 256-bit VNNI) loses **3.2×** against the zmm path —
that is the width+columns part, and the rest of the old gap is the layout the band filled in.

**Reading the numbers:** more than half the prefill gap on a non-VNNI machine is the **tiled layout**
(one weight unpack serving 16 activations), not the 512-bit width — so if you port anything, port the
layout. Decode loses only 32% because a batch of one never goes through the tile; prefill is where it
hurts. 512 beats 4096 on both arms (204.8 vs 142.6): attention grows with depth, matching the prefill
section above.

### Kept lever: narrow chunk only on the non-VNNI arm (9%, `prefill_chunk`)

The row kernel reads activations for **every row** with a working set of `chunk × 288` bytes (256 codes
+ 8 scales): 36 KB at chunk 128, past the 32 KB L1D; 9 KB at chunk 32. Measured in one binary with
`VIPERA_PREFILL_CHUNK` (new), alternating sweep:

| arm | chunk 128 | chunk 32 | ratio |
|---|---:|---:|---:|
| `avx512-vnni`, 4096 | 30.58 / 30.66 s | 35.13 s | **+14.9% (worse)** |
| `avx2`, 4096 | 155.18 / 152.66 s | 139.55 / 140.17 s | **−9.1%** |
| `avx2`, 512 | 18.05 / 18.06 s | 16.33 / 16.50 s | **−9.1%** |

So `prefill_chunk()` keeps `MAX_BATCH` (128) when the tile is available and uses 32 when it is not;
`VIPERA_PREFILL_CHUNK` overrides it for A/B. Bit-identity: 8 greedy tokens from a 530-token prompt give
the **same md5** at chunk 32 and chunk 128 on the AVX2 arm (`4862c0fc…`), because a chunk only splits
positions and does not change what is computed per row. The VNNI arm does **not** change its numbers.

**Determinism — same prompt, different level:** a short prompt (10 tokens), 32 greedy tokens:
byte-identical between `avx512-vnni` and `avx2`. A 530-token prompt: diverges on the very first token,
because prefill sums in a different order (`q4k_tiled_matvec_worker`: deviation ≤ `1e-3 + 1e-4·|ref|`),
enough to flip a near-tie. So "deterministic" is only promised within *one* dispatch level on *one*
machine.

### Measurement lesson — `PROFILE` prints a running average, and the binary must be the one under test

The first two versions of this section had wrong numbers, both because of how they were measured, not
because of the engine:

1. **Summing `PROFILE ... N X ms` lines.** `X` is the average of N passes (`finish_pass` divides by
   `steps`), not the time of each pass; when one chunk is split across several `run_batch` calls the
   line only counts part of it. One experiment that lowered `MAX_BATCH` from 128 to 32 read "622 tok/s"
   (3.7×) out of `PROFILE` while the wall clock was **32.7 s against 29.5 s** — slower, and the 3.7×
   figure does not exist.
2. **Measuring with an old binary.** After `MAX_BATCH` was set back to 128, the next sweep still ran a
   `target/release` built with 32 (only the later `gate.sh` rebuilt it), so the "128" table was really
   32: prefill 4096 gave 33.3 s instead of 29.0 s, and the ratio was reported as 4.1× instead of 4.9×.

From then on: prefill/decode totals come from the **wall clock** (minus the separately measured model
load) or from summing the `this pass` column of `PROFILE`; before each sweep, record
`md5sum target/release/vipera` and rebuild if the source just changed. Both root causes above are fixed
in the code — see the last section of this file.

## Prefill/decode wall clock against llama.cpp, same session — 2026-11-24 (corrected method)

**Why this section exists:** the "Prefill re-measured" section above sums the `PROFILE chunk N X ms`
lines, where `X` is a running average over N passes — not a total. On the same engine and model, the
correct total for prefill 4096 today is 28.31 s (144.7 tok/s) while the old summation gives 162.4 tok/s;
~11% off, enough to turn "0.87×" into "1.03×". The llama.cpp number had moved too (157.2 → 165.5
tok/s), so the table below re-measures both sides in one session.

**Method.** Engine time = the **last** `PROFILE chunk` line's average × the number of passes (checked
against the wall clock: 28.31 s engine + 0.54 s load = 28.85 s wall); decode = the average of the last
`PROFILE decode` line (matching the marginal 33.6 ms wall). llama.cpp: `llama-bench -p N -n 64 -r 2 -t 8`,
same GGUF file, same eight threads, same session. `N` is counted with `vipera tokenize`
(`"the" + " the" × (N−1)`).

| prompt tokens | vipera tok/s | llama.cpp tok/s | vipera / llama.cpp |
|---|---:|---:|---:|
| 128 | 232.6 (230.5–234.7) | 229.2 | 1.01 |
| 512 | 220.7 | 222.2 | 0.99 |
| 1024 | 203.2 (201.2–205.1) | 210.5 | 0.97 |
| 4096 | 144.7 | 165.5 | **0.87** |
| decode 64 (steps) | 29.5 tok/s (33.9 ms) | 37.2 tok/s (26.9 ms) | **0.79** |

**Verdict:** prefill is level with llama.cpp at 128/512, 3% behind at 1024 and **13% behind at 4096**;
decode is **21% behind** at shallow depth. The old README claim "level with llama.cpp to +4%" rested on
the wrong summation and is withdrawn; the README now carries this table. Decode at 33.9 ms/step splits by
phase: q4k 19.86 (59%), q6k 11.59 (34%), attention 2.12 (6%) — the gap against llama is not attributed
to any phase yet, which was the next session's open question. The machine was not throttled in this
session: llama.cpp measured at the start and the end differed by <2%.

## Diagnosing the 0.79× decode gap — which phase, and is it a regression — 2026-11-24

**Question:** decode is 33.9 ms/step against llama.cpp's 26.9 ms. Did this branch (RoPE scaling,
`prefill_chunk`, TriAttention WIP) slow it down, and which phase holds those 6–7 ms?

**It is not a regression from the branch.** Built `origin/main` (7b61555) in a worktree and measured
alternately, same file, same eight threads, 200 tokens, `PROFILE`:

| | step | q4k | q6k | attention |
|---|---:|---:|---:|---:|
| `origin/main`, vòng 1 | 32.75 ms | 19.41 | 11.35 | 1.66 |
| nhánh, vòng 1 | 33.15 ms | 19.65 | 11.69 | 1.48 |
| `origin/main`, vòng 2 | 33.46 ms | 19.79 | 11.69 | 1.64 |
| nhánh, vòng 2 | 33.51 ms | 19.77 | 11.78 | 1.62 |

The two agree within noise (±0.5 ms). The 29.95 ms recorded on 2026-11-22 does not reproduce on
*main* today, so that was machine state, not a code change.

**Where the 6.3 ms is.** Converting phases to bandwidth (Q4_K 625 MB, Q6_K 191 MB per
`docs/benchmarks.md`):

| phase | ms/step | GB/s | machine ceiling ~43 GB/s |
|---|---:|---:|---:|
| Q4_K (14 tensor) | 19.75 | 31.6 | 73% |
| Q6_K (output, 151936×1536) | 11.72 | **16.3** | **38%** |
| attention | 1.6 | — | — |

If llama.cpp runs Q4_K at the same ~31 GB/s (it reads the same 625 MB), then 26.9 − 19.8 − 1.6 ≈ **5.5 ms
for its Q6_K**, i.e. ~35 GB/s. So almost the whole decode gap is the **Q6_K output projection**, not Q4_K
and not attention. That matches an old note (`CONSTRAINTS.md`: `output` Q6_K at 5.2 ms/call = 36.5 GB/s) —
5.2 ms was once achieved, while the same tensor now measures 11.7 ms.

**Next session's hypothesis (threshold set in advance):** the decode Q6_K kernel (B=1 through
`dot_batch`) unpacks 6 bits at twice the cost of the read itself; drop it if a same-shape A/B cannot
bring q6k down by ≥2 ms/step. Before writing a kernel, reproduce the old 5.2 ms/call with that exact
bench, because if the old figure was measured on a different path (tiled rather than row) the
"regression" is just a path mismatch.

## 256-bit tiled band (AVX2) for Q4_K prefill — 2026-11-24

**Hypothesis (set in advance):** a machine without AVX-512 VNNI runs the row kernel; the same tiled
layout as the zmm version but with 8 columns per `ymm` and `vpmaddubsw`+`vpmaddwd` instead of `vpdpbusd`
should remove most of the 4.9× prefill gap. Keep if prefill is ≥10% faster; drop it below that.

**Code:** `q4k_matvec_tiled_ymm` + `q4k_tiled_band_ymm::<N>` (`N` = 4 rows per band instead of 8: AVX2
has only 16 registers), sharing `ROW_WIN` 32 and the same float epilogue order as the zmm version.
Selected in `fill_rows_batch` when `available() && !vnni512_available()`; `VIPERA_TILED_AVX2=0` turns it
off, `VIPERA_TILED=0` returns to the row kernel. Integer sums are exact, so the band performs the same
arithmetic as the zmm tile; the only difference is columns per register.

**Codegen gate** (`scripts/objdump_gate.py … q4k_tiled_band_ymm --dot-op vpmaddubsw`):
`zmm=0`, `vector rsp st=0 ld=0`, `branches=9`, dot 148 instructions with `vpmaddubsw=32 vpmaddwd=32
vpaddd=28 vpbroadcastd=32` — **GATE: PASS**.

**Parity:** new test `the_256_bit_band_matches_the_row_kernel_and_ignores_the_window_split`: 9 rows
(two bands of 4 plus a tail of 1), 4 activations, deviation ≤ `1e-3 + 1e-4·|ref|` against `q4k_dot`;
re-run with a 5-row split boundary gives **the same bits** on the overlapping rows (a row's value does
not depend on the window).

**Measurement** (same binary, alternating, 4096/512 tokens, wall − 0.56 s load; `VIPERA_NO_VNNI=1` so
the band runs on this machine):

| | row kernel (`TILED=0`) | 256-bit band | ratio |
|---|---:|---:|---:|
| prefill 512 | 31.6 tok/s (16.80/16.68 s) | **92.6 tok/s** (6.08/6.09 s) | **2.93×** |
| prefill 4096 | 30.0 tok/s (134.83/138.07/137.00 s) | **79.5 tok/s** (51.37/54.77 s) | **2.65×** |

Against the 512-bit tiled path (204.8 / 144.7 tok/s), the AVX2 arm's gap narrows from **4.9× to 1.82×**
at 4096 and from 6.3× to **2.21×** at 512. Decode is unchanged (the band only runs at batches ≥
`TILE_MIN_BATCH`).

**End-to-end:** a 530-token prompt with 8 greedy tokens — the band and the row kernel produce **the same
text** (`4862c0fc…`); the zmm path differs (`83583642…`) because the `NO_VNNI` arm also changes the Q6_K
kernel, not because of the band. This is numeric-policy behaviour like the zmm tile, not bit-identity
with it on every prompt.

**Verdict: keep** (2.65–2.93×, far past the 10% threshold). The surprise: the row kernel's bottleneck is
not instruction width — `pmaddubsw` carries half the MACs of `vpdpbusd` per instruction — but that every
row re-reads the activation and pays its own epilogue; the tiled layout turned out to be worth more than
the width.

## `PROFILE`: print each pass's time, and a slice mis-classified as decode — 2026-11-24

**Bug 1 (data):** the `PROFILE chunk N X ms` line only carries a running average, not the time of the
pass that just finished, so there is no way to take a total from the output — summing the averages is
wrong (see "Measurement lesson" above, where that turned prefill 4096 into 162.4 instead of 144.7
tok/s).

**Bug 2 (classification):** `run_batch_n` calls `begin(std::mem::take(&mut self.chunk_pass))`, so the
**first slice** of a prompt chunk is counted as chunk and the later slices are counted as decode: the
chunk total comes out low by exactly the slice count, and the decode average is polluted by prefill
work. With `VIPERA_PREFILL_CHUNK=32` (4 slices per chunk), 4096 tokens produced 32 chunk lines + **96
decode lines** and a chunk total of only 7.9 s against a 32.7 s wall.

**Fix:** the `chunk_pass` flag stays for the whole prompt (cleared after `run_positions`), and
`run_batch_n` reads it instead of `take`-ing it; the `PROFILE` line gains `(this pass X ms)` after the
average, and the phase percentages stay averages. `render_pass_line` was split out for tests
(`a_pass_line_carries_its_own_time_and_the_running_split`, `two_passes_average_but_do_not_sum`).

**Verification, same binary, 4096 tokens:**

| mode | chunk lines | decode lines | `this pass` total | wall |
|---|---:|---:|---:|---:|
| before the fix, chunk 32 | 32 | 96 | 7.9 s | 32.7 s |
| after the fix, chunk 32 | **128** | **0** | **32.12 s** | 32.68 s |
| after the fix, chunk 128 (default) | 32 | 0 | 27.93 s | 28.48 s |

The `this pass` total + 0.56 s load matches the wall clock within 0.6 s in both modes, and no decode
line remains during prefill. This is measurement tooling, not a model path: it changes no result, only
what is reported.

## H4 TriAttention phase-1 — recorded neutral — 2026-11-25

**Context:** H4 (`VIPERA_TRIATTENTION`, skipping prefill QK tiles whose max score is < 1e-2 inside
`attend_rows_shared`) had not been measured since 2026-11-24 ("measurement pending" in recent wins).

**Hypothesis set in advance:** ON pulls the prefill chunk by ≥ 3%, decode unchanged.

**Measurement (alternating A/B, taskset -c 2-7, VIPERA_THREADS=8, median):**

| Arm | Decode step ms/step (n=66) | Prefill chunk-sum (n=5) |
|---|---:|---:|
| OFF (default) | 283.8 | 10,638.9 ms (pp512, 520 tok) |
| ON (`VIPERA_TRIATTENTION=1`) | 290.1 | 9,241.0 ms |

| Prefill p4096 (n=3) | OFF 37,659.1 ms | ON 35,580.6 ms |

The machine coughed that day — per this ledger, "absolutes move ~20% between runs" — so both arms sit
inside the noise and no other number here is meaningful.

**Result:** **neutral** — the switch stays off by default; the real numbers are recorded above.

## Three switches turned on by default (ADR-005) — 2026-11-25

**Decision:** `VIPERA_TILED_A` and `VIPERA_Q4K8` move to on by default; `VIPERA_ATTN_GEMM` stays
opt-in. This is a decision record, not a new measurement: each switch's before/after numbers are
already in this ledger (the W-1a section and the 8x8 repack section above) and in ADR-004/ADR-006.

| Switch | Before | After | Evidence |
|---|---|---|---|
| `VIPERA_TILED_A` | off by default | on by default (`=0` turns it off) | W-1a: NLL +0.45..0.69%; 8T chunk +2.6% (inside noise) |
| `VIPERA_Q4K8` | off by default | on by default (`=0` turns it off) | lab 1.056x at 8 threads; per-256 activations |
| `VIPERA_ATTN_GEMM` | off by default | **still off** | `logits_each_matches_single_passes` fails at "position 1 differs" when it is on |

**Not run:** the paired measurement with all three switches on at once, and ADR-003's 6-text NLL
set on the new configuration. `VIPERA_ATTN_GEMM` can only be turned on once the tile kernel and the
per-entry kernel share one summation order (or the owner changes the speculation/prefix-cache
invariant). Details: ADR-005 §2-§3.


## Q4K8 on by default — re-measured end-to-end — 2026-11-25

**Context:** ADR-005 moved `VIPERA_Q4K8` to on by default, citing the lab's 1.056x at 8 threads, but
no end-to-end measurement existed for the wired path (`fill_rows_q4k8*`).

**Command:** `VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf VIPERA_THREADS=8
taskset -c 2-7 <win_vs_llama> --ignored --nocapture <test>`, two alternating rounds with the arm
order reversed. Machine: i5-11300H, 4C/8T, AVX-512 VNNI (`cpu_simd: avx512-vnni`), governor powersave.

| Arm (`VIPERA_Q4K8`) | decode ctx 32 | prefill n=512 chunked | batch B=8 | ffn_gate Q4_K |
|---|---:|---:|---:|---:|
| OFF (`=0`) | 35.7–36.5 ms (27.4–28.0 tok/s) | 4394–4449 ms (116–117 tok/s) | 46.2–47.2 tok/s | 26.4–29.5 GB/s |
| ON (default) | 71.5–72.9 ms (13.7–14.0 tok/s) | 4351–4462 ms (115–118 tok/s) | 36.5–36.8 tok/s | 12.3–15.4 GB/s |

ON/OFF ratios: decode **0.49x**, batch B=8 **0.78x**, chunked prefill ~**1.00x**, single-thread kernel
**0.30x** (3.88 vs 12.97 GB/s).

**Cause read from the code:** `quant.rs::fill_rows_q4k8_groups` calls `make_blocks_q4k8` **inside every
call**, so one token reads the weights, writes the repacked copy and reads it back — ~3x the traffic.
The codegen gate (`q4k8_groups`) PASSes with zmm=0, so this is not an AVX-512 downclock.

**Result:** **on by default is a regression on this machine** — the 1.056x does not reproduce. Proposal:
return `VIPERA_Q4K8` to off by default until the repack is hoisted out of the call path (packed at load
like `repack.rs`), then measure paired again. The numbers above were taken on commit `f869a79` plus
this session's `VIPERA_Q4K_F32` fix.

## TILED_A on by default — prefill re-measured — 2026-11-25

**Context:** in the same ADR-005 batch, `VIPERA_TILED_A` was moved to on by default on the evidence of
"8T chunk +2.6%" (2026-11-24). The measurement below is a paired end-to-end at pp128/pp512.

**Command:** `VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf VIPERA_THREADS=8
taskset -c 0-7 <win_vs_llama> --ignored --nocapture prefill_vs_decode`; the `VIPERA_Q4K8=0` arm is held
fixed to isolate TILED_A, two rounds.

| Arm | pp128 | pp512 | decode ctx 32 |
|---|---:|---:|---:|
| `VIPERA_TILED_A=0` (the new default) | **213.2 tok/s** | **202.6 tok/s** | 32.5 tok/s |
| `VIPERA_TILED_A=1` (the old default) | 122.9 tok/s | 116.9 tok/s | 32.4 tok/s |

Ratios: prefill **0.58x** when on; decode unchanged. ik_llama.cpp `1180df7` in the same session: pp128
253.6 tok/s — still 19% ahead of vipera with the switch off, matching the 15-20% gap recorded in the
ik_llama.cpp section.

**Result:** **on by default is a regression on this machine**; `VIPERA_TILED_A` goes back to opt-in.
What prefill still lacks with it off is Q4_K unpack plus thread scheduling (priced at 8.8% plus a few
percent), not activation granularity.

## Q4K8 repack hoisted to load time — re-measured — 2026-11-26

**Change:** `VIPERA_Q4K8=1` now packs each Q4_K tensor once at load time
(`WeightSource::set_q4k8` → `simd::pack_q4k8_rows`), and `fill_rows_q4k8_groups` reads that buffer
instead of calling `make_blocks_q4k8` per product. The buffer is the same size as the source (1152 B
per 8 rows) and is only built when the switch is on; bit-for-bit parity is covered by
`q4k8_load_time_packing_matches_the_per_call_pack`.

**Command:** `VIPERA_THREADS=8 taskset -c 0-7 <win_vs_llama> --ignored --nocapture prefill_vs_decode`,
two alternating rounds with the order reversed, same Qwen2.5-1.5B Q4_K_M GGUF.

| Round | Q4K8 | pp128 | decode ctx 32 |
|---|---|---:|---:|
| 1 | off | 209.8 | 30.8 |
| 1 | on | 206.7 | 29.2 |
| 2 | off | 205.2 | 33.3 |
| 2 | on | 206.2 | 29.9 |

Decode on/off ratios: **0.95x / 0.90x**; prefill is a wash. Before the hoist the on path ran at
13.7–16.4 tok/s (0.49x), so the hoist removes the 2x regression, but **the 8x8 kernel still loses to
the row kernel on this machine** — the lab's 1.056x at 8T does not reproduce end-to-end (the VNNI-256
row kernel here is faster than the lab's baseline). Conclusion: **NO-GO for the default**,
`VIPERA_Q4K8` stays opt-in; the hoist is kept because it makes the opt-in path usable
(16.4 → 29.2 tok/s).

## The prefill gap against ik_llama.cpp — thread count — 2026-11-26

With the two default regressions turned off, prefill is still ~20% behind ik_llama.cpp. Tested the
scheduling hypothesis by varying the thread count (same 4C/8T machine, `taskset -c 0-7`, TILED_A off):

| Threads | pp128 | pp512 | decode |
|---:|---:|---:|---:|
| 4 (physical) | 174.8 | 151.0 | 30.4 |
| 6 | 182.6 | 175.6 | 28.2 |
| 8 (SMT) | **203.2** | **197.1** | **31.5** |

Eight threads win at both lengths, so this is **not a work-splitting/thread-count** problem: SMT still
helps this kernel. The remaining gap is not in scheduling either; it is in the Q4_K kernel body
(unpack is 8.8% of the q4k phase ≈ 5% of prefill, plus the weight read/`vpbroadcastd` the probe priced
but whose 16x16 port was ruled out by measurement). Closing the 20% needs a row-contiguous i8 weight
layout plus Q8 activations on the batch path (the "Q4_K repack, second look" row in CONSTRAINTS),
not a small change.

## Prefill profile by phase, and why the i8 port is no longer a "new kernel" — 2026-11-26

**Method:** `VIPERA_PROFILE_STEP=1` + `vipera generate` (prompt ~320 tokens, 4 generated),
`taskset -c 0-7`, `VIPERA_THREADS=8`, the new defaults (Q4K8/TILED_A off). The printed table is a
running average across chunks, so read the shares, not absolute ms.

| Phase | Share of the chunk |
|---|---:|
| q4k | **71%** |
| q6k | 17% |
| attention | 10% |
| rope/kv_write/elem/rest | ~2% |

Decode cùng máy: q4k 56-58%, q6k 34-36%, attention 7%.

**On the "port a row-contiguous i8 kernel" idea:** that path already exists —
`simd::q4k_matvec_tiled_range` is an 8-row × 16-column `vpdpbusd` band: weights unpacked row-major
into `wq` (u8 0..15), i8 activations shared across 32 rows, exactly the IQK structure. The only
remaining difference is that the unpack is redone per 32-row window instead of once at load; this
ledger prices unpack at **8.8% of the q4k phase** (≈6% of prefill). Pre-unpacking at load costs 1.78x
more memory for Q4_K (~1.1 GB on a 1.5B model) for a ceiling of ~6%, not the missing 20%; what remains
is the band's throughput (a 16x16 microkernel measured equivalent at +0.3% in CONSTRAINTS), not the
layout.

**Two other hypotheses ruled out by measurement the same day:**
- Thread count: 4/6/8 → pp128 174.8 / 182.6 / **203.2** tok/s; scheduling is not the bottleneck.
- `VIPERA_Q6K_IQK=1` (repacked Q6_K GEMM, 17% of prefill): pp128 185.3 vs 211.1 tok/s, decode 5.0 vs
  31.3 tok/s — a **heavy regression**, kept opt-in and left alone.

So the ~20% against ik_llama.cpp cannot be closed by porting a layout: it lives in the throughput of
the Q4_K band body (already the best form measured in this repo), not in unpack, scheduling or attention.

## Q4_K tiled band: the ceiling of unpack, measured with a probe — 2026-11-26

**Purpose:** decide whether to hoist unpack to load time. A test-only probe inside
`q4k_tiled_matvec_worker` skips the nibble-decode loop entirely (`wq` stays zero) and changes nothing
else — which is the **upper bound** for any pre-unpack scheme.

**Command:** `cargo test -p vipera-backend-cpu --release --lib bench_q4k_unpack_probe -- --ignored
--nocapture`, shape 8960x1536 (ffn_gate), B=16, 1 thread, best of 6:

| Arm | Time | GB/s | Ratio |
|---|---:|---:|---:|
| real (full unpack) | 11.7 ms | 2.6 | — |
| no-unpack (decode removed) | 11.4 ms | 2.7 | **1.022x** |

**Conclusion: unpack is only ~2.2% of the band at B=16, and in a real B=128 chunk (8 halves) it is
shared eight times, so ~0.3%.** Therefore:
- The "8.8% of the q4k phase" figure in the older ledger is **too high** for the current kernel.
- Hoisting unpack to load time has a ceiling of ~1.5% of prefill *at B=16*, in practice ~0.3% at
  B=128, in exchange for +78% Q4_K memory (~1.1 GB) — **do not do it**.
- The ~20% against ik_llama.cpp is not in unpack. At instruction level, each 32-value group of the
  band is one weight-dword load + one `vpmaddubsw` + one `vpmaddwd` + one add per row, i.e. four
  instructions for 32 MACs; unpack adds ~20 instructions per 128 bytes of weights, exactly the ~2%
  measured.

## Q4_K schedule và Q6_K band: hai probe kernel — 2026-11-26

**Q4_K schedule (two even/odd chains).** `q4k_tiled_band` with two `__m512i` accumulators per row
(even sub-blocks into `acc`, odd into `acc_odd`, added together at the end — the same arithmetic
result). Probe `bench_q4k_schedule_probe`, 8960x1536, B=16, 1 thread, best of 6:

| Arm | ms | GB/s |
|---|---:|---:|
| one-acc (current) | 12.1 | 2.6 |
| two-acc | 11.9 | 2.6 |

**1.021x** — inside noise. An 8-row band already has 8 independent chains, enough to hide `vpdpbusd`
latency; another chain does not raise throughput. Not wired.

**Q6_K (17% of prefill).** Two existing probes, same shape, B=16, 1 thread:

| Probe | real | probe | Ratio |
|---|---:|---:|---:|
| unpack removed (`no-unpack`) | 24.3 ms | 22.5 ms | **1.082x** |
| epilogue removed (`no-epi`) | 23.7 ms | 20.2 ms | **1.170x** |

Q6_K's unpack is worth ~8%, and its epilogue ~17% of the band. The epilogue does 4-5 float operations
plus 2 broadcasts per (row, sub-block) because activations have one scale per 32 values; it can only
shrink with a per-256 scale (`block_q8_K`) — i.e. a change of arithmetic that needs an ADR, not a pure
optimisation. Pre-unpacking Q6_K is worth only ~8% × 17% ≈ 1.4% of prefill, not enough for a new kernel
plus ~1.8x the memory.

**Conclusion on both requests:** the Q4_K schedule is saturated; Q6_K could be ~17% faster in the band
if per-256 activation scales were accepted (the `VIPERA_TILED_A`/`block_q8_K` path), but that is a numeric
policy decision (ADR), not a pure engineering change. Total prefill potential from both directions is
≈ 3% (17% × 17%), which still does not close the ~20% gap against ik_llama.cpp.

## Q6_K per-256 scale: speed ceiling and quality — 2026-11-26

**Speed ceiling (measured):** the `no-epi` probe on the Q6_K band = **1.170x**, i.e. the epilogue is
most of the band's cost. Q6_K is 17% of prefill (profile the same day) → a prefill ceiling of
**17% × 17% ≈ 2.9%**; Q6_K is 34-36% of decode → a ceiling of ≈ **6%** decode. Moving to `block_q8_K`
activations (one scale per 256) removes 4-5 float operations plus 2 broadcasts per (row, sub-block),
but that is a change of **arithmetic**.

**Quality — current baseline:** `vipera score` over 322 tokens (the first 1200 bytes of
`docs/benchmarks.md`, ctx 512, 8T): **mean NLL 3.8578 nats/token, perplexity 47.3619**.

**Quality — the cost of the same granularity change:** W-1a measured it on Q4_K: per-256 activation
scales cost **NLL +0.45..0.69% on every text** (`docs/benchmarks.md`, W-1). The Q6_K here is the
**output projection**, so the error goes straight into the logits; there is no reason for it to be
cheaper than that. There is no Q6_K-specific NLL number yet because measuring it needs the q8_K kernel
wired for Q6_K first — not done.

**Preliminary conclusion:** ~2.9% prefill / ~6% decode in exchange for ≥0.5% NLL and an ADR. That
ratio does not close the 20% prefill gap; if decode is the priority, this direction is the more
meaningful one.

## Q4_K: "two weight blocks per activation load" — nothing to share — 2026-11-26

In `q4k_tiled_band`, the activation is loaded at `half_act.add(grp * 64)`, and `half_act` is already
offset by block: `(b * halves + half) * 64 * COLS * 4`. Blocks `b` and `b+1` use **two different
256-value vectors**, so merging two blocks saves no activation loads; it only adds another independent
`dpbusd` chain — exactly the schedule experiment that measured **1.021x** (two even/odd accumulators).
Nothing was wired.

## Decode: the bandwidth ceiling is reached — 2026-11-26

**Measurement:** `kernel_gbps_fused_q4k_q6k` (8T, taskset 0-7): the Q6_K output projection 151936x1536
reads **191.4 MB/call in 6.0 ms = 31.83 GB/s**. The whole model is 1.04 GiB and decode runs ~31 tok/s
⇒ ~33 GB/s — close to the real bandwidth of an i5-11300H (DDR4-3200 dual channel, theoretical peak
51.2 GB/s, in practice ~35-40). ik_llama.cpp at 29.2 tok/s is ~31.6 GB/s.

**Which means:** the decode phase has no room left for scheduling/kernel work — it is limited by the
bytes read per token, not by `dpbusd`. Raising tok/s means reading fewer bytes or producing more tokens
per read.

**Speculative decoding is slower on this machine** (`speculative_decode_wins`, 32 tokens, 8T):

| Arm | t/s |
|---|---:|
| plain | **29.9** |
| draft n=1 k=1 | 23.2 |
| k=2 | 17.2 |
| k=3 | 14.4 |
| adaptive | 21.5 |

speedup 0.78x, with identical output tokens. A 1.5B draft model on 4 cores is not cheap enough to pay
for itself.

**Conclusion:** decode already beats ik at short ctx (31-33 vs 29.2 tok/s) and sits at the bandwidth
ceiling; raising decode means fewer bytes per token (vocab/logit pruning, lower-bit weight
quantization), not kernel optimisation. Wiring the per-256 Q6_K kernel to measure NLL stopped at the
user's request to change direction.

## Skipping the output projection for tokens that "cannot win" — measuring the limit — 2026-11-26

**The real cost of the output projection (Q6_K 151936x1536):** `kernel_gbps_fused_q4k_q6k`, 8T:
**191.4 MB/call, 6.0 ms/call (31.83 GB/s)**. A decode step is ~31.5 ms over ~1.04 GiB, so skipping this
step entirely would save **~18% of the bytes and ~19% of the time** per token (an upper bound, with
wrong output).

**But "cannot win" cannot be decided without computing logits:** to know whether a vocab entry reaches
top-k/top-p you need its logit, and the logit is the projection's own result. There is no cheap bound
available: an upper bound needs the L1 norm of every weight row, and reading the weights costs as much
as the projection. So skipping by vocab is circular unless an approximate candidate set (draft/prior)
is used — which changes the distribution and needs its own quality measurement.

**The case that can be skipped, and is:** in a pass over many positions, only the last position needs
logits. `model.rs` already does exactly that through `only_last` (piece_need_logits = need_logits &&
(!only_last || is_last_piece)), so prefill does not project the vocab for positions that do not need
it. Nothing was added.

**Conclusion:** the potential 18% decode byte saving is real but cannot be exploited as "tokens that
cannot win"; it can only be exploited structurally (already done) or with an approximate candidate set
(at a quality cost).

## Q3_K row kernel + NLL of pure Q3_K — 2026-11-26

**Kernel:** `quant::q3k_block` (decodes the 110-byte `block_q3_K` in the `hmask[32], qs[64],
scales[12], d` order of llama.cpp's `dequantize_row_q3_K`) plus a scalar `q3k_dot`, wired into
`dot_scalar`, `read_row`, `row_bytes`. The parity test `q3k_dequantizes_the_packed_layout` builds
blocks by hand (packing 16 6-bit scales itself) and compares every position against an independent
formula, in both high-bit states; the dot matches dequant-then-multiply bit for bit. There is no
AVX2/tiled kernel yet, so Q3_K runs the scalar row path.

**Quantize:** llama.cpp `llama-quantize --allow-requantize --pure`, from Q4_K_M to pure Q3_K:
1059.89 MiB (5.00 BPW) → **728.71 MiB (3.44 BPW)**, a **31% reduction in bytes/token** (the output
is 3-bit too).

**NLL** (`vipera score`, ctx 512, 8T, same 322-token text):

| Model | mean NLL | perplexity |
|---|---:|---:|
| Q4_K_M (baseline) | **3.8578** | 47.36 |
| Q3_K pure (requantized from Q4_K_M) | **4.3554** | 77.90 |

**+12.9% NLL, +64.5% perplexity.** Note: this is a requantize of an already quantized model (double
quantization) with 3 bits for *every* tensor including the output, so it is an upper bound on the
loss; standard Q3_K_M (Q3_K + Q5_K, Q6_K output) is better but needs a Q5_K kernel. Speed at this
point: 322 tokens took 3m40s (scalar) — not usable as a speed figure.

**Conclusion:** Q3_K runs correctly and saves 31% of the bytes, but quality falls hard in pure form;
practical use needs Q3_K_M plus a Q5_K kernel plus an AVX2/tiled kernel for Q3_K.

## Q5_K row kernel + standard Q3_K_M (from F16) — 2026-11-26

**Q5_K kernel:** `quant::q5k_block` decodes the 176-byte `block_q5_K` (`d`, `dmin`, `scales[12]`,
`qh[32]`, `qs[128]`) per `dequantize_row_q5_K`; scale/min reuse `q4k_scale_min`
(`get_scale_min_k4`). A scalar `q5k_dot` is wired into `dot_scalar`, `read_row`, `row_bytes`. The
parity test `q5k_dequantizes_the_packed_layout` builds blocks by hand and compares every position
against an independent formula (low 4 bits + 16 words from `qh`, the `u1/u2` bits per 64-group); the
dot matches bit for bit.

**Quantized the right way:** Q4_K_M → **F16** (no extra loss) → Q3_K_M. Result: **875.96 MiB
(4.13 BPW)**, types Q3_K 113 / Q4_K 81 / Q5_K 3 / Q6_K 1 — all of which already have kernels.

**NLL** (322-token text, ctx 512, 8T):

| Model | Size | mean NLL | perplexity | vs Q4_K_M |
|---|---:|---:|---:|---:|
| Q4_K_M baseline | 1059.89 MiB | **3.8578** | 47.36 | — |
| Q3_K pure (requantized from Q4_K_M) | 728.71 MiB | 4.3554 | 77.90 | +12.9% NLL |
| **Q3_K_M from F16** | 875.96 MiB | **3.9287** | 50.84 | **+1.84% NLL, +7.35% ppl** |

Q3_K_M loses very little against Q4_K_M when it is quantized from F16; the earlier +12.9% came from
double quantization plus 3 bits for the output, not from Q3_K itself. Bytes/token drop **17.4%**
(1059.89 → 875.96 MiB), a decode ceiling of ~+17% if bandwidth-bound.

**Speed at this point:** Q3_K still runs the scalar path, so 322 tokens took 2m3s; not usable as a
speed figure. Collecting the 17% byte saving needs an AVX2/tiled kernel for Q3_K.

## Q3_K/Q5_K AVX2 row kernel + Q3_K_M decode — 2026-11-26

**Kernel:** `simd::q3k_dot_avx2` and `simd::q5k_dot_avx2`, following the `q6k_dot` pattern: eight
`f32` lanes, one accumulator per block, one `hsum` per block. Q3_K applies the `-4` bias with a mask
(`cmpeq` → `-4`) and shifts lanes with `_mm256_srlv_epi32`; Q5_K takes level 16 from `qh` with
`andnot(cmpeq,16)` and accumulates `dmin*min*Σx` on the same activation load. Q3_K's scales are
unpacked scalar once per block (`q3k_scales`), Q5_K's scale/min reuse `q4k_scale_min`. Wired into
`try_dot` and `try_dot_batch` (the batch path has no integer kernel yet: one row-kernel call per
entry). Test `q3k_and_q5k_row_kernels_match_the_scalar_reference`: random 256/1536-column blocks,
matching `dot_scalar` within `1e-3 + 1e-4·|ref|`.

**Decode** Q3_K_M (875.96 MiB), ctx 32, 8T, same binary, A/B via `VIPERA_EXACT_DOT=1` (the scalar
path for Q3_K/Q5_K):

| | decode | prefill pp512 |
|---|---:|---:|
| scalar (Q3_K/Q5_K) | 1.12 tok/s (0.895 s/token) | — |
| **AVX2 row** | **17.8 tok/s** (56.3 ms/step) | 22.8 tok/s |
| Q4_K_M (reference) | 31.8 tok/s | 201.6 tok/s |

Decode is **~11x** faster than scalar (measured with `generate` at 16 vs 64 tokens: 80.8 vs 895.3
ms/token).

**But Q3_K_M is still slower than Q4_K_M** (17.8 vs 31.8 tok/s) despite 17% fewer bytes. The cause is
the kernel: Q4_K goes through `maddubs`/VNNI on i8 activations, while Q3_K/Q5_K currently widen codes
to `f32` and multiply — four instructions per eight weights instead of one. Fewer bytes do not make
up for that. Making Q3_K_M faster than Q4_K_M needs an integer kernel (maddubs/VNNI) for these two
formats, reusing the `q4k_dot_vnni` structure (Q5_K is Q4_K plus `qh`).

## Q3_K/Q5_K integer kernel (maddubs + VNNI) + decode profile — 2026-11-26

**Kernel:** `q5k_dot_int`/`q5k_dot_vnni` (reuse `q4k_scale_vectors`, OR `qh` into the nibble to get
codes 0..31, one `dpbusd` per 32 values) and `q3k_dot_int`/`q3k_dot_vnni` (3-bit codes become the
unsigned `code + 4·high` 0..7, the `-4` bias is repaid as `4·Σxq`; one 32-byte run covers two
16-value sub-blocks, so the coefficient differs between the two lane halves). The default is the
integer kernel like Q6_K's; `VIPERA_EXACT_DOT=1` returns to this branch's `f32` kernel. The batch path
has no weight-sharing kernel yet, so each entry runs exactly the kernel a lone sequence would run.
Test `q3k_and_q5k_integer_kernels_match_the_f32_kernel_on_dequantized_x` compares both forms against
the `f32` kernel on dequantized activations (separating kernel error from quantization error), and
`maddubs`/`vnni` match bit for bit.

**Decode** Q3_K_M, ctx 32, 8T, `prefill_vs_decode`:

| Q3_K/Q5_K kernel | decode | pp512 |
|---|---:|---:|
| scalar | 1.12 tok/s | — |
| AVX2 `f32` | 17.8 tok/s | 22.8 tok/s |
| **integer (VNNI)** | **26.7–27.8 tok/s** | 48.2–49.5 tok/s |

**Decode profile** (`VIPERA_PROFILE_STEP=1`, steady state ~35 ms/token):

| component | time | share | bytes | GB/s |
|---|---:|---:|---:|---:|
| Q3_K + Q5_K (`other_dot`) | 20.2 ms | **58%** | 452.5 MiB | **23.5** |
| Q4_K | 8.7 ms | 25% | 240.3 MiB | 29.1 |
| Q6_K | 5.7 ms | 16% | 182.6 MiB | 33.4 |
| attention + rest | ~0.4 ms | 1% | — | — |

Bytes per type come from the GGUF (matching 875.955 MiB exactly). Conclusion: Q3_K/Q5_K are still
slower than Q4_K_M (27 vs 31.8 tok/s) because the kernel runs at ~23.5 GB/s against 29–33 GB/s for
Q4_K/Q6_K — Q3_K pays **two** integer dots per 32 values (the dot and `Σxq` for the bias) and has
**16** scale groups per block instead of 8. Building the coefficients with vectors instead of eight
scalar inserts per run gave 26.7 vs 27.8 tok/s, i.e. no improvement (one sample of noise each way),
so the bottleneck is not there.

## Q3_K bias dot and batch kernel: both measured and rejected — 2026-11-26

**Bias dot (`Σxq` for the -4 bias):** the test-only probe `bench_q3k_bias_dot` runs `q3k_dot_vnni`
against a build with the bias dot removed entirely, same 2048-column row, 100k iterations, order
reversed between rounds to avoid clock drift:

| round | with bias | without bias | ratio |
|---|---:|---:|---:|
| 4 | 14.0 ms | 16.0 ms | 0.878x |
| 5 | 14.8 ms | 15.2 ms | 0.974x |
| 6 | 14.3 ms | 16.0 ms | 0.891x |

Removing the bias dot is **not faster** (it is even slower): the kernel is limited by memory/ILP, not
the ALU, and the second dot forms an independent chain that hides load latency. So `sums16` is not
added to `QuantizedX`: it costs another 64 B per activation block (+17% of the band's traffic) for
zero or negative benefit.

**Weight-sharing batch kernel:** implemented `q3k_dot_batch`/`q5k_dot_batch` (decode the block once,
loop over entries), with the batch == single test bit for bit. Measured:

| | before (one row kernel per entry) | batch |
|---|---:|---:|
| prefill pp512 | 48.7 tok/s | 32.4 tok/s |
| decode ctx32 | 28.0 tok/s | 20.6 tok/s |

Slower in both directions, so it was reverted. The reason: when looping over entries on the same row
the weights are already in L1, so "sharing" saves nothing; and a batch of 64 entries spills the
accumulator array while decode at B=1 falls off the VNNI path. The state kept is one integer (VNNI)
row-kernel call per entry.

## Why Q3_K/Q5_K only reach 23.5 GB/s — and the final Q3_K_M table — 2026-11-26

**Reduced to time per block**, from the decode profile itself (35 ms/token, 8T):

| type | blocks | time | ns/block | bytes/block | GB/s |
|---|---:|---:|---:|---:|---:|
| Q3_K + Q5_K | 4.279e6 | 20.2 ms | **4.72** | 110 / 176 | 23.5 |
| Q4_K | 1.749e6 | 8.66 ms | **4.95** | 144 | 29.1 |
| Q6_K | 0.912e6 | 5.73 ms | **6.28** | 210 | 33.4 |

The per-block cost is nearly the same (4.7–6.3 ns) while the bytes per block differ. So the kernel is
limited by **fixed work per block** (activation load, integer dot, epilogue, two `hsum`s), not by the
weight bytes. Q3_K is not uniquely "bad": its block is only 110 bytes against Q4_K's 144, so the same
~4.7 ns carries 24% fewer bytes → 23.5 instead of 29 GB/s.

That also explains the prefill gap: every activation (entry) pays the full per-block work, so prefill
is only ~1.7x faster than decode, while Q4_K_M is 6.4x faster because the tiled kernel amortises one
block pass over 16 activations. And it explains why the batch kernel failed: it adds per-entry work
without reducing per-block work.

**The final Q3_K_M table** (875.96 MiB, 8T, ctx 32):

| | vipera | ik_llama.cpp (1180df7) | ratio |
|---|---:|---:|---:|
| pp64 | 51.0 tok/s | — | — |
| pp128 | 50.3 tok/s | — | — |
| pp512 | 48.7 tok/s | 325.8 tok/s | 0.15x |
| tg32 (decode) | 28.0 tok/s | 34.13 tok/s | 0.82x |
| NLL (322 token) | 3.9287 (ppl 50.84) | — | — |

Q4_K_M reference on the same machine: pp512 201.6, tg32 31.8. Q3_K_M's prefill gap is the missing
tiled path, not the format.

**A tiled kernel for Q3_K/Q5_K:** not a straight port. `q4k_tiled_band` reads the repacked layout
(`wq + row*256 + grp*4`, 4-byte weight broadcast, `_mm512_dpbusd_epi32` over 16 activations), i.e.
it depends on the Q4K8 repack rather than reading the GGUF. Doing it properly needs: (1) a repack
layout for Q3_K (2-bit codes + `qh` + 16 6-bit scales) and Q5_K, (2) a band kernel over 16
activations × N rows, (3) a driver plus a clamp on `count`, (4) a parity test against the row kernel.
That is a change of several hundred lines, not done in this round.

## Q3_K repacked layout + 16-activation band — 2026-11-26

**Design.** `pack_q3k_rows` turns each block into 320 bytes: 256 code bytes `0..7` (one byte per
value, exactly the `code + 4·high` form `dpbusd` needs) + 16 `f32` coefficients `d·(scale-32)`. Each
activation is transposed into a tile at `block·4096 + grp·64 + column·4` so one `dpbusd` covers 16
activations against the same 4 weights. The `q3k_band_16::<N>` kernel spends **one** `dpbusd` chain
per 16-value group on `Σxq` (shared by every row) plus `N` chains for the weights, i.e. `N+1` instead
of the row kernel's `8·N`; the per-block prologue (scale unpack, coefficients) is paid once per
`N·16` outputs.

**Parity:** `q3k_band_matches_the_row_kernel` — 4 rows × 16 activations × 6 blocks, every cell
matching `q3k_dot_vnni` within `1e-3 + 1e-4·|ref|`.

**Measurement** (`bench_q3k_band`, cache-warm, 4 rows × 16 activations × 6 blocks, 20k rounds):

| | time | ratio |
|---|---:|---:|
| `q3k_band_16` (64 outputs per pass) | 21.1 ms | **6.49x** |
| 64 row-kernel calls | 137.1 ms | 1.00x |

**Status:** self-contained, `#[cfg(test)]`, **not wired into dispatch**. Still missing for real use:
(1) repack at load like Q4K8, (2) an activation tile shared across row windows, (3) the
`try_q3k_matvec_tiled_range` driver plus the `count` clamp, (4) a fallback branch.

**Q4_K_M prefill profile** (same command, chunk 2 = 48.59 ms): q4k 73%, q6k 25%, attention 1%.
Q4_K_M's prefill is 6.3x faster than its own decode (4.96 vs 31.4 ms/token), while Q3_K_M is only
1.74x (20.5 vs 35.7) — exactly the 16-activation amortisation the band measured (6.49x).

## Q3_K tiled path wired into prefill — 2026-11-26

The real wiring: the band reads the GGUF directly (no load-time repack), extracts codes once per
row-block and reuses them for all 16 activations in the tile; the tile reuses the existing
`SharedTile` (same layout as Q4_K/Q6_K), a band is 4 rows, and the remainder of `count` is filled by
the row kernel. Dispatch: `fill_rows_batch` → `try_q3k_matvec_tiled_range` when VNNI-512 is present
and the activations are quantized.

| | before | after |
|---|---:|---:|
| pp64 | 51.0 tok/s | 69.3 tok/s |
| pp128 | 50.3 tok/s | 70.2 tok/s |
| pp512 | 48.7 tok/s | **68.1 tok/s** |
| decode ctx32 | 28.0 tok/s | 26.4 tok/s (unchanged within noise) |

**1.40x prefill.** The `bench_q3k_tiled_range` microbench (64 rows × 16 activations, 1536 columns)
gives 1.26–1.35x — far below the old bench's 6.49x estimate, because that bench compared against 64
row-kernel calls on rows of only 6 blocks (the call overhead dominated); the end-to-end number is the
correct one.

**Still a long way from Q4_K_M (201.6) and ik_llama (325.8).** What remains is `q3k_decode_codes`: 256
code bytes extracted by a scalar loop for **every row-block**, something Q4_K never pays because it
repacks at load. That is the next piece of work if this is pursued: repack the codes at load (needs
plumbing like Q4K8) or vectorise the extraction step.

Parity: `q3k_tiled_range_matches_the_row_kernel` — batches 4/16/32/40 × counts 1/4/9, every cell
matching `q3k_dot_vnni`.

## Q3_K: vectorising the code extraction in the band — 2026-11-26

**Hypothesis:** `q3k_decode_codes` (256 code bytes extracted scalar per row-block) is most of the
band's time; vectorising it as shift+mask over eight 32-byte groups will cut that. Threshold: prefill
≥ 73 tok/s.

**Before:** prefill pp512 68.1, decode 26.4 tok/s.
**After:** pp64 155.1, pp128 159.2, **pp512 151.0**, decode 27.0 tok/s.

**2.22x prefill**, so keep it.

Worth recording: the `bench_q3k_decode_codes` probe did **not** move (12.6 → 13.2 ns/row-block, still
"23%") because that measurement is dominated by `let mut codes = [0u8; 256]` (a 256-byte memset per
round) — the 23% figure was the memset, not the extraction step. The lesson: a probe must measure what
it claims to measure; here the end-to-end run is the evidence, and it gave 2.22x while the probe said
"no change".

The likely reason for 2.22x: the scalar version does 256 byte stores plus a shift and a branch per
group, creating store-forwarding stalls and blocking scheduling; the vector version writes eight 32-byte
chunks and has no branch. How much each contributes is not separated yet — that needs a clean probe
(reused buffer, no memset) if an exact figure is wanted.

Parity unchanged: `q3k_tiled_range_matches_the_row_kernel` (batches 4/16/32/40 × counts 1/4/9) stays
green.

### Band rows 4 → 8: neutral

`prefill_vs_decode` on Q3_K_M: pp512 151.0 tok/s (N=4) vs **155.1** (N=8), inside this machine's ±3%
noise. Recorded as "neutral", N=4 kept (the smaller diff). Change it only if five runs later show N=8
stable at ≥5%.

## Q3_K: vectorising the scale unpack in the prologue — 2026-11-26

**Hypothesis:** `q3k_scales` (unpack 12 bytes into 16 scales, 16 scalar conversions per block) is the
remaining prologue in the row kernel; vectorising the conversion will cut ≥8% of the block time.
Threshold: decode ctx32 ≥ 29.5 tok/s.

Change: the 12 bit-unpack operations stay (already minimal), but the 16 `f32::from(byte as i8 - 32)`
calls become two `_mm256_cvtepi8_epi32` groups → subtract 32 → `cvtepi32_ps`. No model byte changes.

| | before | after |
|---|---:|---:|
| decode ctx32 | 27.0 tok/s (37.0 ms) | **30.4 tok/s (32.9 ms)** |
| prefill pp512 | 151.0 tok/s | 155.1 tok/s |

**+12.6% decode**, prefill inside noise. The numeric values do not change (same scales, same order),
and both the row and tiled parity tests stay green. This is near the ceiling: Q4_K_M decode on the
same machine is 31.8 tok/s.

## Q5_K: a band for prefill — 2026-11-26

Ported the `q3k` band to Q5_K: eight groups of 32 values, 5-bit codes (nibble + `qh` bit, each 32-byte
half using its own bit), and the `dmin·min·Σx` term taken from the float `sums` the activation already
carries — exactly as `q5k_dot_vnni` does, without multiplying by `dx` twice. The kernel takes
`Q5kArgs { xs, sums }` to stay within clippy's 7-parameter budget.

Parity: `q5k_tiled_range_matches_the_row_kernel` — batches 4/16/40 × counts 1/4/9, matching the row
kernel within 1e-3 + 1e-4·|want|, including the final band that has fewer than 4 rows.

**The gain cannot be measured on Q3_K_M:** Q5_K is only 9.5 MiB of 876 MiB (1.1%), a ceiling of ~1% —
below this machine's resolution. The number obtained (155.1 → 159.8 tok/s in one pass) is **noise**, not
evidence; a later pass had even the sequential path drop from 22.5 to 17.7 tok/s (the host was
throttled), so no absolute comparison is usable.

This needs a Q5_K_M model to measure properly; none could be produced this time (`/tmp` filled up
mid-run, since cleaned).

## Q3_K band: interleave `dpbusd` rows, align the decode buffer — REJECTED, reverted 2026-11-27

The lever in commit `a7e886e`: inside `q3k_band_rows`, reorder the four `dpbusd` of each 16-value group
from "all four words of one row, then the next row" to "each word for all four rows", and wrap the
`codes` buffer in `#[repr(align(32))]`. Threshold set in advance: prefill pp512 ≥5%.

**Codegen (same shape, 4 rows × 6 blocks × 16 columns).** The two orders do **not** produce the same
assembly — the aligned version is 713 instructions / 3074 bytes, the unaligned one 689 / 2965,
differing in the `vpdpbusd` region and in 24 prologue instructions (`and rsp` plus save/restore for
the stack realignment). The alignment really does change eight `vmovdqu` stores to `vmovdqa`; but it
changes **not one instruction of the inner loop**.

**Kernel A/B (one process, two alternating arms, best of 6, `ns/row-block`):**

| build | interleaved | row order | ratio |
|---|---:|---:|---:|
| `codes` aligned to 32 bytes | 182.10 | 181.81 | 0.998× |
| `codes` a plain `[u8; 256]` | 173.02 | 173.19 | 1.001× |

Two conclusions, both against the commit: (1) the reorder is **neutral** (0.998–1.001, nowhere near the
5% threshold) — LLVM reschedules the chains itself, so source order does not decide the dependency
chain; (2) the 32-byte-aligned buffer is **5.0% slower** (181.81 vs 173.19), because the price is the
realignment prologue, not the stores.

**The end-to-end pair is unusable:** pp512 18.5 → 18.0 tok/s, a single pair ~6 minutes apart, with the
host drifting 12% between them (decode 264 → 296 ms/step in an unrelated phase), so that pair cannot
resolve 5%. The model measured was `q8src-imbf-q3km.gguf` (7.3 GB), not the 876 MiB model of the older
rows, so the absolute numbers do not compare with 151 tok/s either.

**Decision:** revert `a7e886e`. Neither arm reaches the threshold in the claimed direction, and the
alignment half is negative on the kernel.

**Measurement lesson (third time for the same mistake):** `diff <(objdump …) <(objdump …) | head -20`
cuts off the function body, and the first 20 lines are all symbol names — which read as "the two arms
are identical". A diff must run without `head` before concluding two binaries are the same.

## Q3_K band vs row kernel, end-to-end, one process — 2026-11-27

**Question.** How much faster is the tiled band than the row kernel on the current binary, measured so
that host drift cannot decide the answer? Earlier rows answered it twice (1.40x when wired, 2.22x
after `q3k_decode_codes` was vectorised) on an 876 MiB model that no longer exists, and the last
end-to-end attempt could not resolve 5% because its two runs were six minutes apart (the row above).

**Method.** Added switch `VIPERA_Q3K_TILED=0` (only Q3_K falls back to the row kernel; Q4_K/Q6_K/Q5_K
and every other default unchanged) and a `pin_q3k_tiled` hook so a single process can run both arms:
the workspace is `forbid(unsafe_code)`, so an integration test cannot call `std::env::set_var`. New
test `win_vs_llama::prefill_q3k_band_vs_row`: 512 fixed token ids, one warm-up per arm, then 5 rounds
with the arm order reversed each round and a fresh `State` per arm.

```bash
VIPERA_TEST_MODEL=~/.vipera/models/q8src-imbf-q3km.gguf VIPERA_THREADS=8 \
  taskset -c 2-7 cargo test -p vipera-backend-cpu --release \
  --test win_vs_llama prefill_q3k_band_vs_row -- --ignored --nocapture
```

**Result** (one process, one binary, 6.9 GB model, i5-11300H, governor `powersave`, load ~1.6):

| round | band ms | row ms | row/band |
|---:|---:|---:|---:|
| 0 | 29421.1 | 85403.1 | 2.903 |
| 1 | 29676.6 | 85397.2 | 2.878 |
| 2 | 29627.2 | 85789.4 | 2.896 |
| 3 | 29652.7 | 85619.8 | 2.887 |
| 4 | 29857.9 | 85951.5 | 2.879 |
| **median** | **29652.7** (17.3 tok/s) | **85619.8** (6.0 tok/s) | **2.887** |

The band is **+188.7%** throughput at pp512; all five rounds land in 2.878–2.903 (0.9% spread), so the
ratio is resolvable — unlike the earlier 18.5/18.0 tok/s pair.

**Arithmetic check.** The band and the row kernel sum in different orders (numeric policy, not
bit-identity). Top-1 over the 512 positions is identical (token 1112); `max |logit delta|` =
**0.39785**. That is a post-network logit delta, not a single matvec delta: the band's parity test
matches the row kernel within `1e-3 + 1e-4·|ref|`.

**Note.** The absolute numbers (17.3 vs 6.0 tok/s) belong to this 6.9 GB model and do not compare with
the 151/155 tok/s rows measured on the 876 MiB model. The 2.887x ratio is the usable number on the
model in hand. The switch defaults **on**; `VIPERA_Q3K_TILED=0` exists for measurement and fallback.

## Q3_K band: two tile halves per pass, bit-identical, +6.7% pp512

The band runs one pass per 16-activation tile half, so at a 128-token chunk it decodes every row-block
**eight times**, although the codes and scales depend only on `(row, block)`. Grouping two halves into
one pass (`q3k_band_rows::<4, 2>`) decodes each row-block once for 32 activations. Each half keeps its
own accumulator and its own summation order, so the result is **bit-identical**, not a numeric-policy
change: `max |logit delta|` = 0 over the 512 positions.

**Band bench** (`cargo test --release --lib bench_q3k_decode_codes -- --ignored --nocapture`, both arms
in one process, 200k iterations per round, `taskset -c 2-5`):

| per row-block (1536 columns, band of 4) | ns | paired gain |
|---|---:|---:|
| single pass (H=1) | 55.6–57.7 | — |
| paired per half (H=2) | 49.2–51.8 | **6.7–14.4%** (median 10.5%) |

Codegen gate on the release object: `vpdpbusd` stays 20 per group per half (320/block, no increase), and
the only `(%rsp)` traffic in the kernel is the `codes`/`coef` zero-init and the epilogue `lanes` store —
no accumulator spills in the dot loop. The 20→40 instructions in the disassembly are two halves of the
same rolled group loop.

**End to end** (`prefill_q3k_pair_vs_single`, one process, arms interleaved, 6.9 GB model, i5-11300H,
governor `powersave`):

```bash
VIPERA_TEST_MODEL=~/.vipera/models/q8src-imbf-q3km.gguf VIPERA_THREADS=8 \
  taskset -c 2-7 cargo test -p vipera-backend-cpu --release \
  --test win_vs_llama prefill_q3k_pair_vs_single -- --ignored --nocapture
```

| round | paired ms | single ms | single/paired |
|---:|---:|---:|---:|
| 0 | 31290.4 | 33551.6 | 1.072 |
| 1 | 31975.6 | 33820.2 | 1.058 |
| 2 | 32043.7 | 34132.2 | 1.065 |
| 3 | 31912.4 | 34117.5 | 1.069 |
| 4 | 35105.7 | 35085.7 | 0.999 |
| **median** | **31975.6** (16.0 tok/s) | **34117.5** (15.0 tok/s) | **1.067** |

**+6.7% pp512**, against a 9.8%-of-the-band ceiling (decode share 19.6%) — the pairing collects about
two thirds of it, as the plan predicted. Round 4 is the one the host's drift ate (both arms slowed);
the four other rounds sit in 1.058–1.072.

**Threshold and state.** The pre-registered gate was ≥5% pp512 and ≥6% on the band bench; both cleared,
so the switch defaults **on** like the other 2026-11 defaults and `VIPERA_Q3K_PAIR=0` keeps the
single-half band for measurement and fallback. Absolute ms here belong to the 6.9 GB model and do not
compare with the older 876 MiB rows.

**Next lever, unchanged:** H=4 (14.7% of the band) needs 16 accumulators and is now the obvious follow-up;
the plan's spill risk is the thing to check first, since H=2 already widened the live set to 8 `zmm`.

## Q3_K band: four tile halves per pass — H=4 does not spill, but buys only ~3%

2026-11-28. `VIPERA_Q3K_QUAD` (default **off**) groups four tile halves into one `q3k_band_rows` pass,
so a row-block is decoded once for 64 activations instead of twice for 32. The change is a width in the
driver plus `q3k_band_rows::<4, 4>`; the kernel keeps one accumulator per half, so the result is still
bit-identical (asserted: `max |logit delta| == 0` in `prefill_q3k_quad_vs_pair`).

**Codegen gate, first, because this lever's risk is the spill.** In the release object
(`q3k_band_rows::<4, 4>`), `vpdpbusd` stays 20 per rolled group loop — no increase — and the sixteen
accumulators stay in registers: the only `(%rsp)` `zmm` traffic is the `codes`/`coef` zero-init and the
epilogue `lanes` buffer (16 stores, then 12 reloads for the scatter). There is no store/load of an
accumulator inside the block loop, so the 8→16 live `zmm` was absorbed by the 32-register file.

Sample of the quiet rounds (`bench_q3k_decode_codes`, same invocation as above):

| per row-block | ns per half | gain |
|---|---:|---:|
| H=2 (paired, shipped) | 48.15–48.55 | — |
| H=4 (quad) | 46.93–47.89 | **1.4–2.8%** (median 2.6% over the four quiet rounds) |

Four halves buys ~2.6% of the band, not the 4.9% the decode share (17–19%) allows: at H=4 the decode is
already 4× cheaper than at H=1, so one more halving saves only ~4.8 ns of the ~9.7 ns decode, and part
of that moves into the wider pass's longer live ranges.

**End to end**, `prefill_q3k_quad_vs_pair`, five interleaved rounds in one process: the bit-identity
check passed with delta 0, and the median read pair/quad **1.158× (+15.8%)** — which is drift, not the
lever. The host was degraded for that whole run (each pp512 prefill took 52–79 s instead of the ~32 s of
the H=2 run, with a load average of 10 on 8 CPUs from outside this repo, and per-round ratios swinging
0.970–1.492). The band bench is the number to keep: **~2.6%**, far under the 4.9% ceiling and under the
5% gate the H=2 lever used.

**Threshold and state.** Under the pre-registered gate (≥5% pp512, ≥6% band) this does **not** clear, so
`VIPERA_Q3K_QUAD` stays **off**: it is in the tree as a measured lever and a switch for the next probe,
not as a default. `VIPERA_Q3K_PAIR=1` (the default) is unchanged. Re-run
`prefill_q3k_quad_vs_pair` on a quiet host before ever flipping it.

## Weight probe: the code load and its broadcast are ~55% of the paired band

2026-11-28, plan §7 lever #1. Test-only probe (`NO_Q3K_WEIGHT_PROBE`, folded to `false` outside `cfg(test)`):
in the `dpbusd` loop the packed dword comes from a constant instead of `codes[t][k * 16 + word * 4..]`.
The `dpbusd` chain, the activations, `dxs`, the decode itself and the epilogue are untouched, so the
difference prices the 4-byte code read, the `vpbroadcastd` that turns it into a vector, and their
dependency on the decode's stores. No default changes; the probe is not reachable outside tests.

| per row-block, H=2 | ns per half | share of the paired band |
|---|---:|---:|
| paired, real weights | 48.15–48.55 | 100% |
| paired, constant weight dword | 21.4–21.9 | 44.4–44.9% |
| **weight side** | **~26.7** | **~55%** (55.1–55.6% across the four quiet rounds) |

Read against the plan's ≤32% "unexplained cycles" ceiling, this is larger, because the probe removes
more than a load: with a constant dword the compiler materialises the broadcast once and hoists it out
of the block loop, so the ~16 `vpbroadcastd` per row per half disappear as well. Those were never in
the 320-`dpbusd` floor. The gate was "close if the probe is < 8% of the band": it is **55%**, so plan
§7 lever #2 — decoding straight into `u32` order so the band reads 16 bytes per group instead of four
4-byte loads that overlap the decode's 32-byte stores (store-forwarding being the prime suspect) — is
open. Caveat on the number: this ratio was measured while an unrelated process held the box at load
10, and the noisiest rounds read as high as 66%; the 55% is the four quiet rounds, not a best case.

**Re-run with the same tree on a quieter moment (2026-11-28, load 2.9 → 9.4 during the run):** five
interleaved rounds read pair/quad 1.366, 0.948, 1.047, 1.020, 1.058 — **median 1.077× (+7.7%)**, still
7-8 tok/s rather than the 16 tok/s of the H=2 run, because the host never got back to its baseline
(each prefill took 52–76 s instead of ~32 s, and the load average climbed from 1.9 to 9.4 while the run
was going). Two runs of this test now read +15.8% and +7.7% while the band bench reads 2.6%; the spread
between the two end-to-end answers is larger than the effect, so neither is evidence for H=4. Re-run it
on a genuinely idle box before using any end-to-end number for this lever.

## Lever #2 rejected: the band's "four narrow loads" are already one fused broadcast

2026-11-28, plan §7 lever #2. The probe above priced the weight side of the Q3_K band at ~55%, and the
plan named store forwarding as the prime suspect: the decode stores 32 bytes at a time, and the band
then reads four 4-byte dwords out of that store, one per `dpbusd`. The lever was to read all sixteen
bytes once (`VIPERA_Q3K_WIDE`, written and then removed) and broadcast the dwords out of the register.

Band bench, H=2, four interleaved rounds in one process:

| round | four 4-byte loads | one 16-byte load + register broadcasts | gain |
|---|---:|---:|---:|
| 0 | 48.15 | 47.96 | 0.4% |
| 1 | 48.00 | 48.05 | −0.1% |
| 2 | 47.92 | 47.81 | 0.2% |
| 3 | 48.04 | 48.11 | −0.2% |

**Median +0.1%, against a 3% gate.** The parity test was green in every combination (wide on/off ×
quad on/off), so the numbers were right; the code just was not different.

**Why: neither formulation survives codegen.** `_mm512_castsi128_si512(_mm_loadu_si128(..))` followed by
`_mm512_permutexvar_epi32` compiles to `vpbroadcastd (mem)` per word — the H=2 kernel has **0
`vpermd`** and 69 memory-source `vpbroadcastd`. The second attempt, `_mm_loadu_si128` + `_mm_extract_epi32`
+ `_mm512_set1_epi32`, folded the same way: **0 `vpextrd`**, 55 memory-source broadcasts. LLVM
canonicalises "load sixteen bytes, then broadcast one dword of them" into "broadcast-load one dword",
which is one instruction doing both jobs. There is no version of this restructure that is cheaper than
what the compiler already emits, and a 16-byte load is strictly worse than four fused ones because it
needs a separate extract per use.

So the lever is closed, and it also corrects the probe's interpretation: the ~55% weight side is the
**fused broadcast-load instruction itself** (its issue slot and its dependence on the decode's store),
not a store-forwarding penalty on narrow loads. A probe that wants to split those two apart would have
to stop the fold with an opaque load, and even then the ceiling is the three loads it removes — the
same order as the noise this box produces. `CONSTRAINTS.md` §Rejected carries the row so nobody
re-derives it. Nothing is left in the tree: the switch, the kernel branch and the bench arm were
removed after the measurement.

## Q3_K band, re-baselined on a quieter box (2026-11-28, load ~2.2)

Every number in this section comes from one `bench_q3k_decode_codes` run with the machine at load 2.2
(it had been at 8–10 for the H=4 work), repeated twice for the spreads. All arms are timed in the same
process, cache-warm, 200k iterations per round; only rounds 2–5 are printed.

| arm | ns per row-block (per half) | vs the paired band |
|---|---:|---:|
| decode alone | 8.83–9.85 | — |
| band, one half (H=1) | 51.3–54.4 | — |
| paired (H=2, shipped) | 46.4–50.5 | 100% |
| quad (H=4) | 44.6–47.7 | 3.1–9.1% better |
| eight halves over two rows (H=8, N=2) | 52.9–53.2 | **−9.6 to −11.1% (median −10.7%)** |
| no-weight probe | 20.5–22.0 | weight side 55.0–58.0% |
| opaque 16-byte code load | 47.7–51.7 | **−5.6 to +2.5% (median −2.9%)** |
| pre-decoded 320 B blocks | 43.2–46.1 | **+6.3 to +10.8% (median +7.6%)** |

**Reconciliation with the rows above.** The H=2 pairing was recorded at 6.7–14.4% (median 10.5%) on
`55.6–57.7 → 49.2–51.8` ns. Today the same two arms read `51.3–54.4 → 46.4–50.5` ns, i.e. **3.3–8.2%,
median 5.6%**. The pair saves ~3 ns per half in both cases; what changed is the band baseline, which is
~8% faster today than when the 10.5% median was taken. So the honest band-bench figure for this lever is
**~5.5%, not ~10.5%** — the earlier row measured a slower band arm against a normal one, which flatters
the ratio. The end-to-end record (**1.067x pp512**, five interleaved rounds) is unaffected by this and
remains the basis for the default; a fresh pp512 pair on an idle box is the way to settle whether the
band-bench correction changes it.

**Opaque code load: the band is not waiting on the decode's store.** Forcing one 16-byte code load plus
four register broadcasts (the only form the compiler will not fold back) is *slower*, so the fused
`vpbroadcastd (mem)` per code word is already the cheap shape. This closes the half of the weight-probe
question that pointed at store forwarding: the ~7.6% the pre-decoded arm buys is the decode's own
instructions, not a stall the band inherits.

**Pre-decoded blocks: lever #3's ceiling, +7.6% of the band.** `q3k_band_rows_packed::<4, 2>` reads a
320-byte block (256 code bytes + sixteen `f32`) instead of running `q3k_decode_codes` per pass. That
clears the 6% gate ADR-008 pre-registered, but the probe is cache-hot: the real repacked block is
2.91x the bytes of the 110-byte block it replaces, and pp512 streams those bytes from RAM. ADR-008
therefore records option B as designed and deferred — a repacked 6.9 GiB model is ~20 GiB on a 15 GB
box with ~3 GB free, so the traffic cost cannot be measured here at all. Both probes stay in the bench
as `cfg(test)` code so the next machine can re-run them.

## Q3_K at real depths: flat ~6.4 s per chunk, 69% of the first chunk and 44% of a 4k one

2026-11-28, `prefill_long_prompt` (1024 and 4096 tokens), `VIPERA_PROFILE_STEP=1`, 8 threads,
`q8src-imbf-q3km.gguf`, load ~2–3. The question: does the Q3_K work still matter once attention is
growing with depth, or is it a first-chunk effect?

`PROFILE` only prints the phase split as a **running average** over every pass of a kind, which cannot
answer this (thirty-two chunks average into something that describes none of them). The profiler now
also prints `PROFILEPASS`: the split of *this* pass, same switches, purely additive line.

| pass | position | total | `other_dot` (Q3_K + Q5_K) | attention | q4k |
|---|---:|---:|---:|---:|---:|
| 1 (first chunk) | 0–127 | 9.30 s | **6.39 s (69%)** | 0.24 s (3%) | 2.29 s (25%) |
| 85 | ~3.7k | 13.69 s | 6.39 s (47%) | 4.71 s (34%) | 2.56 s (19%) |
| 86 | ~3.8k | 14.01 s | 6.37 s (45%) | 4.93 s (35%) | 2.56 s (18%) |
| 87 | ~3.9k | 14.33 s | 6.28 s (44%) | 5.16 s (36%) | 2.57 s (18%) |
| 88 (last) | ~4.0k | 15.11 s | 6.60 s (44%) | 5.17 s (34%) | 2.63 s (17%) |
| **mean, last 4** | ~3.9k | **14.29 s** | **6.41 s (45%)** | **4.99 s (35%)** | 2.58 s (18%) |

**The absolute cost is flat; only the share moves.** `other_dot` is 6.39 s in the first chunk and
6.41 s as the mean of the last four at ~3.9k — the matmul reads the weights once per chunk whatever the
depth, so this is the same work. Attention grows from 0.24 s to 5.0 s, which is what turns 69% into 44%.

**So decode work still matters at real depths, but it is diluted ~1.5x.** A 10% gain in the Q3_K band
is worth ~0.64 s per 128-token chunk: **6.9% of a first chunk, 4.5% of a 4k chunk**. A long prefill is
dominated by its late chunks, so a band improvement should be scored at about **0.45** of its
first-chunk value, not the 0.68 the short-prompt phase table suggested. It is still the largest single
phase in a late chunk: 45% against attention's 35%.

Caveats: `other_dot` is Q3_K **plus** Q5_K (this model reports q6k ~0 in prefill, so the Q6_K path is
not in the picture), so these are upper bounds for the Q3_K band alone; and the chunk total varies with
the same host noise as everything else in this ledger — the ratio that survives it is the flat 6.4 s.

**Fresh pp512 pair, same evening (load ~2 → 10 during the run).** Re-ran `prefill_q3k_pair_vs_single`
after the band re-baseline correction above, to check whether the corrected 5.6% band figure changes
the default: rounds 1.104, 1.059, 1.086, 1.045, 1.076 — **median 1.076x (+7.6% for the pair)**, all five
positive and the spread 5.6%. The band bench under-reports the lever; pp512 still shows +7.6% (the
earlier run: +6.7%). `VIPERA_Q3K_PAIR` stays on by default, and this is the number it rests on.

**Byte split of the model** (parsed from the GGUF header, 443 tensors, 6976.5 MiB): Q3_K 3756.3 MiB
(53.8%), Q4_K 2486.2 (35.6%), Q6_K 608.6 (8.7%), Q5_K 123.8 (1.8%). `other_dot` in the phase split is
therefore the Q3_K band: Q5_K is 3.2% of `Q3_K + Q5_K`, so a Q5_K improvement is worth a third of a
percent of the phase at most.

## Attention at depth (2026-11-28)

What the walk costs, from the phase split of one 1024-token prompt (default path, load ~2):

| depth | attention | chunk total | share |
|---|---:|---:|---:|
| first chunk (128 tokens of history) | 0.24 s | 9.30 s | 3% |
| late chunk (~3.9k of history) | **4.99 s** | 14.29 s | **35%** |

The band under it is flat (6.39 → 6.41 s); attention is the phase that grows, and it grows as O(n²) in
the score pass. So the first real-depth lever is here, not in the Q3_K kernel.

**The tiled kernel is the only thing in the tree that removes most of it.** `attention_qblock_enabled`
(`Q_TILE=32`, `KV_TILE=64`, one K/V decode per query tile and both GEMMs out of shared tiles) is
measured in its own doc comment at −48% attention and −13% of a chunk set at 3.7k, −52% / −6.7% at
1.5k. It is off by default for a *correctness* reason, not a speed one: the shared kernel is entered at
`entries.div_ceil(QBLOCK) > 1`, so a position's logits depend on how many tokens share its chunk, and
`logits_each_matches_single_passes` fails at position 1 with it on (ADR-005). Speculative decode and the
prefix cache both need a position to be bit-stable across chunkings.

**It re-verifies at −47% attention, in one process.** `pin_attention_qblock` and the ignored test
`prefill_attention_tile_vs_entry` (1024-token prefills alternating the two kernels, `arm:` markers
lining up with the `PROFILEPASS` lines) on 2026-11-28, two rounds, attention of the last three passes:

| arm | round 0 | round 1 | attention series, first pass → last |
|---|---:|---:|---|
| per-entry (default) | 1042 ms | 1012 ms | 248 → 1212 ms |
| tiled | 662 ms | 497 ms | 71 → 641 ms |

That is **−47% (median)**, in the same range as the −48% / −52% records, and it cost nothing in the
chunk total at this depth only because attention is 4% of a 1024-token chunk (1.03 s of 24–25 s — the
host was carrying a VM and running ~2× slow, which the interleaved arms absorb).

The instrument is the point: the switch caches its answer in a `OnceLock`, so before the pin there was
no way to price both kernels in one process. Two processes did not work — one such attempt, with
`VIPERA_ATTN_GEMM=1`, moved q4k, a matvec the switch cannot touch, from 2.6 s to 6.6 s, i.e. the host
moved and the comparison said nothing.

**First lever: make the tiled kernel chunk-invariant.** At 4k attention is 35% of a chunk, so −47% of it
is **~16% of a real-depth chunk** — four times what the best remaining Q3_K lever was worth, and the only
lever in the tree of that size. It is blocked on the reduction order, not on speed: the shared kernel is
entered at `entries.div_ceil(QBLOCK) > 1`, so a position's logits depend on how many tokens share its
chunk. Only after that is worth touching the kernel at all.

## q-block single-entry — 2026-11-28

Makes `attend_rows_shared` run for `entries > 0` when `VIPERA_ATTN_QBLOCK` is on, and pads the fold
to 16 so the GEMM always takes the AVX-512 path regardless of chunk size. Tail rows in
`gemm_avx512` are folded with masked stores instead of a scalar tail. A position's logits no longer
depend on how many tokens share its chunk (`logits_each_matches_single_passes` passes with the
switch on).

Measured on i5-11300H, 8 threads, Qwen2.5-1.5B Q4_K_M, f16 KV:
- decode attention tile vs entry: 44.8 / 33.9 -> 36.7 / 37.9 ms/step
- chunk attention share: ~10% -> ~5-6%
- codegen: no vector traffic through `%rsp` (st=0 ld=0); zmm expected for gemm

Default unchanged at the time (opt-in); it was flipped in the next entry. Branch
`perf/attention-qblock-single-entry`.

## q-block default on — 2026-11-28

The tiled attention kernel (`attend_rows_shared` / `attention_qblock_enabled`) is the default now.
The two commits that made it possible and then took it are in this branch: `attend_rows_shared` runs
for `entries > 0` and the fold is padded to 16, so the reduction order no longer depends on chunk
size, and `logits_each_matches_single_passes` passes with the switch on — the blocker ADR-005 ran into
is fixed, not waived.

One process, i5-11300H, 8 threads, Qwen2.5-1.5B Q4_K_M, f16 KV, ~4k-token prompt:

| arm | attention share of a chunk | chunk wall time |
|---|---:|---:|
| per-entry (`VIPERA_ATTN_QBLOCK=0`) | 22-23% | ~641 ms |
| tiled (default) | 16% | ~622 ms |

At the 1024-token depth, the interleaved rounds in the entry above read 1042 / 1012 ms of attention
per-entry against 662 / 497 ms tiled (**-47%**) — the same kernel, a depth where attention is 4% of a
chunk, so it moves nothing there. Decode is untouched: a step has `entries == 1` and the tiled path is
what it now takes; the earlier note that decode attention was neutral stands.

**NLL on five texts — the gap ADR-004 left, measured 2026-11-29.** ADR-004's five texts were ad-hoc
slices that were never checked in, so this is a different but reproducible set: the first 6000 bytes
of five files (`docs/design/ADR-001-ggml-q4k-bind.md`, `ADR-002-weight-mapping.md`,
`ADR-003-fused-prefill-epilogue.md`, `ADR-006-q4k8-repack-default.md` and `docs/benchmarks.md`),
10,003 tokens, `vipera score ... --ctx 4096 --json`. Two rounds per arm, order reversed in the second
(A then B, then B then A), one process per arm, same box, no other job running; **every digit below
reproduces between the rounds**, so the comparison is not noise.

| text (first 6000 bytes of) | tokens | tile (default) | per-entry (`VIPERA_ATTN_GEMM=0`) | Δ nats | % |
|---|---:|---:|---:|---:|---:|
| `ADR-001-ggml-q4k-bind.md` | 2076 | 3.020785 | 3.018548 | +0.002237 | +0.074% |
| `ADR-002-weight-mapping.md` | 1928 | 2.865355 | 2.865029 | +0.000326 | +0.011% |
| `ADR-003-fused-prefill-epilogue.md` | 2106 | 2.560449 | 2.556229 | +0.004220 | +0.165% |
| `ADR-006-q4k8-repack-default.md` | 1891 | 2.977243 | 2.977802 | -0.000559 | -0.019% |
| `docs/benchmarks.md` | 2002 | 2.823423 | 2.822996 | +0.000427 | +0.015% |
| **all texts** | **10,003** | **2.846178** | **2.844783** | **+0.001395** | **+0.049%** |

Perplexity 17.2218 against 17.1978. Four of five texts get **less** likely, one more — the same
direction as ADR-004's +0.086% over its own five texts, and smaller. So the regrouping is not free and
the default now pays for it: **+0.049% mean NLL**, measured here rather than inherited from ADR-004.
At the resolution ADR-003 quotes for this instrument (~0.003 nats, ±0.1% per text) only the third
text is clearly above the floor, so the mean is the number to read, not the rows. `VIPERA_ATTN_GEMM=0`
is the bit-stable path and the way back.

**Depth sweep — where the crossover is (2026-11-29).** `vipera generate ... --max-tokens 1 --json`,
the `compute` figure from the stage micros (the prompt's prefill plus one decode step), three
interleaved pairs per depth with the order reversed on the even pairs, f16 KV, default threads:

| prompt | tile, median | per-entry, median | Δ | tile / entry tok/s |
|---:|---:|---:|---:|---:|
| 348 tokens | 1.691 s | 1.800 s | -6.0% | 205.8 / 193.4 |
| 809 | 4.065 s | 4.294 s | -5.3% | 199.0 / 188.4 |
| 1785 | 9.131 s | 10.069 s | -9.3% | 195.5 / 177.3 |
| 3641 | 21.405 s | 25.356 s | **-15.6%** | 170.1 / 143.6 |

No depth measured prefers the per-entry kernel, and the gain grows with depth — 6% at 350 tokens, 16% at
3.6k — which is the shape the -47% attention figure predicts, since the tile cuts a phase whose share
grows. One 809-token tile sample read 4.361 s against its neighbours' 4.060 s; the table carries the
medians. Nothing below 348 tokens was measured, so "never slower" is a claim about 348 tokens and up.

**ADR-004's five texts cannot be reconstructed.** Its slices were ad-hoc and were never checked in, and
the documents have moved since: ADR-003's own row pins "ADR-001, first 60 lines" at 1504 tokens, and
those 60 lines now tokenize to 1457. No section boundary of ADR-001 or ADR-003 lands on 986 / 1492 /
1494 / 1697 / 2444. Three approximations were measured anyway — first 3900 bytes of ADR-001, lines
66-334 of ADR-001, and §2 of ADR-003, at 1465 / 1903 / 1358 tokens:

| slice | tokens | tile | per-entry | Δ |
|---|---:|---:|---:|---:|
| ADR-001 opening, approx | 1465 | 2.917849 | 2.916814 | +0.036% |
| ADR-001 §2-end, approx | 1903 | 3.032108 | 3.033876 | -0.058% |
| ADR-003 §2, approx | 1358 | 2.664698 | 2.663312 | +0.052% |
| all three | 4726 | 2.8911 | 2.8919 | -0.026% |

Two worse, one better, the mean moving the other way: at 4.7k tokens this set does not separate the arms
at all. Its absolute values are not ADR-004's either (its "ADR-001 opening" read 3.324126), which is the
other reason it proves no identity. The 10k-token reproducible set above is what measured the penalty,
and it — not these slices — is what a future A/B should use.

**A batched step takes the tile too (fix, 2026-11-29).** With the default on, `cargo test --workspace`
failed at `a_batched_step_matches_every_sequence_run_alone` (batched 7.995487 against alone 8.098078 — a
0.1-logit gap, the softmax grouping and not rounding) and at
`a_batch_that_splits_across_kernel_widths_matches_every_sequence_run_alone`.
The cause was dispatch, not arithmetic: the kernel was decided once per pass, a batch carries one KV
view per sequence so `one_kv_for_all` was false and the pass fell through to the per-entry kernel,
while the same sequence decoded alone took the tile — two reduction orders for one position.
`attend_runs` now splits a pass into runs that share one KV view *and* consecutive positions (a prompt
chunk is one run, a batch is one per sequence) and sends every run through `attend_rows_shared`; both
tests pass, and batched decode was not timed for this fix.

**What this entry does not have.** No `pp512` row: the depth sweep above replaced it. No NLL on
ADR-004's original five slices — see the paragraph above on why they are gone.

**Withdraws:** the "off by default" statements in the entries and ADRs above — "Attention at depth"'s
"it is off by default for a *correctness* reason", ADR-004's status line and ADR-005's "ADR-004 still
holds". The switch is unchanged: `VIPERA_ATTN_GEMM=0` or `VIPERA_ATTN_QBLOCK=0`, either one, restores
the per-entry path, and the tile is read once per process.

Branch `perf/attn-qblock-default-on`.

## W-1a is at parity: the 0.58x was the quantizer inside the kernel — 2026-11-29

`VIPERA_TILED_A` (the ik-style per-256 activation the integer epilogue needs) has been 1.7x slower at
prefill since 2026-11-25. The cause was not the arithmetic: `fill_rows_batch` called
`TiledActivation::new(*activation.x())` on every dispatch, i.e. once per product per worker slice —
**4,032 times for one 128-token chunk**, 7.0 s of CPU in `TiledActivation::new` alone against 6.4 s in
the band it feeds. The per-32 `QuantizedX` never paid this because it is built once per activation in
`OwnedActivation`.

Three fixes, each measured with the same two-arm protocol (`vipera generate --max-tokens 1 --json`,
`compute` micros, 8 threads pinned `taskset -c 0-7`, Qwen2.5-1.5B Q4_K_M, f16 KV, order reversed on
even pairs):

| arm | 708-token prompt (3 pairs) | 3,499-token prompt (3 pairs) |
|---|---:|---:|
| default (`VIPERA_TILED_A` off) | 3.579 / 3.607 / 3.645 s | 22.288 / 23.023 / 23.539 s |
| per-256 band | 3.720 / 3.767 / 3.787 s | 23.366 / 23.889 / 24.140 s |
| **cost** | **+3.9 / +3.9 / +4.4%, median +3.9%** | **-0.7 / +4.9 / +7.2%, median +4.9%** |

(The 3,499-token row is noisy — the middle pair's off arm read 23.54 s against its neighbours' 22.29
and 23.02 — so read it as "a few percent", not as 7%.)

1. **Built once, not per call.** `TiledActivation` is now one activation (not a batch of them) and
   lives in `OwnedActivation` next to `QuantizedX`, borrowed by the band as `[&TiledActivation; B]`.
   This alone took the switch from **1.75x slower** (4.05 vs 3.55 s, before the change) to +13.5%.
2. **Only Q4_K pays for it.** The builder was keyed on `quantizes(ty)`, which is true for Q6_K, Q5_K
   and Q3_K too, so those phases quantized a form no kernel could read: q6_k went 52.03 → 65.89 ms on
   a 128-token chunk. Now it is keyed on the band's own dispatch conditions (`tiled_band_serves`), and
   q6_k is back to 52.31 ms.
3. **Vectorized, and the per-32 form is skipped.** The per-256 quantizer was scalar while the per-32 one
   has been AVX2 since it was written; `simd::quantize_tiled_blocks` is the same 8-lane
   divide/round/`packs` sequence over 256 values, held to the scalar definition bit for bit by
   `quantize_tiled_blocks_gives_exactly_what_the_scalar_definition_gives` (40 adversarial seeds, scales
   compared by `to_bits`). A product the band will read also no longer builds `QuantizedX` or the
   32-value sums: that is the second quantization pass which was worth 13.5% → 2.7%.

A probe that kept every buffer but skipped the quantizer's arithmetic read **3.7821 s against the
default's 3.7841 s** — that is what identified the builder, not the band, as the whole remaining cost,
and it is why the residual ~4% is the 16-value sums plus the vector path's second pass over the block
rather than anything in the kernel. Its codegen is gated: `block_max` and `quantize_block_codes`
PASS `objdump_gate.py` at 0 vector stack traffic, after the inlined form was measured at 33 stores and
53 loads through `%rsp` (the maximum pass's 32 loaded vectors parked in a 1 KB stack array); the
wrapper around them carries 5 stores and 2 loads, the same call-convention spill class as the shipped
per-32 quantizer's 3 and 3.

**What this is not.** It is not a speed win: the switch still costs ~3%, inside this machine's ±3%
noise floor, and it stays **opt-in** because it changes the engine's numbers (NLL +0.45..0.69%,
ADR-005). What it does is remove the objection that killed W-1 from the perf side: the ik epilogue's
ceiling (`PER_BLOCK_EPI_PROBE`: kernel +1.24..1.36x, chunk +14..20% at 8T) is finally reachable, so
the whole question is now the one ADR-005 has been holding — is +0.45..0.69% NLL worth +10..16% chunk
after the ~4% this path costs?

Decode is untouched: a step has `B == 1`, outside the band's `16..=128` window, so it builds the per-32
form exactly as before.

Branch `perf/tiled-a-parity`.

## Attention tile shape: 32x64 is already the best of the four tried — 2026-11-29

With the tiled kernel now the default, attention is the largest phase of a late chunk: on a
3,499-token prompt, `PROFILEPASS` reads attention **42–51%** of the last chunks (q4_k 40–46%, q6_k
8–16%). That made the two tile constants worth a sweep. Two runs per arm, same prompt, 8 threads
pinned, `compute` micros of the whole prompt (baseline 21.96 / 23.46 s — the host moves ±5%, so only
the size of the differences is readable):

| `Q_TILE` x `KV_TILE` | runs | vs baseline |
|---|---|---:|
| **32 x 64 (shipped)** | 21.96 / 23.46 s | — |
| 64 x 64 | 26.42 / 26.46 s | **+18%** |
| 16 x 64 | 24.15 / 27.98 s | worse, and noisy |
| 32 x 128 | 23.22 / 23.27 s | +4% |

No arm wins, so the constants stay. `Q_TILE` alone is bit-identical (each query's result depends only
on the KV tile order, not on how many queries share the pass), which is why it was tried first; the
`KV_TILE` arm does change the accumulation order and would have needed its own NLL row had it won.

Branch `perf/tiled-a-parity`.

## Attention tile at depth: a decode row cost 3-4x the serial kernel, and the tile's own phases — 2026-11-30

**What was found.** Since the tile kernel became the default (2026-11-28) every pass takes it, including a
decode step with one query row, and `attend_entries` returns into it before the `VIPERA_ATTN_KV_SPLIT`
branch is reached. On one thread, one layer, Qwen2.5-1.5B shape (12 heads, 2 KV heads, head dim 128, f16
KV), the tile kernel against the per-entry serial kernel it replaced (`decode_tile_vs_serial_at_depth`,
interleaved arms in one process, best of 5):

| positions | tile (before) | serial | tile / serial |
|---:|---:|---:|---:|
| 1024 | 0.697 ms | 0.173 ms | 4.02x |
| 4096 | 2.874 ms | 0.771 ms | 3.73x |
| 8192 | 5.899 ms | 1.552 ms | 3.80x |
| 32768 | 25.168 ms | 8.052 ms | 3.13x |

Phases of one 64-key tile for one KV head with its six query heads at one row
(`decode_tile_phase_cost`): K decode into the `[dim][keys]` operand 5507 ns, V decode 2590 ns, score GEMM
1720 ns, softmax 1729 ns, value GEMM 1733 ns — 13.3 us, 208 ns a key. Two of those were slow for reasons
that are not the arithmetic: `f16_row_to_f32` and `f16_row_to_f32_strided` called `_mm256_cvtph_ps` from
functions without `#[target_feature]`, so every conversion was a call (the same trap the
`NO_WEIGHT`/test-function rows above describe); and K was written transposed with one scalar store per value.

**What changed, all bit-identical.** One concern, the tile kernel's cost per row:

1. The query heads of one KV head are stacked as the rows of one GEMM when a tile has fewer than four query
   rows (`BATCH_HEADS_BELOW`): `gemm` works in blocks of four rows, so one decode row per head computed four.
2. Row conversions under `#[target_feature]`, AVX-512 for V (`f16_row_to_f32`), and K as a 16 x 16
   register transpose (`f16_rows_to_f32_transposed`) instead of 128 scalar stores a key.
3. `gemm` blocks of 4 rows x 2 vectors (eight accumulators, was four): a fused chain is four cycles deep.
4. The softmax row maximum as a vector maximum (`max_of`) instead of `fold(f32::max)`, a serial chain.

Every output element is still the same fused multiply-add chain in `k` order, the conversions are exact, and
a maximum is order-independent. Held by `gemm_is_the_fused_chain_bit_for_bit`,
`transposed_key_decode_matches_the_per_row_store_bit_for_bit`, `f16_row_conversion_is_exact_at_every_length`,
`max_of_matches_the_scalar_fold` and `batched_group_gemm_is_bit_identical_to_per_head`, and end to end by
`attention_output_bits_hash`: the original and the changed build print the same hash
(`0929ad7cec6c87a5`) over 27 shape/history/width cases (decode rows, small chunks, a 128-row chunk at 3.9k,
f16 and q8_0, one and three workers).

**Result, one thread, same machine, `decode_tile_vs_serial_at_depth` after:**

| positions | tile before | tile after | gain | serial | tile / serial |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.697 ms | 0.203 ms | 3.4x | 0.179 ms | 1.13x |
| 4096 | 2.874 ms | 0.973 ms | 3.0x | 0.773 ms | 1.26x |
| 8192 | 5.899 ms | 2.001 ms | 2.9x | 1.565 ms | 1.28x |
| 32768 | 25.168 ms | 7.937 ms | 3.2x | 6.343 ms | 1.25x |

Prompt chunk, 128 query rows over 1024 / 4096 positions of history, one worker (`prefill_tile_at_depth`,
the original binary and the changed one alternated, three rounds each): 16.1-16.7 -> 10.9-11.2 ms a layer
at 1024 and 61.5-62.5 -> 40.7-41.2 ms at 4096, **-33%** both, every round. Phases after
(`decode_tile_phase_cost`): K 989 ns, V 940, score GEMM 933, softmax 618, value GEMM 971 — 4.5 us a tile.

**What this does not have.** Measured on a Xeon (Sapphire Rapids) VM with one vCPU and no model file, not
on the i5-11300H the rest of this ledger uses: ratios between arms in one process are the claim, absolute
milliseconds do not travel, and a core with one 512-bit FMA unit may gain less from item 3. No end-to-end
tok/s, no multi-thread number, and `logits_each_matches_single_passes` and
`a_batched_step_matches_every_sequence_run_alone` (they need `VIPERA_TEST_MODEL`) were not run; the hash
above is what stands in for them. Decode attention is still one thread: the KV-chunk parallel decode
(2026-11-17, 2.6-2.9x at 4-8k, -16% a step at 4096 on the i5) sits behind the tile branch in
`attend_entries` and is unreachable with the default switches, so making the tile's reduction order
independent of the worker split is the next lever for decode at depth.

## KV blocks: decode attention on several threads, the same bits at every chunk size — 2026-11-30

**Why.** The entry above made the tile kernel cheap per row, but a decode step is still one row on
one thread: `attend_entries` returns into the tile kernel before the `VIPERA_ATTN_KV_SPLIT` branch, so
the 2026-11-17 KV-chunk parallel decode (2.6-2.9x at 4-8k, -16% a step at 4096, on the i5) cannot run
with the default switches. Re-ordering the two branches would give a decoded position the bits of a
different reduction than the same position inside a prompt chunk, which speculative decode and the
prefix cache cannot take.

**What changed.** The history is cut into blocks of `KV_BLOCK` = 1024 positions at fixed absolute
offsets. A row's attention is the in-order merge (`fold_kv_block`) of one softmax state per block,
each state computed from scratch over its block with the same tile walk as before (`walk`): the
first block a row sees is copied, a later one rescales both sides by `exp(m - largest)`. Because a
row's state per block depends only on that row's query and the keys of the block, and the merge order
is the block order, the result does not depend on how many rows share the pass or on which worker ran
which block. A pass of at most 8 rows (`BLOCK_PARALLEL_MAX_ROWS`) over at least 2048 positions
(`BLOCK_PARALLEL_MIN_HISTORY`) runs its blocks on up to `min(max_threads, physical cores)` workers
in contiguous runs, the calling thread taking the first run; a longer pass keeps one worker per tile
of queries and walks that tile's blocks in order, as before.

**Numerics.** A history of at most one block takes no merge: it is the previous kernel bit for bit.
Longer histories regroup the softmax sums, which moves outputs by rounding. This is a numeric change
and it is the one the earlier entries did not make.

**What holds, and how it is checked.**

- One block is the old bits: `attention_output_bits_hash` prints `0929ad7cec6c87a5` for the
  single-block run, the same hash the original build gave over 27 shape/history/width cases (decode
  rows, small chunks, a 128-row chunk, f16 and q8_0, one and three workers).
- Blocks regroup within rounding: `kv_blocks_stay_within_rounding_of_the_unsplit_walk`, 1, 4 and 40
  rows over five blocks, worst output difference 1e-5 of the largest output or less.
- A position's bits do not depend on the chunk: `kv_blocks_give_a_position_the_same_bits_at_any_chunk_size`,
  every row of chunks of 1, 2, 5, 33 and 40 rows equals the same position run alone, at a 128-position
  block over 700 positions and the default block over 3000.
- Nor on the worker count: `kv_blocks_give_the_same_bits_at_any_worker_count`, 1, 3, 8 and 70 rows
  over 5000 positions on 1, 2, 3, 4, 5 and 8 workers, bit for bit.

**Cost of the merge and of starting the workers, measured.** One core only, so this is the price and
not the gain: `decode_tile_vs_serial_at_depth`, one layer, four workers against one on a machine
that has one core (the extra threads only time-slice), best of 5:

| positions | one worker | four workers | difference |
|---:|---:|---:|---:|
| 4096 | 0.853 ms | 1.087 ms | +0.234 ms |
| 8192 | 2.029 ms | 2.200 ms | +0.171 ms |
| 32768 | 7.859 ms | 8.810 ms | +0.950 ms |

The prompt-chunk path (128 rows over 1024 / 4096 positions, one worker) against the build before the
split, ten interleaved rounds each on a VM that alternates between a fast and a slow state:
minimum 34.69 -> 34.76 ms a layer at 4096 and 9.66 -> 8.87 ms at 1024, medians 44.4 -> 46.8 and
11.9 -> 12.5 ms. The fast-state minima agree; the medians differ by a few percent, inside what this
VM does between two runs of the same binary, so a cost under about 5% is not resolved here.

**What this does not have.** No multi-core measurement: one vCPU, no model file, and not the i5 the
rest of this ledger uses. A model, not a measurement: one layer at 4096 positions is 0.853 ms on one
worker and four workers each take a quarter of the blocks plus a fixed cost of the order of the
difference above or less (a real second core does not pay the time-slicing), so roughly 0.3-0.45 ms,
2-2.7x; at 32768 positions 7.9 ms becomes about 2-3 ms. Whether the i5's four cores give that, and
what it does to a decode step, has to be read off `vipera generate` at depth with and without the
change. `logits_each_matches_single_passes` and `a_batched_step_matches_every_sequence_run_alone`
(they need `VIPERA_TEST_MODEL`) were not run.

## H1 integer epilogue on the per-256 band — below the gate — 2026-11-29

Branch `perf/epilogue-int` from `9a90365`, switch `VIPERA_EPI_INT` (default off, `env_truthy`), wired
only into `q4k_matvec_tiled_range_a`, so `VIPERA_TILED_A=1` is required to reach it. The i32
accumulator takes the 6-bit weight scale through `vpmulld`; the min term stays in float; the float
epilogue collapses to one `cvt`+`fma` per `(row, 256 block)`. The new
`q4k_int_epilogue_matches_the_scalar_definition` pins that path by `to_bits`; `cargo check`,
`cargo fmt --check` and `cargo test -p vipera-backend-cpu --lib` are clean (145 passed).

Ceiling probe on the same tree (`VIPERA_EPI_PROBE`, test-only, default off): kernel **1.336 / 1.346 /
1.404x** on my re-run (agent: 1.357 / 1.305 / 1.383x; switch-unset control 0.999x). That is an upper
bound — the probe also cuts the loop-carried `facc` dependency.

NLL, six fixed 6000-byte texts, `VIPERA_TILED_A=1`, EPI_INT off vs on, two deterministic repeats:
`t1 −0.001898 · t2 +0.002300 · t3 +0.001870 · t4 +0.000240 · t5 −0.002601 · t6 +0.009696` nats.
The pre-set `±0.003 nats/text` gate fails on t6. The owner explicitly accepted that delta as inside
the already-signed `+0.45..0.69%` numeric envelope and ordered B7 to run rather than weakening a
check silently.

Chunk, 337-token prompt, `generate --max-tokens 1 --json`, `micros.compute`, 8T pinned
`taskset -c 0-7`, five alternating pairs with the order reversed, `VIPERA_TILED_A=1` on **both**
arms so only the epilogue differs:

| pair | EPI_INT=0 (s) | EPI_INT=1 (s) | on/off |
|---|---:|---:|---:|
| 1 | 1.626385 | 1.665660 | 1.0242 |
| 2 | 1.681377 | 1.572066 | 0.9350 |
| 3 | 1.660281 | 1.606452 | 0.9676 |
| 4 | 1.667107 | 1.624859 | 0.9747 |
| 5 | 1.776785 | 1.763885 | 0.9927 |

Median off **1.667107 s**, on **1.624859 s**, ratio **0.9747 = −2.53%** with 4/5 pairs faster.
That is under the ≥3% gate and inside this machine's ±3% noise, so **no PR**. Codegen gate note:
`objdump_gate.py` on `q4k_tiled_matvec_worker::<128>` is not applicable to this AVX-512 band —
baseline `zmm=537`, vector stack `st=11 ld=10`; EPI_INT `zmm=718`, `st=13 ld=10`, plus 9 `vpmulld`
and 9 `vpaddd`. The script's `zmm=0` rule targets a different, 256-bit kernel.

Conclusion: one-op-per-256 collapse is worth ~2.5% of a chunk end-to-end, not the **+26..31% chunk**
upper bound derived in this section as `(1.34–1.40x − 1) × 0.765` q4k share (`taskset -c 0-7
VIPERA_THREADS=8 VIPERA_EPI_PROBE=1 cargo test --release -p vipera-backend-cpu --lib -- --ignored
--nocapture q4k_tiled_batch128_throughput`, agent + controller re-run above). The older 1.24..1.36x
probe in ADR-005 §5 implied +18..28% on a different tree and is not the number quoted here.
Toolchain for this window: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, commit `9a90365`.
Branch closed. Next hypotheses were OE-1 (dual-int8 rows) and IK-1 (`Q8_1_R8` staging), both since
closed at their own pre-code probes.

## W-3 Q6_K integer epilogue — the probe's −7.4% does not transfer — 2026-11-29

Branch `perf/q6k-epi-int`, switch `VIPERA_Q6K_EPI_INT` (default off, `env_truthy`). The six-bit weight
scale moves into the i32 accumulator; two 16-value groups sharing one activation scale are summed
before one `cvt`+`fma`, i.e. **eight** float steps per `(row, 256 block)`, not one. Q6_K has no min
term — the +32 bias stays in i32. OFF keeps the original per-group float statements. New test
`q6k_int_epilogue_matches_the_scalar_definition` compares by `to_bits`; 145 tests pass, fmt/check/
clippy clean.

B5: `objdump_gate.py` on `q6k_matvec_tiled_range::<128>` is not applicable to this AVX-512 kernel
(baseline `zmm=305`, vector stack `st=2 ld=2`; new `zmm=604`, `st=4 ld=2`, +9 `vpmulld`), same
class of gate note as H1.

B6, six fixed 6000-byte texts (`vipera score --json`, 8T pinned), off → on:
`t1 −0.002959 · t2 +0.001577 · t3 −0.000390 · t4 −0.001451 · t5 −0.000366 · t6 −0.003464` nats.
No regression; t6 improves. Gate passed.

B7, 337-token prompt, `generate --max-tokens 1 --json`, `micros.compute`, 8T pinned, five
alternating pairs with reversed order, no other switch changed:

| pair | off (s) | on (s) | on/off |
|---|---:|---:|---:|
| 1 | 1.537925 | 1.550471 | 1.0082 |
| 2 | 1.601559 | 1.561918 | 0.9752 |
| 3 | 1.575047 | 1.562972 | 0.9923 |
| 4 | 1.568017 | 1.569741 | 1.0011 |
| 5 | 1.598231 | 1.598140 | 0.9999 |

Median paired ratio **0.99994 (−0.01%)**, ratio of medians 1.575047 → 1.562972 (−0.77%), 3/5 pairs
faster. Under the ≥3% gate, inside noise — **no PR**. The probe's 1.173x / −7.4% came from a
cache-hot B=16 kernel bench; the engine runs B=128 and the real path adds 16 `vpmulld` plus two
coefficient tables. Same lesson as H1: a probe that deletes arithmetic prices an upper bound, not
a delivered gain. Toolchain `rustc 1.99.1`, commit `9a90365`.

## IK-2 `_R4` in-place Q4_K repack — 5.4% slower — 2026-11-29

Branch `perf/q4k-r4-inplace`, switch `VIPERA_Q4K_R4` (default off, `env_truthy`), load-time
permutation of each four-row group into the ik `_R4` plane order (8 f16 d/dmin, `scales_h`,
`scales_l`, 512 quant bytes), decoded in the band by fixed shifts instead of `get_scale_min_k4`.
Same 144 B/row, no GGUF type, no on-disk format. OFF passes `None` and restores the byte-identical
GGUF path. Bit-identity is proven two ways: `q4k_r4_band_is_bit_identical_to_the_gguf_band` (5
shapes incl. odd rows, `to_bits`) and `q4k_r4_repack_is_a_pure_byte_permutation` (inverse
reconstruction byte-for-byte); both pass in release with the switch on. The 100-prompt end-to-end
comparison was **not run** — not claimed.

B5: gate not applicable to the AVX-512 band; relative to baseline `zmm=537` unchanged, vector stack
`st 11→12 ld 10→12`, branches 140→308 (both arms compiled in), 45 new `vpextrd` from the
fixed-shift decode.

B7, 337-token prompt, `generate --max-tokens 1 --json`, `micros.compute`, 8T pinned, five
alternating pairs, no other switch changed (`VIPERA_TILED_A` off — it would bypass the repacked band):

| pair | off (s) | on (s) | on/off |
|---|---:|---:|---:|
| 1 | 1.498799 | 1.586814 | 1.0587 |
| 2 | 1.529898 | 1.579014 | 1.0321 |
| 3 | 1.514655 | 1.622933 | 1.0715 |
| 4 | 1.534554 | 1.604865 | 1.0458 |
| 5 | 1.546000 | 1.629447 | 1.0540 |

Median paired ratio **1.05398 = +5.4% slower**, 5/5 pairs slower — decisively under no gate.
The pre-code probe's 10.94% scale share was an optimistic ceiling (constant scales let LLVM fold two
int→f32 conversions, exceeding the 8.8% measured for the *whole* unpack), and this kernel uses
16-byte rather than ik's 32-byte loads. No PR. Toolchain `rustc 1.99.1`, commit `9a90365`.

## Where the prefill gap actually is: per-MAC density, not bytes — 2026-11-30

Attribution run, no source change. Box: i5-11300H (4C/8T), governor `powersave`, `taskset -c 0-7`,
`VIPERA_THREADS=8`, Qwen2.5-1.5B Q4_K_M, binary from `9a90365`, `rustc 1.99.1`, commit `204f7bc`.
ik_llama.cpp `1180df7`, `llama-bench -p 512 -n 0 -t 8 -r 1 -ngl 0`.

**Work per token, from the GGUF rather than assumed** (`gguf` reader over the same file):
applied matmul params **1310.3 M**/token → **2.622 GFLOP/token** (`token_embd` 233.4 M is a row
lookup, `output.weight` 233.4 M is projected only for the final position). Per 128-token chunk: Q4_K 284.7 GFLOP, Q6_K 50.7 GFLOP, total 335.4.

**Phase split, 511-token prompt, `VIPERA_PROFILE_STEP=1`, 3 runs (median chunk = 560 ms):**

| phase | ms/chunk | GFLOP/chunk | GFLOPS | share of time |
|---|---:|---:|---:|---:|
| q4_k band | 418 | 284.7 | **681** | 75% |
| q6_k band | 98 | 50.7 | **517** | 18% |
| attention | 24 | — | — | 4% |
| rope/kv_write/elem/proj/rest | 20 | — | — | 4% |
| chunk | 560 | 335.4 | **599** | |

**Machine ceiling, measured** (`/tmp/peak_dpbusd.c`: 8 independent `vpdpbusd` ymm accumulators on
constant registers, 40 M×8 per thread, so this is the pure register peak, no loads):

| threads | GFLOPS |
|---:|---:|
| 1 | 190 |
| 4 | 630–683 |
| 8 | 742–759 |

**Paired A/B in one window** (the box drifts ~15% between windows; both engines lost ~15% against
the numbers recorded on 2026-11-29, so only the ratio is usable):

| pair | vipera pp512 | ik pp512 | ik/vipera |
|---|---:|---:|---:|
| 1 | 188.5 | 220.3 | 1.168 |
| 2 | 186.4 | 223.8 | 1.200 |
| 3 | 187.9 | 223.2 | 1.188 |

Median **1.188x**. Whole-engine: vipera **493 GFLOPS**, ik **585 GFLOPS**, peak 742.

**What the gap is made of.** Bytes are idle: one 128-token chunk streams 1110.8 MB (all weights
once) in 0.56 s = **2.0 GB/s** against a ~40 GB/s read ceiling, so the chunk is pure ALU and batch
size, prefetch and byte-focused repacks cannot move it. In same-window scale (our chunk at ik's
speed = 678 ms, q4_k 506, q6_k 119, other 53):

1. **q6_k runs at 57% of peak against q4_k's 76%** → 4.3% of a chunk if it reached q4_k's rate.
   The Q6_K tiled path is the least efficient kernel in the chunk.
2. **Non-matmul phases are 8% of the chunk and 0 GFLOP** → ~3.5% if ik's overhead is half of ours.
3. **The rest, ~11 points, is q4_k instruction density**: the same MACs, ~10% more instructions per
   MAC. ik's whole engine sits at 79% of peak, so its q4_k is above that; ours is at 76%.

Thread scaling says SMT is already used: our engine is 1.30x faster on 8 threads than on 4
(8T/4T = 0.761 / 0.768 / 0.772 / 0.778 over four alternating pairs), while the register-only loop
gains only 1.11x — so nothing is being left by "the second thread is idle".

**What this closes.** The gap is not bandwidth, not batch, not a due-to-SMT scheduling loss, and not
a phase that can be skipped. Epilogue arithmetic was the cheapest thing to try and it is now
measured at ~0 three times (H1 −2.5%, W-3 −0.01%, IK-2 slower); this section says why: the kernel
was already at 76% of a peak that only a register-only loop reaches.

**What survives.** The one structural difference nobody has isolated is the *load* count in the
band. IK-2 bundled a `qs` 4-row interleave with a fixed-shift scale decode, and its own B5 blamed
the 45 `vpextrd`; the `qs` sharing half was never measured on its own. That is the next candidate,
and it needs a no-op probe first (`bench_q4k_schedule_probe`-style) under the usual 3% rule.

## Attention tile "cheaper per row" (imported patch) — no gain on this machine — 2026-11-30

Patch delivered from another agent (`vipera-attention-tile.patch`, code hunks only; its README row and
ledger section were **not** taken). Branch `perf/attn-tile-rows` from `6bfea5a`, one commit. Changes
`model.rs` + `simd.rs`: for a tile narrower than four query rows it stacks one KV head's query heads
into one GEMM (`BATCH_HEADS_BELOW = 4`), decodes V with AVX-512 and K through a 16x16 register
transpose, and uses a vector softmax max. `cargo build --release`, `cargo fmt --check` and
`cargo clippy -D warnings` clean; `cargo test -p vipera-backend-cpu --release --lib` **149 passed**
(the four new bit-exactness tests included: batched-group GEMM = per-head, transposed K decode = the
strided store, `gemm` = the fused chain, `max_of` = the scalar fold).

**The claim was measured against the wrong baseline.** The patch reports "decode row 3.0–3.4x
faster"; on this box that is `tile-batched / tile-per-head`, and the **serial** path was already
faster than either. `decode_tile_vs_serial_at_depth`, i5-11300H, 8 threads pinned:

| history | tile batched | tile per-head | serial | batched vs serial |
|---:|---:|---:|---:|---:|
| 1024 | 4.8 ms/token | 9.1 | 4.3 | +12% slower |
| 4096 | 20.5 | 38.0 | 18.8 | +9% slower |
| 8192 | 45.5 | 81.0 | 42.6 | +7% slower |
| 32768 | 197.9 | 338.7 | 185.3 | +7% slower |

**In the engine it is noise.** 4096-token prompt, ctx 8192, 8T pinned, `VIPERA_PROFILE_STEP=1`,
first decode step (attention is 65% of it):

| build | step | attention |
|---|---:|---:|
| unpatched `6bfea5a` | 94.6 / 95.0 ms | 63.2 / 63.7 ms |
| patch | 95.3 / 96.7 ms | 61.8 / 64.7 ms |

The harness' per-layer figure (0.73 ms) is 3x below what the engine spends on attention at 4096
(~2.25 ms/layer), so its ratios never modelled this path and were never going to transfer. Prefill is
untouched by construction: `BATCH_HEADS_BELOW = 4` never fires at the 32-row prefill tile.

**Why it is not merged:** no gain here, and it carries no production switch — the "off" arm is
`#[cfg(test)]` only, so the repo's fallback rule (`vipera-perf-loop` §1.3) has no exit. Branch kept
for the record; nothing in the tree's defaults changed.

## Decode attention at B=1 takes the tile and one thread — 2026-11-30

Not a change, a reading, after importing the attention-tile patch made the decode numbers not add up.
Qwen2.5-1.5B Q4_K_M, i5-11300H, 8 logical CPUs, `VIPERA_PROFILE_STEP=1`, 4096-token prompt,
ctx 8192, first decode step (`this pass`):

| threads | attention | step |
|---:|---:|---:|
| 1 | 55.9 / 57.2 ms | 145.3 / 147.8 |
| 8 | 61.2 / 63.0 | 93.2 / 96.5 |

Attention does not move with `VIPERA_THREADS`: **decode attention is single-threaded here**, and the
8-thread `step` gain is all matvec. The cause is the dispatch, not a lost thread: a decode pass is
one entry, `attend_runs` finds one run, and hands it `workers = max_threads().min(1.div_ceil(QBLOCK))`
= 1 (`model.rs`, `attend_runs`). The tile kernel it then runs splits its KV walk by *entries*, so with
one entry there is nothing to split. `VIPERA_ATTN_GEMM=0` (per-entry path, `attention_streaming_heads`,
which splits by *heads*) with the same prompt:

| ctx | tile (default) | per-entry | attention | step |
|---:|---:|---:|---:|---:|
| 1024 | 15.5 / 16.4 ms | 3.4 / 3.8 | −77% | 44.2 → 34.5 (−22%) |
| 4096 | 61.2 / 63.0 | 8.2 / 8.6 | −86% | 94.9 → 37.9 (−60%) |

40 greedy tokens at 4096 are the same text on both paths, but the two softmax orders are not
bit-identical (CONSTRAINTS §Rejected, 2026-11-28 row), so this is a numeric-policy decision, not a
free swap. **Nothing changed in the tree.**

Why the harness that came with the patch read lower than the engine: `decode_tile_vs_serial_at_depth`
calls `attend_rows_shared` 488 times over the same 4 MB of KV and keeps the best of five, so it
measures a hot loop; the engine walks the same KV once per layer, cold. Same kernel, 1.36 vs
2.2 ms/layer. The harness' *ratios* still held — its serial arm is the same one measured above.

## Where the Q6_K tiled band's 43% goes: three instruction streams, not one — 2026-11-30

Branch `perf/q6k-split-probe`, test-only probes (no default touched). Shape 8960x1536, `B = 16`,
8 copies, one call, `taskset -c 0-7 VIPERA_THREADS=8`, release, best of 3, single-threaded kernel:

| arm | time | vs real |
|---|---:|---:|
| real | 23.0 / 23.4 ms | — |
| unpack skipped (`NO_UNPACK_PROBE`, existing) | 22.0 | 1.08x, **7.4%** |
| epilogue folded (`NO_EPI_PROBE`, existing) | 19.9 | 1.17x, **14.7%** |
| weight load + broadcast → constant (`NO_WEIGHT_PROBE` on the Q6_K band, new) | 18.4 / 18.5 | 1.24–1.27x, **~20%** |
| all three off | 12.7 / 13.1 | 1.79–1.82x, **43–45%** |

The three shares are additive to within noise (7.4 + 14.7 + 20 = 42%, all-off = 43–45%), so the
missing 43% is **not** one bottleneck: it is three per-`dpbusd` instruction streams of comparable size.
Each needs a different contract, and none of them is a tighter loop:

1. **6-bit unpack, 7.4%** — removable only by a load-time repack at 256 B per 210-byte block (1.35x the
   bytes, so it is a traffic trade, ADR-008's problem).
2. **Epilogue, 14.7%** — four vector ops plus two broadcasts per (row, sub-block); removable by a
   per-256-block activation scale (`block_q8_K`), which this repo's one-scale-per-32 activations do not
   allow.
3. **Scalar weight load + `vpbroadcastd` per `dpbusd`, ~20%** — the same instruction pair already priced
   at +29–56% for Q4_K (CONSTRAINTS §Rejected, repack row). It is the largest single item here too, and
   the one with a known shape on the other side: row-contiguous `i8` weights and a vector activation load.

`NO_WEIGHT_PROBE` was previously reachable only from the Q4_K band; `q6k_tile_rows` now takes the same
test-only flag (`tiled_no_weight()` folds to `false` outside `cfg(test)`). Both probes read a runtime
bool, so the "real" arm carries one predictable compare per `dpbusd` that the shipped build does not.

## The Q6_K split is instruction issue, not traffic: same shares from 0.3 MB to 11 MB — 2026-11-30

`bench_q6k_working_set_probe`, branch `perf/q6k-l2-probe` on top of the split probe. Same four arms,
three working sets, `B = 16`, 3 rounds after a warm-up call, single-threaded kernel:

| set | real | unpack | epilogue | weight load+broadcast | all three |
|---:|---:|---:|---:|---:|---:|
| 0.32 MB (L2) | 0.073 / 0.075 ms | 8.1 / 11.9% | 17.7 / 20.0% | 24.1 / 24.2% | 52.4 / 54.1% |
| 1.29 MB (L2) | 0.296 / 0.295 | 9.2 / 7.1% | 17.2 / 16.0% | 24.2 / 22.2% | 52.0 / 50.8% |
| 11.29 MB (L3) | 2.711 / 2.854 | 10.3 / 9.7% | 17.7 / 17.7% | 22.4 / 26.1% | 52.2 / 54.1% |

The shares are flat across a 35x working-set change, so the 43-45% is **instruction issue and the
`dpbusd` chain's feed**, not bandwidth: caching the rows removes none of it. The earlier 43% figure was
taken at 90 MB (8 copies), where DRAM stalls diluted the shares; in cache they are 51-54%, i.e. a
~2.1x ceiling for all three, not 1.8x. The weight load + broadcast stays the largest single item at
every size (22-26%), which is the same instruction pair the Q4_K repack row priced at +29-56%.

## The other end of the Q6_K weight share: repacked `i8` rows are 2.46x — 2026-11-30

`bench_q6k_repack_ceiling`, branch `perf/q6k-l2-probe`. Two inner loops over the same 512x1536 x16 work
(384 `dpbusd` per row on both sides, 16 registers of accumulators, 3 rounds, 8 calls per round):

| loop | ns/row | cycles per `dpbusd` |
|---|---:|---:|
| shipped tile: 210-byte block, 6-bit unpack, 4-byte load + `vpbroadcastd` per `dpbusd` | 281.6 / 282.4 / 284.3 | ~2.5 |
| repacked: 64-byte row-contiguous `i8` weight load against a 64-byte activation load | 114.4 / 114.7 / 115.5 | ~1.04 |

**2.46x**, stable across three runs, at 0.81 MB (L2). The repacked loop sits at ~1 `dpbusd`/cycle, i.e.
the machine's issue limit for `vpdpbusd`, and pays one 16-lane reduce per row per column.

Read it as a ceiling, not a forecast. The repacked loop has no scales and no unpack in it: a real port
still needs the Q6_K per-(row, 16-group) coefficient applied somewhere, and the last section priced
the epilogue at 17-20%. Even so, this is the largest single lever the split probes found, it is the
same shape llama.cpp's repacked blocks use, and it is what CONSTRAINTS §Rejected's Q4_K repack row
already points at — for Q4_K the equivalent pair was priced at +29-56%, here the whole restructure is
worth up to 2.46x. The cost is the same as ADR-008's: 256 bytes of repacked `i8` per 210-byte block,
1.22x the bytes, traded against a streaming budget that matters for Q4_K's 1112 M parameters but not
for Q6_K's 198 M.

### 2026-11-30 — a lone entry's tile, split by head (`VIPERA_ATTN_TILE_HEADS`)

Decode at B=1 is one row, so `attend_rows_shared` had one tile and its `workers =
max_threads().min(entries.div_ceil(32))` was 1: the tile ran on a single thread even with eight. The
heads inside a tile are independent — a head's score GEMM, its softmax row and its value fold read
only that head's slice of the same decoded K/V tile — so the workers can split `head_first..head_last`
instead of the entries. On, by default, `VIPERA_ATTN_TILE_HEADS=0` puts the one-worker arm back.

The split is bit-identical, not an approximation: `qblock_head_split_is_bit_identical_to_one_worker`
runs the same call at 2, 3 and 8 workers and compares the output slices with `assert_eq!` on `f32`,
and a 40-token greedy run is the same text as the one-worker arm. That is the difference from
`VIPERA_ATTN_DECODE_ENTRY`, which dispatches to the per-entry path and is 2.25x but is only within
rounding, so it fails the batch parity tests and stays off.

i5-11300H, `VIPERA_THREADS=8`, ctx 8192, five interleaved pairs (step ms, switch off → on):

| pair | off | on | ratio |
|---|---:|---:|---:|
| 1 | 90.37 | 58.90 | 1.534x |
| 2 | 90.80 | 58.30 | 1.558x |
| 3 | 93.00 | 58.26 | 1.596x |
| 4 | 96.15 | 64.74 | 1.485x |
| 5 | 97.46 | 62.24 | 1.566x |

Median **1.55x** on the step, attention 59-65 ms → 28-32 ms. Contexts: 1024 step 46.5 → 39.6
(attn 17.1 → 9.1), 4096 step 94.3 → 63.9 (attn 63.0 → 30.6).

It is not the per-entry path's 2.25x because every head-split worker still decodes the K/V tile for
its own head range — two KV heads over eight workers means the rows are decoded four times over —
and one query row per GEMM is the tile's worst shape. Sharing the decode across workers while
keeping the split (a per-kv-head broadcast tile) is the next lever here.
### 2026-11-30 — a live repack of the unpack, Q6_K and Q4_K (`VIPERA_Q6K_REPACK`, `VIPERA_Q4K_REPACK`)

The split probes priced the unpack at 7.4% of the Q6_K tile and asked what a repacked layout would
buy. This is the real kernel: both types now keep a matrix-wide copy of their codes at one `u8` per
weight — `w[(b * rows + r) * 256 + v]`, the exact addresses the per-call unpack writes — built on the
first product of a tensor and reused by every later token, so the unpack leaves the token loop. The
scales, the `dpbusd` band and the epilogue are the shipped ones, untouched. Bit-identical to the
shipped kernel by construction (`q4k` and `q6k` arms assert `to_bits()` equality in
`q4k_matvec_tiled_matches...` and the Q6_K tiled test), and 40 greedy tokens come out the same text.

Both switches are off. The measurements say the repack loses, and they say why:

| arm | shipped | repacked | delta |
|---|---:|---:|---:|
| Q6_K, decode 4096, step ms | 59.88 / 59.79 / 59.25 / 63.48 / 58.45 | 60.30 / 62.23 / 64.91 / 63.29 | +5.9% (median) |
| Q4_K, decode 4096, step ms | 60.96 / 64.53 | 64.82 / 67.42 | +5.3% |
| Q4_K, prefill chunk ms (1024 tokens) | 567.4 / 574.3 / 574.4 | 664.9 / 662.0 / 670.4 | +17% |
| Q4_K section inside the chunk | 420.9 / 427.0 / 425.4 | 515.8 / 513.6 / 523.6 | +22% |

The unpack is not what the split probe's arithmetic suggested it was, because the unpack is not the
thing the weight stream pays for. Decode and prefill both stream the weights every token, and the
repack makes that stream 256/210 = 1.22x wider for Q6_K and 256/144 = 1.78x wider for Q4_K. Replacing
a few ALU ops per 4 weights with 22-78% more bytes is a loss on a bandwidth-bound path, and the
split probe's own working-set sweep said the same thing from the other side: the Q6_K shares barely
moved from 0.32 MB to 11.29 MB, so the kernel is issue-bound on unpack and weight-load instructions,
but the *bytes* still have to come from somewhere, and the repack adds them.

So the 2.46x ceiling is still standing, and this path does not reach it: the ceiling assumed the
group-major layout — 64-byte weight loads, lanes holding different 16-value groups, one scale
multiply per 8 groups — which is a different kernel from this one, not a different store of the same
codes. That rewrite is the honest next step, and its cost is the same 1.22x (Q6_K) it always was, so
it also has to win back the bandwidth before it can win the loop. Q4_K's 1.78x makes it a prefill
question, and prefill's answer here is already no.

## QK-1 at the engine's batch: the unpack is not one of the streams there — 2026-11-30

The Q6_K split probes ran at `B = 16`, where a band unpacks its row window once for a single tile
half. Prefill calls the same kernel at `B = 128`, i.e. eight halves against that one unpack, so the
shares cannot be carried across widths without checking. `bench_q6k_split_at_engine_batch`, one core
(`taskset -c 2`), release, best of three per arm over two rounds, shape 8960x1536, `rustc 1.99.1`,
`a358614` plus the probe:

| arm | B=16, 4 copies (45 MB) | B=128, 1 copy (11 MB, L3) |
|---|---:|---:|
| real | 11.96 ms | 17.46 ms |
| unpack skipped | **10.0%** | **0.7%** |
| epilogue folded | 15.7% | **19.9%** |
| weight load + `vpbroadcastd` → constant | 23.2% | **27.7%** |
| all three | 47.8% (1.92x) | **53.9% (2.17x)** |

At the width the engine actually runs, the 6-bit unpack is **not** a stream: it is 0.7% of the band,
because eight tile halves share one window unpack, where the B=16 probe charged it to a single half.
The split therefore has two contracts at B=128, not three — the epilogue (~20%) and the scalar weight
load + broadcast (~28%) — and they still add up (20 + 28 = 48% against 53.9% measured), so neither
one is hiding the other. The two-stream ceiling is **2.17x** for the band, which is where the
group-major repack's measured 2.46x inner loop has to be read from.

QK-1 closes as "measured, and the answer moves with the width": the unpack item it was chasing is a
`B = 16` artifact, and the real lever here is the same weight-load/broadcast pair the Q4_K band priced
— row-contiguous `i8` weights with a vector activation load, not another unpack trade.

### 2026-11-30 — QS-1: the band's weight load is free, the broadcast is not (`SHARED_WORD_PROBE`)

QS-1 asked whether loading one 32-byte window of `qs` words for four rows (`IK-2`'s load-sharing half,
measured alone this time, with `q4k_scale_min` untouched) would move the Q4_K band. The probe
(`SHARED_WORD_PROBE`, `#[cfg(test)]`, default off, unreachable in a release build) does the optimistic
version of that idea rather than the literal one: each group loads row 0's 4-byte word once and one
broadcast feeds all four rows' `dpbusd`, so the band issues two loads and two broadcasts per group
instead of eight and eight. `bench_q4k_shared_word_probe`, B=128, five interleaved pairs, best of three
per arm, one core (`taskset -c 2`), shape 8960x1536 and 1536x8960, `rustc 1.99.1`, commit `a358614`
plus this probe:

| arm | 8960x1536 | 1536x8960 |
|---|---:|---:|
| shared load, load+broadcast once per four rows | 1.4160x / 1.4332x | 1.4896x / 1.5231x |
| **control**: shipped kernel, weight load dropped outright | **0.9899x / 0.9948x** | **0.9937x / 1.0067x** |

(Two independent sessions, each a median of five interleaved pairs; both listed because the probe's
own spread is ~2 points and the conclusion must not depend on the better run.)

The control is the answer. Removing the 4-byte load and keeping the broadcast changes nothing
(0.99x, both shapes), so there is no load to share: `vpbroadcastd zmm, m32` is one fused uop and the
load port is not what binds this band. The 1.42x / 1.52x the idealized arm shows is the **broadcast**
it also removed — six of eight `vpbroadcastd` per group — and no four-row sharing kernel can remove
those: every row needs its own weight vector in the operand, and getting one from a shared 16-byte
load costs `vpextrd` + `vpbroadcastd` per row, which is what made `_R4`/IK-2 5.4% slower.

So QS-1 closes at 0% of the q4_k section against its 4% gate, and the number it leaves behind is the
prize for the one shape that *can* amortise the broadcast: a transposed tile — weight dwords across
16 rows, activation codes in the broadcast lane — one `dpbusd` per 16 rows. It streams the same 64
bytes per `dpbusd` (16 rows x 4 weights) and issues a sixteenth of the `dpbusd`, which is the
`CPU-contract` rewrite `CONSTRAINTS.md` §Rejected already points at and the 2026-11-30 repack entry
called the honest next step. This probe is the size of that prize (broadcast ~30% of the band), not a
forecast for any kernel built today.

Baseline the same window (HEAD `a358614`, `target/release/vipera`, i5-11300H, 8T `taskset -c 0-7`,
`VIPERA_THREADS=8`, Qwen2.5-1.5B Q4_K_M): decode step median **30.745 ms** (32.5 tok/s), q4_k 21.03 ms,
q6_k 12.30 ms, 100 samples; prefill 510 tokens 2.74 / 2.90 / 2.80 s wall against 0.53 / 0.54 / 0.51 s
of model load, chunk passes 514 / 553 / 542 / 552 ms per 128-token chunk (~215-250 tok/s).

## B0 2026-12-01 and the Q6_K decode lead: it closes at 33.6 GB/s — 2026-12-01

**Why this section exists.** `perf/QUEUE.md`'s newest entries leave one open question from 2026-11-30:
"`output` Q6_K measured 11.7 ms/step at 16.3 GB/s, while 5.2 ms was once achieved; reproduce the old
5.2 ms with that exact bench before writing a kernel, because if the old figure was measured on a
different path the 'regression' is a path mismatch." It was. No kernel was written.

**B0, today, same machine and model** (i5-11300H, 8T `taskset -c 0-7`, `VIPERA_THREADS=8`,
Qwen2.5-1.5B Q4_K_M, release `target/release/vipera` at `fe8b7c0`):

| pass | ms | q4_k | q6_k | attention | rest |
|---|---:|---:|---:|---:|---:|
| decode step (median of 8 samples, 100 tokens) | 29.0–32.5 (median **30.9**) | 17.4–19.5 (60%) | 10.0–10.6 (34%) | 1.35 (5%) | 0.5 (1%) |
| prefill chunk, 128 tokens (4 full chunks) | 517.4 / 525.1 / 533.2 / 481.8 (median **521.3** = 245.6 tok/s) | 386.7 (75%) | 93.2 (18%) | 13.7–27.0 (3–5%) | 7% |

Command: `taskset -c 0-7 env VIPERA_THREADS=8 VIPERA_PROFILE_STEP=1 ./target/release/vipera generate
~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf --prompt … --max-tokens 100 --temperature 0 --json`
(11-token prompt for decode, a 2200-byte repeated sentence for the chunk). Reported 31.15 tok/s.

**The exact bench the queue asked for** (`pooled_matvec_throughput_by_tensor_type`, release, pinned,
8T): `output (Q6_K)` 151936x1536, 191.4 MB — spawned **5.6 ms / 34.36 GB/s**, pooled **5.8 ms /
33.08 GB/s**. `ffn_down (Q6_K)` 1536x8960, 11.3 MB — 25.6 GB/s pooled. `ffn_gate (Q4_K)` 8960x1536 —
48.1 GB/s pooled. In the engine, per `VIPERA_PROFILE_WIDTHS=1`: `Q6_K b1 151936x1536` **5.694 ms/call,
33.6 GB/s**, `Q6_K b1 1536x8960` 0.358 ms/call, 31.5 GB/s.

So the Q6_K output projection does 33-34 GB/s today — the 5.2 ms figure. The 11.7 ms that started the
lead was the **q6_k profile slice**, which sums every Q6_K product of a pass (`output` plus the
`ffn_down` rows), not one call, and the two were compared as if they were the same measurement.
**Verdict: closed, path mismatch, nothing to fix.** What stays open: the shape table's call counts are
aggregated over prefill *and* decode passes, so they do not reconstruct the 10 ms slice (28 `ffn_down`
calls at 0.358 ms would be 10 ms before `output`'s 5.7 ms). Closing that needs per-call attribution;
it is not a kernel question and no kernel was written.

**What is left, as a ceiling, from today's shares** (derived; the phase shares above, the 43 GB/s
read ceiling from `simd.rs`, and the 742–759 GFLOPS `vpdpbusd` roof at 8T from the 2026-11-30
section). The file holds 169 Q4_K and 29 Q6_K tensors (28 `ffn_down` + `output`), and of the 1.31B
transformer parameters the Q6_K ones are 0.386B + 0.233B = 0.619B, so the Q4_K matvecs carry
**0.925B** parameters: one 128-token chunk is 2 x 0.925e9 x 128 = 237 GFLOP in 386.7 ms = **612
GFLOPS, ~82% of the 742–759 GFLOPS instruction roof** (4T roof is 630–683, and this run is pinned to
8T). That number is the answer to "where does the prefill gap go": four fifths of it is not there to
take, and the part that is (q6_k at ~57% of the roof, ~18% of a chunk) is the group-major rewrite
`perf/QUEUE.md` QK-1 already named, with its 1.22x bytes attached.

| bound | prefill chunk | decode step |
|---|---:|---:|
| every remaining lever at its own measured roof (q4k 100%, q6k 100%, non-matmul halved) | ~1.3x | ~1.28x |
| matvec at zero cost (Amdahl on today's shares) | ~14x | ~17x |

A 100x request is therefore two orders of magnitude outside what any loop-level change can be, on
this machine, whatever the kernel: even a free matmul caps at 14–17x and the engine would then spend
all its time in attention, rope, kv_write and elem.

## Decode at depth: attention goes from 5% to 70% of the step — 2026-12-01

Same binary, machine and model as the section above; prompts of **7,757** tokens (`--ctx 8192`) and
**28,405** tokens (`--ctx 32768`), `VIPERA_PROFILE_STEP=1`, `--temperature 0`, 8T pinned. Shares are
within-run ratios, so they survive this machine's drift; the absolute ms are one load window.

| depth | decode step | q4_k | q6_k | attention | attention ms |
|---|---:|---:|---:|---:|---:|
| 11 tokens | 30.9 (median of 8) | 17.4 (60%) | 10.0 (34%) | 5% | 1.35 |
| 7,757 | 47.5 / 48.3 / 49.1 | 18.6–18.9 (39%) | 10.5 (22%) | 38% | 17.9–18.4 |
| 28,405 | 185.8 / 222.6 / 259.3 | 43.6–47.7 (18–20%) | 27.7–29.1 (11–12%) | **68–70%** | **150.3–181.5** |

The model's own phases barely move with depth (q4_k 17.4 → 18.6 → 43.6 ms, and the 28k figure is the
same kernel under the longer KV walk), so **the entire 47 → 220 ms growth is attention**. Prefill at
depth says the same: chunks 61–62 of the 7,757-token prompt are 820–832 ms per 128 tokens with
attention at 300–305 ms (**37%**), q4_k 410 ms (50%), q6_k 96 ms (12%).

**Where the 150 ms at 28.4k is not going.** 12 heads x 28,405 keys x 128 dim x 2 (score and fold)
x 2 FLOP = 174 MFLOP a layer, 4.9 GFLOP a step in 0.150 s = **~32 GFLOPS, ~8% of the machine's FMA
peak**. The bytes: 28 layers x 2 KV heads x 28,405 positions x 128 x 2 B x 2 (K and V) = **815 MB a
step** in 0.150 s = **5.4 GB/s, ~13% of the 43 GB/s ceiling**. So neither the multiplier nor the read
ceiling binds this phase — it is the *shape*: decode has one query row per head, the attention tile
works in 16-row units, and fifteen sixteenths of its work is padding.

**Not measured, and why.** The two switches that would address that were run at 8k and thrown away:
`VIPERA_ATTN_DECODE_ENTRY=1` read attention 18.98 ms (baseline 18.6, i.e. no gain) and `--kv-type
q8_0` read 27–46 ms, while `q4_k` in those same arms read 28.6 and 34.9 ms against a clean 18.6. The
box was at load average 3.6 with a 95%-CPU process, so both arms are throttled and **not results**.
They need a quiet box before either is called a lever.

**Hypothesis this leaves, for the next loop (threshold set before code):** dispatch the one-row decode
to a path that does not pad it to sixteen — either the per-entry path the 2026-11-30 section measured
at 2.25x (which is within rounding, not bit-identical, so it is a numeric-policy switch needing the
owner), or a tile narrowed to the real row count (which keeps the order and can be bit-identical).
Keep it if the 8k step falls by >= 20%; drop it below that.

### The one-row decode lever, closed — 2026-12-01

The section above left one hypothesis open: dispatch a one-row decode to a path that does not pad it to
sixteen. Four attempts at the attention phase were run and measured; three are closed, and the fourth
is the one that survived. Every arm ran on a box that was **not** quiet (a 95%-CPU process, so the
absolute milliseconds sit above the clean numbers earlier in this file), and every comparison below is
A/B interleaved inside one session against the same prompt, 7248 tokens, ctx 8192, `VIPERA_THREADS=8`,
so only the **ratio** is a result. Prompt, model and binary are identical within a pair.

**Narrowing the tile loses.** The per-entry path already exists (`VIPERA_ATTN_QBLOCK=0`) and needs no
new kernel, so this was measurable without writing code. Three pairs:

| arm | attention (3 pairs) | decode step |
|---|---:|---:|
| tile, 16-row padded (default) | 23.04 / 22.24 / 22.42 ms | 61.56 / 60.51 / 61.02 ms |
| per-entry (`QBLOCK=0`) | 28.07 / 28.76 / 30.16 ms | 63.67 / 67.07 / 71.11 ms |

The unpadded path is **22–35% slower** at attention. The sixteen-row padding is not the cost; the cost
is the work each row pays on its own, and the tile shares it. The hypothesis as written is false.

**Splitting the history across workers buys nothing.** `VIPERA_ATTN_KV_SPLIT=1` against the default,
three pairs: attention 32.55 ms median against 33.51 ms, step 87.29 against 90.79 ms — 3–4%, and the
sign flips between pairs. It stays opt-in, as it already was.

**Widening the softmax exponent is slower.** The softmax pass is the only part of attention no earlier
arm had touched, so it was priced before it was written: turning off the polynomial exponential
(`VIPERA_FAST_SOFTMAX=0`, libm instead) moved attention from 31.61 / 32.95 ms to 38.12 / 39.16 ms, so
the whole exponential pass is ~6–7 ms of a 33 ms attention, ~7% of a step. Doubling it was therefore
worth at most ~3.5 ms, and both lanes of the polynomial are already one AVX2 vector. A sixteen-lane
AVX-512 kernel was written anyway — same polynomial, same round-by-magic trick, same Horner order, and
the same two eight-lane accumulator groups so the total does not move — and it **lost**: 8192 values
took 5 µs in eight lanes against 6 µs in sixteen (**0.85x**) over eight interleaved rounds, and the
step could not tell the arms apart (86.75 / 86.16 / 95.35 ms against 88.02 / 89.81 / 86.99 ms). It was
reverted, not shipped: a 512-bit operation costs more than a chain of six multiply-adds per value buys
back.

**A smaller tile is slower, which separates two causes that looked alike.** Per-tile phases were priced
on the Qwen2.5-1.5B shape: reading 64 positions in place costs 1.16 µs, zero-filling and storing
`keys_f32` 1.83 µs, storing `values_f32` 0.86 µs — materialization is 2.31x the read, and at 7168 tiles
per token that is **8.33 ms of reading against 19.24 ms of writing `f32`**. If that were a capacity
problem, a tile of 16 (working set 8 KB, inside L1) would be faster. It is not:

| `KV_TILE` | attention | decode step |
|---|---:|---:|
| 64 (default) | 31.57 / 32.40 / 33.72 ms | 84.46 / 85.43 / 90.58 ms |
| 16 | 36.76 / 36.64 / 37.59 ms | 90.00 / 91.49 / 91.29 ms |

Thirteen percent slower: four times the tiles, bookkeeping per tile, and a walk with no continuity. So
the 19.24 ms is the **volume** of stores, not where they land — which is what keeps the last lever
open: a kernel that decodes K and V inside the multiply and never stores them as `f32` removes all of
it, and only that.

**What survives, with its gate.** The score GEMM reads `keys_f32` in `[dim][key]` order and each output
is one fused multiply-add chain in dimension order (`gemm_avx512`), so a fused kernel that reads f16
rows directly keeps the bits only if it transposes sixteen keys into lanes **in registers** before the
multiply. That is the whole design: no `keys_f32`, no `values_f32`, transpose per sixteen keys, and the
existing `fold_pad` unchanged so the reduction order still does not depend on how many tokens share a
pass. Predicted: 2x attention takes a step from 88 to ~70 ms at 8k (**1.25x**) and from 186–259 to
110–140 ms at 28.4k (**1.8–2.3x**); attention at its traffic floor would be 1.45x and ~2.4x. Threshold
set before code: **keep it at >= 1.5x attention**, drop it below, and drop it if the parity suite shows
the bits moved without a `tolerance` label and the owner's signature.

### The fused one-read tile: bit-identical, and slower — 2026-12-01

The section above left one lever open with its gate written down: decode K and V inside the multiply
so neither `keys_f32` nor `values_f32` is ever stored, keep the bits, and keep it only at **>= 1.5x
attention**. It was written. It is bit-identical. It is **0.82x**, so it was reverted, and this is
the record.

**What was built.** Two kernels in `simd.rs`:

- `qk_scores_f16` — the score tile straight from the key rows: sixteen keys and sixteen dimensions
  at a time through `transpose16x16_ps` (the register transpose the tile's store already used), then
  one fused multiply-add chain per output element in dimension order. The padded columns are masked
  in the load and the store, so `scores` keeps the zero the walk wrote and the softmax pass sees the
  same tile.
- `pv_fold_f16` — the value fold straight from the value rows, four vectors per pass: no transpose,
  because a value row is already `[dim]` and contiguous.

Both take the same four-row block `gemm_avx512` walks and the same chain order, so a row's
arithmetic is the one it would have been given there; the f16 → f32 conversion is exact, so the
operands are the floats the materialised path stores. `model.rs` skipped both buffers and the zero
fill when the layout is f16, and kept every padded width (`fold_pad`) and the `fold_kv_block` merge
untouched. A switch, `VIPERA_ATTN_FUSED` (default on), made the two arms one binary.

**The bits do not move.** `attention_output_bits_hash` prints `0929ad7cec6c87a5` for the single-block
run — the hash the build before the change printed over the same 27 shape/history/width cases — and
`kv_blocks_give_a_position_the_same_bits_at_any_chunk_size`, `..._at_any_worker_count` and
`..._stay_within_rounding_of_the_unsplit_walk` all pass. A new test,
`fused_f16_attention_is_the_materialised_tile_bit_for_bit`, holds the pair against
`f16_rows_to_f32_transposed` + `gemm` bit for bit over 1-8 rows, head dimensions 16/32/64/128 and
folds either side of the padding (1-64). Nothing here needed a `tolerance` label or a signature.

**The measurement.** One binary, one prompt (7248 tokens, `--ctx 8192`), `VIPERA_THREADS=8`, pinned,
`VIPERA_PROFILE_STEP=1`, three interleaved pairs with the order reversed on the even one. The box was
quiet for a change (load average 1.0 on eight cores, no other job), so the absolute milliseconds are
comparable, not just the ratios. Decode step 3:

| arm | attention | decode step |
|---|---:|---:|
| fused, both signals | 27.18 / 28.91 / 29.54 ms | 67.56 / 70.93 / 73.76 ms |
| materialised (default) | 23.71 / 23.70 / 24.28 ms | 66.11 / 66.27 / 68.44 ms |

Attention is **14.6 / 22.0 / 21.7% slower**, median 28.91 against 23.71 ms = **0.82x**; the step pays
2.2 / 7.0 / 7.8%. The gate asked for 1.5x the other way.

**Why the 19.24 ms was not the stores.** The materialised tile pays the decode — `cvtph` and the
transpose — **once per tile** and shares it across every query row in the pass. The fused kernel pays
it once per four-row block instead, and in exchange it swaps a plain 64-byte vector load of
`keys_f32` for that transpose's ~16 converts and ~50 shuffles. With one query row (decode) that is
the same number of transposes and *more* work in the inner loop; the 8 KB memset and the 8 KB store
the fusion removes are the cheap half of the 1.83 µs. So the phase is ALU-bound, and materialising is
how this kernel amortises it — the opposite of what the earlier split suggested. The 13%
`KV_TILE` 64 → 16 result pointed at *volume*, but volume of what the kernel recomputes, not of what it
writes.

**What this closes, and the only variant left.** The fused re-decode is not a lever for the decode
step; the remaining 19.24 ms is the price of the amortisation and has no candidate behind it. Fusing
the value fold alone is coherent — it has no transpose and only saves the `values_f32` store (0.86 of
3.85 µs a block) — but its ceiling is far under the 1.5x gate that was fixed before code, so it was
not written. Nothing in the attention-8k step changed: the tile and the KV blocks remain the shipped
kernels.
