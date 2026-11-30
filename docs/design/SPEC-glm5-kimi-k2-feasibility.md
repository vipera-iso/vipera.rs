# SPEC: GLM-5.x / Kimi K2.x feasibility — config alias (S) vs new block builder (L)

Status: **Draft — decision document only. No code, no kernel, no whitelist change in this change.**
Date: 2026-11-30. Scope: `docs/design/` only. Dep: T084, T087 (prerequisites, see §0).

## 0. Why this document exists, and what is actually in the tree

The question is not "does the name GLM-5 / Kimi K2 look familiar" but "does a real GGUF of it fit the
block the CPU backend already executes". This document fixes the decision rule and the evidence a
later change must bring. It deliberately does **not** pick a class for either model: no such GGUF is
in this sandbox, so any verdict from the name alone would be a guess.

Observed state at HEAD `4bea75e` (`fix/t077-json-schema`, clean tree), read before writing:

- `ModelConfig::from_gguf` (`crates/vipera-backend-cpu/src/model.rs:1631-1767`) whitelists exactly
  `"qwen2" | "qwen3" | "llama"` at `:1639`. The arch string is also the **metadata key prefix**
  (`{architecture}.{suffix}`, `:1645`), not just a label. It reads `block_count`, `embedding_length`,
  `attention.head_count`, `attention.head_count_kv`, `feed_forward_length`, optional
  `attention.key_length`, and the `rope.scaling.*` family; it rejects unknown scaling kinds by name
  (`:1732-1743`), demands an even head width (`:1700`) and `heads % kv_heads == 0` (`:1705`).
- `rope_layout` is derived from the arch, not the file: `llama -> Norm`, everything else `NeoX`
  (`:1721-1725`). ADR-007 records what happens when an accepted arch is rotated with the wrong
  pairing: silently wrong logits, not a load error.
- The block builder (`:699-753`) binds a fixed tensor set: `blk.{i}.attn_norm`, `attn_q/k/v`
  (+ optional bias), `attn_output`, optional `attn_q_norm`/`attn_k_norm`, `ffn_norm`, `ffn_gate`,
  `ffn_up`, `ffn_down`, with shapes derived only from `ModelConfig`. The forward pass (`:905-970`,
  batch `:1310-1500`) is hard-coded to that order: norm -> q/k/v -> RoPE -> attention -> o -> norm
  -> gate/up/down. There is no router, expert branch, or latent cache in it.
- MLA (`crates/vipera-backend-cpu/src/mla.rs:1-57`) is a standalone absorbed-attention kernel behind
  `VIPERA_MLA`, default off, with **no consumer**: its own header says wiring needs a DeepSeek-V2/V3
  block layout (latent cache, `W_UK`/`W_UV`, rope split).
- MoE at runtime is a cache helper (`crates/vipera-runtime/src/moe.rs:1-114`); `MoeOffloader`
  (`crates/vipera-traits/src/lib.rs:172-179`) is a trait with no production caller. `model.rs` has
  **zero** occurrences of `expert`, `moe`, `mla` or `latent` — so T084's config fields are absent.

**Prerequisite discrepancy, recorded rather than papered over:** the brief calls the MoE fields and
MLA status "vừa thêm" (just added by T084/T087). On the observed HEAD they are not present. This
spec is written against the code that is here and treats T084/T087 as blocking dependencies. If they
have landed on another branch, §3 stays valid; only the "observed state" column needs re-reading.

## 1. The two change classes

| | **S — config alias** | **L — new block builder** |
|---|---|---|
| Changes | A new string in the whitelist plus an explicit alias -> metadata-prefix map and a `rope_layout` decision. Nothing else. | A new `Layer`-shaped struct, a new tensor-binding pass, a new forward branch, possibly new dtype/KV support. |
| Reuses | All of `blk.{i}.*`, the shape rules, both forward paths, all kernels. | The loader/quant/cache plumbing only. |
| Trigger | The file's tensor names, shapes and intra-block math are identical to a supported arch; only the arch string and its metadata prefix differ. | Any different tensor name, extra tensor, different shape relation, or extra/moved stage inside the block. |
| Evidence needed | Real GGUF metadata + tensor list; logits parity against llama.cpp on the same prompt/quant. | Correctness oracle for the new stage, plus a measured perf gate; a separate ADR. |
| Files (when later landed) | `model.rs` `from_gguf` only (whitelist/prefix/layout) + tests. | `model.rs` (builder + forward), maybe `quant.rs`, `mla.rs`/`moe.rs`, KV layout, tests. |
| This change | Not done. | Not done. |

The distinction is about **what the engine computes**, not about model marketing names or parameter
counts. S is a metadata edit; L is a new graph. An alias that quietly reuses a different graph is
the failure ADR-007 was written to prevent.

### Decision procedure (run on a real file, in this order)

1. Dump `general.architecture` and every `{arch}.*` metadata key. Can each key be mapped, by an
   explicit table, to a key `from_gguf` already reads? If a value needs a new rule (new scaling type,
   new norm epsilon semantics), stop — that is L.
2. Dump all `blk.{i}.*` tensor names, dtypes and dims. Does the fixed set in §0 match exactly, with
   dims matching the `ModelConfig` formulas? Any missing, extra, or differently-shaped tensor is L.
3. Confirm the intra-block order (including where norm and RoPE are applied) against the reference
   implementation of that GGUF. Any router, shared expert, expert weights, latent cache or
   `W_UK`/`W_UV` is L.
4. Only if 1-3 all hold, classify S. Then still require logits parity on a real file before the
   alias is called supported; a synthetic GGUF only proves the loader path.

## 2. MoE / MLA dependency table

"Relevant?" rows name what must be confirmed from the GGUF; none is asserted as fact about a model
that is not in the sandbox.

| Dependency | Observed state at `4bea75e` | Relevant to GLM-5.x? | Relevant to Kimi K2.x? | Class if required |
|---|---|---|---|---|
| Arch whitelist / `{arch}.*` key map | Only qwen2/qwen3/llama, no alias map | Always (any file) | Always (any file) | S |
| `ModelConfig` MoE fields (`n_expert`, top-k) — T084 | **Absent** in `ModelConfig` | If the file declares experts | If the file declares experts | S for the fields alone; L once used |
| MoE router + top-k — T083 | Not implemented; only `MoeOffloader` trait exists | Confirm from tensor list | Confirm from tensor list | L |
| `MoEExpertCache` production caller — T085 | Cache exists, zero production callers | Only if experts are dispatched | Only if experts are dispatched | L |
| GPU/CPU expert tiering — T086 | Absent | Only if offload needed | Only if offload needed | L (perf scope) |
| MLA absorbed kernel — T087 | Module exists; `VIPERA_MLA` no-op switch | Unlikely but confirm | Confirm (MLA is the usual suspect) | L |
| DeepSeek-style latent block (latent cache, `W_UK`/`W_UV`, rope split) — T087 | Absent; `mla.rs:49-57` says so explicitly | Only if latent tensors exist | Only if latent tensors exist | L |

Reading of the table: T084/T087 are **not shortcuts** that turn an L model into an S model. They
supply config fields and a kernel; the block builder and forward path are still new work. A config
alias may only be proposed for a dense, non-latent model that passes §1 steps 1-3.

## 3. Risks

- **Silent wrong math.** Accepting an arch whose RoPE pairing/scaling differs rotates every position
  wrongly without a load error (ADR-007). Parity on a real file is the only cure.
- **Prefix mismatch.** Keys are `{arch}.*`; an alias that changes only `general.architecture` reads
  missing keys or, worse, reads a different model's numbers. Always map prefixes explicitly.
- **Cache/router mistaken for execution.** Having `MoEExpertCache` or `mla::attend` in the tree does
  not mean the forward pass calls them. Both are inert today; claiming support from their presence
  is a false claim.
- **Unknown scaling or dtype.** `none`/`linear`/`yarn` only; a new rule must be rejected by name, not
  ignored. A dtype without a kernel (`T093`) is likewise not "supported" because the GGUF parses.
- **Dimension constraints.** `head_dim % 2 == 0`, GQA divisibility, and KV layout width rules can
  reject a file even when its block is otherwise familiar; do not relax them to admit a model.
- **Perf surprise.** A wider whitelist invites a support claim with no measured prefill/decode. If a
  new kernel is needed, that is L and carries the repo's benchmark gate.

## 4. Rejection criteria (any one => do not land an alias)

1. Any `blk.{i}.*` tensor name, dtype or shape differs from §0, or a required tensor is absent.
2. Any extra tensor that the forward pass would have to consume (expert weights, router logits,
   latent up-projections, `W_UK`/`W_UV`) is present.
3. Any extra or moved intra-block stage: expert routing, shared expert, different norm/RoPE order.
4. A metadata rule the loader cannot express (new scaling kind, new epsilon semantics) is present.
5. Expert or latent config is present but ignored: do not "support" a MoE/MLA file by dropping its
   experts or reading its latent as an ordinary K/V row.
6. No real GGUF available for the parity check, or logits disagree with the reference beyond the
   repo's tolerance. A synthetic fixture is not sufficient evidence.
7. The proposed edit touches a kernel, a KV layout, or a forward branch: that is L, not S, and must
   go through its own ADR/PR with tests and measurements.

## 5. Explicitly out of scope for this change

No architecture string added to the whitelist, no `ModelConfig` field, no router, no expert cache
wiring, no MLA graph wiring, no kernel, no benchmark, no code outside `docs/design/`. This document
is the decision rule; implementing either class is a later, separately reviewed change.

## 6. For the main agent

Doc-only change: no Rust compile is implied by this file. If the parent PR contains code as well,
run the normal gate (`cargo fmt --check`, `cargo clippy --workspace --all-targets`,
`cargo test --workspace`) and quote real output. This subagent ran **no** test, clippy, build or
bench and claims no PASS.
