//! One always-on tiny synthetic fixture: a hand-built GGUF in memory, no model file, no network.
//!
//! Every other integration test in this crate needs a real GGUF on disk, and under
//! `VIPERA_REQUIRE_MODEL` a missing model is a hard failure. This test needs neither, so the
//! default `cargo test -p vipera-backend-cpu` can never pass vacuously.

use vipera_backend_cpu::CpuBackend;
use vipera_core::gguf::{GgmlType, GgufFile};
use vipera_runtime::{ForwardContext, ForwardPass};

/// Small llama-layout model. Every dim is a multiple of two so the rotary width is even; head_dim
/// stays below 32 only because nothing here uses a block-quant KV cache.
const HIDDEN: usize = 32;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const FFN: usize = 64;
const VOCAB: usize = 16;
const LAYERS: usize = 1;
const HEAD_DIM: usize = HIDDEN / HEADS;
const TOKENS_PER_BLOCK: u64 = 16;

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn meta_string(out: &mut Vec<u8>, key: &str, value: &str) {
    push_string(out, key);
    out.extend_from_slice(&8u32.to_le_bytes()); // GGUF string type tag
    push_string(out, value);
}

fn meta_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    push_string(out, key);
    out.extend_from_slice(&4u32.to_le_bytes()); // GGUF u32 type tag
    out.extend_from_slice(&value.to_le_bytes());
}

/// Deterministic small weights, never all-zero.
fn weights(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let mixed = (index as u64 + seed)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed);
            ((mixed % 2000) as f32 / 1000.0 - 1.0) * 0.05
        })
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A complete GGUF v3 image with `LAYERS` llama-layout F32 layers.
fn tiny_synthetic_gguf() -> Vec<u8> {
    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], data: Vec<f32>| {
        tensors.push((name.to_owned(), dims.to_vec(), f32_bytes(&data)));
    };

    push(
        "token_embd.weight",
        &[HIDDEN as u64, VOCAB as u64],
        weights(HIDDEN * VOCAB, 1),
    );
    push("output_norm.weight", &[HIDDEN as u64], vec![1.0; HIDDEN]);
    push(
        "output.weight",
        &[HIDDEN as u64, VOCAB as u64],
        weights(HIDDEN * VOCAB, 2),
    );

    for layer in 0..LAYERS {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let kv_width = KV_HEADS * HEAD_DIM;
        push(
            &name("attn_norm.weight"),
            &[HIDDEN as u64],
            vec![1.0; HIDDEN],
        );
        push(
            &name("attn_q.weight"),
            &[HIDDEN as u64, (HEADS * HEAD_DIM) as u64],
            weights(HIDDEN * HEADS * HEAD_DIM, 3 + layer as u64 * 8),
        );
        push(
            &name("attn_k.weight"),
            &[HIDDEN as u64, kv_width as u64],
            weights(HIDDEN * kv_width, 4 + layer as u64 * 8),
        );
        push(
            &name("attn_v.weight"),
            &[HIDDEN as u64, kv_width as u64],
            weights(HIDDEN * kv_width, 5 + layer as u64 * 8),
        );
        push(
            &name("attn_output.weight"),
            &[HIDDEN as u64, HIDDEN as u64],
            weights(HIDDEN * HIDDEN, 6 + layer as u64 * 8),
        );
        push(
            &name("ffn_norm.weight"),
            &[HIDDEN as u64],
            vec![1.0; HIDDEN],
        );
        push(
            &name("ffn_gate.weight"),
            &[HIDDEN as u64, FFN as u64],
            weights(HIDDEN * FFN, 7 + layer as u64 * 8),
        );
        push(
            &name("ffn_up.weight"),
            &[HIDDEN as u64, FFN as u64],
            weights(HIDDEN * FFN, 8 + layer as u64 * 8),
        );
        push(
            &name("ffn_down.weight"),
            &[FFN as u64, HIDDEN as u64],
            weights(FFN * HIDDEN, 9 + layer as u64 * 8),
        );
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    // general.architecture (string) + six llama.* u32 keys
    let metadata_count = 7;
    out.extend_from_slice(&(metadata_count as u64).to_le_bytes());

    meta_string(&mut out, "general.architecture", "llama");
    meta_u32(&mut out, "llama.block_count", LAYERS as u32);
    meta_u32(&mut out, "llama.embedding_length", HIDDEN as u32);
    meta_u32(&mut out, "llama.attention.head_count", HEADS as u32);
    meta_u32(&mut out, "llama.attention.head_count_kv", KV_HEADS as u32);
    meta_u32(&mut out, "llama.feed_forward_length", FFN as u32);
    meta_u32(&mut out, "llama.context_length", TOKENS_PER_BLOCK as u32);

    // Tensor table with offsets into the data section, each tensor padded to 32 bytes.
    let mut offset: u64 = 0;
    for (name, dims, data) in &tensors {
        push_string(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&GgmlType::F32.id().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u64;
        offset = offset.div_ceil(32) * 32;
    }

    while out.len() % 32 != 0 {
        out.push(0);
    }

    let mut written: u64 = 0;
    for (_, _, data) in &tensors {
        out.extend_from_slice(data);
        while !(written + data.len() as u64).is_multiple_of(32) {
            out.push(0);
            written += 1;
        }
        written += data.len() as u64;
    }
    out
}

fn forward(
    backend: &mut CpuBackend,
    kv: &mut [u8],
    bytes_per_token: u64,
    prompt: &[u32],
) -> Vec<f32> {
    let table = [0u32];
    backend
        .logits(&mut ForwardContext {
            tokens: &[],
            new_tokens: prompt,
            first_position: 0,
            block_table: &table,
            kv,
            tokens_per_block: TOKENS_PER_BLOCK,
            bytes_per_token,
        })
        .expect("forward pass over the tiny synthetic model")
}

#[test]
fn tiny_synthetic_model_always_runs_a_forward_pass() {
    let bytes = tiny_synthetic_gguf();
    let file = GgufFile::parse(&bytes).expect("hand-built synthetic GGUF parses");
    let mut backend = CpuBackend::from_bytes(bytes, &file).expect("synthetic model loads");

    assert_eq!(backend.architecture(), "llama");
    let config = backend.config();
    assert_eq!(config.vocab, VOCAB);
    assert_eq!(config.hidden, HIDDEN);

    let bytes_per_token = config.kv_bytes_per_token();
    assert!(bytes_per_token > 0, "one KV position must occupy bytes");
    let block = TOKENS_PER_BLOCK as usize * bytes_per_token as usize;

    let prompt = [1u32, 2, 3];
    let first = forward(
        &mut backend,
        &mut vec![0u8; block],
        bytes_per_token,
        &prompt,
    );
    let second = forward(
        &mut backend,
        &mut vec![0u8; block],
        bytes_per_token,
        &prompt,
    );

    assert_eq!(first.len(), VOCAB, "one logit per vocabulary entry");
    assert!(
        first.iter().all(|value| value.is_finite()),
        "logits over a synthetic model must be finite, got {first:?}"
    );
    assert_eq!(
        first, second,
        "the same synthetic input must produce bit-identical logits"
    );
}

#[test]
fn a_failed_chunk_hands_the_kv_buffer_back() {
    let bytes = tiny_synthetic_gguf();
    let file = GgufFile::parse(&bytes).expect("hand-built synthetic GGUF parses");
    let mut backend = CpuBackend::from_bytes(bytes, &file).expect("synthetic model loads");
    let bytes_per_token = backend.config().kv_bytes_per_token();
    let block = TOKENS_PER_BLOCK as usize * bytes_per_token as usize;

    for range in [false, true] {
        let mut kv = vec![0u8; block];
        // Block 5 is past the end of a one-block buffer, so the batch kernel refuses the step
        // before writing anything — after the caller's buffer has been taken out of the context.
        let table = [5u32];
        let mut context = ForwardContext {
            tokens: &[],
            new_tokens: &[1, 2],
            first_position: 0,
            block_table: &table,
            kv: &mut kv,
            tokens_per_block: TOKENS_PER_BLOCK,
            bytes_per_token,
        };
        let result = if range {
            backend.logits_range(&mut context).map(|rows| rows.len())
        } else {
            backend.logits(&mut context).map(|row| row.len())
        };
        assert!(
            result.is_err(),
            "an out-of-range block has to fail the step"
        );
        assert_eq!(
            context.kv.len(),
            block,
            "the failed step has to hand the caller's KV buffer back"
        );
        assert!(
            context.kv.iter().all(|byte| *byte == 0),
            "a refused step must not write into the buffer"
        );
    }
}
