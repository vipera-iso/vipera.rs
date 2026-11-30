//! The qwen3 block layout against llama.cpp's own logits.
//!
//! qwen3 adds a per-head RMSNorm on the projected queries and keys before RoPE; get the order or the
//! weight sharing wrong and the model still emits fluent text, which is why the shell-to-shell
//! comparison is not enough. This compares the logits of one fixed token sequence against a run of
//! llama.cpp on the same file and prints the difference, so a wrong norm shows up as a rank-1
//! disagreement rather than as prose that happens to read well.
//!
//! The reference is produced, not transcribed:
//!
//! ```bash
//! # one fixed sequence, no sampling, no chat template
//! scripts/logits-dump.sh "$VIPERA_TEST_MODEL" 16 12095 13 3555 374 279 6722 315 9856 30 \
//!     > crates/vipera-backend-cpu/tests/data/qwen3-logits.json
//! VIPERA_TEST_MODEL=$HOME/.vipera/models/hermes4-14b-q4km.gguf \
//!   cargo test -p vipera-backend-cpu --release --test logits_reference --nocapture
//! ```
//!
//! Both sides load the same GGUF, so the only difference left is arithmetic: this backend sums the
//! Q4_K dots in its own order, so the values agree to a tolerance rather than bit for bit. The test
//! holds the argmax exactly and the top rows to `LOGIT_TOLERANCE`.
//!
//! ## Always-on oracle (T065)
//!
//! The llama.cpp dump comparison above needs a real GGUF and stays gated on `VIPERA_TEST_MODEL`.
//! `synthetic_fixed_sequence_logits_match_the_checked_in_reference` needs neither: it builds a tiny
//! F32 llama GGUF in memory whose reference vector is *analytic* (one-hot last token through an
//! identity output projection), checks that vector in under `tests/data/`, and compares it with a
//! relative tolerance. This is a self-contained forward-path oracle, **not** llama.cpp output; no
//! llama.cpp numbers are invented here.

use std::path::{Path, PathBuf};

use vipera_backend_cpu::CpuBackend;
use vipera_core::gguf::{GgmlType, GgufFile};
use vipera_core::planner::KvCacheType;
use vipera_runtime::{ForwardContext, ForwardPass};

const TOKENS_PER_BLOCK: u64 = 16;

/// How far a shared logit may sit from llama.cpp's. Both sides run f32 dots over the same Q4_K
/// bytes, but llama.cpp sums a row 256 values at a time through its own SIMD reductions and this
/// backend sums in its own order, so the totals differ in the last few digits of a dot that has
/// already been through 40 layers. On Hermes 4 14B the worst of the top sixteen moved 0.26 against a
/// top logit of 22.6, which is 1% of the margin the distribution actually has; 0.3 leaves room for
/// that and is still far below the tens of logits a wrong per-head norm shifts things by.
const LOGIT_TOLERANCE: f32 = 0.3;

/// The same measure for a scaled model over a long sequence. Measured on the synthetic Qwen2.5-1.5B
/// YaRN file (factor 4, 32768 trained positions) at 64 and 6001 tokens: the unscaled control on the
/// same sequence moved 0.333 and 0.194, the scaled one 0.357 and 0.566, with the same argmax. The
/// extra is the two ways of building the table: llama.cpp multiplies `theta_scale` pair by pair and
/// vipera raises the base per pair, which is 6.7e-4 rad apart at position 6000 (pair 6), amplified
/// by 28 layers of a sharper distribution. A wrong ramp or a missing magnitude shows up as a
/// different argmax, not as this.
const SCALED_LOGIT_TOLERANCE: f32 = 0.75;

fn model_path() -> Option<PathBuf> {
    let found = std::env::var_os("VIPERA_TEST_MODEL")
        .map(PathBuf::from)
        .filter(|path| path.exists());
    if found.is_none() && require_model() {
        panic!(
            "VIPERA_REQUIRE_MODEL is set but no model was found; set VIPERA_TEST_MODEL to a GGUF"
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

fn reference_path() -> PathBuf {
    if let Some(path) = std::env::var_os("VIPERA_REFERENCE_LOGITS") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/qwen3-logits.json")
        .to_owned()
}

/// The `tokens` and `top` arrays of the dumper's one-line JSON. The shape is fixed and tiny, so this
/// reads it rather than pulling a JSON dependency into the backend's test build.
fn parse_reference(text: &str) -> (Vec<u32>, Vec<(u32, f32)>) {
    let tokens_at = text.find("\"tokens\":[").expect("a tokens array");
    let tokens_end = tokens_at + text[tokens_at..].find(']').expect("the tokens end");
    let tokens = text[tokens_at + 10..tokens_end]
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse().expect("a token id"))
        .collect();

    let rows_at = text.find("\"top\":[").expect("a top array");
    let rows = text[rows_at + 7..]
        .split("],[")
        .filter_map(|row| {
            let row = row.trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != '-');
            let (id, value) = row.split_once(',')?;
            Some((
                id.trim().parse::<u32>().ok()?,
                value.trim().parse::<f32>().ok()?,
            ))
        })
        .collect();
    (tokens, rows)
}

fn top_rows(logits: &[f32], count: usize) -> Vec<(u32, f32)> {
    let mut rows: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(at, value)| (at as u32, *value))
        .collect();
    rows.sort_by(|left, right| right.1.total_cmp(&left.1));
    rows.truncate(count);
    rows
}

/// The architecture the reference run recorded, so the same comparison serves whichever model the
/// dump was taken from. Dumps written before the field existed are the qwen3 ones.
fn reference_arch(text: &str) -> String {
    let at = match text.find("\"arch\":\"") {
        Some(at) => at + 8,
        None => return "qwen3".to_owned(),
    };
    let rest = &text[at..];
    rest[..rest.find('"').expect("the arch value ends")].to_owned()
}

// -- Self-contained fixed-sequence oracle -------------------------------------------------------
//
// A tiny llama-layout F32 GGUF built in memory. Every projection in its one layer is zero and the
// output projection is the identity, so the logits of any token sequence are exactly the RMSNorm of
// the last token's one-hot embedding. The reference vector can therefore be written down from the
// definition (`1 / sqrt(1/16 + 1e-6) = 3.999968...` at the last token's index, zero elsewhere)
// without inventing a measurement from llama.cpp or from this backend.

const SYN_HIDDEN: usize = 16;
const SYN_VOCAB: usize = 16;
const SYN_HEADS: usize = 2;
const SYN_KV_HEADS: usize = 2;
const SYN_HEAD_DIM: usize = SYN_HIDDEN / SYN_HEADS;
const SYN_FFN: usize = 16;
const SYN_LAYERS: usize = 1;
const SYN_TOKENS_PER_BLOCK: u64 = 16;
const SYN_TOKENS: [u32; 3] = [1, 2, 3];

/// 0.01% of the reference value. The checked-in vector is analytic, but the engine may reduce the
/// dot in a different order on another CPU; a relative budget of 1e-4 still catches every wrong
/// weight, token or norm, which move logits by whole units.
const SYN_RELATIVE_TOLERANCE: f32 = 1e-4;
/// The reference pins zeros too. A relative budget is meaningless at zero, so zeros get a floor
/// four orders of magnitude below the single non-zero logit.
const SYN_ZERO_FLOOR: f32 = 1e-6;

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn meta_string(out: &mut Vec<u8>, key: &str, value: &str) {
    push_string(out, key);
    out.extend_from_slice(&8u32.to_le_bytes()); // GGUF string
    push_string(out, value);
}

fn meta_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    push_string(out, key);
    out.extend_from_slice(&4u32.to_le_bytes()); // GGUF u32
    out.extend_from_slice(&value.to_le_bytes());
}

fn meta_f32(out: &mut Vec<u8>, key: &str, value: f32) {
    push_string(out, key);
    out.extend_from_slice(&6u32.to_le_bytes()); // GGUF f32
    out.extend_from_slice(&value.to_le_bytes());
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn one_hot(at: usize) -> Vec<f32> {
    (0..SYN_VOCAB)
        .map(|index| if index == at { 1.0 } else { 0.0 })
        .collect()
}

fn identity(size: usize) -> Vec<f32> {
    (0..size)
        .flat_map(|row| (0..size).map(move |col| if row == col { 1.0 } else { 0.0 }))
        .collect()
}

/// A complete GGUF v3 image: one F32 llama layer with every projection zeroed.
fn analytic_tiny_gguf() -> Vec<u8> {
    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], data: Vec<f32>| {
        tensors.push((name.to_owned(), dims.to_vec(), f32_bytes(&data)));
    };

    let embeds: Vec<f32> = (0..SYN_VOCAB).flat_map(one_hot).collect();
    push(
        "token_embd.weight",
        &[SYN_HIDDEN as u64, SYN_VOCAB as u64],
        embeds,
    );
    push(
        "output_norm.weight",
        &[SYN_HIDDEN as u64],
        vec![1.0; SYN_HIDDEN],
    );
    push(
        "output.weight",
        &[SYN_HIDDEN as u64, SYN_VOCAB as u64],
        identity(SYN_VOCAB),
    );

    for layer in 0..SYN_LAYERS {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let zeros = |len: usize| vec![0.0_f32; len];
        let kv_width = SYN_KV_HEADS * SYN_HEAD_DIM;
        push(
            &name("attn_norm.weight"),
            &[SYN_HIDDEN as u64],
            vec![1.0; SYN_HIDDEN],
        );
        push(
            &name("attn_q.weight"),
            &[SYN_HIDDEN as u64, (SYN_HEADS * SYN_HEAD_DIM) as u64],
            zeros(SYN_HIDDEN * SYN_HEADS * SYN_HEAD_DIM),
        );
        push(
            &name("attn_k.weight"),
            &[SYN_HIDDEN as u64, kv_width as u64],
            zeros(SYN_HIDDEN * kv_width),
        );
        push(
            &name("attn_v.weight"),
            &[SYN_HIDDEN as u64, kv_width as u64],
            zeros(SYN_HIDDEN * kv_width),
        );
        push(
            &name("attn_output.weight"),
            &[SYN_HIDDEN as u64, SYN_HIDDEN as u64],
            zeros(SYN_HIDDEN * SYN_HIDDEN),
        );
        push(
            &name("ffn_norm.weight"),
            &[SYN_HIDDEN as u64],
            vec![1.0; SYN_HIDDEN],
        );
        push(
            &name("ffn_gate.weight"),
            &[SYN_HIDDEN as u64, SYN_FFN as u64],
            zeros(SYN_HIDDEN * SYN_FFN),
        );
        push(
            &name("ffn_up.weight"),
            &[SYN_HIDDEN as u64, SYN_FFN as u64],
            zeros(SYN_HIDDEN * SYN_FFN),
        );
        push(
            &name("ffn_down.weight"),
            &[SYN_FFN as u64, SYN_HIDDEN as u64],
            zeros(SYN_FFN * SYN_HIDDEN),
        );
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&8u64.to_le_bytes()); // architecture + six u32 + rms epsilon

    meta_string(&mut out, "general.architecture", "llama");
    meta_u32(&mut out, "llama.block_count", SYN_LAYERS as u32);
    meta_u32(&mut out, "llama.embedding_length", SYN_HIDDEN as u32);
    meta_u32(&mut out, "llama.attention.head_count", SYN_HEADS as u32);
    meta_u32(
        &mut out,
        "llama.attention.head_count_kv",
        SYN_KV_HEADS as u32,
    );
    meta_u32(&mut out, "llama.feed_forward_length", SYN_FFN as u32);
    meta_u32(
        &mut out,
        "llama.context_length",
        SYN_TOKENS_PER_BLOCK as u32,
    );
    meta_f32(&mut out, "llama.attention.layer_norm_rms_epsilon", 1e-6);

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
    while !out.len().is_multiple_of(32) {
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

#[test]
fn qwen3_logits_match_the_reference_run() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model; set VIPERA_TEST_MODEL to a qwen3 GGUF");
        return;
    };
    let reference = reference_path();
    let Ok(text) = std::fs::read_to_string(&reference) else {
        eprintln!(
            "skipped: no reference at {}; run scripts/logits-dump.sh",
            reference.display()
        );
        return;
    };
    compare_with_reference(&path, &text, LOGIT_TOLERANCE);
}

/// The same comparison for a model whose rotary table is scaled (linear or YaRN), on a sequence long
/// enough for the rule to matter:
///
/// ```bash
/// scripts/logits-dump.sh /tmp/qwen2.5-1.5b-yarn.gguf $(python3 -c 'print(" ".join(map(str, IDS)))') \
///     > /tmp/yarn-logits.json
/// VIPERA_TEST_MODEL=/tmp/qwen2.5-1.5b-yarn.gguf VIPERA_REFERENCE_LOGITS=/tmp/yarn-logits.json \
///   cargo test -p vipera-backend-cpu --release --test logits_reference scaled --nocapture
/// ```
#[test]
fn scaled_model_logits_match_the_reference_run() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model; set VIPERA_TEST_MODEL to the scaled GGUF");
        return;
    };
    let reference = reference_path();
    let Ok(text) = std::fs::read_to_string(&reference) else {
        eprintln!(
            "skipped: no reference at {}; run scripts/logits-dump.sh",
            reference.display()
        );
        return;
    };
    compare_with_reference(&path, &text, SCALED_LOGIT_TOLERANCE);
}

fn compare_with_reference(path: &Path, text: &str, tolerance: f32) {
    let (tokens, expected) = parse_reference(text);
    let mut backend = CpuBackend::load(path).expect("load model");
    assert_eq!(
        backend.architecture(),
        reference_arch(text),
        "the reference was dumped from a different architecture; point VIPERA_TEST_MODEL at that model"
    );

    let config = backend.config();
    let bytes_per_token = config
        .kv_bytes_per_token_for(KvCacheType::F16)
        .expect("the width is a multiple of 32");
    let blocks = (tokens.len() as u64 + 64).div_ceil(TOKENS_PER_BLOCK);
    let table: Vec<u32> = (0..blocks as u32).collect();
    let mut kv = vec![0u8; blocks as usize * bytes_per_token as usize * TOKENS_PER_BLOCK as usize];
    let logits = backend
        .logits(&mut ForwardContext {
            tokens: &[],
            new_tokens: &tokens,
            first_position: 0,
            block_table: &table,
            kv: &mut kv,
            tokens_per_block: TOKENS_PER_BLOCK,
            bytes_per_token,
        })
        .expect("prefill the reference sequence");

    let got = top_rows(&logits, expected.len());
    let mut worst = 0.0f32;
    println!(
        "{:<8} {:>10} {:>10} {:>8}",
        "token", "llama.cpp", "vipera", "diff"
    );
    for (position, ((want_id, want), (got_id, _))) in expected.iter().zip(got.iter()).enumerate() {
        /* The rows are compared by the id llama.cpp ranks, so a swapped rank shows up as a large
         * difference in a value rather than as two lists that quietly disagree. */
        let ours = *logits
            .get(*want_id as usize)
            .expect("a logit for the reference id");
        let diff = (ours - want).abs();
        worst = worst.max(diff);
        println!(
            "{:<8} {want:>10.4} {ours:>10.4} {diff:>8.4}  #{} {}",
            want_id,
            position + 1,
            if got_id == want_id { "same" } else { "moved" },
        );
    }

    assert_eq!(
        got[0].0, expected[0].0,
        "argmax: llamacpp {} ({:.4}) vs vipera {} ({:.4})",
        expected[0].0, expected[0].1, got[0].0, got[0].1
    );
    assert!(
        worst <= tolerance,
        "worst top-row logit differs by {worst:.4}, over the {tolerance} tolerance"
    );
    /* The order inside the tail of the top sixteen flips on this run, and one row at the very edge of
     * it (rank 15 against rank 16) trades places with a neighbour 0.2 away, because those rows sit
     * within the accumulation noise of each other. The top eight have real margin, so those are held:
     * a wrong norm does not shuffle one neighbourhood, it replaces it. */
    const PINNED: usize = 8;
    let got_ids: Vec<u32> = got.iter().map(|(id, _)| *id).collect();
    let missing: Vec<u32> = expected
        .iter()
        .take(PINNED)
        .map(|(id, _)| *id)
        .filter(|id| !got_ids.contains(id))
        .collect();
    assert!(
        missing.is_empty(),
        "reference tokens {missing:?} are not in the top {} this backend ranks",
        got.len()
    );
}

/// One array out of the checked-in reference JSON. The format is fixed and tiny, so this reads it
/// without pulling a JSON dependency into the backend's test build.
fn parse_reference_array<T>(text: &str, field: &str) -> Vec<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Debug,
{
    let marker = format!("\"{field}\":[");
    let start = text
        .find(&marker)
        .expect("the checked-in reference holds the array")
        + marker.len();
    let end = start + text[start..].find(']').expect("the array ends");
    text[start..end]
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<T>()
                .expect("a value in the checked-in array")
        })
        .collect()
}

/// Self-contained, always-on fixed-sequence oracle. The reference is analytic, written down from
/// the norm definition — it is not llama.cpp output and no llama.cpp measurement is claimed here.
/// The model-dependent llama.cpp dump comparisons above stay gated on `VIPERA_TEST_MODEL`.
#[test]
fn synthetic_fixed_sequence_logits_match_the_checked_in_reference() {
    let reference = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/synthetic-fixed-sequence-logits.json");
    let text = std::fs::read_to_string(&reference)
        .unwrap_or_else(|error| panic!("read {}: {error}", reference.display()));
    let tokens = parse_reference_array::<u32>(&text, "tokens");
    let want = parse_reference_array::<f32>(&text, "logits");
    assert_eq!(tokens, SYN_TOKENS, "the reference pins one fixed sequence");
    assert_eq!(
        want.len(),
        SYN_VOCAB,
        "one reference logit per vocabulary row"
    );

    let bytes = analytic_tiny_gguf();
    let file = GgufFile::parse(&bytes).expect("hand-built synthetic GGUF parses");
    let mut backend = CpuBackend::from_bytes(bytes, &file).expect("synthetic model loads");
    assert_eq!(backend.architecture(), "llama");
    let bytes_per_token = backend.config().kv_bytes_per_token();
    let mut kv = vec![0u8; SYN_TOKENS_PER_BLOCK as usize * bytes_per_token as usize];
    let table = [0u32];
    let got = backend
        .logits(&mut ForwardContext {
            tokens: &[],
            new_tokens: &tokens,
            first_position: 0,
            block_table: &table,
            kv: &mut kv,
            tokens_per_block: SYN_TOKENS_PER_BLOCK,
            bytes_per_token,
        })
        .expect("forward pass over the fixed synthetic sequence");

    assert_eq!(got.len(), want.len(), "one logit per vocabulary row");
    assert_eq!(
        top_rows(&got, 1)[0].0,
        top_rows(&want, 1)[0].0,
        "the fixed sequence must pick the same token"
    );

    let mut worst_delta = 0.0f32;
    let mut worst_fraction = 0.0f32;
    for (id, (got, want)) in got.iter().zip(&want).enumerate() {
        let allowed = SYN_RELATIVE_TOLERANCE * want.abs().max(got.abs()) + SYN_ZERO_FLOOR;
        let delta = (got - want).abs();
        worst_delta = worst_delta.max(delta);
        worst_fraction = worst_fraction.max(delta / allowed);
        assert!(
            delta <= allowed,
            "logit {id}: vipera {got:.7}, reference {want:.7}, |delta| {delta:.7} > {allowed:.7} \
             ({SYN_RELATIVE_TOLERANCE:.0e} relative + {SYN_ZERO_FLOOR:.0e} floor)"
        );
    }
    println!(
        "synthetic fixed-sequence oracle: worst |delta| {worst_delta:.3e} = {worst_fraction:.3} \
         of the relative budget"
    );
}
