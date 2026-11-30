//! CPU oracles for the device attention kernels.
//!
//! Numeric policy, not bit-exact: the reference evaluates the scores, softmax and V sum in f64,
//! while the CUDA kernels accumulate in f32. For the longest history in these tests (4096 rows)
//! the worst-case rounding of a running f32 sum of bounded terms is `N * 2^-24 * max|term|`,
//! about `1.2e-4` here (terms are at most `1/4096 * 0.5`). The caller's absolute tolerance leaves
//! a margin over that bound; it is still far below the change a wrong cache index, scale or chunk
//! boundary would produce.

use vipera_backend_gpu::layer::LayerShape;

/// Compare a device result against a host reference element by element.
///
/// A non-finite value fails explicitly: `f32::max` ignores NaN, so a plain max-abs diff would
/// otherwise let a NaN slip through as "zero difference". Returns the largest difference so the
/// caller can print it alongside its own measurements.
pub fn assert_abs_close(label: &str, got: &[f32], reference: &[f32], tol: f32) -> f32 {
    assert_eq!(
        got.len(),
        reference.len(),
        "{label}: device returned {} values, the reference computed {}",
        got.len(),
        reference.len()
    );
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (index, (&value, &want)) in got.iter().zip(reference).enumerate() {
        assert!(
            value.is_finite() && want.is_finite(),
            "{label}: non-finite at {index}: device {value}, reference {want}"
        );
        let diff = (value - want).abs();
        if diff > worst {
            worst = diff;
            at = index;
        }
    }
    println!("{label}: max |device - cpu| = {worst:.2e} at {at}, tolerance {tol:.2e}");
    assert!(
        worst <= tol,
        "{label}: the device result moved {worst:.2e} > {tol:.2e} from the CPU reference"
    );
    worst
}

/// Causal grouped-query attention over the first `positions` cached rows, computed on the host in
/// f64. This is the arithmetic all three device arms implement: one query head per output block,
/// `group = heads / kv_heads` query heads sharing each K/V row, scaled dot scores, a softmax over
/// the whole history, and the weighted V sum.
pub fn attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: LayerShape,
    positions: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(
        q.len(),
        shape.query_width(),
        "query row has the wrong width"
    );
    assert!(
        k.len() >= positions * shape.kv_width() && v.len() >= positions * shape.kv_width(),
        "the caches hold fewer than {positions} rows"
    );
    let group = shape.heads / shape.kv_heads;
    let kv_width = shape.kv_width();
    let width = shape.head_dim;
    let scale = f64::from(scale);
    let mut out = vec![0.0f32; shape.query_width()];
    for head in 0..shape.heads {
        // Cache layout (layer.cu `attention_decode`: `kv_row = kv_heads * head_dim`,
        // `kh = k_cache + at * kv_row + kv_head * head_dim`): the row stride is `kv_width`, but
        // a KV head's slice *inside* that row starts at `kv_head * head_dim`, not at
        // `kv_head * kv_width`. The latter reads a different position's row entirely.
        let base = (head / group) * width;
        let qh = &q[head * width..][..width];
        let mut scores = vec![0.0f64; positions];
        for (at, score) in scores.iter_mut().enumerate() {
            let row = &k[at * kv_width + base..][..width];
            let dot = qh
                .iter()
                .zip(row)
                .fold(0.0f64, |acc, (&a, &b)| acc + f64::from(a) * f64::from(b));
            *score = dot * scale;
        }
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut weights = Vec::with_capacity(positions);
        for score in &scores {
            weights.push((score - top).exp());
        }
        let total: f64 = weights.iter().sum();
        for (dimension, output) in out[head * width..][..width].iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (at, weight) in weights.iter().enumerate() {
                acc += weight * f64::from(v[at * kv_width + base + dimension]);
            }
            *output = (acc / total) as f32;
        }
    }
    out
}
