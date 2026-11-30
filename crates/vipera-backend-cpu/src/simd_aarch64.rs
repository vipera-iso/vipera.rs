//! NEON kernels for aarch64.
//!
//! NEON is mandatory on AArch64, so these paths run without a runtime feature check. The float
//! kernels below use 128-bit SIMD; the f16-group kernels fall through to the scalar reference
//! because widening half floats per lane keeps this correct on cores without the optional FP16
//! vector extension and because their structure is dominated by the reduction rather than the
//! conversion. The scalar module remains the source of truth for their semantics.
//!
//! Like the x86 module this is the sanctioned home for `unsafe`: `std::arch` intrinsics require
//! it, and each kernel stays inside the lengths its caller established.

#![allow(unsafe_code)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

pub(crate) use crate::scalar::{
    GROUP_ROWS, axpy_f16_f32, axpy_f16_f32_heads, axpy_f16_f32_heads_exact,
    axpy_f16_f32_heads_exact_block, axpy_f16_group, dot_f16_f32, dot_f16_f32_heads,
    dot_f16_f32_heads_exact, dot_f16_group, exp_sum_shifted, silu_mul,
};

/// Whether an in-place `f16` row and a row decoded to `f32` produce the same bits.
///
/// They do not here yet. [`dot_f32`] adds into four accumulators and [`axpy_f32`] fuses its
/// multiply and add, while the `f16` kernels above are the scalar reference: one running sum, one
/// unfused multiply-add. The in-place path decides which of the two a row takes, so turning it on
/// would make two attention entry points disagree in the last bits instead of agreeing, which is
/// what the bit-identity test in `model` holds them to. It stays off until the `f16` kernels get
/// the same shape as the `f32` ones.
pub(crate) const IN_PLACE_KV_BIT_EXACT: bool = false;

/// Widen little-endian `f16` values into `f32`, stopping at whichever slice is shorter.
pub(crate) fn half_to_float(source: &[u8], values: &mut [f32]) {
    crate::scalar::half_to_float(source, values);
}

/// `sum(a[i] * b[i])` over the shorter length.
#[cfg(target_arch = "aarch64")]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let length = a.len().min(b.len());
    if length == 0 {
        return 0.0;
    }
    // SAFETY: NEON is baseline on aarch64; every load is inside `length`.
    unsafe {
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let (left, right) = (a.as_ptr(), b.as_ptr());
        let mut at = 0;
        while at + 16 <= length {
            acc0 = vfmaq_f32(acc0, vld1q_f32(left.add(at)), vld1q_f32(right.add(at)));
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(left.add(at + 4)),
                vld1q_f32(right.add(at + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(left.add(at + 8)),
                vld1q_f32(right.add(at + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(left.add(at + 12)),
                vld1q_f32(right.add(at + 12)),
            );
            at += 16;
        }
        while at + 4 <= length {
            acc0 = vfmaq_f32(acc0, vld1q_f32(left.add(at)), vld1q_f32(right.add(at)));
            at += 4;
        }
        let sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        let mut total = vaddvq_f32(sum);
        while at < length {
            total += *left.add(at) * *right.add(at);
            at += 1;
        }
        total
    }
}

/// `target[i] += weight * source[i]` over the shorter length.
#[cfg(target_arch = "aarch64")]
pub(crate) fn axpy_f32(target: &mut [f32], weight: f32, source: &[f32]) {
    let length = target.len().min(source.len());
    if length == 0 {
        return;
    }
    // SAFETY: NEON is baseline on aarch64; every access stays inside `length`.
    unsafe {
        let scale = vdupq_n_f32(weight);
        let (dst, src) = (target.as_mut_ptr(), source.as_ptr());
        let mut at = 0;
        while at + 16 <= length {
            let t0 = vld1q_f32(dst.add(at));
            let t1 = vld1q_f32(dst.add(at + 4));
            let t2 = vld1q_f32(dst.add(at + 8));
            let t3 = vld1q_f32(dst.add(at + 12));
            vst1q_f32(dst.add(at), vfmaq_f32(t0, scale, vld1q_f32(src.add(at))));
            vst1q_f32(
                dst.add(at + 4),
                vfmaq_f32(t1, scale, vld1q_f32(src.add(at + 4))),
            );
            vst1q_f32(
                dst.add(at + 8),
                vfmaq_f32(t2, scale, vld1q_f32(src.add(at + 8))),
            );
            vst1q_f32(
                dst.add(at + 12),
                vfmaq_f32(t3, scale, vld1q_f32(src.add(at + 12))),
            );
            at += 16;
        }
        while at + 4 <= length {
            let t = vld1q_f32(dst.add(at));
            vst1q_f32(dst.add(at), vfmaq_f32(t, scale, vld1q_f32(src.add(at))));
            at += 4;
        }
        while at < length {
            *dst.add(at) += weight * *src.add(at);
            at += 1;
        }
    }
}

/// `C[m x n] += A[m x k] * B[k x n]`, with the row strides of `A` and `C` given.
///
/// `A` is `m` rows of `k` values every `a_row` values, `B` is `k` contiguous rows of `n`, and `C`
/// is `m` rows of `n` every `c_row`. The portable triple loop — the same arithmetic order as the
/// x86 scalar fallback — is used on aarch64; there is no wider tile kernel here.
///
/// Safe to call; it checks the extents itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    a_row: usize,
    b: &[f32],
    c: &mut [f32],
    c_row: usize,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let a_last = (m - 1) * a_row + k;
    let c_last = (m - 1) * c_row + n;
    assert!(
        a.len() >= a_last && b.len() >= k * n && c.len() >= c_last,
        "a {m}x{k} every {a_row}, b {k}x{n}, c {m}x{n} every {c_row} need {a_last}/{}/{c_last} values, got {}/{}/{}",
        k * n,
        a.len(),
        b.len(),
        c.len()
    );
    for i in 0..m {
        let arow = &a[i * a_row..][..k];
        let crow = &mut c[i * c_row..][..n];
        for (j, target) in crow.iter_mut().enumerate() {
            let column = &b[j..];
            let mut total = *target;
            for (offset, weight) in arow.iter().enumerate() {
                total += weight * column[offset * n];
            }
            *target = total;
        }
    }
}

/// The largest of `values`, `f32::NEG_INFINITY` for none, ignoring NaN: what
/// `values.iter().copied().fold(f32::NEG_INFINITY, f32::max)` returns.
pub(crate) fn max_of(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// `out[i] = row[i]` read as `f16`, for every `i` the two slices share.
///
/// One key or value row of a KV tile, decoded once so the tile's GEMMs read `f32` unchanged.
pub(crate) fn f16_row_to_f32(row: &[u8], out: &mut [f32]) {
    let length = row.len() / 2;
    let keep = out.len().min(length);
    crate::scalar::half_to_float(row, &mut out[..keep]);
}

/// `out[i * stride] = row[i]` read as `f16`: one key row written where a `[dim][rows]` operand
/// wants it, so a tile of rows becomes the second operand of a score GEMM without a transpose
/// pass over the tile.
pub(crate) fn f16_row_to_f32_strided(row: &[u8], out: &mut [f32], stride: usize) {
    let length = row.len() / 2;
    // Every write lands on `out[i * stride]`, so the row fits one value into each stride step: the
    // slot count is the *ceiling* of the length over the stride.
    let slots = if stride == 0 {
        0
    } else {
        out.len().div_ceil(stride).min(length)
    };
    for at in 0..slots {
        let chunk = &row[at * 2..at * 2 + 2];
        out[at * stride] = crate::quant::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

/// `out[d * stride + r] = rows[r][d]` read as `f16`, for every row `r` and dimension `d`: a tile of
/// key rows written as the `[dim][rows]` operand of a score GEMM.
///
/// `out` must cover `(dim - 1) * stride + rows.len()` values and `stride` must be at least
/// `rows.len()`; every row must hold `dim` halves, `dim` being the first row's length.
pub(crate) fn f16_rows_to_f32_transposed(rows: &[&[u8]], out: &mut [f32], stride: usize) {
    let Some(first) = rows.first() else {
        return;
    };
    let dim = first.len() / 2;
    assert!(
        stride >= rows.len()
            && rows.iter().all(|row| row.len() >= dim * 2)
            && out.len() >= (dim.saturating_sub(1)) * stride + rows.len(),
        "{} rows of {dim} halves into stride {stride} need {} values, got {}",
        rows.len(),
        (dim.saturating_sub(1)) * stride + rows.len(),
        out.len()
    );
    for (at, row) in rows.iter().enumerate() {
        f16_row_to_f32_strided(&row[..dim * 2], &mut out[at..], stride);
    }
}

/// Whether the AVX-512 VNNI tiled kernel can run. There is no VNNI path on aarch64, so this is
/// always `false`; callers take their portable fallback.
pub fn vnni512_available() -> bool {
    false
}

/// Quantize `x` in 256-value blocks, giving exactly what
/// [`crate::quant::TiledActivation::quantize_block`] gives for every block.
///
/// Returns `false`, having written nothing, so the caller quantizes the scalar way; there is no
/// vector kernel on aarch64.
pub(crate) fn quantize_tiled_blocks(_x: &[f32], _q: &mut [i8], _scale: &mut [f32]) -> bool {
    false
}

/// `block_q4_Kx8`: eight interleaved `block_q4_K` rows, the ggml layout `make_block_q4_Kx8` builds.
#[repr(C, align(8))]
pub(crate) struct BlockQ4Kx8 {
    /// `d` of the eight rows.
    pub d: [u16; 8],
    /// `dmin` of the eight rows.
    pub dmin: [u16; 8],
    /// Per sub-block pair: eight scales, eight mins, then the high nibbles of the last four.
    pub scales: [u8; 96],
    /// The nibbles of the eight rows, 8 bytes interleaved.
    pub qs: [u8; 1024],
}

/// Bytes of one `block_q4_Kx8`: eight rows, one super-block each — the same 144 bytes per row as
/// `block_q4_K`, so the layout moves nothing but the order.
pub(crate) const Q4K8_BLOCK: usize = 1152;

const _: () = assert!(core::mem::size_of::<BlockQ4Kx8>() == Q4K8_BLOCK);

/// The Q4_K activation tile of one batched product, built once for every participant.
///
/// Layout is `(half, group, entry, 4)` `i8`, so one 64-byte load holds four codes for each of the
/// sixteen columns of a half. The activation-prep workers fill the entries they own; the row
/// workers only read it once [`crate::pool::Pool::prepare`] has joined them, which is the
/// happens-before that makes the read safe. On aarch64 there is no Q4_K VNNI consumer, but the
/// tile is still built and shared.
pub(crate) struct SharedTile {
    act: std::cell::UnsafeCell<Vec<i8>>,
    blocks: usize,
    halves: usize,
}

// SAFETY: `fill_entries` is called only with the disjoint entry ranges of one `prepare`, and no
// reader runs until that prepare has joined every worker.
unsafe impl Sync for SharedTile {}

impl SharedTile {
    fn needed(blocks: usize, halves: usize) -> usize {
        blocks * halves * 64 * 16 * 4
    }

    pub(crate) fn new(blocks: usize, halves: usize) -> Self {
        let len = Self::needed(blocks, halves);
        Self {
            act: std::cell::UnsafeCell::new(vec![0_i8; len]),
            blocks,
            halves,
        }
    }

    /// Wrap a buffer recycled from an earlier product. The bytes a later `fill_entries`
    /// overwrites are the bytes that matter; columns past the batch are multiplied by a zero
    /// scale on every participant, so stale bytes there cannot reach an output.
    pub(crate) fn from_buffer(mut buffer: Vec<i8>, blocks: usize, halves: usize) -> Self {
        let len = Self::needed(blocks, halves);
        if buffer.len() < len {
            buffer.resize(len, 0);
        }
        Self {
            act: std::cell::UnsafeCell::new(buffer),
            blocks,
            halves,
        }
    }

    /// Give the buffer back to the pool's free list.
    pub(crate) fn into_buffer(self) -> Vec<i8> {
        self.act.into_inner()
    }

    /// Write the columns of `first_entry..first_entry + q.len()`.
    ///
    /// Concurrent calls must cover disjoint entries: every entry owns its own `col` slot, so two
    /// calls that touch different entries never write the same byte.
    pub(crate) fn fill_entries(&self, first_entry: usize, q: &[&[i8]]) {
        // SAFETY: disjoint columns per the contract above; no reader runs until `prepare` joins.
        let act = unsafe { &mut *self.act.get() };
        for (offset, chunk_all) in q.iter().enumerate() {
            let entry = first_entry + offset;
            let half = entry / 16;
            let col = entry % 16;
            for b in 0..self.blocks {
                let chunk = &chunk_all[b * 256..b * 256 + 256];
                let base = (b * self.halves + half) * 64 * 16 * 4;
                for grp in 0..64 {
                    act[base + grp * 64 + col * 4..][..4].copy_from_slice(&chunk[grp * 4..][..4]);
                }
            }
        }
    }
}
