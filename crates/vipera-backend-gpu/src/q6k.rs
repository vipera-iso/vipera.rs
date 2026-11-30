//! Q6_K, the format a Q4_K_M file keeps `attn_v` and `ffn_down` in.
//!
//! Float activations for now: the kernel exists so a whole layer can run, and the int8 (`dp4a`)
//! version is a separate step once the layer's numbers are right. Q6_K is not affine the way Q4_K is —
//! it is `d * sc * (q - 32)` with no minimum term — so the int8 form needs only the dot, which makes
//! it a smaller job than Q4_K's.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use vipera_errors::ViperaError;

use crate::device::{Device, DeviceBuffer};

/// Values per block.
pub const QK_K: usize = 256;

/// Bytes per block: 128 low nibbles, 64 high pairs, 16 scales, one f16.
pub const BLOCK_BYTES: usize = 210;

/// One warp per row; a CUDA block holds at most 1024 threads, so at most 32 rows.
const MAX_ROWS_PER_BLOCK: usize = 32;
const THREADS_PER_ROW: usize = 32;
pub(crate) const SOURCE: &str = include_str!("q6k_matvec.cu");

/// Rows one block stages, derived from the device's dynamic shared-memory limit.
///
/// Each warp stages a whole row in `blocks_per_row * BLOCK_BYTES` bytes, so `rows` of them ask for
/// `rows * row_bytes`. The kernel takes its warp count from `blockDim.x`, so this only changes how
/// many rows a block covers; the grid grid-strides over the rest, including a partial last block.
fn rows_per_block(blocks_per_row: usize, max_shared_mem_bytes: usize) -> usize {
    let row_bytes = blocks_per_row.saturating_mul(BLOCK_BYTES);
    if row_bytes == 0 {
        return MAX_ROWS_PER_BLOCK;
    }
    (max_shared_mem_bytes / row_bytes).clamp(1, MAX_ROWS_PER_BLOCK)
}

/// Q6_K weights resident on the device.
pub struct Q6kMatrix {
    rows: usize,
    cols: usize,
    weights: DeviceBuffer<u8>,
}

impl Q6kMatrix {
    /// Copy a Q6_K tensor up, checking the byte count against the shape.
    pub fn upload(
        device: &Device,
        weights: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ViperaError> {
        if !cols.is_multiple_of(QK_K) {
            return Err(ViperaError::invalid_argument(format!(
                "Q6_K needs a column count that is a multiple of {QK_K}, got {cols}"
            )));
        }
        let blocks_per_row = cols / QK_K;
        let expected = rows * blocks_per_row * BLOCK_BYTES;
        if weights.len() != expected {
            return Err(ViperaError::invalid_argument(format!(
                "Q6_K weights are {} bytes, {rows}x{cols} needs {expected}",
                weights.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            weights: device.upload(weights)?,
        })
    }

    /// Rows in the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Bytes of weights held on the device.
    pub fn bytes(&self) -> usize {
        self.weights.len()
    }

    /// `y = W · x` into a caller's buffer.
    pub fn matvec_into(
        &self,
        device: &Device,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), ViperaError> {
        matvec_view(
            device,
            &self.weights.slice.slice(..),
            self.rows,
            self.cols,
            x,
            out,
        )
    }
}

/// `out = W · x` for Q6_K weights that live inside a larger buffer, such as a pool slot.
pub fn matvec_view(
    device: &Device,
    weights: &cudarc::driver::CudaView<'_, u8>,
    rows: usize,
    cols: usize,
    x: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
) -> Result<(), ViperaError> {
    if x.len() != cols {
        return Err(ViperaError::invalid_argument(format!(
            "the activation row is {} values, the matrix has {cols} columns",
            x.len()
        )));
    }
    if out.len() != rows {
        return Err(ViperaError::internal(format!(
            "the output buffer is {} rows, the matrix has {rows}",
            out.len()
        )));
    }
    let blocks_per_row = cols / QK_K;
    if weights.len() < rows * blocks_per_row * BLOCK_BYTES {
        return Err(ViperaError::invalid_argument(
            "the weight view is smaller than the matrix",
        ));
    }
    let row_bytes = blocks_per_row * BLOCK_BYTES;
    let rows_per_block = rows_per_block(blocks_per_row, device.max_shared_mem_bytes);
    let shared = rows_per_block * row_bytes;
    if shared > device.max_shared_mem_bytes {
        // Even one row is too wide to stage on this device; refuse by name rather than let the
        // driver reject the launch with an opaque "too much shared memory" error.
        return Err(ViperaError::infeasible(format!(
            "Q6_K needs {row_bytes} bytes of shared memory for one row of {blocks_per_row} blocks, \
             above this device's {} bytes",
            device.max_shared_mem_bytes
        )));
    }
    // `shared` is at most the device limit, which came from a positive i32 attribute, so it fits a
    // launch config without truncation.
    let config = LaunchConfig {
        grid_dim: (rows.div_ceil(rows_per_block) as u32, 1, 1),
        block_dim: ((THREADS_PER_ROW * rows_per_block) as u32, 1, 1),
        shared_mem_bytes: shared as u32,
    };
    let rows_arg = rows as i32;
    let blocks = blocks_per_row as i32;
    let mut launch = device.stream.launch_builder(&device.q6k_matvec);
    launch.arg(weights);
    launch.arg(&x.slice);
    launch.arg(&mut out.slice);
    launch.arg(&rows_arg);
    launch.arg(&blocks);
    // SAFETY: the view is at least `rows*blocks_per_row*210` bytes (checked above), `x` is exactly
    // `cols` and `out` exactly `rows`; the kernel writes only `out[0..rows]`.
    unsafe { launch.launch(config) }
        .map_err(|error| ViperaError::internal(format!("Q6_K launch failed: {error}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BLOCK_BYTES, MAX_ROWS_PER_BLOCK, THREADS_PER_ROW, rows_per_block};

    #[test]
    fn a_48kb_device_drops_to_three_rows_for_a_68_block_tensor() {
        // 68 blocks/row is 14,280 bytes staged per warp: the old fixed four rows asked for 57,120
        // bytes, above this device's 49,152-byte limit. Three fit; four still do not.
        let limit = 48 * 1024;
        assert_eq!(rows_per_block(68, limit), 3);
        assert!(3 * 68 * BLOCK_BYTES <= limit);
        assert!(4 * 68 * BLOCK_BYTES > limit);
    }

    #[test]
    fn a_57kb_device_regains_four_rows_for_the_same_tensor() {
        let limit = 57 * 1024;
        assert_eq!(rows_per_block(68, limit), 4);
        assert!(4 * 68 * BLOCK_BYTES <= limit);
        assert!(5 * 68 * BLOCK_BYTES > limit);
    }

    #[test]
    fn the_row_choice_never_exceeds_a_block_or_divides_by_zero() {
        // A 35-block row: six fit in 48 KB, seven do not.
        assert_eq!(rows_per_block(35, 48 * 1024), 6);
        assert_eq!(rows_per_block(0, 48 * 1024), MAX_ROWS_PER_BLOCK);
        assert_eq!(rows_per_block(1, usize::MAX), MAX_ROWS_PER_BLOCK);
        const { assert!(THREADS_PER_ROW * MAX_ROWS_PER_BLOCK <= 1024) };
    }
}
