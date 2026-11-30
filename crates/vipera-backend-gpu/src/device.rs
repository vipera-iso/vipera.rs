//! The device and its allocator.
//!
//! [`Device`] owns the CUDA context, the stream every copy and launch runs on, and the compiled
//! module. [`DeviceBuffer`] is a typed allocation that knows how to come back to the host.
//!
//! Contract this module upholds (the reason its `unsafe` calls are sound): a buffer is allocated on
//! the device of the context that made it, is only ever passed to kernels loaded from that context's
//! module, and is not touched from the host except through the copy methods below, which enqueue
//! their copies on the same stream so later launches see the data. They do not wait for the device:
//! [`Device::synchronize`] is the explicit host-side wait a caller needs before reading results.

use std::sync::Arc;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use vipera_errors::ViperaError;

use crate::q4k;

/// Lowest compute capability the kernels can run on: the int8 matvec path uses `__dp4a`, introduced
/// on Pascal sm_61. Below that a compiled module would fail to load at open time, so refuse by name.
const MIN_COMPUTE_CAPABILITY: (i32, i32) = (6, 1);
const MIN_CAPABILITY_REASON: &str =
    "the int8 matvec kernels use __dp4a, which needs Pascal sm_61 or newer";

/// Check the device capability before compiling kernels, so the reason is named at open time rather
/// than surfacing as an opaque NVRTC or module-load failure.
fn require_compute_capability(major: i32, minor: i32) -> Result<(), ViperaError> {
    if (major, minor) < MIN_COMPUTE_CAPABILITY {
        return Err(ViperaError::unsupported(format!(
            "CUDA compute capability {major}.{minor} is below {}.{}: {MIN_CAPABILITY_REASON}",
            MIN_COMPUTE_CAPABILITY.0, MIN_COMPUTE_CAPABILITY.1
        )));
    }
    Ok(())
}

/// Turn a dynamic shared-memory request into a launch config value, refusing one that the device
/// cannot give a block instead of letting the driver reject the launch later.
fn checked_shared_bytes(
    bytes: usize,
    device_limit: usize,
    kernel: &str,
    remedy: &str,
) -> Result<u32, ViperaError> {
    if bytes > device_limit {
        return Err(ViperaError::infeasible(format!(
            "{kernel} asks for {bytes} bytes of dynamic shared memory, above this device's \
             {device_limit}-byte CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK limit; {remedy}"
        )));
    }
    u32::try_from(bytes).map_err(|_| {
        ViperaError::invalid_argument(format!(
            "{kernel} shared-memory request of {bytes} bytes does not fit a launch config"
        ))
    })
}

/// A CUDA context with the backend's kernels already compiled into it.
#[derive(Clone)]
pub struct Device {
    pub(crate) context: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    /// `q4k_matvec`, loaded once so a call does not walk the module's symbol table.
    pub(crate) q4k_matvec: Arc<CudaFunction>,
    /// `q4k_matvec_q8`, the int8 activation path.
    pub(crate) q4k_matvec_q8: Arc<CudaFunction>,
    /// `q6k_matvec`, for the tensors a Q4_K_M file keeps at 6 bits.
    pub(crate) q6k_matvec: Arc<CudaFunction>,
    /// `q4k_matvec_q8_batch`, the prefill path: one weight read for up to eight tokens.
    pub(crate) q4k_matvec_q8_batch: Arc<CudaFunction>,
    /// The elementwise and attention kernels that make a whole layer possible.
    pub(crate) ops: Ops,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK`, read once at open and used to cap every
    /// dynamic shared-memory request before a launch is attempted.
    pub(crate) max_shared_mem_bytes: usize,
}

/// One handle per kernel in `layer.cu`.
#[derive(Clone)]
pub(crate) struct Ops {
    pub(crate) rmsnorm: Arc<CudaFunction>,
    pub(crate) rope: Arc<CudaFunction>,
    pub(crate) attention_decode: Arc<CudaFunction>,
    pub(crate) attention_decode_shared: Arc<CudaFunction>,
    pub(crate) attention_split: Arc<CudaFunction>,
    pub(crate) attention_combine: Arc<CudaFunction>,
    pub(crate) swiglu: Arc<CudaFunction>,
    pub(crate) add_inplace: Arc<CudaFunction>,
    pub(crate) quantize_q8: Arc<CudaFunction>,
    pub(crate) q4k_row: Arc<CudaFunction>,
}

impl Device {
    /// Wait for the work queued on the stream, so a measurement times the kernels rather than the
    /// launches.
    pub fn synchronize(&self) -> Result<(), ViperaError> {
        self.stream
            .synchronize()
            .map_err(|error| ViperaError::internal(format!("synchronize failed: {error}")))
    }

    /// Open device `ordinal` (0 is the only one this backend picks) and compile the kernels.
    ///
    /// Returns an error rather than panicking when the driver is missing, so a build with the GPU
    /// backend compiled in still runs on a machine without one.
    pub fn open(ordinal: usize) -> Result<Self, ViperaError> {
        let context = CudaContext::new(ordinal).map_err(|error| {
            ViperaError::unsupported(format!("no CUDA device {ordinal}: {error}"))
        })?;
        let major = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|error| {
                ViperaError::unsupported(format!("cannot read the compute capability: {error}"))
            })?;
        let minor = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(|error| {
                ViperaError::unsupported(format!("cannot read the compute capability: {error}"))
            })?;
        require_compute_capability(major, minor)?;
        let max_shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .map_err(|error| {
                ViperaError::unsupported(format!(
                    "cannot read CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: {error}"
                ))
            })?;
        let max_shared_mem_bytes = usize::try_from(max_shared).map_err(|_| {
            ViperaError::internal(format!(
                "the device reported a negative shared-memory limit: {max_shared}"
            ))
        })?;
        let stream = context.default_stream();
        let mut loaded = Vec::new();
        for (index, source) in q4k::sources().iter().enumerate() {
            let name = q4k::FUNCTIONS[index];
            let ptx = q4k::compile(&context, source).map_err(|error| {
                ViperaError::unsupported(format!("the {name} kernel did not compile: {error}"))
            })?;
            let module = context.load_module(ptx).map_err(|error| {
                ViperaError::unsupported(format!("the {name} module did not load: {error}"))
            })?;
            let function = module.load_function(name).map_err(|error| {
                ViperaError::internal(format!("the module has no {name}: {error}"))
            })?;
            loaded.push(Arc::new(function));
        }
        let batch = loaded.pop().expect("kernels compiled");
        let q6k = loaded.pop().expect("kernels compiled");
        let int8 = loaded.pop().expect("kernels compiled");
        let float = loaded.pop().expect("kernels compiled");

        let ptx = q4k::compile(&context, crate::layer::SOURCE).map_err(|error| {
            ViperaError::unsupported(format!("the layer kernels did not compile: {error}"))
        })?;
        let module = context.load_module(ptx).map_err(|error| {
            ViperaError::unsupported(format!("the layer module did not load: {error}"))
        })?;
        let op = |name: &str| -> Result<Arc<CudaFunction>, ViperaError> {
            module
                .load_function(name)
                .map(Arc::new)
                .map_err(|error| ViperaError::internal(format!("no {name}: {error}")))
        };
        let ops = Ops {
            rmsnorm: op("rmsnorm")?,
            rope: op("rope")?,
            attention_decode: op("attention_decode")?,
            attention_decode_shared: op("attention_decode_shared")?,
            attention_split: op("attention_split")?,
            attention_combine: op("attention_combine")?,
            swiglu: op("swiglu")?,
            add_inplace: op("add_inplace")?,
            quantize_q8: op("quantize_q8")?,
            q4k_row: op("q4k_row")?,
        };
        Ok(Self {
            context,
            stream,
            q4k_matvec: float,
            q4k_matvec_q8: int8,
            q6k_matvec: q6k,
            q4k_matvec_q8_batch: batch,
            ops,
            max_shared_mem_bytes,
        })
    }

    /// The name the driver reports for this device, for the startup line.
    pub fn name(&self) -> Result<String, ViperaError> {
        self.context
            .name()
            .map_err(|error| ViperaError::internal(format!("the device has no name: {error}")))
    }

    /// Bytes free and total, as the driver sees them.
    pub fn memory(&self) -> Result<(usize, usize), ViperaError> {
        self.context
            .mem_get_info()
            .map_err(|error| ViperaError::internal(format!("no memory info: {error}")))
    }

    /// Allocate `len` zeroed values on the device.
    pub fn alloc<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<DeviceBuffer<T>, ViperaError> {
        let slice = self
            .stream
            .alloc_zeros::<T>(len)
            .map_err(|error| ViperaError::internal(format!("device allocation failed: {error}")))?;
        Ok(DeviceBuffer { slice })
    }

    /// Copy `values` to a fresh device buffer.
    pub fn upload<T: cudarc::driver::DeviceRepr>(
        &self,
        values: &[T],
    ) -> Result<DeviceBuffer<T>, ViperaError> {
        let slice = self.stream.clone_htod(values).map_err(|error| {
            ViperaError::internal(format!("copy to the device failed: {error}"))
        })?;
        Ok(DeviceBuffer { slice })
    }
}

impl Device {
    /// Copy a host row into an existing device buffer.
    pub fn copy_into<T: cudarc::driver::DeviceRepr>(
        &self,
        host: &[T],
        dst: &mut DeviceBuffer<T>,
    ) -> Result<(), ViperaError> {
        if host.len() != dst.len() {
            return Err(ViperaError::invalid_argument(format!(
                "copy of {} values into {} slots",
                host.len(),
                dst.len()
            )));
        }
        self.stream
            .memcpy_htod(host, &mut dst.slice)
            .map_err(|error| ViperaError::internal(format!("copy to the device failed: {error}")))
    }

    /// Copy a host row into the middle of a device buffer.
    ///
    /// The backend's KV cache is one allocation per layer, and a step writes one position into it;
    /// copying the whole buffer up would move the history for a row's worth of new data.
    pub fn upload_at<T: cudarc::driver::DeviceRepr>(
        &self,
        host: &[T],
        dst: &mut DeviceBuffer<T>,
        offset: usize,
    ) -> Result<(), ViperaError> {
        if offset
            .checked_add(host.len())
            .is_none_or(|end| end > dst.len())
        {
            return Err(ViperaError::invalid_argument(format!(
                "copy of {} values at {offset} into {} slots",
                host.len(),
                dst.len()
            )));
        }
        self.stream
            .memcpy_htod(host, &mut dst.slice.slice_mut(offset..offset + host.len()))
            .map_err(|error| ViperaError::internal(format!("copy to the device failed: {error}")))
    }

    /// Copy part of a device buffer back to the host.
    pub fn download_at<T: cudarc::driver::DeviceRepr>(
        &self,
        src: &DeviceBuffer<T>,
        offset: usize,
        out: &mut [T],
    ) -> Result<(), ViperaError> {
        if offset
            .checked_add(out.len())
            .is_none_or(|end| end > src.len())
        {
            return Err(ViperaError::invalid_argument(format!(
                "copy of {} values at {offset} out of {} slots",
                out.len(),
                src.len()
            )));
        }
        self.stream
            .memcpy_dtoh(&src.slice.slice(offset..offset + out.len()), out)
            .map_err(|error| ViperaError::internal(format!("copy to the host failed: {error}")))
    }

    /// Copy one device buffer into another of the same length.
    pub fn copy_buffer(
        &self,
        src: &DeviceBuffer<f32>,
        dst: &mut DeviceBuffer<f32>,
    ) -> Result<(), ViperaError> {
        if src.len() != dst.len() {
            return Err(ViperaError::internal("a buffer copy changed length"));
        }
        self.stream
            .memcpy_dtod(&src.slice, &mut dst.slice)
            .map_err(|error| ViperaError::internal(format!("device copy failed: {error}")))
    }

    /// `rms_norm` for one row.
    pub fn rmsnorm(
        &self,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        epsilon: f32,
    ) -> Result<(), ViperaError> {
        let n = x.len() as i32;
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut launch = self.stream.launch_builder(&self.ops.rmsnorm);
        launch.arg(&x.slice);
        launch.arg(&weight.slice);
        launch.arg(&mut out.slice);
        launch.arg(&n);
        launch.arg(&epsilon);
        // SAFETY: one block reduces `n` squares, then writes `n` values on every thread; buffers are
        // all `n` long (the caller sizes them from the model's hidden width).
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("rmsnorm launch failed: {error}")))?;
        Ok(())
    }

    /// `rope_with` over `heads` heads of `head_dim`, in place.
    pub fn rope(
        &self,
        vector: &mut DeviceBuffer<f32>,
        position: usize,
        heads: usize,
        head_dim: usize,
        base: f32,
    ) -> Result<(), ViperaError> {
        let config = LaunchConfig {
            grid_dim: (heads as u32, 1, 1),
            block_dim: ((head_dim / 2).min(128) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let position = position as i32;
        let heads = heads as i32;
        let head_dim = head_dim as i32;
        let mut launch = self.stream.launch_builder(&self.ops.rope);
        launch.arg(&mut vector.slice);
        launch.arg(&position);
        launch.arg(&heads);
        launch.arg(&head_dim);
        launch.arg(&base);
        // SAFETY: one block per head, each thread touching two values inside its own head.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("rope launch failed: {error}")))?;
        Ok(())
    }

    /// Put the new K and V rows into the cache slot for `position`.
    pub fn write_kv(
        &self,
        position: usize,
        k: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        k_cache: &mut DeviceBuffer<f32>,
        v_cache: &mut DeviceBuffer<f32>,
        width: usize,
    ) -> Result<(), ViperaError> {
        let src = position * width;
        if src + width > k_cache.len() {
            return Err(ViperaError::invalid_argument(
                "the KV cache has no slot for this position",
            ));
        }
        self.stream
            .memcpy_dtod(&k.slice, &mut k_cache.slice.slice_mut(src..src + width))
            .map_err(|error| ViperaError::internal(format!("K write failed: {error}")))?;
        self.stream
            .memcpy_dtod(&v.slice, &mut v_cache.slice.slice_mut(src..src + width))
            .map_err(|error| ViperaError::internal(format!("V write failed: {error}")))
    }

    /// Causal grouped-query attention over `positions` cached rows.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &DeviceBuffer<f32>,
        k_cache: &DeviceBuffer<f32>,
        v_cache: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        positions: usize,
        shape: crate::layer::LayerShape,
        scale: f32,
    ) -> Result<(), ViperaError> {
        if !crate::layer::attention_supported(shape) {
            return Err(ViperaError::invalid_argument(format!(
                "the decode kernel needs a head width that is a whole number of warps, got {}",
                shape.head_dim
            )));
        }
        // The scores, then one reduction slot per thread: the softmax pass writes
        // `partials[tid]` for every thread in the block, not only the warps.
        let shared = positions
            .checked_add(shape.head_dim)
            .and_then(|values| values.checked_mul(4))
            .ok_or_else(|| {
                ViperaError::invalid_argument("attention shared-memory size overflowed")
            })?;
        let shared_mem_bytes = checked_shared_bytes(
            shared,
            self.max_shared_mem_bytes,
            "attention_decode",
            "use attention_split with a smaller chunk",
        )?;
        let config = LaunchConfig {
            grid_dim: (shape.heads as u32, 1, 1),
            block_dim: (shape.head_dim as u32, 1, 1),
            shared_mem_bytes,
        };
        let positions = positions as i32;
        let heads = shape.heads as i32;
        let kv_heads = shape.kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let mut launch = self.stream.launch_builder(&self.ops.attention_decode);
        launch.arg(&q.slice);
        launch.arg(&k_cache.slice);
        launch.arg(&v_cache.slice);
        launch.arg(&mut out.slice);
        launch.arg(&positions);
        launch.arg(&heads);
        launch.arg(&kv_heads);
        launch.arg(&head_dim);
        launch.arg(&scale);
        // SAFETY: one block per head, `head_dim` threads; the cache holds `max_positions` rows of
        // `kv_heads*head_dim` and `positions` is checked against it by the caller's slot check.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("attention launch failed: {error}")))?;
        Ok(())
    }

    /// Causal grouped-query attention with one block per KV head: the `group` query heads that share
    /// its rows score each K row once from shared memory and read each V row once.
    ///
    /// `scores` is scratch of at least `heads * positions` floats; it holds the softmax weights
    /// between the two halves of the kernel, because a group's score rows do not fit in shared
    /// memory at long contexts. Callers pick this path for KV-shared models where
    /// `group * head_dim` fits a block and `head_dim` is a whole number of warps.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_shared(
        &self,
        q: &DeviceBuffer<f32>,
        k_cache: &DeviceBuffer<f32>,
        v_cache: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        scores: &mut DeviceBuffer<f32>,
        positions: usize,
        shape: crate::layer::LayerShape,
        scale: f32,
    ) -> Result<(), ViperaError> {
        let group = shape.heads / shape.kv_heads.max(1);
        if shape.kv_heads == 0 || !shape.heads.is_multiple_of(shape.kv_heads) {
            return Err(ViperaError::invalid_argument(
                "the query heads do not divide into the KV heads",
            ));
        }
        if !shape.head_dim.is_multiple_of(32) {
            return Err(ViperaError::invalid_argument(
                "the shared path needs a head width that is a whole number of warps",
            ));
        }
        if group * shape.head_dim > 1024 {
            return Err(ViperaError::invalid_argument(format!(
                "{} threads would be one block; the limit is 1024",
                group * shape.head_dim
            )));
        }
        if scores.len() < shape.heads * positions {
            return Err(ViperaError::invalid_argument(format!(
                "the score scratch holds {} floats, the heads need {}",
                scores.len(),
                shape.heads * positions
            )));
        }
        let warps = shape.head_dim / 32;
        let shared = (shape.head_dim + group * warps + 2 * group)
            .checked_mul(4)
            .ok_or_else(|| {
                ViperaError::invalid_argument("shared attention shared-memory size overflowed")
            })?;
        let shared_mem_bytes = checked_shared_bytes(
            shared,
            self.max_shared_mem_bytes,
            "attention_decode_shared",
            "use attention_split with a smaller chunk",
        )?;
        let config = LaunchConfig {
            grid_dim: (shape.kv_heads as u32, 1, 1),
            block_dim: ((group * shape.head_dim) as u32, 1, 1),
            shared_mem_bytes,
        };
        let positions = positions as i32;
        let heads = shape.heads as i32;
        let kv_heads = shape.kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let mut launch = self
            .stream
            .launch_builder(&self.ops.attention_decode_shared);
        launch.arg(&q.slice);
        launch.arg(&k_cache.slice);
        launch.arg(&v_cache.slice);
        launch.arg(&mut out.slice);
        launch.arg(&mut scores.slice);
        launch.arg(&positions);
        launch.arg(&heads);
        launch.arg(&kv_heads);
        launch.arg(&head_dim);
        launch.arg(&scale);
        // SAFETY: one block per KV head, `group * head_dim` threads; the cache holds
        // `max_positions` rows of `kv_heads * head_dim`, `positions` is checked against the caller's
        // slot check, and `scores` is checked above for the group's full row.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("shared attention failed: {error}")))?;
        Ok(())
    }

    /// Score and sum `positions` of history in `chunks` blocks per KV head, writing each chunk's
    /// partial softmax to `partial`.
    ///
    /// `partial` holds `heads * (2 * chunks + chunks * head_dim)` floats: per head, the chunk maxima,
    /// then the chunk denominators, then the chunk `sum(exp(score - max) * v)` rows. Follow it with
    /// [`Self::attention_combine`] to produce the output row.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_split(
        &self,
        q: &DeviceBuffer<f32>,
        k_cache: &DeviceBuffer<f32>,
        v_cache: &DeviceBuffer<f32>,
        partial: &mut DeviceBuffer<f32>,
        positions: usize,
        chunk: usize,
        shape: crate::layer::LayerShape,
        scale: f32,
    ) -> Result<usize, ViperaError> {
        if chunk == 0 {
            return Err(ViperaError::invalid_argument("a chunk of zero positions"));
        }
        let group = shape.heads / shape.kv_heads.max(1);
        if shape.kv_heads == 0
            || !shape.heads.is_multiple_of(shape.kv_heads)
            || !shape.head_dim.is_multiple_of(32)
            || group * shape.head_dim > 1024
        {
            return Err(ViperaError::invalid_argument(
                "the split path needs a whole-group block and whole warps per head",
            ));
        }
        let chunks = positions.div_ceil(chunk);
        if partial.len() < shape.heads * (2 * chunks + chunks * shape.head_dim) {
            return Err(ViperaError::invalid_argument(format!(
                "the partial buffer holds {} floats, {} chunks of {} heads need {}",
                partial.len(),
                chunks,
                shape.heads,
                shape.heads * (2 * chunks + chunks * shape.head_dim)
            )));
        }
        let warps = shape.head_dim / 32;
        let shared = shape
            .head_dim
            .checked_add(group.checked_mul(chunk).ok_or_else(|| {
                ViperaError::invalid_argument("split attention shared-memory size overflowed")
            })?)
            .and_then(|values| values.checked_add(group * warps))
            .and_then(|values| values.checked_add(2 * group))
            .and_then(|values| values.checked_mul(4))
            .ok_or_else(|| {
                ViperaError::invalid_argument("split attention shared-memory size overflowed")
            })?;
        let shared_mem_bytes = checked_shared_bytes(
            shared,
            self.max_shared_mem_bytes,
            "attention_split",
            "reduce the chunk and use more split blocks",
        )?;
        let config = LaunchConfig {
            grid_dim: (shape.kv_heads as u32, chunks as u32, 1),
            block_dim: ((group * shape.head_dim) as u32, 1, 1),
            shared_mem_bytes,
        };
        let positions = positions as i32;
        let chunk = chunk as i32;
        let chunks = chunks as i32;
        let heads = shape.heads as i32;
        let kv_heads = shape.kv_heads as i32;
        let head_dim = shape.head_dim as i32;
        let mut launch = self.stream.launch_builder(&self.ops.attention_split);
        launch.arg(&q.slice);
        launch.arg(&k_cache.slice);
        launch.arg(&v_cache.slice);
        launch.arg(&mut partial.slice);
        launch.arg(&positions);
        launch.arg(&chunk);
        launch.arg(&chunks);
        launch.arg(&heads);
        launch.arg(&kv_heads);
        launch.arg(&head_dim);
        launch.arg(&scale);
        // SAFETY: one block per (KV head, chunk), `group * head_dim` threads; the cache holds
        // `max_positions` rows of `kv_heads * head_dim`, `positions` is checked against the caller's
        // slot check, the chunk count is derived from `positions`, and `partial` is checked above for
        // the whole `[max; sum; acc]` layout.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("split attention failed: {error}")))?;
        Ok(chunks as usize)
    }

    /// Fold the partials [`Self::attention_split`] wrote into `out`.
    pub fn attention_combine(
        &self,
        partial: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        chunks: usize,
        shape: crate::layer::LayerShape,
    ) -> Result<(), ViperaError> {
        if chunks == 0 {
            return Err(ViperaError::invalid_argument("no chunks to combine"));
        }
        let config = LaunchConfig {
            grid_dim: (shape.heads as u32, 1, 1),
            block_dim: (shape.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let chunks = chunks as i32;
        let heads = shape.heads as i32;
        let head_dim = shape.head_dim as i32;
        let mut launch = self.stream.launch_builder(&self.ops.attention_combine);
        launch.arg(&partial.slice);
        launch.arg(&mut out.slice);
        launch.arg(&chunks);
        launch.arg(&heads);
        launch.arg(&head_dim);
        // SAFETY: one block per head, `head_dim` threads, each thread owning one output dimension;
        // `partial` is the buffer `attention_split` filled with the same chunk count and shape.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("attention combine failed: {error}")))?;
        Ok(())
    }

    /// Dequantize one Q4_K row into `out`.
    pub fn q4k_row(
        &self,
        row: &cudarc::driver::CudaView<'_, u8>,
        cols: usize,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), ViperaError> {
        if row.len() < (cols / 256) * crate::q4k::BLOCK_BYTES || out.len() < cols {
            return Err(ViperaError::invalid_argument(
                "the row view or the output is too small for the width",
            ));
        }
        let config = LaunchConfig {
            grid_dim: ((cols / 256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cols_arg = cols as i32;
        let mut launch = self.stream.launch_builder(&self.ops.q4k_row);
        launch.arg(row);
        launch.arg(&mut out.slice);
        launch.arg(&cols_arg);
        // SAFETY: one block per 256 values; the view holds `cols/256*144` bytes (checked) and the
        // kernel writes `cols` floats into a buffer at least that long.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("q4k_row launch failed: {error}")))?;
        Ok(())
    }

    /// `swiglu` over `n` values.
    pub fn swiglu(
        &self,
        gate: &DeviceBuffer<f32>,
        up: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: usize,
    ) -> Result<(), ViperaError> {
        self.elementwise(&self.ops.swiglu, &[&gate.slice, &up.slice], out, n)
    }

    /// `a += b` over `n` values.
    pub fn add_inplace(
        &self,
        a: &mut DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        n: usize,
    ) -> Result<(), ViperaError> {
        let config = LaunchConfig::for_num_elems(n as u32);
        let n_arg = n as i32;
        let mut launch = self.stream.launch_builder(&self.ops.add_inplace);
        launch.arg(&mut a.slice);
        launch.arg(&b.slice);
        launch.arg(&n_arg);
        // SAFETY: both buffers are at least `n` long and the kernel touches only `[0, n)`.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("add launch failed: {error}")))?;
        Ok(())
    }

    fn elementwise(
        &self,
        function: &std::sync::Arc<cudarc::driver::CudaFunction>,
        inputs: &[&cudarc::driver::CudaSlice<f32>],
        out: &mut DeviceBuffer<f32>,
        n: usize,
    ) -> Result<(), ViperaError> {
        let config = LaunchConfig::for_num_elems(n as u32);
        let n_arg = n as i32;
        let mut launch = self.stream.launch_builder(function);
        for input in inputs {
            launch.arg(*input);
        }
        launch.arg(&mut out.slice);
        launch.arg(&n_arg);
        // SAFETY: every buffer is at least `n` long and the kernel touches only `[0, n)`.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("kernel launch failed: {error}")))?;
        Ok(())
    }

    /// Quantize `x` into the activation arrays, on the device.
    pub fn quantize_into(
        &self,
        x: &DeviceBuffer<f32>,
        q8: &mut crate::q8::Q8Device,
        groups: usize,
    ) -> Result<(), ViperaError> {
        if groups * 32 > x.len() {
            return Err(ViperaError::internal(
                "quantizing more values than the buffer holds",
            ));
        }
        self.launch_quantize(x, &mut q8.qs, &mut q8.d, &mut q8.s, groups)
    }

    /// Quantize `x` into the three activation arrays, on the device.
    pub(crate) fn launch_quantize(
        &self,
        x: &DeviceBuffer<f32>,
        qs: &mut DeviceBuffer<i8>,
        d: &mut DeviceBuffer<f32>,
        s: &mut DeviceBuffer<f32>,
        groups: usize,
    ) -> Result<(), ViperaError> {
        use cudarc::driver::PushKernelArg;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (groups as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let groups_arg = groups as i32;
        let mut launch = self.stream.launch_builder(&self.ops.quantize_q8);
        launch.arg(&x.slice);
        launch.arg(&mut qs.slice);
        launch.arg(&mut d.slice);
        launch.arg(&mut s.slice);
        launch.arg(&groups_arg);
        // SAFETY: one block per group of 32; the kernel reads `groups*32` floats and writes
        // `groups*32` quants plus one scale and one sum per group, which is the size of each buffer.
        unsafe { launch.launch(config) }
            .map_err(|error| ViperaError::internal(format!("quantize launch failed: {error}")))?;
        Ok(())
    }
}

/// A typed allocation on the device.
pub struct DeviceBuffer<T> {
    pub(crate) slice: CudaSlice<T>,
}

impl<T: cudarc::driver::DeviceRepr> DeviceBuffer<T> {
    /// Number of values held.
    pub fn len(&self) -> usize {
        self.slice.len()
    }

    /// Whether the allocation is empty.
    pub fn is_empty(&self) -> bool {
        self.slice.is_empty()
    }
}

impl<T: cudarc::driver::DeviceRepr + Clone> DeviceBuffer<T> {
    /// Copy the buffer back to the host.
    pub fn download(&self, device: &Device) -> Result<Vec<T>, ViperaError> {
        device
            .stream
            .clone_dtoh(&self.slice)
            .map_err(|error| ViperaError::internal(format!("copy to the host failed: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::{checked_shared_bytes, require_compute_capability};
    use vipera_errors::ViperaError;

    #[test]
    fn capability_gate_accepts_the_floor_and_names_why_it_refuses_below_it() {
        require_compute_capability(6, 1).expect("sm_61 is the floor");
        require_compute_capability(7, 5).expect("a newer device is fine");
        let error = require_compute_capability(6, 0).unwrap_err();
        match error {
            ViperaError::Unsupported { message } => {
                assert!(message.contains("6.0"), "{message}");
                assert!(message.contains("6.1"), "{message}");
                assert!(message.contains("__dp4a"), "{message}");
            }
            other => panic!("expected unsupported, got {other:?}"),
        }
    }

    #[test]
    fn shared_memory_at_the_device_limit_is_accepted() {
        assert_eq!(
            checked_shared_bytes(49_152, 49_152, "attention_decode", "use a smaller chunk")
                .expect("exactly the limit fits"),
            49_152
        );
    }

    #[test]
    fn shared_memory_over_the_limit_names_the_kernel_and_the_remedy() {
        let error = checked_shared_bytes(
            49_156,
            49_152,
            "attention_decode",
            "use attention_split with a smaller chunk",
        )
        .unwrap_err();
        match error {
            ViperaError::Infeasible { message } => {
                assert!(message.contains("attention_decode"), "{message}");
                assert!(message.contains("49156"), "{message}");
                assert!(message.contains("49152"), "{message}");
                assert!(message.contains("MAX_SHARED_MEMORY_PER_BLOCK"), "{message}");
                assert!(message.contains("smaller chunk"), "{message}");
            }
            other => panic!("expected infeasible, got {other:?}"),
        }
    }

    #[test]
    fn a_shared_memory_request_is_never_truncated_into_a_launch_config() {
        let error = checked_shared_bytes(
            usize::MAX,
            usize::MAX,
            "attention_split",
            "reduce the chunk",
        )
        .unwrap_err();
        match error {
            ViperaError::InvalidArgument { message } => {
                assert!(
                    message.contains("does not fit a launch config"),
                    "{message}"
                );
            }
            other => panic!("expected invalid_argument, got {other:?}"),
        }
    }
}
