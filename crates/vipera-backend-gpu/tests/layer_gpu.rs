//! One decoder layer, all of it on the device, timed against the CPU's share of a decode step.
//! Without a device or a model the test prints why it is skipping; `VIPERA_REQUIRE_GPU=1` turns
//! either missing precondition into a failure.
//!
//! ```text
//! VIPERA_TEST_MODEL=~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
//!   cargo test -p vipera-backend-gpu --release --test layer_gpu -- --ignored --nocapture
//! ```

mod common;
#[path = "common/oracle.rs"]
mod oracle;

use std::time::Instant;

use vipera_backend_cpu::quant;
use vipera_backend_gpu::layer::{GpuLayer, LayerShape, LayerWeights, Packed, force_split};
use vipera_backend_gpu::q8::Q8;
use vipera_core::gguf::{GgmlType, GgufFile, Value};

fn f32s(file: &GgufFile, bytes: &[u8], name: &str) -> Vec<f32> {
    let info = file
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    assert!(
        matches!(info.ty, GgmlType::F32 | GgmlType::F16),
        "{name} is {:?}",
        info.ty
    );
    let start = file.data_offset as usize + info.offset as usize;
    let len = info.byte_len().expect("length") as usize;
    let raw = &bytes[start..start + len];
    match info.ty {
        GgmlType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        _ => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                let sign = (h >> 15) & 1;
                let exp = ((h >> 10) & 0x1f) as i32;
                let man = (h & 0x3ff) as f32;
                let v = if exp == 0 {
                    man * 2f32.powi(-24)
                } else if exp == 31 {
                    if man == 0.0 { f32::INFINITY } else { f32::NAN }
                } else {
                    (man + 1024.0) * 2f32.powi(exp - 25)
                };
                if sign == 1 { -v } else { v }
            })
            .collect(),
    }
}

fn quantized<'a>(file: &GgufFile, bytes: &'a [u8], name: &str) -> Packed<'a> {
    let info = file
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    let start = file.data_offset as usize + info.offset as usize;
    let len = info.byte_len().expect("length") as usize;
    let raw = &bytes[start..start + len];
    match info.ty {
        GgmlType::Q4K => Packed::Q4(raw),
        GgmlType::Q6K => Packed::Q6(raw),
        other => panic!("{name} is {other:?}"),
    }
}

fn meta_usize(file: &GgufFile, key: &str, fallback: usize) -> usize {
    file.metadata
        .get(key)
        .and_then(Value::as_u64)
        .map_or(fallback, |value| value as usize)
}

fn meta_f32(file: &GgufFile, key: &str, fallback: f32) -> f32 {
    file.metadata
        .get(key)
        .and_then(Value::as_f32)
        .or_else(|| {
            file.metadata
                .get(key)
                .and_then(Value::as_u64)
                .map(|value| value as f32)
        })
        .unwrap_or(fallback)
}

/// Numeric policy, not bit-exact: the host oracle dequantizes with the CPU backend's own kernels,
/// feeds Q4_K rows the same dequantized Q8 activations the device builds, and evaluates norms,
/// RoPE, softmax and residual adds in f64. A single Q4_K row is held to 2e-5 relative in
/// `q4k_parity.rs`; a layer chains 19 projections and two softmaxes, so 5e-3 absolute is a
/// conservative bound for outputs of order one. It still fails any structural error (a wrong
/// tensor, KV head, rotation or projection) by orders of magnitude.
const LAYER_ABS_TOL: f32 = 5e-3;

/// One projection of the host-side layer.
enum CpuMatrix<'a> {
    /// Q4_K bytes, fed the same 32-wide i8 activations the device kernel builds.
    Q4 {
        data: &'a [u8],
        rows: usize,
        cols: usize,
    },
    /// Q6_K rows dequantized once to f32: the device kernel takes f32 activations here.
    Float {
        data: Vec<u8>,
        rows: usize,
        cols: usize,
    },
}

impl<'a> CpuMatrix<'a> {
    fn load(file: &GgufFile, bytes: &'a [u8], name: &str) -> Self {
        let info = file
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let start = file.data_offset as usize + info.offset as usize;
        let len = info.byte_len().expect("length") as usize;
        let raw = &bytes[start..start + len];
        let cols = *info.dims.first().expect("dims") as usize;
        match info.ty {
            GgmlType::Q4K => {
                let stride = quant::row_bytes(GgmlType::Q4K, cols).expect("q4k row bytes");
                Self::Q4 {
                    data: raw,
                    rows: len / stride,
                    cols,
                }
            }
            GgmlType::Q6K => {
                let stride = quant::row_bytes(GgmlType::Q6K, cols).expect("q6k row bytes");
                let rows = len / stride;
                let values =
                    quant::dequantize(GgmlType::Q6K, raw, cols, rows).expect("cpu q6k dequant");
                let mut data = Vec::with_capacity(values.len() * 4);
                for value in values {
                    data.extend_from_slice(&value.to_le_bytes());
                }
                Self::Float { data, rows, cols }
            }
            other => panic!("{name} is {other:?}"),
        }
    }

    fn project(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Q4 { data, rows, cols } => {
                let mut out = vec![0.0_f32; *rows];
                // The device never dots the raw f32 row: quantize_q8 rounds each 32-wide group to
                // i8 with scale max|x|/127, and the affine `dmin` term uses `x.d[g] * x.s[g]` —
                // the sum of those *quantized* ints, not the sum of the original floats.
                // `quant::matvec` builds its own QuantizedX from the f32 values it is given and
                // derives the dmin sum from them, so feed it the dequantized Q8 values. Then both
                // kernels dot the same integers and use the same dmin sum; passing raw `x` here
                // leaves the dmin term unquantized and moves a layer row by ~5e-2.
                let q8 = Q8::quantize(x);
                let mut activations = Vec::with_capacity(q8.qs.len());
                for (group, scale) in q8.d.iter().enumerate() {
                    for &quantum in &q8.qs[group * 32..][..32] {
                        activations.push(f32::from(quantum) * scale);
                    }
                }
                quant::matvec(GgmlType::Q4K, data, *cols, *rows, &activations, &mut out)
                    .expect("cpu q4k matvec");
                out
            }
            Self::Float { data, rows, cols } => {
                let mut out = vec![0.0_f32; *rows];
                quant::matvec(GgmlType::F32, data, *cols, *rows, x, &mut out)
                    .expect("cpu f32 matvec");
                out
            }
        }
    }
}

/// The same decoder layer, run on the host for the oracle comparison.
struct CpuLayer<'a> {
    shape: LayerShape,
    attn_norm: &'a [f32],
    ffn_norm: &'a [f32],
    matrices: [CpuMatrix<'a>; 7],
    biases: [Option<&'a [f32]>; 3],
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

impl<'a> CpuLayer<'a> {
    fn new(
        file: &GgufFile,
        bytes: &'a [u8],
        shape: LayerShape,
        attn_norm: &'a [f32],
        ffn_norm: &'a [f32],
        biases: [Option<&'a [f32]>; 3],
    ) -> Self {
        let matrices = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]
        .map(|name| CpuMatrix::load(file, bytes, name));
        let cached = shape.max_positions * shape.kv_width();
        Self {
            shape,
            attn_norm,
            ffn_norm,
            matrices,
            biases,
            k_cache: vec![0.0_f32; cached],
            v_cache: vec![0.0_f32; cached],
        }
    }

    fn step(&mut self, x: &[f32], position: usize) -> Vec<f32> {
        let shape = self.shape;
        let normed = rmsnorm(x, self.attn_norm, shape.epsilon);
        let mut q = self.matrices[0].project(&normed);
        let mut k = self.matrices[1].project(&normed);
        let mut v = self.matrices[2].project(&normed);
        for (vector, bias) in [
            (&mut q, self.biases[0]),
            (&mut k, self.biases[1]),
            (&mut v, self.biases[2]),
        ] {
            if let Some(bias) = bias {
                assert_eq!(vector.len(), bias.len(), "QKV bias width");
                for (value, shift) in vector.iter_mut().zip(bias) {
                    *value += shift;
                }
            }
        }
        rope(
            &mut q,
            position,
            shape.heads,
            shape.head_dim,
            shape.rope_base,
        );
        rope(
            &mut k,
            position,
            shape.kv_heads,
            shape.head_dim,
            shape.rope_base,
        );
        let kv = shape.kv_width();
        self.k_cache[position * kv..][..kv].copy_from_slice(&k);
        self.v_cache[position * kv..][..kv].copy_from_slice(&v);

        let positions = position + 1;
        let scale = 1.0 / (shape.head_dim as f32).sqrt();
        let attn = oracle::attention_reference(
            &q,
            &self.k_cache[..positions * kv],
            &self.v_cache[..positions * kv],
            shape,
            positions,
            scale,
        );
        let projection = self.matrices[3].project(&attn);
        let residual: Vec<f32> = x
            .iter()
            .zip(&projection)
            .map(|(&left, &right)| left + right)
            .collect();

        let normed = rmsnorm(&residual, self.ffn_norm, shape.epsilon);
        let gate = self.matrices[4].project(&normed);
        let up = self.matrices[5].project(&normed);
        let activated: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&gate, &up)| {
                let gate = f64::from(gate);
                (gate / (1.0 + (-gate).exp()) * f64::from(up)) as f32
            })
            .collect();
        let down = self.matrices[6].project(&activated);
        residual
            .iter()
            .zip(&down)
            .map(|(&left, &right)| left + right)
            .collect()
    }
}

fn rmsnorm(x: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "norm width");
    let mean = x
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        / x.len() as f64;
    let inverse = 1.0 / (mean + f64::from(epsilon)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&value, &scale)| (f64::from(value) * inverse * f64::from(scale)) as f32)
        .collect()
}

fn rope(vector: &mut [f32], position: usize, heads: usize, head_dim: usize, base: f32) {
    let half = head_dim / 2;
    for head in 0..heads {
        let row = &mut vector[head * head_dim..][..head_dim];
        let (low_half, high_half) = row.split_at_mut(half);
        for (index, (low_slot, high_slot)) in
            low_half.iter_mut().zip(high_half.iter_mut()).enumerate()
        {
            let exponent = 2.0 * index as f64 / head_dim as f64;
            let inverse = 1.0 / f64::from(base).powf(exponent);
            let (sine, cosine) = (position as f64 * inverse).sin_cos();
            let (low, high) = (f64::from(*low_slot), f64::from(*high_slot));
            *low_slot = (low * cosine - high * sine) as f32;
            *high_slot = (low * sine + high * cosine) as f32;
        }
    }
}

#[test]
#[ignore = "needs a CUDA device and a model"]
fn one_layer_on_the_gpu() {
    let Some((device, path)) = common::preflight("one_layer_on_the_gpu", true) else {
        return;
    };
    let bytes = std::fs::read(&path).expect("model bytes");
    let file = GgufFile::parse(&bytes).expect("gguf");
    let arch = file
        .metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or("qwen2")
        .to_owned();
    let key = |name: &str| format!("{arch}.{name}");
    let shape = LayerShape {
        hidden: meta_usize(&file, &key("embedding_length"), 1536),
        ffn: meta_usize(&file, &key("feed_forward_length"), 8960),
        heads: meta_usize(&file, &key("attention.head_count"), 12),
        kv_heads: meta_usize(&file, &key("attention.head_count_kv"), 2),
        head_dim: meta_usize(&file, &key("embedding_length"), 1536)
            / meta_usize(&file, &key("attention.head_count"), 12),
        rope_base: meta_f32(&file, &key("rope.freq_base"), 1_000_000.0),
        epsilon: meta_f32(&file, &key("attention.layer_norm_rms_epsilon"), 1e-6),
        max_positions: 256,
    };
    println!(
        "shape: hidden {} ffn {} heads {}/{} head_dim {}",
        shape.hidden, shape.ffn, shape.heads, shape.kv_heads, shape.head_dim
    );

    let attn_norm = f32s(&file, &bytes, "blk.0.attn_norm.weight");
    let ffn_norm = f32s(&file, &bytes, "blk.0.ffn_norm.weight");
    let matrices = [
        quantized(&file, &bytes, "blk.0.attn_q.weight"),
        quantized(&file, &bytes, "blk.0.attn_k.weight"),
        quantized(&file, &bytes, "blk.0.attn_v.weight"),
        quantized(&file, &bytes, "blk.0.attn_output.weight"),
        quantized(&file, &bytes, "blk.0.ffn_gate.weight"),
        quantized(&file, &bytes, "blk.0.ffn_up.weight"),
        quantized(&file, &bytes, "blk.0.ffn_down.weight"),
    ];
    let has_bias = file
        .tensors
        .iter()
        .any(|tensor| tensor.name == "blk.0.attn_q.bias");
    let (bq, bk, bv) = if has_bias {
        (
            Some(f32s(&file, &bytes, "blk.0.attn_q.bias")),
            Some(f32s(&file, &bytes, "blk.0.attn_k.bias")),
            Some(f32s(&file, &bytes, "blk.0.attn_v.bias")),
        )
    } else {
        (None, None, None)
    };

    let start = Instant::now();
    let mut layer = GpuLayer::upload(
        &device,
        shape,
        LayerWeights {
            attn_norm: &attn_norm,
            ffn_norm: &ffn_norm,
            matrices,
            biases: [bq.as_deref(), bk.as_deref(), bv.as_deref()],
        },
    )
    .expect("upload layer");
    println!(
        "upload: {:.1} ms, {} MB of weights on the device",
        start.elapsed().as_secs_f64() * 1e3,
        layer.weight_bytes() / 1_000_000
    );

    let x: Vec<f32> = (0..shape.hidden)
        .map(|i| ((i as f32 * 0.013).sin()) * 0.5)
        .collect();
    // Warm up three positions (the first launches compile nothing but still fault the weights in).
    for position in 0..3 {
        let _ = layer.step(&device, &x, position).expect("warm up");
    }

    let rounds = 20;
    let start = Instant::now();
    let mut out = Vec::new();
    for position in 3..3 + rounds {
        out = layer.step(&device, &x, position).expect("step");
    }
    let per_layer = start.elapsed().as_secs_f64() / rounds as f64;
    println!(
        "gpu layer: {:.3} ms/step ({} of {} values, e.g. {:.4})",
        per_layer * 1e3,
        shape.hidden,
        out.len(),
        out[0]
    );

    // The CPU figure is the engine's own measured decode step on this machine, amortised over the
    // model's 28 layers: 30.6 ms/step over 28 layers.
    let cpu_per_layer = 30.6 / 28.0;
    println!(
        "cpu layer (amortised from a 30.6 ms decode step over 28 layers): {:.3} ms",
        cpu_per_layer
    );
    println!("speedup: {:.2}x", cpu_per_layer / (per_layer * 1e3));

    // The timing above reuses one input row at 23 successive cache positions. Run exactly those
    // positions through the host oracle and compare the last row; `is_finite()` alone cannot tell
    // a correct layer from a wrong projection.
    let mut cpu = CpuLayer::new(
        &file,
        &bytes,
        shape,
        &attn_norm,
        &ffn_norm,
        [bq.as_deref(), bk.as_deref(), bv.as_deref()],
    );
    let mut reference = Vec::new();
    for position in 0..(3 + rounds) {
        reference = cpu.step(&x, position);
    }
    oracle::assert_abs_close("one layer vs cpu", &out, &reference, LAYER_ABS_TOL);
}

/// The split arm changes which blocks do the work, not the arithmetic: the same layer, the same 700
/// steps, both arms, held to rounding.
///
/// 700 positions is past the arm's threshold and past five chunks of history, so the combine pass
/// folds a real multi-chunk softmax rather than a single trivial one.
#[test]
#[ignore = "needs a CUDA device and a model"]
fn the_split_arm_preserves_a_real_layer() {
    let Some((device, path)) = common::preflight("the_split_arm_preserves_a_real_layer", true)
    else {
        return;
    };
    let bytes = std::fs::read(&path).expect("model bytes");
    let file = GgufFile::parse(&bytes).expect("gguf");
    let arch = file
        .metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or("qwen2")
        .to_owned();
    let key = |name: &str| format!("{arch}.{name}");
    let shape = LayerShape {
        hidden: meta_usize(&file, &key("embedding_length"), 1536),
        ffn: meta_usize(&file, &key("feed_forward_length"), 8960),
        heads: meta_usize(&file, &key("attention.head_count"), 12),
        kv_heads: meta_usize(&file, &key("attention.head_count_kv"), 2),
        head_dim: meta_usize(&file, &key("embedding_length"), 1536)
            / meta_usize(&file, &key("attention.head_count"), 12),
        rope_base: meta_f32(&file, &key("rope.freq_base"), 1_000_000.0),
        epsilon: meta_f32(&file, &key("attention.layer_norm_rms_epsilon"), 1e-6),
        max_positions: 1024,
    };
    let attn_norm = f32s(&file, &bytes, "blk.0.attn_norm.weight");
    let ffn_norm = f32s(&file, &bytes, "blk.0.ffn_norm.weight");
    let has_bias = file
        .tensors
        .iter()
        .any(|tensor| tensor.name == "blk.0.attn_q.bias");
    let (bq, bk, bv) = if has_bias {
        (
            Some(f32s(&file, &bytes, "blk.0.attn_q.bias")),
            Some(f32s(&file, &bytes, "blk.0.attn_k.bias")),
            Some(f32s(&file, &bytes, "blk.0.attn_v.bias")),
        )
    } else {
        (None, None, None)
    };
    let x: Vec<f32> = (0..shape.hidden)
        .map(|i| ((i as f32 * 0.013).sin()) * 0.5)
        .collect();

    let positions = 700;
    let timed = 20;
    let mut arms: Vec<Vec<f32>> = Vec::new();
    let mut times = Vec::new();
    for split in [false, true] {
        force_split(Some(split));
        let matrices = [
            quantized(&file, &bytes, "blk.0.attn_q.weight"),
            quantized(&file, &bytes, "blk.0.attn_k.weight"),
            quantized(&file, &bytes, "blk.0.attn_v.weight"),
            quantized(&file, &bytes, "blk.0.attn_output.weight"),
            quantized(&file, &bytes, "blk.0.ffn_gate.weight"),
            quantized(&file, &bytes, "blk.0.ffn_up.weight"),
            quantized(&file, &bytes, "blk.0.ffn_down.weight"),
        ];
        let mut layer = GpuLayer::upload(
            &device,
            shape,
            LayerWeights {
                attn_norm: &attn_norm,
                ffn_norm: &ffn_norm,
                matrices,
                biases: [bq.as_deref(), bk.as_deref(), bv.as_deref()],
            },
        )
        .expect("upload layer");
        let mut out = Vec::new();
        let mut elapsed = 0.0_f64;
        for position in 0..positions {
            let start = Instant::now();
            out = layer.step(&device, &x, position).expect("step");
            if position >= positions - timed {
                elapsed += start.elapsed().as_secs_f64();
            }
        }
        // Two launches (split + combine) mean the host does not observe the device finishing, so
        // the arms are timed to the last synchronising read rather than per launch: this number is
        // the layer, not the kernel, and it is taken once per arm rather than interleaved.
        device.synchronize().unwrap();
        times.push(elapsed / timed as f64 * 1e3);
        arms.push(out);
    }
    force_split(None);

    println!(
        "layer step at {positions} positions: per-head {:.3} ms, split {:.3} ms ({:+.0}% time)",
        times[0],
        times[1],
        (times[0] - times[1]) / times[0] * 100.0
    );
    let (per_head, split) = (&arms[0], &arms[1]);
    let worst = per_head
        .iter()
        .zip(split)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let largest = per_head.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    println!(
        "{positions} positions on one layer: worst |per-head - split| = {worst:.2e} on values up to {largest:.3}"
    );
    // Both arms are checked against the same host-side layer, so two matching GPU arms cannot hide
    // a shared mistake in the weights, rope or attention. The f64 oracle pays for 700 steps on the
    // host, but the KV cache has to be built at every position before the final row means anything.
    let mut cpu = CpuLayer::new(
        &file,
        &bytes,
        shape,
        &attn_norm,
        &ffn_norm,
        [bq.as_deref(), bk.as_deref(), bv.as_deref()],
    );
    let mut reference = Vec::new();
    for position in 0..positions {
        reference = cpu.step(&x, position);
    }
    oracle::assert_abs_close("per-head layer vs cpu", per_head, &reference, LAYER_ABS_TOL);
    oracle::assert_abs_close("split layer vs cpu", split, &reference, LAYER_ABS_TOL);
    assert!(
        worst < 1e-5 * largest.max(1.0),
        "the split arm moved the layer by {worst:.2e}"
    );
}
