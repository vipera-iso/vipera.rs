//! Activations quantized to 8 bits, in the layout the `dp4a` kernel wants.
//!
//! Groups of 32, one scale each, `scale = max|x| / 127` — the same rule the CPU backend's
//! `QuantizedX` uses, so a row computed here and a row computed there see the same integers. Alongside
//! the scale the kernel needs each group's *sum* of quants, because Q4_K is affine: the `dmin`
//! term multiplies the activation sum, not just the dot.

/// One activation vector, ready to be uploaded.
#[derive(Clone, Debug)]
pub struct Q8 {
    /// The quantized values, 32 per group, in order.
    pub qs: Vec<i8>,
    /// One scale per group; a group of zeros gets scale `0`.
    pub d: Vec<f32>,
    /// The sum of each group's quantized values, which is what the `dmin` term needs.
    pub s: Vec<f32>,
}

impl Q8 {
    /// Quantize `x` in groups of 32. A trailing partial group is ignored.
    pub fn quantize(x: &[f32]) -> Self {
        let groups = x.len() / 32;
        let mut qs = vec![0_i8; groups * 32];
        let mut d = vec![0.0_f32; groups];
        let mut s = vec![0.0_f32; groups];
        for (group, chunk) in x.as_chunks::<32>().0.iter().take(groups).enumerate() {
            let largest = chunk
                .iter()
                .fold(0.0_f32, |acc, value| acc.max(value.abs()));
            let scale = if largest == 0.0 { 0.0 } else { largest / 127.0 };
            d[group] = scale;
            if scale == 0.0 {
                continue;
            }
            let mut sum = 0_i32;
            for (slot, value) in qs[group * 32..][..32].iter_mut().zip(chunk) {
                let q = (value / scale).round().clamp(-127.0, 127.0) as i8;
                *slot = q;
                sum += i32::from(q);
            }
            s[group] = sum as f32;
        }
        Self { qs, d, s }
    }

    /// Groups in the vector.
    pub fn groups(&self) -> usize {
        self.d.len()
    }
}

/// Bounds of the arrays the quantization kernel reads and writes.
///
/// One block per group reads 32 input floats and writes 32 quants, one scale and one sum. Check all
/// four lengths before the launch so a short buffer is reported instead of written past its end.
fn validate_quantize_lengths(
    x_len: usize,
    qs_len: usize,
    d_len: usize,
    s_len: usize,
    groups: usize,
) -> Result<(), vipera_errors::ViperaError> {
    let values = groups * 32;
    if x_len < values {
        return Err(vipera_errors::ViperaError::invalid_argument(format!(
            "the input holds {x_len} floats, {groups} groups need {values}"
        )));
    }
    if qs_len < values {
        return Err(vipera_errors::ViperaError::invalid_argument(format!(
            "the quant buffer holds {qs_len} values, {groups} groups need {values}"
        )));
    }
    if d_len < groups {
        return Err(vipera_errors::ViperaError::invalid_argument(format!(
            "the scale buffer holds {d_len} values, {groups} groups need one each"
        )));
    }
    if s_len < groups {
        return Err(vipera_errors::ViperaError::invalid_argument(format!(
            "the sum buffer holds {s_len} values, {groups} groups need one each"
        )));
    }
    Ok(())
}

/// The same three arrays, quantized on the device so an activation never leaves the card.
pub struct Q8Device {
    /// Quantized values, `32` per group.
    pub qs: crate::device::DeviceBuffer<i8>,
    /// One scale per group.
    pub d: crate::device::DeviceBuffer<f32>,
    /// One quant sum per group.
    pub s: crate::device::DeviceBuffer<f32>,
}

impl Q8Device {
    /// Allocate the arrays for up to `values` activation values, to be filled by [`Self::run`].
    pub fn allocate(
        device: &crate::device::Device,
        values: usize,
    ) -> Result<Self, vipera_errors::ViperaError> {
        Ok(Self {
            qs: device.alloc::<i8>(values)?,
            d: device.alloc::<f32>(values / 32)?,
            s: device.alloc::<f32>(values / 32)?,
        })
    }

    /// Quantize `x` on the device, allocating the three arrays.
    pub fn quantize(
        device: &crate::device::Device,
        x: &crate::device::DeviceBuffer<f32>,
        groups: usize,
    ) -> Result<Self, vipera_errors::ViperaError> {
        let qs = device.alloc::<i8>(groups * 32)?;
        let d = device.alloc::<f32>(groups)?;
        let s = device.alloc::<f32>(groups)?;
        let mut this = Self { qs, d, s };
        this.run(device, x, groups)?;
        Ok(this)
    }

    /// Re-quantize into an existing set of arrays, so a decode step does not allocate.
    pub fn run(
        &mut self,
        device: &crate::device::Device,
        x: &crate::device::DeviceBuffer<f32>,
        groups: usize,
    ) -> Result<(), vipera_errors::ViperaError> {
        validate_quantize_lengths(x.len(), self.qs.len(), self.d.len(), self.s.len(), groups)?;
        device.launch_quantize(x, &mut self.qs, &mut self.d, &mut self.s, groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_group_gets_a_zero_scale_and_the_sum_matches_the_quants() {
        let mut x = vec![0.0_f32; 64];
        x[32..]
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = i as f32 - 16.0);
        let q8 = Q8::quantize(&x);
        assert_eq!(q8.groups(), 2);
        assert_eq!(q8.d[0], 0.0);
        assert_eq!(q8.s[0], 0.0);
        let sum: i32 = q8.qs[32..].iter().map(|q| i32::from(*q)).sum();
        assert_eq!(q8.s[1], sum as f32);
        assert!((q8.d[1] - 16.0 / 127.0).abs() < 1e-9);
    }

    #[test]
    fn quantization_needs_input_quants_scales_and_sums_for_every_group() {
        // Two groups: 64 input floats, 64 quants, one scale and one sum each.
        let short_x = validate_quantize_lengths(63, 64, 2, 2, 2).unwrap_err();
        assert!(matches!(
            short_x,
            vipera_errors::ViperaError::InvalidArgument { .. }
        ));
        assert!(short_x.to_string().contains("63 floats"));
        let short_qs = validate_quantize_lengths(64, 63, 2, 2, 2).unwrap_err();
        assert!(short_qs.to_string().contains("quant buffer holds 63"));
        let short_d = validate_quantize_lengths(64, 64, 1, 2, 2).unwrap_err();
        assert!(short_d.to_string().contains("scale buffer holds 1"));
        let short_s = validate_quantize_lengths(64, 64, 2, 1, 2).unwrap_err();
        assert!(short_s.to_string().contains("sum buffer holds 1"));
        assert!(validate_quantize_lengths(64, 64, 2, 2, 2).is_ok());
        assert!(validate_quantize_lengths(128, 128, 4, 4, 2).is_ok());
    }
}
