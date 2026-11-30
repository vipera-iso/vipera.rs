//! Shared preconditions for the GPU integration tests.
//!
//! Every GPU test goes through `preflight`: a missing device or GGUF is either a printed, deliberate
//! skip (`VIPERA_REQUIRE_GPU` unset) or an explicit failure naming the test (CI runner sets
//! `VIPERA_REQUIRE_GPU=1`). An unmet precondition never returns silently.

use std::path::PathBuf;

use vipera_backend_gpu::Device;

/// The GPU runner sets `VIPERA_REQUIRE_GPU=1`: a missing device or model fails instead of skipping.
/// Unset, empty, `0`, `false`, `no` or `off` keeps the local printed-skip behavior.
pub fn gpu_required() -> bool {
    std::env::var("VIPERA_REQUIRE_GPU").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        )
    })
}

fn model_path() -> PathBuf {
    std::env::var_os("VIPERA_TEST_MODEL").map_or_else(
        || {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
        },
        PathBuf::from,
    )
}

/// Open device 0 and, when `needs_model`, locate the GGUF the test reads. The synthetic kernel tests
/// pass `false`; the model-backed ones pass `true`.
///
/// `None` is returned only after printing the reason, so the caller's `return` is a deliberate skip.
/// With `VIPERA_REQUIRE_GPU` set, either missing precondition panics with the test name instead.
pub fn preflight(test: &str, needs_model: bool) -> Option<(Device, PathBuf)> {
    let device = match Device::open(0) {
        Ok(device) => device,
        Err(error) => {
            if gpu_required() {
                panic!("{test}: VIPERA_REQUIRE_GPU is set and the device did not open: {error}");
            }
            eprintln!("skipped {test}: no CUDA device: {error}");
            return None;
        }
    };
    let path = model_path();
    if needs_model && !path.exists() {
        if gpu_required() {
            panic!(
                "{test}: VIPERA_REQUIRE_GPU is set but no model was found; set VIPERA_TEST_MODEL \
                 to a GGUF, or place one at ~/.vipera/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
            );
        }
        eprintln!("skipped {test}: no model; set VIPERA_TEST_MODEL");
        return None;
    }
    Some((device, path))
}
