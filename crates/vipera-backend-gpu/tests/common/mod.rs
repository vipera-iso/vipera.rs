//! Shared preconditions for the GPU integration tests.
//!
//! Every GPU test goes through `preflight`: a missing device or GGUF is either a printed, deliberate
//! skip (`VIPERA_REQUIRE_GPU` unset) or an explicit failure naming the test (CI runner sets
//! `VIPERA_REQUIRE_GPU=1`). An unmet precondition never returns silently. cudarc panics while
//! loading the CUDA driver, so the device node is checked before `Device::open` is called and the
//! open itself is caught.

use std::any::Any;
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

/// `cudarc` panics instead of returning `Err` when `libcuda` cannot be loaded, so look for a
/// `/dev/nvidiaN` node before touching the driver. `CUDA_VISIBLE_DEVICES` can renumber the visible
/// cards, hence any numbered node counts rather than only `nvidia0`.
fn cuda_device_present() -> bool {
    let Ok(entries) = std::fs::read_dir("/dev") else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(number) = name.strip_prefix("nvidia") else {
            return false;
        };
        !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
    })
}

/// A driver panic payload is a `&str` or a `String`; label anything else rather than guessing.
fn panic_reason(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("an unknown panic")
}

/// Print the skip reason, or fail with the test name when the device was explicitly required.
fn unavailable<T>(test: &str, reason: &str) -> Option<T> {
    if gpu_required() {
        panic!("{test}: VIPERA_REQUIRE_GPU is set but {reason}");
    }
    eprintln!("skipped {test}: {reason}");
    None
}

/// Open device 0 and, when `needs_model`, locate the GGUF the test reads. The synthetic kernel tests
/// pass `false`; the model-backed ones pass `true`.
///
/// `None` is returned only after printing the reason, so the caller's `return` is a deliberate skip.
/// With `VIPERA_REQUIRE_GPU` set, either missing precondition panics with the test name instead.
pub fn preflight(test: &str, needs_model: bool) -> Option<(Device, PathBuf)> {
    if !cuda_device_present() {
        return unavailable(test, "no CUDA device node under /dev");
    }

    // The dynamic loader's panic is caught so a driverless runner skips rather than crashing the
    // test; a runner that requires a GPU still fails with the test name.
    let device = match std::panic::catch_unwind(|| Device::open(0)) {
        Ok(Ok(device)) => device,
        Ok(Err(error)) => return unavailable(test, &format!("no CUDA device: {error}")),
        Err(payload) => {
            return unavailable(
                test,
                &format!("the CUDA driver panicked: {}", panic_reason(&*payload)),
            );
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
