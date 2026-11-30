//! Hardware detection.
//!
//! Reading the OS is separated from parsing, so every rule here is testable on a machine with no GPU.
//! Detection never fails: a missing file means "unknown", and the caller decides what that permits.

use std::path::{Path, PathBuf};
use std::process::Command;

use vipera_traits::{Device, DeviceKind, HardwareProbe, HardwareProfile};

/// Probe that reads `/proc`, `/sys`, and `nvidia-smi` when present.
pub struct SystemProbe {
    proc_root: PathBuf,
    smi: Option<&'static str>,
}

impl SystemProbe {
    /// Probe the machine this process is running on.
    pub fn new() -> Self {
        Self {
            proc_root: PathBuf::from("/proc"),
            smi: Some("nvidia-smi"),
        }
    }

    fn read(&self, path: &Path) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }

    fn cuda_devices(&self) -> Vec<Device> {
        let Some(smi) = self.smi else {
            return Vec::new();
        };
        let output = Command::new(smi)
            .args([
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ])
            .output();
        match output {
            Ok(out) if out.status.success() => {
                parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout))
            }
            _ => Vec::new(),
        }
    }
}

impl Default for SystemProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareProbe for SystemProbe {
    fn profile(&self) -> HardwareProfile {
        let meminfo = self.read(&self.proc_root.join("meminfo"));
        let cpuinfo = self.read(&self.proc_root.join("cpuinfo"));

        let ram_total_bytes = meminfo
            .as_deref()
            .and_then(parse_meminfo_total)
            .unwrap_or(0);
        let cpu_cores_physical = cpuinfo
            .as_deref()
            .and_then(parse_physical_cores)
            .or_else(|| {
                std::thread::available_parallelism()
                    .ok()
                    .map(|n| n.get() as u32)
            })
            .unwrap_or(1);
        let numa_nodes = count_numa_nodes(Path::new("/sys/devices/system/node"));

        HardwareProfile {
            cpu_cores_physical,
            numa_nodes,
            ram_total_bytes,
            devices: self.cuda_devices(),
        }
    }
}

/// `MemTotal:` from `/proc/meminfo`, in bytes.
pub fn parse_meminfo_total(text: &str) -> Option<u64> {
    let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
    let field = line.split_whitespace().nth(1)?;
    let kb: u64 = field.parse().ok()?;
    Some(kb.saturating_mul(1024))
}

/// Physical core count from `/proc/cpuinfo`.
///
/// Counts distinct `(physical id, core id)` pairs; falls back to counting `processor` entries when the
/// kernel does not expose topology (common in containers).
pub fn parse_physical_cores(text: &str) -> Option<u32> {
    let mut pairs = std::collections::BTreeSet::new();
    let mut processors = 0u32;
    let mut physical_id: Option<u32> = None;
    let mut core_id: Option<u32> = None;

    for line in text.lines().chain(std::iter::once("")) {
        let (key, value) = match line.split_once(':') {
            Some((key, value)) => (key.trim(), value.trim()),
            None => ("", ""),
        };
        match key {
            "physical id" => physical_id = value.parse().ok(),
            "core id" => core_id = value.parse().ok(),
            "processor" => {
                processors += 1;
                if let (Some(package), Some(core)) = (physical_id, core_id) {
                    pairs.insert((package, core));
                }
                physical_id = None;
                core_id = None;
            }
            _ => {}
        }
    }

    if !pairs.is_empty() {
        return Some(pairs.len() as u32);
    }
    if processors > 0 {
        return Some(processors);
    }
    None
}

/// Count NUMA nodes in a sysfs directory such as `/sys/devices/system/node`.
///
/// Only directories named `node<number>` count; the kernel's `possible`, `online`, `has_cpu` and
/// similar files are not nodes. A missing or unreadable directory reports one node: a machine
/// built without NUMA sysfs still has a single memory node.
pub fn count_numa_nodes(root: &Path) -> u32 {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 1;
    };
    let count = entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_dir())
                && entry
                    .file_name()
                    .to_str()
                    .and_then(|name| name.strip_prefix("node"))
                    .is_some_and(|digits| {
                        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
                    })
        })
        .count();
    count.max(1) as u32
}

/// Parse a sysfs `cpulist` such as `0-3,7,8-10` into a sorted, duplicate-free list of CPU ids.
///
/// Malformed ranges are dropped rather than guessed at: a kernel file that cannot be parsed must
/// not silently turn into a worker pinned to the wrong CPU.
pub fn parse_cpulist(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let range = match item.split_once('-') {
            Some((first, last)) => {
                match (first.trim().parse::<usize>(), last.trim().parse::<usize>()) {
                    (Ok(first), Ok(last)) if first <= last => Some((first, last)),
                    _ => None,
                }
            }
            None => item.parse::<usize>().ok().map(|cpu| (cpu, cpu)),
        };
        if let Some((first, last)) = range {
            cpus.extend(first..=last);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// CPU ids of each NUMA node that has CPUs, ordered by node number.
///
/// Reads `cpulist` from `/sys/devices/system/node/node<number>/`. Nodes with no CPUs are dropped:
/// they cannot host a worker. An absent or unreadable sysfs tree returns an empty list, which tells
/// the caller there is no NUMA placement to honour.
pub fn numa_cpu_lists(root: &Path) -> Vec<Vec<usize>> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found: Vec<(u32, Vec<usize>)> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| {
            let number = entry
                .file_name()
                .to_str()?
                .strip_prefix("node")?
                .parse::<u32>()
                .ok()?;
            let cpus = parse_cpulist(&std::fs::read_to_string(entry.path().join("cpulist")).ok()?);
            (!cpus.is_empty()).then_some((number, cpus))
        })
        .collect();
    found.sort_unstable_by_key(|(number, _)| *number);
    found.into_iter().map(|(_, cpus)| cpus).collect()
}

/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap`.
///
/// Memory is reported in MiB. A malformed row is skipped rather than treated as a device with zero
/// memory, because planning on a zero-capacity device would refuse every model for the wrong reason.
pub fn parse_nvidia_smi(text: &str) -> Vec<Device> {
    let mut devices = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 4 {
            continue;
        }
        let (Ok(total_mib), Ok(free_mib)) = (fields[1].parse::<u64>(), fields[2].parse::<u64>())
        else {
            continue;
        };
        if fields[0].is_empty() || total_mib == 0 {
            continue;
        }
        devices.push(Device {
            kind: DeviceKind::Cuda,
            name: fields[0].to_owned(),
            memory_total_bytes: total_mib.saturating_mul(1024 * 1024),
            memory_free_bytes: free_mib.saturating_mul(1024 * 1024),
            driver_version: (!fields[3].is_empty()).then(|| fields[3].to_owned()),
        });
    }
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_total_memory_in_bytes() {
        let text = "MemTotal:       16316384 kB\nMemFree:         1234567 kB\n";
        assert_eq!(parse_meminfo_total(text), Some(16_316_384 * 1024));
        assert_eq!(parse_meminfo_total("MemFree: 1 kB\n"), None);
    }

    #[test]
    fn counts_physical_cores_not_hyperthreads() {
        let text = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0

processor\t: 1
physical id\t: 0
core id\t\t: 0
";
        // Two logical CPUs, one physical core.
        assert_eq!(parse_physical_cores(text), Some(1));
    }

    #[test]
    fn falls_back_to_logical_count_without_topology() {
        let text = "processor\t: 0\n\nprocessor\t: 1\n\nprocessor\t: 2\n";
        assert_eq!(parse_physical_cores(text), Some(3));
    }

    #[test]
    fn counts_only_numbered_numa_node_directories() {
        let root = std::env::temp_dir().join("vipera-numa-test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("node0")).unwrap();
        std::fs::create_dir_all(root.join("node1")).unwrap();
        std::fs::create_dir_all(root.join("nodeX")).unwrap();
        std::fs::write(root.join("possible"), "0-1\n").unwrap();
        std::fs::write(root.join("node2"), b"not a directory").unwrap();
        assert_eq!(count_numa_nodes(&root), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn reports_one_numa_node_when_sysfs_is_absent() {
        let root = std::env::temp_dir().join("vipera-numa-test-absent");
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(count_numa_nodes(&root), 1);
    }

    #[test]
    fn parses_sysfs_cpu_lists() {
        assert_eq!(parse_cpulist("0-3,7,8-10\n"), vec![0, 1, 2, 3, 7, 8, 9, 10]);
        assert_eq!(parse_cpulist(" 2 , 1,2-3 "), vec![1, 2, 3]);
        assert!(parse_cpulist("").is_empty());
        assert!(parse_cpulist("3-1,x,1--2").is_empty());
    }

    #[test]
    fn reads_numbered_node_cpu_lists_in_node_order() {
        let root = std::env::temp_dir().join("vipera-numa-cpulist-test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("node0")).unwrap();
        std::fs::create_dir_all(root.join("node1")).unwrap();
        std::fs::create_dir_all(root.join("nodeX")).unwrap();
        std::fs::write(root.join("node0/cpulist"), "0-3\n").unwrap();
        std::fs::write(root.join("node1/cpulist"), "4-7\n").unwrap();
        std::fs::write(root.join("nodeX/cpulist"), "8\n").unwrap();
        assert_eq!(
            numa_cpu_lists(&root),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
        );
        // A node with no CPUs cannot host a worker, so it is not a placement target.
        std::fs::create_dir_all(root.join("node2")).unwrap();
        std::fs::write(root.join("node2/cpulist"), "\n").unwrap();
        assert_eq!(numa_cpu_lists(&root).len(), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn reports_no_numa_placement_when_sysfs_is_absent() {
        let root = std::env::temp_dir().join("vipera-numa-cpulist-absent");
        let _ = std::fs::remove_dir_all(&root);
        assert!(numa_cpu_lists(&root).is_empty());
    }

    #[test]
    fn parses_smi_rows_into_devices() {
        let text = "\
NVIDIA GeForce RTX 3060, 12288, 11000, 560.35.03, 8.6
";
        let devices = parse_nvidia_smi(text);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].memory_total_bytes, 12288 * 1024 * 1024);
        assert_eq!(devices[0].driver_version.as_deref(), Some("560.35.03"));
    }

    #[test]
    fn skips_malformed_or_zero_capacity_rows() {
        let text = "\
broken row
, 12288, 11000, 560.35.03, 8.6
GPU, unknown, 11000, 560.35.03, 8.6
GPU, 0, 0, 560.35.03, 8.6
";
        assert!(parse_nvidia_smi(text).is_empty());
    }
}
