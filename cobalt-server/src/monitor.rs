use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct GpuMetric {
    pub index: u32,
    pub name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub util_percent: u32,
    pub temp_c: u32,
    pub power_w: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SystemMetrics {
    pub ram_used_mib: u64,
    pub ram_total_mib: u64,
    pub gpus: Vec<GpuMetric>,
}

pub(crate) fn sample_metrics() -> SystemMetrics {
    let (ram_used_mib, ram_total_mib) = read_ram_mib();
    let gpus = read_nvidia_gpus();
    SystemMetrics {
        ram_used_mib,
        ram_total_mib,
        gpus,
    }
}

fn read_ram_mib() -> (u64, u64) {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    let used_kb = total_kb.saturating_sub(avail_kb);
    (used_kb / 1024, total_kb / 1024)
}

fn read_nvidia_gpus() -> Vec<GpuMetric> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 7 {
            continue;
        }
        gpus.push(GpuMetric {
            index: parts[0].parse().unwrap_or(0),
            name: parts[1].to_string(),
            vram_used_mib: parts[2].parse().unwrap_or(0),
            vram_total_mib: parts[3].parse().unwrap_or(0),
            util_percent: parts[4].parse().unwrap_or(0),
            temp_c: parts[5].parse().unwrap_or(0),
            power_w: parts[6].parse().unwrap_or(0.0),
        });
    }
    gpus
}
