use anyhow::Result;
use rusqlite::{params, Connection};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::{state_dir, KvCacheType};

#[derive(Debug, Clone)]
pub(crate) struct ModelMemoryProfile {
    pub model_id: String,
    /// Fixed VRAM footprint (model weights + recurrent/SWA states + CUDA context) at ctx=0.
    pub base_vram_mib: f64,
    /// Exact KV cache VRAM scaling per 1,024 tokens (MiB / 1K tokens).
    pub kv_mib_per_1k: f64,
    /// Exact compute/graph buffer VRAM scaling per 1,024 tokens (MiB / 1K tokens).
    pub compute_mib_per_1k: f64,
    /// Base host RAM footprint (e.g. `CUDA_Host` resident buffers).
    #[expect(
        dead_code,
        reason = "retained for diagnostic Debug output and DB schema parity"
    )]
    pub host_ram_base_mib: f64,
    /// Source label: "measured" (recorded on this machine) or "estimated".
    #[expect(
        dead_code,
        reason = "retained for diagnostic Debug output and DB schema parity"
    )]
    pub source: String,
}

#[derive(Debug, Clone)]
pub(crate) struct MemorySample {
    pub model_id: String,
    pub ctx_size: u32,
    pub model_vram_mib: f64,
    pub kv_vram_mib: f64,
    pub compute_vram_mib: f64,
    pub total_vram_mib: f64,
    pub host_ram_mib: f64,
}

pub(crate) fn db_path() -> PathBuf {
    state_dir().join("memory_profiles.db")
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "MiB estimates are checked finite and non-negative before converting to u64"
)]
const fn f64_mib_to_u64(val: f64) -> u64 {
    if val.is_finite() && val > 0.0 {
        val as u64
    } else {
        0
    }
}

fn open_db() -> Result<Connection> {
    let path = db_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(&path)?;
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS model_memory_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL,
            ctx_size INTEGER NOT NULL,
            model_vram_mib REAL NOT NULL,
            kv_vram_mib REAL NOT NULL,
            compute_vram_mib REAL NOT NULL,
            total_vram_mib REAL NOT NULL,
            host_ram_mib REAL NOT NULL,
            recorded_at INTEGER NOT NULL,
            UNIQUE(model_id, ctx_size)
        );

        CREATE TABLE IF NOT EXISTS model_memory_profiles (
            model_id TEXT PRIMARY KEY,
            base_vram_mib REAL NOT NULL,
            kv_mib_per_1k REAL NOT NULL,
            compute_mib_per_1k REAL NOT NULL,
            host_ram_base_mib REAL NOT NULL,
            source TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        ",
    )?;
    seed_measured_defaults(&conn)?;
    Ok(conn)
}

/// Pre-seed exact profiles measured directly on this machine's 2x Tesla P100-16GB
/// (only inserted if the model doesn't already have a profile).
fn seed_measured_defaults(conn: &Connection) -> Result<()> {
    let ts = now_unix();
    let seeds = [
        // Measured on 2x Tesla P100-16GB @ 8K & 32K:
        //   8K:  nvidia-smi 23,510 MiB | KV 164.82 MiB | Compute 127.09 MiB
        //   32K: nvidia-smi 23,842 MiB | KV 470.82 MiB | Compute 155.49 MiB
        //   Slope: KV = 12.75 MiB/1K, Compute = 1.18 MiB/1K, Base = 23,399 MiB
        (
            "Qwen4-35B-A3B-abliterated-UD-Q4_K_M",
            23399.0_f64,
            12.75_f64,
            1.18_f64,
            10987.0_f64,
            "measured",
        ),
        (
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M",
            23350.0_f64,
            12.75_f64,
            1.18_f64,
            13425.0_f64,
            "measured",
        ),
        // Measured on 2x Tesla P100-16GB (PXA & Scream-P100 q4e, 64K..256K ctx)
        (
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-RepairMerged",
            24600.0_f64,
            12.75_f64,
            1.18_f64,
            2048.0_f64,
            "measured",
        ),
        // Measured on 2x Tesla P100-16GB @ 8K & 32K (PXA_SWA_KV=1: 40 SWA layers fixed + 8 full layers):
        //   8K:  Full KV 259.78 MiB (+320.16 fixed SWA) | Compute 532.43 MiB
        //   32K: Full KV 1028.15 MiB (+320.16 fixed SWA) | Compute 881.65 MiB | nvidia-smi 11,450 MiB
        //   Slope: KV = 32.02 MiB/1K, Compute = 14.55 MiB/1K, Base = 9,960 MiB
        (
            "Inkling-2-Mini-UD-Q2_K_XL",
            9960.0_f64,
            32.02_f64,
            14.55_f64,
            235.0_f64,
            "measured",
        ),
        // Scream-P100 NVFP4-Q8_0 (Inkling 2 Mini)
        (
            "Inkling-2-Mini-NVFP4-Q8_0",
            18211.0_f64,
            32.00_f64,
            4.00_f64,
            512.0_f64,
            "measured",
        ),
        (
            "Inkling-2-Mini-Scream",
            18211.0_f64,
            32.00_f64,
            4.00_f64,
            512.0_f64,
            "measured",
        ),
        // Measured on 2x Tesla P100-16GB (Scream-P100 engine-mg + DFlash 2, 150W: 18,930 MiB @ 64K, 19,762 MiB @ 128K)
        (
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K",
            18100.0_f64,
            13.00_f64,
            0.00_f64,
            1536.0_f64,
            "measured",
        ),
        // GGUF-derived defaults for Muse Glimmer 1.5 30B (13 global × 2 kv_heads × 128 dim = 13.0 MiB/1K FP16)
        (
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
            16779.0_f64,
            13.00_f64,
            4.00_f64,
            256.0_f64,
            "calculated-gguf",
        ),
        (
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M-PXQ4",
            15906.0_f64,
            13.00_f64,
            4.00_f64,
            256.0_f64,
            "calculated-gguf",
        ),
        // Measured on 2x Tesla P100-16GB (Scream-P100 engine-mg + DFlash 2, 150W: 19,762 MiB @ 128K)
        (
            "Loyal-Puli-1.5-30B-Q4_K_M",
            18100.0_f64,
            13.00_f64,
            0.00_f64,
            1536.0_f64,
            "measured",
        ),
        // Measured on 2x Tesla P100-16GB (Scream-P100 mg-puli glimmer-ternary-v1: 3.87 + 3.72 GiB @ 4K)
        (
            "loyal-puli-1.5-30b",
            7200.0_f64,
            13.00_f64,
            1.00_f64,
            600.0_f64,
            "measured",
        ),
        (
            "Loyal-Puli-1.5-30B",
            7200.0_f64,
            13.00_f64,
            1.00_f64,
            600.0_f64,
            "measured",
        ),
        // Measured on 2x Tesla P100-16GB (PXA v5.1.0, 24,806 MiB @ 32K, 2.6 GiB RAM)
        (
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M",
            24550.0_f64,
            6.00_f64,
            2.00_f64,
            2600.0_f64,
            "measured",
        ),
        // Measured on 1x Tesla P100-16GB (PXA v5.1.0, 5,281 MiB @ 128K, 1.43 GiB RAM)
        (
            "LFM3-1.7B-Uncensored-AD-Q6_K",
            2600.0_f64,
            12.00_f64,
            9.00_f64,
            128.0_f64,
            "measured",
        ),
    ];

    for (id, base, kv, comp, host, src) in seeds {
        conn.execute(
            "INSERT INTO model_memory_profiles
             (model_id, base_vram_mib, kv_mib_per_1k, compute_mib_per_1k, host_ram_base_mib, source, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(model_id) DO UPDATE SET
               base_vram_mib = excluded.base_vram_mib,
               kv_mib_per_1k = excluded.kv_mib_per_1k,
               compute_mib_per_1k = excluded.compute_mib_per_1k,
               host_ram_base_mib = excluded.host_ram_base_mib,
               source = excluded.source,
               updated_at = excluded.updated_at
             WHERE model_memory_profiles.source != 'measured' OR excluded.source = 'measured'",
            params![id, base, kv, comp, host, src, ts],
        )?;
    }
    Ok(())
}

/// Ensure the SQLite database exists and is seeded.
pub(crate) fn init_db() {
    let _unused = open_db();
}

/// Look up a learned/measured memory profile for `model_id`.
pub(crate) fn get_profile(model_id: &str) -> Option<ModelMemoryProfile> {
    let conn = open_db().ok()?;
    let mut stmt = conn
        .prepare(
            "SELECT model_id, base_vram_mib, kv_mib_per_1k, compute_mib_per_1k, host_ram_base_mib, source
             FROM model_memory_profiles
             WHERE model_id = ?1",
        )
        .ok()?;
    if let Ok(profile) = stmt.query_row(params![model_id], |row| {
        Ok(ModelMemoryProfile {
            model_id: row.get(0)?,
            base_vram_mib: row.get(1)?,
            kv_mib_per_1k: row.get(2)?,
            compute_mib_per_1k: row.get(3)?,
            host_ram_base_mib: row.get(4)?,
            source: row.get(5)?,
        })
    }) {
        return Some(profile);
    }

    // Fallback: case-insensitive exact match
    let mut stmt_ci = conn
        .prepare(
            "SELECT model_id, base_vram_mib, kv_mib_per_1k, compute_mib_per_1k, host_ram_base_mib, source
             FROM model_memory_profiles
             WHERE LOWER(model_id) = LOWER(?1)
             LIMIT 1",
        )
        .ok()?;
    stmt_ci
        .query_row(params![model_id], |row| {
            Ok(ModelMemoryProfile {
                model_id: row.get(0)?,
                base_vram_mib: row.get(1)?,
                kv_mib_per_1k: row.get(2)?,
                compute_mib_per_1k: row.get(3)?,
                host_ram_base_mib: row.get(4)?,
                source: row.get(5)?,
            })
        })
        .ok()
}

/// Record a live memory sample measured from `pxa-server` / `llama-server` startup logs
/// + `nvidia-smi`, then recompute the model's exact linear memory profile in SQLite.
pub(crate) fn record_sample(sample: &MemorySample) -> Result<()> {
    if sample.ctx_size == 0 || sample.total_vram_mib <= 0.0 {
        return Ok(());
    }
    let conn = open_db()?;
    let ts = now_unix();
    conn.execute(
        "INSERT INTO model_memory_samples
         (model_id, ctx_size, model_vram_mib, kv_vram_mib, compute_vram_mib, total_vram_mib, host_ram_mib, recorded_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(model_id, ctx_size) DO UPDATE SET
           model_vram_mib = excluded.model_vram_mib,
           kv_vram_mib = excluded.kv_vram_mib,
           compute_vram_mib = excluded.compute_vram_mib,
           total_vram_mib = excluded.total_vram_mib,
           host_ram_mib = excluded.host_ram_mib,
           recorded_at = excluded.recorded_at",
        params![
            sample.model_id,
            i64::from(sample.ctx_size),
            sample.model_vram_mib,
            sample.kv_vram_mib,
            sample.compute_vram_mib,
            sample.total_vram_mib,
            sample.host_ram_mib,
            ts,
        ],
    )?;

    // Fetch all samples for this model ordered by ctx_size
    let mut stmt = conn.prepare(
        "SELECT ctx_size, model_vram_mib, kv_vram_mib, compute_vram_mib, total_vram_mib, host_ram_mib
         FROM model_memory_samples
         WHERE model_id = ?1
         ORDER BY ctx_size ASC",
    )?;
    let rows: Vec<(f64, f64, f64, f64, f64, f64)> = stmt
        .query_map(params![sample.model_id], |r| {
            Ok((
                f64::from(u32::try_from(r.get::<_, i64>(0)?).unwrap_or(0)),
                r.get::<_, f64>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, f64>(3)?,
                r.get::<_, f64>(4)?,
                r.get::<_, f64>(5)?,
            ))
        })?
        .filter_map(Result::ok)
        .collect();

    if rows.is_empty() {
        return Ok(());
    }

    let (base_vram_mib, kv_mib_per_1k, compute_mib_per_1k, host_ram_base_mib) =
        if let [low, .., high] = rows.as_slice() {
            // Use lowest and highest ctx_size samples for an exact empirical slope.
            let delta_k = (high.0 - low.0) / 1024.0;
            if delta_k >= 1.0 {
                let kv_slope = ((high.2 - low.2) / delta_k).max(0.5);
                let comp_slope = ((high.3 - low.3) / delta_k).max(0.0);
                let high_k = high.0 / 1024.0;
                let base = f64::mul_add(high_k, -(kv_slope + comp_slope), high.4).max(high.1);
                (base, kv_slope, comp_slope, high.5)
            } else {
                let s = high;
                let k = (s.0 / 1024.0).max(1.0);
                let kv_slope = (s.2 / k).max(0.5);
                let comp_slope = ((s.3 * 0.25) / k).max(0.0);
                let base = f64::mul_add(k, -(kv_slope + comp_slope), s.4).max(s.1);
                (base, kv_slope, comp_slope, s.5)
            }
        } else {
            let s = rows[0];
            let k = (s.0 / 1024.0).max(1.0);
            let kv_slope = (s.2 / k).max(0.5);
            let comp_slope = ((s.3 * 0.25) / k).max(0.0);
            let base = k.mul_add(-(kv_slope + comp_slope), s.4).max(s.1);
            (base, kv_slope, comp_slope, s.5)
        };

    conn.execute(
        "INSERT INTO model_memory_profiles
         (model_id, base_vram_mib, kv_mib_per_1k, compute_mib_per_1k, host_ram_base_mib, source, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, 'measured', ?6)
         ON CONFLICT(model_id) DO UPDATE SET
           base_vram_mib = excluded.base_vram_mib,
           kv_mib_per_1k = excluded.kv_mib_per_1k,
           compute_mib_per_1k = excluded.compute_mib_per_1k,
           host_ram_base_mib = excluded.host_ram_base_mib,
           source = 'measured',
           updated_at = excluded.updated_at",
        params![
            sample.model_id,
            base_vram_mib,
            kv_mib_per_1k,
            compute_mib_per_1k,
            host_ram_base_mib,
            ts,
        ],
    )?;

    Ok(())
}

/// Parse a `... = <number> MiB` value from a llama.cpp / PXA log line.
pub(crate) fn parse_mib_from_line(line: &str) -> Option<f64> {
    let (_, rhs) = line.split_once('=')?;
    let mib_part = rhs.split("MiB").next()?.trim();
    mib_part.parse::<f64>().ok()
}

pub(crate) const CTX_STOPS: &[u32] = &[
    2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131_072, 196_608, 262_144, 524_288,
    1_048_576,
];

pub(crate) fn ctx_stop_index(ctx_size: u32) -> usize {
    CTX_STOPS
        .iter()
        .enumerate()
        .min_by_key(|(_, &v)| (i64::from(v) - i64::from(ctx_size)).abs())
        .map_or(2, |(i, _)| i)
}

#[derive(Debug, Clone)]
pub(crate) struct ContextMemEstimate {
    pub kv_mib: u64,
    pub model_vram_mib: u64,
    pub total_vram_mib: u64,
    pub usable_vram_mib: u64,
    pub vram_total_est_mib: u64,
    pub ram_offload_enabled: bool,
    pub ram_offload_mib: u64,
    pub system_ram_total_mib: u64,
    pub is_measured: bool,
}

pub(crate) fn estimate_context_memory(
    ctx_size: u32,
    model_id: Option<&str>,
    model_size_bytes: Option<u64>,
    metrics: &crate::monitor::SystemMetrics,
) -> ContextMemEstimate {
    let default_kv = KvCacheType::default_for_model(model_id.unwrap_or(""));
    estimate_context_memory_with_kv(ctx_size, model_id, model_size_bytes, default_kv, metrics)
}

pub(crate) fn estimate_context_memory_with_kv(
    ctx_size: u32,
    model_id: Option<&str>,
    model_size_bytes: Option<u64>,
    kv_cache_type: KvCacheType,
    metrics: &crate::monitor::SystemMetrics,
) -> ContextMemEstimate {
    estimate_context_memory_with_options(
        ctx_size,
        model_id,
        model_size_bytes,
        kv_cache_type,
        false,
        metrics,
    )
}

/// Measured PXA non-Flash-Attention compute buffer overhead (~9,242 MiB at 512K ctx on GPU 0)
/// when a runtime `--lora` adapter forces Flash Attention OFF and V-cache to FP16.
pub(crate) const LORA_NON_FA_COMPUTE_MIB_PER_1K: f64 = 18.0;

fn estimate_measured_context_memory(
    ctx_size: u32,
    profile: &ModelMemoryProfile,
    kv_cache_type: KvCacheType,
    has_lora: bool,
    total_vram_mib: u64,
    gpu_count: u64,
    system_ram_total_mib: u64,
) -> ContextMemEstimate {
    let usable_vram_mib = total_vram_mib.saturating_sub(gpu_count.saturating_mul(512));
    let k = f64::from(ctx_size) / 1024.0;
    let baseline_kv = KvCacheType::default_for_model(&profile.model_id);
    // When LoRA is attached, K uses kv_cache_type and V is forced to FP16 (1.0x).
    let eff_ratio = if has_lora {
        (kv_cache_type.bytes_ratio() + 1.0) * 0.5
    } else {
        kv_cache_type.bytes_ratio()
    };
    let kv_scale = eff_ratio / baseline_kv.bytes_ratio();
    let scaled_kv_per_1k = profile.kv_mib_per_1k * kv_scale;
    let extra_comp = if has_lora {
        LORA_NON_FA_COMPUTE_MIB_PER_1K
    } else {
        0.0
    };
    let kv_mib =
        f64_mib_to_u64((k * (scaled_kv_per_1k + profile.compute_mib_per_1k + extra_comp)).round());
    let model_vram_mib = f64_mib_to_u64(profile.base_vram_mib.round());
    let needed_total_mib = model_vram_mib.saturating_add(kv_mib);
    let ram_offload_enabled = total_vram_mib == 0 || needed_total_mib > usable_vram_mib;
    let ram_offload_mib = if ram_offload_enabled {
        let spill = needed_total_mib.saturating_sub(usable_vram_mib);
        spill.max(f64_mib_to_u64((k * scaled_kv_per_1k).round()))
    } else {
        0
    };
    let vram_total_est_mib = if ram_offload_enabled {
        model_vram_mib.min(usable_vram_mib)
    } else {
        needed_total_mib
    };

    ContextMemEstimate {
        kv_mib,
        model_vram_mib,
        total_vram_mib,
        usable_vram_mib,
        vram_total_est_mib,
        ram_offload_enabled,
        ram_offload_mib,
        system_ram_total_mib,
        is_measured: true,
    }
}

pub(crate) fn estimate_context_memory_with_options(
    ctx_size: u32,
    model_id: Option<&str>,
    model_size_bytes: Option<u64>,
    kv_cache_type: KvCacheType,
    has_lora: bool,
    metrics: &crate::monitor::SystemMetrics,
) -> ContextMemEstimate {
    let total_vram_mib: u64 = metrics.gpus.iter().map(|g| g.vram_total_mib).sum();
    let gpu_count = metrics.gpus.len() as u64;

    if let Some(profile) = model_id.and_then(get_profile) {
        return estimate_measured_context_memory(
            ctx_size,
            &profile,
            kv_cache_type,
            has_lora,
            total_vram_mib,
            gpu_count,
            metrics.ram_total_mib,
        );
    }

    let overhead_mib = gpu_count.saturating_mul(1024);
    let usable_vram_mib = total_vram_mib.saturating_sub(overhead_mib);

    let model_total_mib = model_size_bytes.map_or(18_000, |b| b / (1024 * 1024));
    let mid = model_id.unwrap_or("");
    let is_qwen4 = crate::config::is_qwen4_model(mid);
    let is_lfm3 = crate::config::is_lfm3_model(mid);
    let is_ink2 = crate::config::is_inkling2_model(mid);
    let is_muse = crate::config::is_muse_glimmer_model(mid);
    let is_cascade3 = crate::config::is_nemotron_cascade3_model(mid);
    let is_nemochonk = crate::config::is_nemochonk_model(mid);

    let model_vram_mib = if is_qwen4 && model_total_mib > 16_000 {
        // Split Qwen4-35B-A3B GGUFs store the ~10.7–20.3 GiB n-gram table in shard 2 (NVMe-streamed).
        let est_ngram_mib = if model_total_mib > 48_000 {
            20_752
        } else if model_total_mib > 38_000 {
            14_649
        } else {
            10_987
        };
        model_total_mib
            .saturating_sub(est_ngram_mib)
            .max(model_total_mib / 2)
    } else if model_total_mib > 24_000 {
        (model_total_mib * 70) / 100
    } else {
        model_total_mib
    };

    let (kv_fp16_per_1k, comp_per_1k): (f64, f64) = if is_qwen4 {
        (24.0, 1.18) // Measured 12.75 MiB/1K @ Q8_0 (0.53125x) + 1.18 compute
    } else if is_lfm3 {
        (12.0, 4.0) // GGUF header: 6 full attention layers (5 SWA win=256, 13 rec) × 128 dim @ FP16
    } else if is_ink2 {
        (32.02, 14.55) // Measured 32.02 MiB/1K @ FP16 + 14.55 compute (SWA KV enabled)
    } else if is_muse {
        (13.0, 4.0) // 13 global layers × 2 kv_heads × 128 dim @ FP16 (39 SWA layers capped at 2048)
    } else if is_cascade3 {
        (6.0, 4.0) // 6 attention layers (23 Mamba-2 + 23 MoE + 6 attention) × tiny FP16 KV (~6 MiB/1K)
    } else if is_nemochonk {
        (13.0, 6.0) // ~13 KB/token KV + indexer keys (~13 MiB/1K @ FP16)
    } else if model_total_mib <= 6_000 {
        (32.0, 2.0)
    } else if model_total_mib <= 16_000 {
        (48.0, 3.0)
    } else if model_total_mib <= 40_000 {
        (64.0, 4.0)
    } else {
        (128.0, 6.0)
    };
    let eff_ratio = if has_lora {
        (kv_cache_type.bytes_ratio() + 1.0) * 0.5
    } else {
        kv_cache_type.bytes_ratio()
    };
    let extra_comp = if has_lora {
        LORA_NON_FA_COMPUTE_MIB_PER_1K
    } else {
        0.0
    };
    let k = f64::from(ctx_size) / 1024.0;
    let kv_mib = f64_mib_to_u64(
        (k * f64::mul_add(kv_fp16_per_1k, eff_ratio, comp_per_1k + extra_comp)).ceil(),
    );

    let needed_total_mib = model_vram_mib.saturating_add(kv_mib);
    let ram_offload_enabled = total_vram_mib == 0 || needed_total_mib > usable_vram_mib;
    let ram_offload_mib = if ram_offload_enabled {
        let spill = needed_total_mib.saturating_sub(usable_vram_mib);
        spill.max(kv_mib)
    } else {
        0
    };
    let vram_total_est_mib = if ram_offload_enabled {
        model_vram_mib.min(usable_vram_mib)
    } else {
        needed_total_mib
    };

    ContextMemEstimate {
        kv_mib,
        model_vram_mib,
        total_vram_mib,
        usable_vram_mib,
        vram_total_est_mib,
        ram_offload_enabled,
        ram_offload_mib,
        system_ram_total_mib: metrics.ram_total_mib,
        is_measured: false,
    }
}

/// Find the largest context size `<= requested_ctx` that fits safely in GPU VRAM
/// when a runtime `--lora` adapter disables Flash Attention and forces FP16 V-cache.
pub(crate) fn max_safe_lora_ctx(
    requested_ctx: u32,
    model_id: &str,
    model_size_bytes: u64,
    kv_cache_type: KvCacheType,
    metrics: &crate::monitor::SystemMetrics,
) -> u32 {
    if metrics.gpus.is_empty() {
        return requested_ctx;
    }
    let gpu_count = metrics.gpus.len() as u64;
    let min_gpu_vram = metrics
        .gpus
        .iter()
        .map(|g| g.vram_total_mib)
        .min()
        .unwrap_or(0);

    let mut candidates: Vec<u32> = CTX_STOPS
        .iter()
        .copied()
        .filter(|&c| c <= requested_ctx)
        .rev()
        .collect();
    if !candidates.contains(&requested_ctx) {
        candidates.insert(0, requested_ctx);
    }

    for ctx in candidates {
        let est = estimate_context_memory_with_options(
            ctx,
            Some(model_id),
            Some(model_size_bytes),
            kv_cache_type,
            true,
            metrics,
        );
        if est.ram_offload_enabled {
            continue;
        }
        let non_fa_comp_mib =
            f64_mib_to_u64(((f64::from(ctx) / 1024.0) * LORA_NON_FA_COMPUTE_MIB_PER_1K).ceil());
        let per_gpu_weights_and_kv = est
            .model_vram_mib
            .saturating_add(est.kv_mib.saturating_sub(non_fa_comp_mib))
            / gpu_count.max(1);
        if per_gpu_weights_and_kv
            .saturating_add(non_fa_comp_mib)
            .saturating_add(1024)
            <= min_gpu_vram
        {
            return ctx;
        }
    }

    8192.min(requested_ctx)
}

/// Given a target VRAM + RAM budget chosen for a previous model, pick the largest `CTX_STOPS`
/// context size for `model_id` that stays within that same VRAM + RAM budget, along with whether
/// RAM offloading should be enabled.
pub(crate) fn recalibrate_ctx_for_budget(
    model_id: &str,
    model_size_bytes: Option<u64>,
    target_vram_mib: u64,
    target_ram_offload_mib: u64,
    metrics: &crate::monitor::SystemMetrics,
) -> (u32, bool) {
    let total_budget_mib = target_vram_mib.saturating_add(target_ram_offload_mib);
    let mut best = (CTX_STOPS[0], false);

    for &stop in CTX_STOPS {
        let est = estimate_context_memory(stop, Some(model_id), model_size_bytes, metrics);
        let used_total = est.vram_total_est_mib.saturating_add(est.ram_offload_mib);
        let fits_vram = est.vram_total_est_mib <= target_vram_mib.max(est.model_vram_mib);
        let fits_host_ram = est.ram_offload_mib <= target_ram_offload_mib;
        let fits_total = used_total <= total_budget_mib;

        if (fits_total && fits_vram && fits_host_ram) || stop == CTX_STOPS[0] {
            best = (stop, est.ram_offload_enabled);
        } else {
            break;
        }
    }

    best
}
