use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

use crate::config::{
    default_lora_adapters_dir, default_models_dir_for_engine, CobaltServerConfig, EngineCategory,
    EngineKind, KvCacheType, NgramStorageMode, SavedModelConfig,
};
use crate::memdb::CTX_STOPS;
use crate::monitor::SystemMetrics;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogFile {
    pub repo_path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub is_ngram_table: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dest_rel: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogLora {
    pub repo_path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub label: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogQuant {
    pub quant_id: String,
    pub model_id: String,
    pub quality_tag: String,
    pub vram_bytes: u64,
    pub nvme_bytes: u64,
    pub total_bytes: u64,
    pub size_label: String,
    pub files: Vec<CatalogFile>,
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogVariant {
    pub repo: String,
    pub publisher: String,
    pub variant_label: String,
    pub variant_note: String,
    pub is_uncensored: bool,
    pub is_base_model: bool,
    pub companion_loras: Vec<CatalogLora>,
    pub quants: Vec<CatalogQuant>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogFamily {
    pub id: String,
    pub name: String,
    pub category: EngineCategory,
    pub category_key: String,
    pub target_engine: Option<EngineKind>,
    pub has_uncensored_variant: bool,
    pub architecture: String,
    pub arch_summary: String,
    pub params_summary: String,
    pub native_context: u32,
    pub native_context_label: String,
    pub default_ctx_size: u32,
    pub default_kv_cache: KvCacheType,
    pub kv_mib_per_1k_fp16: f64,
    pub compute_mib_per_1k: f64,
    pub has_ngram_streaming: bool,
    pub ngram_note: String,
    pub thinking_summary: String,
    pub looping_summary: String,
    pub tool_calling: bool,
    pub license: String,
    pub recommended_engines: String,
    pub summary: String,
    pub standard: CatalogVariant,
    pub uncensored: CatalogVariant,
}

impl CatalogFamily {
    pub(crate) const fn variant(&self, uncensored: bool) -> &CatalogVariant {
        if uncensored && self.has_uncensored_variant {
            &self.uncensored
        } else {
            &self.standard
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct QuantMemEstimate {
    pub ctx_size: u32,
    pub kv_cache: KvCacheType,
    pub kv_offload_ram: bool,
    pub weights_vram_mib: u64,
    pub kv_cache_mib: u64,
    pub compute_mib: u64,
    pub nvme_streamed_mib: u64,
    pub total_vram_needed_mib: u64,
    pub total_ram_needed_mib: u64,
    pub usable_vram_mib: u64,
    pub system_ram_total_mib: u64,
    pub max_ctx_in_vram: u32,
    pub fit: String, // "fits_vram" | "kv_ram" | "tight_oom"
    pub fit_label: String,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped non-negative estimate fits comfortably in u64"
)]
const fn ceil_nonneg_u64(val: f64) -> u64 {
    val.max(0.0).ceil() as u64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only throughput calculation tolerates >52-bit f64 rounding"
)]
fn calc_speed_bps(bytes: u64, elapsed: Duration) -> f64 {
    bytes as f64 / elapsed.as_secs_f64()
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "progress percentage is display-only in [0.0, 100.0]"
)]
fn progress_percent(downloaded: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        ((downloaded as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "ETA seconds is a display-only estimate"
)]
fn estimate_eta_secs(remaining_bytes: u64, speed_bps: f64) -> u64 {
    ceil_nonneg_u64(remaining_bytes as f64 / speed_bps)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only GB formatting tolerates >52-bit f64 rounding"
)]
pub(crate) fn format_gb(bytes: u64) -> String {
    let gb = bytes as f64 / GIB;
    if gb >= 100.0 {
        format!("{gb:.0} GB")
    } else if gb >= 10.0 {
        format!("{gb:.1} GB")
    } else if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        let mb = bytes.saturating_add(MIB_BYTES / 2) / MIB_BYTES;
        format!("{} MB", mb.max(1))
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only GiB formatting tolerates >52-bit f64 rounding"
)]
pub(crate) fn format_mib_as_gb(mib: u64) -> String {
    let gb = mib as f64 / 1024.0;
    if gb >= 10.0 {
        format!("{gb:.1} GB")
    } else if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        format!("{mib} MB")
    }
}

pub(crate) fn format_ctx(ctx: u32) -> String {
    if ctx >= 1_048_576 {
        format!("{}M", ctx / 1_048_576)
    } else if ctx >= 1024 {
        format!("{}K", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

pub(crate) fn format_eta(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}h {}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

fn quality_tag_for(q: &str) -> (&'static str, bool) {
    let u = q.to_ascii_uppercase();
    if u == "UD-Q4_K_M" || u == "AD-Q4_K_M" || u == "Q4_K_M" || u == "AD-Q4_K" {
        ("Recommended", true)
    } else if u.contains("IQ1") {
        ("Ultra-Tiny", false)
    } else if u.contains("IQ2") || u.contains("Q2_K") {
        ("Very Small", false)
    } else if u.contains("IQ3") || u.contains("Q3_K") {
        ("Compact", false)
    } else if u.contains("IQ4") || u.contains("Q4_") || u.contains("QAD-Q4") || u.contains("NVFP4")
    {
        ("Balanced", false)
    } else if u.contains("Q5_") {
        ("High Quality", false)
    } else if u.contains("Q6_") {
        ("Very High", false)
    } else if u.contains("Q8_") {
        ("Near-Lossless", false)
    } else if u == "BF16" || u == "F16" {
        ("Full Precision", false)
    } else {
        ("GGUF", false)
    }
}

fn make_split_quant(
    model_id: &str,
    quant_id: &str,
    files: Vec<(&str, u64, bool)>,
    recommended_override: Option<bool>,
) -> CatalogQuant {
    let mut vram_bytes = 0u64;
    let mut nvme_bytes = 0u64;
    let mut cfiles = Vec::with_capacity(files.len());
    for (repo_path, size_bytes, is_ngram_table) in files {
        let filename = repo_path
            .rsplit('/')
            .next()
            .unwrap_or(repo_path)
            .to_string();
        if is_ngram_table {
            nvme_bytes += size_bytes;
        } else {
            vram_bytes += size_bytes;
        }
        cfiles.push(CatalogFile {
            repo_path: repo_path.to_string(),
            filename,
            size_bytes,
            is_ngram_table,
            repo_override: None,
            dest_rel: None,
        });
    }
    let total_bytes = vram_bytes + nvme_bytes;
    let (tag, rec_default) = quality_tag_for(quant_id);
    let recommended = recommended_override.unwrap_or(rec_default);
    let size_label = if nvme_bytes > 0 {
        format!(
            "{} (+{} SSD/NVMe Streamed)",
            format_gb(vram_bytes),
            format_gb(nvme_bytes)
        )
    } else {
        format_gb(vram_bytes)
    };
    CatalogQuant {
        quant_id: quant_id.to_string(),
        model_id: model_id.to_string(),
        quality_tag: if recommended { "Recommended" } else { tag }.to_string(),
        vram_bytes,
        nvme_bytes,
        total_bytes,
        size_label,
        files: cfiles,
        recommended,
    }
}

fn make_single_quant(
    model_id: &str,
    quant_id: &str,
    repo_path: &str,
    size_bytes: u64,
    recommended_override: Option<bool>,
) -> CatalogQuant {
    make_split_quant(
        model_id,
        quant_id,
        vec![(repo_path, size_bytes, false)],
        recommended_override,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "static built-in model catalog definition table"
)]
pub(crate) fn default_catalog() -> Vec<CatalogFamily> {
    // 1. Qwen4-35B-A3B (Unsloth) & Uncensored (AtomicChat v6 + Repair LoRA)
    let mut qwen4_std = vec![
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ1_S",
            "UD-IQ1_S",
            vec![
                (
                    "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                    9_752_076_384,
                    false,
                ),
                (
                    "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ1_M",
            "UD-IQ1_M",
            vec![
                (
                    "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
                    10_825_818_208,
                    false,
                ),
                (
                    "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ2_XXS",
            "UD-IQ2_XXS",
            vec![
                (
                    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                    11_876_524_128,
                    false,
                ),
                (
                    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ2_XS",
            "UD-IQ2_XS",
            vec![
                (
                    "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
                    12_954_108_000,
                    false,
                ),
                (
                    "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ2_S",
            "UD-IQ2_S",
            vec![
                (
                    "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
                    14_020_075_616,
                    false,
                ),
                (
                    "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ2_M",
            "UD-IQ2_M",
            vec![
                (
                    "UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
                    15_092_736_096,
                    false,
                ),
                (
                    "UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q2_K_XL",
            "UD-Q2_K_XL",
            vec![
                (
                    "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
                    16_161_538_144,
                    false,
                ),
                (
                    "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ3_XXS",
            "UD-IQ3_XXS",
            vec![
                (
                    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                    17_214_963_808,
                    false,
                ),
                (
                    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ3_S",
            "UD-IQ3_S",
            vec![
                (
                    "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                    18_288_935_008,
                    false,
                ),
                (
                    "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q3_K_XL",
            "UD-Q3_K_XL",
            vec![
                (
                    "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                    19_360_743_520,
                    false,
                ),
                (
                    "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ4_XS",
            "UD-IQ4_XS",
            vec![
                (
                    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                    20_516_282_464,
                    false,
                ),
                (
                    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-IQ4_NL",
            "UD-IQ4_NL",
            vec![
                (
                    "UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
                    21_581_766_752,
                    false,
                ),
                (
                    "UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q4_K_S",
            "UD-Q4_K_S",
            vec![
                (
                    "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                    22_655_508_576,
                    false,
                ),
                (
                    "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q4_K_M",
            "UD-Q4_K_M",
            vec![
                (
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                    23_664_328_800,
                    false,
                ),
                (
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            Some(true),
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q4_K_XL",
            "UD-Q4_K_XL",
            vec![
                (
                    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                    24_719_106_144,
                    false,
                ),
                (
                    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q5_K_S",
            "UD-Q5_K_S",
            vec![
                (
                    "UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf",
                    25_898_205_792,
                    false,
                ),
                (
                    "UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00002-of-00002.gguf",
                    15_360_344_256,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q5_K_M",
            "UD-Q5_K_M",
            vec![
                (
                    "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                    27_017_822_816,
                    false,
                ),
                (
                    "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf",
                    15_360_344_256,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q5_K_XL",
            "UD-Q5_K_XL",
            vec![
                (
                    "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
                    27_838_636_640,
                    false,
                ),
                (
                    "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
                    15_360_344_256,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q6_K",
            "UD-Q6_K",
            vec![
                (
                    "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
                    29_186_981_984,
                    false,
                ),
                (
                    "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q6_K_XL",
            "UD-Q6_K_XL",
            vec![
                (
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
                    30_450_999_392,
                    false,
                ),
                (
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Q8_0",
            "Q8_0",
            vec![
                (
                    "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                    38_232_743_776,
                    false,
                ),
                (
                    "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-UD-Q8_K_XL",
            "UD-Q8_K_XL",
            vec![
                (
                    "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                    40_530_169_952,
                    false,
                ),
                (
                    "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-BF16",
            "BF16",
            vec![
                (
                    "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                    36_113_704_416,
                    false,
                ),
                (
                    "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                    35_736_365_888,
                    false,
                ),
                (
                    "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
                    40_960_917_696,
                    true,
                ),
            ],
            None,
        ),
    ];
    qwen4_std.sort_by_key(|q| q.vram_bytes);

    let mut qwen4_unc = vec![
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS",
            "AD-IQ2_XXS",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf",
                    11_619_170_592,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS",
            "AD-IQ2_XS",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
                    12_709_689_632,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-IQ3_S",
            "AD-IQ3_S",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
                    19_568_091_424,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
                    11_520_258_240,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS",
            "AD-IQ4_XS",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
                    22_629_933_344,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf",
                    12_800_286_912,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M",
            "AD-Q4_K_M",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
                    24_496_398_624,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf",
                    14_080_315_584,
                    true,
                ),
            ],
            Some(true),
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M",
            "AD-Q5_K_M",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf",
                    28_292_243_744,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00002-of-00002.gguf",
                    15_360_344_256,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-AD-Q6_K",
            "AD-Q6_K",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf",
                    32_381_690_144,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-AD-Q6_K-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
        make_split_quant(
            "Qwen4-35B-A3B-Uncensored-Q8_0",
            "Q8_0",
            vec![
                (
                    "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
                    38_232_744_224,
                    false,
                ),
                (
                    "Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
                    21_760_487_616,
                    true,
                ),
            ],
            None,
        ),
    ];
    qwen4_unc.sort_by_key(|q| q.vram_bytes);

    let qwen4 = CatalogFamily {
        id: "qwen4-35b-a3b".into(),
        name: "Qwen4-35B-A3B".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: true,
        architecture: "qwen4exp".into(),
        arch_summary: "Sparse MoE + Per-Layer N-Gram Embeddings".into(),
        params_summary: "56.4B total (35B MoE + 21.4B N-Gram · 3B active)".into(),
        native_context: 1_048_576,
        native_context_label: "1M tokens (1,048,576)".into(),
        default_ctx_size: 65_536,
        default_kv_cache: KvCacheType::Q8,
        kv_mib_per_1k_fp16: 25.5,
        compute_mib_per_1k: 1.18,
        has_ngram_streaming: true,
        ngram_note: "Shard 2 (00002-of-00002, or 00003 for BF16) is the n-gram/engram table. Automatically streamed off SSD/NVMe by default (PXA_PLE_DIRECT=1).".into(),
        thinking_summary: "Yes (off / low / high / xhigh)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "Apache 2.0".into(),
        recommended_engines: "Scream-P100 (recommended on 2× P100, engine-q4e), PXA, llama.cpp".into(),
        summary: "Hybrid linear + sparse attention MoE with massive SSD-streamable n-gram embedding table and 1M native context.".into(),
        standard: CatalogVariant {
            repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            publisher: "unsloth".into(),
            variant_label: "Official / Unsloth Dynamic 2.0".into(),
            variant_note: "Standard Qwen4-35B-A3B GGUFs with Unsloth Dynamic quantization.".into(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: qwen4_std,
        },
        uncensored: CatalogVariant {
            repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            publisher: "AtomicChat".into(),
            variant_label: "No Refusals / Uncensored v6 + Repair LoRA".into(),
            variant_note: "AtomicChat v6 uncensored GGUFs. Automatically downloads & attaches Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf (3.8 MB) for cleaner, faster responses (-19% tokens, -17% latency).".into(),
            is_uncensored: true,
            is_base_model: false,
            companion_loras: vec![CatalogLora {
                repo_path: "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf".into(),
                filename: "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf".into(),
                size_bytes: 4_006_208,
                label: "Repair LoRA (v6)".into(),
                note: "Auto-downloaded to ~/cobalt-server/lora-adapters/ and attached via --lora".into(),
            }],
            quants: qwen4_unc,
        },
    };

    // 2. LFM3-1.7B (LiquidAI) & Uncensored (AtomicChat)
    let lfm3_std = vec![
        make_single_quant(
            "LFM3-1.7B-QAD-Q4_0",
            "QAD-Q4_0",
            "LFM3-1.7B-QAD-Q4_0.gguf",
            1_049_615_680,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-Q4_K_M",
            "Q4_K_M",
            "LFM3-1.7B-Q4_K_M.gguf",
            1_099_627_808,
            Some(true),
        ),
        make_single_quant(
            "LFM3-1.7B-Q5_K_M",
            "Q5_K_M",
            "LFM3-1.7B-Q5_K_M.gguf",
            1_258_663_200,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-NVFP4",
            "NVFP4",
            "LFM3-1.7B-NVFP4.gguf",
            1_280_019_776,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-Q6_K",
            "Q6_K",
            "LFM3-1.7B-Q6_K.gguf",
            1_427_638_304,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-Q8_0",
            "Q8_0",
            "LFM3-1.7B-Q8_0.gguf",
            1_846_238_496,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-F16",
            "F16",
            "LFM3-1.7B-F16.gguf",
            3_466_626_336,
            None,
        ),
        make_single_quant(
            "LFM3-1.7B-BF16",
            "BF16",
            "LFM3-1.7B-BF16.gguf",
            3_466_626_336,
            None,
        ),
    ];

    let lfm3_unc = vec![
        make_single_quant(
            "LFM3-1.7B-Uncensored-AD-Q4_K_M",
            "AD-Q4_K_M",
            "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf",
            1_132_208_000,
            Some(true),
        ),
        make_single_quant(
            "LFM3-1.7B-Uncensored-AD-Q6_K",
            "AD-Q6_K",
            "LFM3-1.7B-Uncensored-AD-Q6_K.gguf",
            1_587_969_920,
            None,
        ),
    ];

    let lfm3 = CatalogFamily {
        id: "lfm3-1.7b".into(),
        name: "LFM3-1.7B".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: true,
        architecture: "lfm3".into(),
        arch_summary: "Hybrid ShortConv + GQA Attention (24 layers: 13 conv, 11 attn)".into(),
        params_summary: "1.73B total (dense)".into(),
        native_context: 262_144,
        native_context_label: "256K tokens (262,144)".into(),
        default_ctx_size: 65_536,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 22.0,
        compute_mib_per_1k: 4.0,
        has_ngram_streaming: false,
        ngram_note: "Single-file dense hybrid model (no separate n-gram table needed).".into(),
        thinking_summary: "Yes (<think> / reasoning_effort)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "LFM Open License v1.0".into(),
        recommended_engines: "PXA, llama.cpp, ik_llama.cpp".into(),
        summary: "Ultra-fast, lightweight LiquidAI hybrid edge model supporting 16 languages and 256K context.".into(),
        standard: CatalogVariant {
            repo: "LiquidAI/LFM3-1.7B-GGUF".into(),
            publisher: "LiquidAI".into(),
            variant_label: "Official / LiquidAI".into(),
            variant_note: "Official LiquidAI LFM3-1.7B GGUF builds.".into(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: lfm3_std,
        },
        uncensored: CatalogVariant {
            repo: "AtomicChat/LFM3-1.7B-Uncensored-GGUF".into(),
            publisher: "AtomicChat".into(),
            variant_label: "No Refusals / Uncensored".into(),
            variant_note: "AtomicChat safety-ablated LFM3-1.7B (rank-1 edit merged directly into the GGUF; no separate LoRA required).".into(),
            is_uncensored: true,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: lfm3_unc,
        },
    };

    // 3. Inkling-2-Mini (Unsloth) & Base / No Refusals (AtomicChat)
    let mut ink_std = vec![
        make_single_quant(
            "Inkling-2-Mini-UD-IQ1_S",
            "UD-IQ1_S",
            "Inkling-2-Mini-UD-IQ1_S.gguf",
            7_764_293_056,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-IQ1_M",
            "UD-IQ1_M",
            "Inkling-2-Mini-UD-IQ1_M.gguf",
            8_024_442_304,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-IQ2_XXS",
            "UD-IQ2_XXS",
            "Inkling-2-Mini-UD-IQ2_XXS.gguf",
            8_486_237_632,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-Q2_K_XL",
            "UD-Q2_K_XL",
            "Inkling-2-Mini-UD-Q2_K_XL.gguf",
            9_138_716_608,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-IQ3_XXS",
            "UD-IQ3_XXS",
            "Inkling-2-Mini-UD-IQ3_XXS.gguf",
            11_663_310_784,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-Q3_K_XL",
            "UD-Q3_K_XL",
            "Inkling-2-Mini-UD-Q3_K_XL.gguf",
            13_631_779_296,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-IQ4_XS",
            "UD-IQ4_XS",
            "Inkling-2-Mini-UD-IQ4_XS.gguf",
            15_733_756_512,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-Q4_K_M",
            "UD-Q4_K_M",
            "Inkling-2-Mini-UD-Q4_K_M.gguf",
            16_610_544_608,
            Some(true),
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-Q4_K_XL",
            "UD-Q4_K_XL",
            "Inkling-2-Mini-UD-Q4_K_XL.gguf",
            17_629_760_736,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-UD-Q8_K_XL",
            "UD-Q8_K_XL",
            "Inkling-2-Mini-UD-Q8_K_XL.gguf",
            22_867_452_896,
            None,
        ),
    ];
    ink_std.sort_by_key(|q| q.vram_bytes);

    let mut ink_unc = vec![
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ1_S",
            "AD-IQ1_S",
            "Inkling-2-Mini-Base-AD-IQ1_S.gguf",
            6_964_622_144,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ1_M",
            "AD-IQ1_M",
            "Inkling-2-Mini-Base-AD-IQ1_M.gguf",
            7_346_828_096,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ2_XXS-Q2",
            "AD-IQ2_XXS-Q2",
            "Inkling-2-Mini-Base-AD-IQ2_XXS-Q2.gguf",
            7_983_838_016,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ2_M",
            "AD-IQ2_M",
            "Inkling-2-Mini-Base-AD-IQ2_M.gguf",
            8_748_249_920,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ2_XXS",
            "AD-IQ2_XXS",
            "Inkling-2-Mini-Base-AD-IQ2_XXS.gguf",
            10_508_653_376,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ2_S",
            "AD-IQ2_S",
            "Inkling-2-Mini-Base-AD-IQ2_S.gguf",
            11_640_040_640,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ3_XXS",
            "AD-IQ3_XXS",
            "Inkling-2-Mini-Base-AD-IQ3_XXS.gguf",
            12_659_256_512,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ3_S",
            "AD-IQ3_S",
            "Inkling-2-Mini-Base-AD-IQ3_S.gguf",
            13_423_668_416,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-IQ4_XS",
            "AD-IQ4_XS",
            "Inkling-2-Mini-Base-AD-IQ4_XS.gguf",
            15_079_894_208,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-Q4_K",
            "AD-Q4_K",
            "Inkling-2-Mini-Base-AD-Q4_K.gguf",
            16_608_718_016,
            Some(true),
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-Q4_K_M",
            "Q4_K_M",
            "Inkling-2-Mini-Base-Q4_K_M.gguf",
            17_478_087_264,
            Some(false),
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-Q5_K",
            "AD-Q5_K",
            "Inkling-2-Mini-Base-AD-Q5_K.gguf",
            19_156_757_696,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-Q5_K_M",
            "Q5_K_M",
            "Inkling-2-Mini-Base-Q5_K_M.gguf",
            19_906_429_536,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-AD-Q6_K",
            "AD-Q6_K",
            "Inkling-2-Mini-Base-AD-Q6_K.gguf",
            23_870_631_104,
            None,
        ),
        make_single_quant(
            "Inkling-2-Mini-Base-Q8_0",
            "Q8_0",
            "Inkling-2-Mini-Base-Q8_0.gguf",
            27_820_092_384,
            None,
        ),
    ];
    ink_unc.sort_by_key(|q| q.vram_bytes);

    let inkling = CatalogFamily {
        id: "inkling-2-mini".into(),
        name: "Inkling-2-Mini".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: true,
        architecture: "inkling2_loop".into(),
        arch_summary: "Looped Transformer (3 default passes · 1–6 configurable)".into(),
        params_summary: "26.1B total (~3B effective active @ 3 loops)".into(),
        native_context: 1_048_576,
        native_context_label: "1M tokens (1,048,576)".into(),
        default_ctx_size: 32_768,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 32.02,
        compute_mib_per_1k: 14.55,
        has_ngram_streaming: false,
        ngram_note: "Single-file looped transformer (no separate n-gram table; 1 GPU recommended for speed).".into(),
        thinking_summary: "Yes (continuous 0..0.99 effort via Cobalt adapter)".into(),
        looping_summary: "Yes (default 3 passes, 1–6 supported)".into(),
        tool_calling: true,
        license: "Apache 2.0".into(),
        recommended_engines: "PXA (recommended), llama.cpp".into(),
        summary: "Looped autoregressive transformer with configurable recurrent depth and 1M native context.".into(),
        standard: CatalogVariant {
            repo: "unsloth/Inkling-2-Mini-GGUF".into(),
            publisher: "unsloth".into(),
            variant_label: "Official / Unsloth Dynamic 2.0".into(),
            variant_note: "Instruct Inkling-2-Mini GGUFs with Unsloth Dynamic quantization (rendered by Cobalt's built-in Inkling 2 adapter).".into(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: ink_std,
        },
        uncensored: CatalogVariant {
            repo: "AtomicChat/Inkling-2-Mini-Base-GGUF".into(),
            publisher: "AtomicChat".into(),
            variant_label: "Base Checkpoint (No Refusals / Raw)".into(),
            variant_note: "Pretrained Inkling-2-Mini Base checkpoint (no safety alignment / refusals; note: raw base model without an instruct chat template).".into(),
            is_uncensored: true,
            is_base_model: true,
            companion_loras: Vec::new(),
            quants: ink_unc,
        },
    };

    // 4. Muse-Glimmer-1.5-30B (Unsloth Dynamic v3.1) & Uncensored (AtomicChat)
    let mut muse_std = vec![
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ2_XXS",
            "UD-IQ2_XXS",
            "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
            10_740_580_128,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ2_XS",
            "UD-IQ2_XS",
            "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf",
            11_508_309_792,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ2_M",
            "UD-IQ2_M",
            "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf",
            12_251_578_656,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q2_K_XL",
            "UD-Q2_K_XL",
            "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf",
            12_439_331_104,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ3_XXS",
            "UD-IQ3_XXS",
            "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
            13_124_419_872,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ3_M",
            "UD-IQ3_M",
            "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf",
            13_354_025_248,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q3_K_XL",
            "UD-Q3_K_XL",
            "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf",
            14_115_152_160,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-IQ4_XS",
            "UD-IQ4_XS",
            "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
            15_678_766_368,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
            "UD-Q4_K_XL",
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            15_686_273_120,
            Some(true),
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-NVFP4",
            "NVFP4",
            "Muse-Glimmer-1.5-30B-NVFP4.gguf",
            16_358_746_144,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q5_K_M",
            "UD-Q5_K_M",
            "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf",
            19_194_299_168,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q5_K_L",
            "UD-Q5_K_L",
            "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf",
            19_768_552_224,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q5_K_XL",
            "UD-Q5_K_XL",
            "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf",
            21_777_060_128,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-UD-Q6_K_XL",
            "UD-Q6_K_XL",
            "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf",
            26_245_435_936,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Q8_0",
            "Q8_0",
            "Muse-Glimmer-1.5-30B-Q8_0.gguf",
            29_612_982_336,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-BF16",
            "BF16",
            "Muse-Glimmer-1.5-30B-BF16.gguf",
            55_725_521_120,
            None,
        ),
    ];
    muse_std.sort_by_key(|q| q.vram_bytes);

    let mut muse_unc = vec![
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XXS",
            "IQ2_XXS",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XXS.gguf",
            7_955_190_560,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XS",
            "IQ2_XS",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XS.gguf",
            8_713_868_064,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_S",
            "IQ2_S",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf",
            9_130_803_232,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_M",
            "IQ2_M",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf",
            9_845_178_400,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q2_K",
            "Q2_K",
            "Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf",
            10_686_723_104,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS",
            "IQ3_XXS",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf",
            11_142_406_176,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S",
            "IQ3_S",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf",
            12_524_101_920,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M",
            "Q3_K_M",
            "Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M.gguf",
            13_680_541_792,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS",
            "IQ4_XS",
            "Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf",
            15_218_454_048,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
            "Q4_K_M",
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
            16_935_315_808,
            Some(true),
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M",
            "Q5_K_M",
            "Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf",
            19_811_400_032,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q6_K",
            "Q6_K",
            "Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf",
            22_867_239_520,
            None,
        ),
        make_single_quant(
            "Muse-Glimmer-1.5-30B-Uncensored-Q8_0",
            "Q8_0",
            "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
            29_612_982_368,
            None,
        ),
    ];
    muse_unc.sort_by_key(|q| q.vram_bytes);

    let muse_glimmer = CatalogFamily {
        id: "muse-glimmer-1.5-30b".into(),
        name: "Muse-Glimmer-1.5-30B".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: true,
        architecture: "muse_glimmer".into(),
        arch_summary: "Dense Transformer + Perception Encoder (52 layers: 39 SWA + 13 full)".into(),
        params_summary: "29.6B total (dense · ~1.8B ViT-G/14 vision encoder)".into(),
        native_context: 1_048_576,
        native_context_label: "1M tokens (1,048,576)".into(),
        default_ctx_size: 65_536,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 13.0,
        compute_mib_per_1k: 4.0,
        has_ngram_streaming: false,
        ngram_note: "Single-file dense multimodal transformer with tiny KV cache (~13 MiB/1K @ FP16 thanks to 39 SWA + 13 global layers).".into(),
        thinking_summary: "Yes (low / medium / high / xhigh · default xhigh)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "Apache 2.0".into(),
        recommended_engines: "Scream-P100 (engine-mg + DFlash 2, pure Q4_K)".into(),
        summary: "Meta's 30B dense multimodal coding & agentic model with 1M context, QAT-friendly 4-bit quantization, and controllable reasoning effort.".into(),
        standard: CatalogVariant {
            repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF".into(),
            publisher: "unsloth".into(),
            variant_label: "Official / Unsloth Dynamic v3.1".into(),
            variant_note: "Unsloth Dynamic v3.1 GGUFs. UD-Q4_K_XL is a near-lossless conversion of Meta's INT4 QAT checkpoint. Compatible with AtomicChat's Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf via --lora.".into(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: muse_std,
        },
        uncensored: CatalogVariant {
            repo: "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF".into(),
            publisher: "AtomicChat".into(),
            variant_label: "No Refusals / Uncensored (Baked)".into(),
            variant_note: "AtomicChat uncensored GGUFs with rank-1 refusal-direction edit baked in at strength 1.0. (AtomicChat's separate Uncensored-LoRA.gguf is for standard/Unsloth GGUFs — do not stack on baked files.)".into(),
            is_uncensored: true,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: muse_unc,
        },
    };

    // 4b. Loyal-Puli-1.5-30B (LoyalAI GGUF — Muse Glimmer 1.5 architecture)
    let loyal_puli_quants = vec![
        make_single_quant(
            "Loyal-Puli-1.5-30B-Q4_K_M",
            "Q4_K_M",
            "Loyal-Puli-1.5-30B-Q4_K_M.gguf",
            16_935_315_872,
            Some(true),
        ),
        make_single_quant(
            "Loyal-Puli-1.5-30B-Q5_K_M",
            "Q5_K_M",
            "Loyal-Puli-1.5-30B-Q5_K_M.gguf",
            19_811_399_904,
            Some(false),
        ),
        make_single_quant(
            "Loyal-Puli-1.5-30B-Q6_K",
            "Q6_K",
            "Loyal-Puli-1.5-30B-Q6_K.gguf",
            22_867_239_392,
            Some(false),
        ),
        make_single_quant(
            "Loyal-Puli-1.5-30B-Q8_0",
            "Q8_0",
            "Loyal-Puli-1.5-30B-Q8_0.gguf",
            29_612_982_240,
            Some(false),
        ),
    ];

    let loyal_puli = CatalogFamily {
        id: "loyal-puli-1.5-30b".into(),
        name: "Loyal-Puli-1.5-30B".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: false,
        architecture: "muse_glimmer".into(),
        arch_summary: "Muse Glimmer 1.5 dense Transformer (52 layers: 39 SWA + 13 full)".into(),
        params_summary: "27.9B text params (dense · ternary native 6.95 GB checkpoint available)".into(),
        native_context: 131_072,
        native_context_label: "128K tokens (131,072)".into(),
        default_ctx_size: 131_072,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 13.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Runs at full Muse Glimmer 1.5 speed on 2× P100 via Scream-P100 engine-mg + DFlash 2 (load-time Q6_K->Q4_K). Native 6.9 GB ternary checkpoint fits 100% on 1× P100 via mg-puli.".into(),
        thinking_summary: "Yes (low / medium / high / xhigh · default xhigh)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "Apache 2.0".into(),
        recommended_engines: "Scream-P100 (2× P100: engine-mg + DFlash 2 Q4_K_M; 1× P100: mg-puli 6.9 GB ternary), ik_llama.cpp".into(),
        summary: "LoyalAI's compressed Muse Glimmer 1.5 30B model. Runs identically to Muse Glimmer 1.5 on 2× P100 (479.1 pp / 95–131 tg) and fits on a single 16 GB P100 in native ternary form (74.3 pp / 14.0 tg).".into(),
        standard: CatalogVariant {
            repo: "LoyalAI/Loyal-Puli-1.5-30B-GGUF".into(),
            publisher: "LoyalAI".into(),
            variant_label: "Official LoyalAI GGUF".into(),
            variant_note: "Official GGUF releases (Q4_K_M recommended on 2× P100 with Scream-P100 engine-mg + DFlash 2). For 1× P100 native ternary (7.71 GiB VRAM), download LoyalAI/Loyal-Puli-1.5-30B into ~/Models/SCREAM/.".into(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: loyal_puli_quants,
        },
        uncensored: CatalogVariant {
            repo: String::new(),
            publisher: String::new(),
            variant_label: String::new(),
            variant_note: String::new(),
            is_uncensored: false,
            is_base_model: false,
            companion_loras: Vec::new(),
            quants: Vec::new(),
        },
    };

    // 5. Nemotron-Labs-Cascade-3-30B-A3B (NetProjects GGUF)
    let mut cascade3_quants = vec![
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0",
            "LayerFit-Q2_0",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf",
            9_715_461_248,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_M",
            "LayerFit-Q2_0_M",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_M.gguf",
            13_846_293_632,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_L",
            "LayerFit-Q2_0_L",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_L.gguf",
            16_001_510_528,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL",
            "IQ4_NL",
            "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf",
            17_977_126_016,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-IQ4_NL",
            "LayerFit-IQ4_NL",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-IQ4_NL.gguf",
            17_977_126_016,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q4_K_XL",
            "LayerFit-Q4_K_XL",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q4_K_XL.gguf",
            22_833_954_944,
            Some(false),
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_XL",
            "Q4_K_XL",
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_XL.gguf",
            22_833_954_944,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M",
            "Q4_K_M",
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
            24_515_137_664,
            Some(true),
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-Q5_K_M",
            "Q5_K_M",
            "Nemotron-Labs-Cascade-3-30B-A3B-Q5_K_M.gguf",
            26_040_169_088,
            None,
        ),
        make_single_quant(
            "Nemotron-Labs-Cascade-3-30B-A3B-Q8_0",
            "Q8_0",
            "Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf",
            33_585_503_360,
            None,
        ),
    ];
    cascade3_quants.sort_by_key(|q| q.vram_bytes);

    let cascade3_var = CatalogVariant {
        repo: "netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF".into(),
        publisher: "netprojects".into(),
        variant_label: "NetProjects GGUF (Standard & LayerFit)".into(),
        variant_note: "NetProjects imatrix & LayerFit GGUFs. Q4_K_M (24.5 GB) and LayerFit-Q4_K_XL (22.8 GB, lower KL) both fit fully in 2× Tesla P100 16 GB VRAM on PXA v5.1.0.".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: cascade3_quants,
    };

    let cascade3 = CatalogFamily {
        id: "nemotron-labs-cascade-3-30b-a3b".into(),
        name: "Nemotron-Labs-Cascade-3-30B-A3B".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: false,
        architecture: "nemotron_h_moe".into(),
        arch_summary: "Hybrid Mamba-2 + MoE Transformer (52 layers: 23 Mamba-2, 23 MoE, 6 attn)".into(),
        params_summary: "30B total / ~3B active (128 experts, 6 active)".into(),
        native_context: 1_048_576,
        native_context_label: "1M tokens (1,048,576)".into(),
        default_ctx_size: 65_536,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 6.0,
        compute_mib_per_1k: 4.0,
        has_ngram_streaming: false,
        ngram_note: "Single-file Mamba-2 + MoE hybrid with tiny KV cache (~6 MiB/1K @ FP16 across 6 attention layers).".into(),
        thinking_summary: "Yes (reasoning toggle via <think>)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "NVIDIA Open Model License (openmdw-1.1)".into(),
        recommended_engines: "PXA (recommended), llama.cpp".into(),
        summary: "NVIDIA's 30B/3B-active hybrid Mamba-2 + MoE model built for agentic coding, tool use, and reasoning with 1M context.".into(),
        standard: cascade3_var.clone(),
        uncensored: cascade3_var,
    };

    // 6. NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano Preview, Unsloth Dynamic v3.1)
    let mut nemochonk_quants = vec![
        make_single_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS",
            "UD-IQ2_XXS",
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
            26_760_020_512,
            None,
        ),
        make_single_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL",
            "UD-Q2_K_XL",
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
            38_325_811_744,
            Some(true),
        ),
        make_single_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS",
            "UD-IQ3_XXS",
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf",
            41_400_149_536,
            None,
        ),
        make_single_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL",
            "UD-Q3_K_XL",
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
            49_906_151_968,
            None,
        ),
        make_split_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL",
            "UD-Q4_K_XL",
            vec![
                (
                    "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                    49_524_185_280,
                    false,
                ),
                (
                    "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf",
                    3_858_659_584,
                    false,
                ),
            ],
            None,
        ),
        make_split_quant(
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL",
            "UD-Q8_K_XL",
            vec![
                (
                    "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                    49_963_182_176,
                    false,
                ),
                (
                    "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf",
                    8_061_577_568,
                    false,
                ),
            ],
            None,
        ),
    ];
    nemochonk_quants.sort_by_key(|q| q.vram_bytes);

    let nemochonk_var = CatalogVariant {
        repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF".into(),
        publisher: "unsloth".into(),
        variant_label: "Unsloth Dynamic v3.1".into(),
        variant_note: "Unsloth Dynamic v3.1 GGUFs. UD-IQ2_XXS (26.8 GB) fits fully in 2× P100 32 GiB VRAM; UD-Q2_K_XL (38.3 GB) partially offloads to host RAM. Needs llama.cpp b8cf501a3+ (PXA v5.1.0 does not yet support nemochonk).".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: nemochonk_quants,
    };

    let nemochonk = CatalogFamily {
        id: "nemochonk-nano-95b-a7b".into(),
        name: "NemoChonk-Nano-95B-A7B-Preview".into(),
        category: EngineCategory::Llm,
        category_key: "llm".into(),
        target_engine: None,
        has_uncensored_variant: false,
        architecture: "nemochonk".into(),
        arch_summary: "Hybrid GDP + MQA MoE Transformer (512 experts, 3 hyper-connection streams, multimodal)".into(),
        params_summary: "95.2B total / 6.7B active (512 experts · text + vision)".into(),
        native_context: 1_048_576,
        native_context_label: "1M tokens (1,048,576)".into(),
        default_ctx_size: 65_536,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 13.0,
        compute_mib_per_1k: 6.0,
        has_ngram_streaming: false,
        ngram_note: "Unsloth Dynamic v3.1 GGUF (~13 MiB/1K KV+indexer @ FP16). Requires llama.cpp b8cf501a3+ (PXA v5.1.0 lacks nemochonk; Scream-P100 engine-m5n requires ggml-org MXFP4 + ~52 GB RAM).".into(),
        thinking_summary: "Yes (low / high / max · default high)".into(),
        looping_summary: "No".into(),
        tool_calling: true,
        license: "Mistral 5 Ecosystem Open-Weight License".into(),
        recommended_engines: "ik_llama.cpp (recommended for P100 & CPU), llama.cpp".into(),
        summary: "Mistral 5 Nano Preview (NemoChonk 95B/6.7B active MoE) jointly pretrained with NVIDIA — frontier coding, agentic tool use, vision, and 1M context.".into(),
        standard: nemochonk_var.clone(),
        uncensored: nemochonk_var,
    };

    // ── STT: Whisper.cpp (official ggerganov/whisper.cpp) ──────────────────
    let make_audio_quant = |model_id: &str,
                            quant_id: &str,
                            tag: &str,
                            files: Vec<CatalogFile>,
                            recommended: bool,
                            size_note: Option<&str>|
     -> CatalogQuant {
        let total: u64 = files.iter().map(|f| f.size_bytes).sum();
        let size_label = size_note.map_or_else(
            || format_gb(total),
            |n| format!("{} ({n})", format_gb(total)),
        );
        CatalogQuant {
            quant_id: quant_id.to_string(),
            model_id: model_id.to_string(),
            quality_tag: tag.to_string(),
            vram_bytes: total,
            nvme_bytes: 0,
            total_bytes: total,
            size_label,
            files,
            recommended,
        }
    };
    let cf = |repo_path: &str,
              size_bytes: u64,
              dest_rel: Option<&str>,
              repo_override: Option<&str>| CatalogFile {
        repo_path: repo_path.to_string(),
        filename: repo_path
            .rsplit('/')
            .next()
            .unwrap_or(repo_path)
            .to_string(),
        size_bytes,
        is_ngram_table: false,
        repo_override: repo_override.map(str::to_string),
        dest_rel: dest_rel.map(str::to_string),
    };

    let whisper_en_var = CatalogVariant {
        repo: "ggerganov/whisper.cpp".into(),
        publisher: "ggerganov".into(),
        variant_label: "Official whisper.cpp (English)".into(),
        variant_note: "Official GGML English-only Whisper checkpoints (faster & slightly higher accuracy on English).".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: vec![
            make_audio_quant("ggml-tiny.en-q5_1", "tiny.en · Q5_1", "Ultra-Fast", vec![cf("ggml-tiny.en-q5_1.bin", 32_166_155, None, None)], false, None),
            make_audio_quant("ggml-tiny.en-q8_0", "tiny.en · Q8_0", "Fast", vec![cf("ggml-tiny.en-q8_0.bin", 43_550_795, None, None)], false, None),
            make_audio_quant("ggml-tiny.en", "tiny.en · F16", "Fast", vec![cf("ggml-tiny.en.bin", 77_704_715, None, None)], false, None),
            make_audio_quant("ggml-base.en-q5_1", "base.en · Q5_1", "Compact", vec![cf("ggml-base.en-q5_1.bin", 59_721_011, None, None)], false, None),
            make_audio_quant("ggml-base.en-q8_0", "base.en · Q8_0", "Balanced", vec![cf("ggml-base.en-q8_0.bin", 81_781_811, None, None)], false, None),
            make_audio_quant("ggml-base.en", "base.en · F16", "Recommended", vec![cf("ggml-base.en.bin", 147_964_211, None, None)], true, None),
            make_audio_quant("ggml-small.en-q5_1", "small.en · Q5_1", "Balanced", vec![cf("ggml-small.en-q5_1.bin", 190_098_681, None, None)], false, None),
            make_audio_quant("ggml-small.en-q8_0", "small.en · Q8_0", "Accurate", vec![cf("ggml-small.en-q8_0.bin", 264_477_561, None, None)], false, None),
            make_audio_quant("ggml-small.en", "small.en · F16", "Accurate", vec![cf("ggml-small.en.bin", 487_614_201, None, None)], false, None),
            make_audio_quant("ggml-medium.en-q5_0", "medium.en · Q5_0", "High", vec![cf("ggml-medium.en-q5_0.bin", 539_225_533, None, None)], false, None),
            make_audio_quant("ggml-medium.en-q8_0", "medium.en · Q8_0", "High", vec![cf("ggml-medium.en-q8_0.bin", 823_382_461, None, None)], false, None),
            make_audio_quant("ggml-medium.en", "medium.en · F16", "Studio", vec![cf("ggml-medium.en.bin", 1_533_774_781, None, None)], false, None),
        ],
    };
    let whisper_en = CatalogFamily {
        id: "whisper-en".into(),
        name: "Whisper.cpp (English)".into(),
        category: EngineCategory::Stt,
        category_key: "stt".into(),
        target_engine: Some(EngineKind::Whisper),
        has_uncensored_variant: false,
        architecture: "whisper".into(),
        arch_summary: "Encoder-Decoder Speech Transformer (English)".into(),
        params_summary: "39M – 769M (tiny → medium)".into(),
        native_context: 30_000,
        native_context_label: "30s audio chunks".into(),
        default_ctx_size: 30_000,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 0.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Single .bin file saved to ~/cobalt-server/models/whisper/.".into(),
        thinking_summary: "No".into(),
        looping_summary: "No".into(),
        tool_calling: false,
        license: "MIT".into(),
        recommended_engines: "whisper.cpp".into(),
        summary: "Fast English speech-to-text checkpoints from official ggerganov/whisper.cpp."
            .into(),
        standard: whisper_en_var.clone(),
        uncensored: whisper_en_var,
    };

    let whisper_multi_var = CatalogVariant {
        repo: "ggerganov/whisper.cpp".into(),
        publisher: "ggerganov".into(),
        variant_label: "Official whisper.cpp (99 Languages)".into(),
        variant_note:
            "Multilingual Whisper checkpoints including Large-v3-Turbo (best speed/accuracy)."
                .into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: vec![
            make_audio_quant(
                "ggml-tiny-q5_1",
                "tiny · Q5_1",
                "Ultra-Fast",
                vec![cf("ggml-tiny-q5_1.bin", 32_152_673, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-tiny-q8_0",
                "tiny · Q8_0",
                "Fast",
                vec![cf("ggml-tiny-q8_0.bin", 43_537_433, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-tiny",
                "tiny · F16",
                "Fast",
                vec![cf("ggml-tiny.bin", 77_691_713, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-base-q5_1",
                "base · Q5_1",
                "Compact",
                vec![cf("ggml-base-q5_1.bin", 59_707_625, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-base-q8_0",
                "base · Q8_0",
                "Balanced",
                vec![cf("ggml-base-q8_0.bin", 81_768_585, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-base",
                "base · F16",
                "Balanced",
                vec![cf("ggml-base.bin", 147_951_465, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-small-q5_1",
                "small · Q5_1",
                "Balanced",
                vec![cf("ggml-small-q5_1.bin", 190_085_487, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-small-q8_0",
                "small · Q8_0",
                "Accurate",
                vec![cf("ggml-small-q8_0.bin", 264_464_607, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-small",
                "small · F16",
                "Accurate",
                vec![cf("ggml-small.bin", 487_601_967, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-medium-q5_0",
                "medium · Q5_0",
                "High",
                vec![cf("ggml-medium-q5_0.bin", 539_212_467, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-medium-q8_0",
                "medium · Q8_0",
                "High",
                vec![cf("ggml-medium-q8_0.bin", 823_369_779, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-medium",
                "medium · F16",
                "High",
                vec![cf("ggml-medium.bin", 1_533_763_059, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-large-v3-turbo-q5_0",
                "large-v3-turbo · Q5_0",
                "Fast + High",
                vec![cf("ggml-large-v3-turbo-q5_0.bin", 574_041_195, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-large-v3-turbo-q8_0",
                "large-v3-turbo · Q8_0",
                "Recommended",
                vec![cf("ggml-large-v3-turbo-q8_0.bin", 874_188_075, None, None)],
                true,
                None,
            ),
            make_audio_quant(
                "ggml-large-v3-turbo",
                "large-v3-turbo · F16",
                "Very High",
                vec![cf("ggml-large-v3-turbo.bin", 1_624_555_275, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-large-v3-q5_0",
                "large-v3 · Q5_0",
                "Max Acc",
                vec![cf("ggml-large-v3-q5_0.bin", 1_081_140_203, None, None)],
                false,
                None,
            ),
            make_audio_quant(
                "ggml-large-v3",
                "large-v3 · F16",
                "Studio",
                vec![cf("ggml-large-v3.bin", 3_095_033_483, None, None)],
                false,
                None,
            ),
        ],
    };
    let whisper_multi = CatalogFamily {
        id: "whisper-multi".into(),
        name: "Whisper.cpp (Multilingual)".into(),
        category: EngineCategory::Stt,
        category_key: "stt".into(),
        target_engine: Some(EngineKind::Whisper),
        has_uncensored_variant: false,
        architecture: "whisper".into(),
        arch_summary: "Encoder-Decoder Speech Transformer (99 languages)".into(),
        params_summary: "39M – 1.55B (tiny → large-v3)".into(),
        native_context: 30_000,
        native_context_label: "30s audio chunks".into(),
        default_ctx_size: 30_000,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 0.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Single .bin file saved to ~/cobalt-server/models/whisper/.".into(),
        thinking_summary: "No".into(),
        looping_summary: "No".into(),
        tool_calling: false,
        license: "MIT".into(),
        recommended_engines: "whisper.cpp".into(),
        summary: "99-language Whisper STT including Large-v3-Turbo and Large-v3.".into(),
        standard: whisper_multi_var.clone(),
        uncensored: whisper_multi_var,
    };

    // ── TTS: audio.cpp (official audio-cpp/audio.cpp-gguf) & Higgs Audio v2 ─
    let pocket_voices: &[(&str, u64)] = &[
        ("alba.safetensors", 6_194_424),
        ("anna.safetensors", 7_816_440),
        ("azelma.safetensors", 7_963_896),
        ("bill_boerst.safetensors", 6_735_096),
        ("caro_davy.safetensors", 5_260_536),
        ("charles.safetensors", 6_194_424),
        ("cosette.safetensors", 6_194_424),
        ("eponine.safetensors", 6_931_704),
        ("estelle.safetensors", 8_258_808),
        ("eve.safetensors", 6_538_488),
        ("fantine.safetensors", 6_538_488),
        ("george.safetensors", 6_243_576),
        ("giovanni.safetensors", 4_621_552),
        ("jane.safetensors", 7_374_072),
        ("javert.safetensors", 6_194_424),
        ("jean.safetensors", 6_194_424),
        ("juergen.safetensors", 6_243_576),
        ("lola.safetensors", 5_948_664),
        ("marius.safetensors", 6_194_424),
        ("mary.safetensors", 6_194_424),
        ("michael.safetensors", 7_275_768),
        ("paul.safetensors", 6_980_856),
        ("peter_yearsley.safetensors", 3_736_816),
        ("rafael.safetensors", 6_194_424),
        ("stuart_bell.safetensors", 5_260_536),
        ("vera.safetensors", 6_735_096),
    ];
    let build_pocket_files = |gguf_name: &str, gguf_sz: u64| -> Vec<CatalogFile> {
        let mut out = vec![cf(
            &format!("PocketTTS-GGUF/english/{gguf_name}"),
            gguf_sz,
            Some(&format!("PocketTTS-English/{gguf_name}")),
            None,
        )];
        for &(vname, vsz) in pocket_voices {
            out.push(cf(
                &format!("PocketTTS-GGUF/english/embeddings/{vname}"),
                vsz,
                Some(&format!("PocketTTS-English/embeddings/{vname}")),
                None,
            ));
        }
        out
    };
    let pocket_var = CatalogVariant {
        repo: "audio-cpp/audio.cpp-gguf".into(),
        publisher: "audio-cpp".into(),
        variant_label: "Kyutai PocketTTS · English (+26 voices)".into(),
        variant_note: "Ultra-fast ~100M streaming TTS (~25 ms TTFA on P100) with 26 built-in voice embeddings.".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: vec![
            make_audio_quant("PocketTTS-English", "Q8_0", "Recommended", build_pocket_files("pocket-tts-english-q8_0.gguf", 127_867_968), true, Some("incl. 26 voices")),
            make_audio_quant("PocketTTS-English", "BF16", "Full Precision", build_pocket_files("pocket-tts-english-bf16.gguf", 219_107_328), false, Some("incl. 26 voices")),
        ],
    };
    let pocket_tts = CatalogFamily {
        id: "pocket-tts-english".into(),
        name: "PocketTTS (English)".into(),
        category: EngineCategory::Tts,
        category_key: "tts".into(),
        target_engine: Some(EngineKind::AudioCpp),
        has_uncensored_variant: false,
        architecture: "pocket_tts".into(),
        arch_summary: "Streaming Flow-Matching TTS + Voice Cloning".into(),
        params_summary: "100M (26 built-in voices)".into(),
        native_context: 0,
        native_context_label: "Streaming".into(),
        default_ctx_size: 4096,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 0.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Saved to ~/cobalt-server/models/audiocpp/PocketTTS-English/.".into(),
        thinking_summary: "No".into(),
        looping_summary: "No".into(),
        tool_calling: false,
        license: "CC-BY-4.0".into(),
        recommended_engines: "audio.cpp".into(),
        summary: "Tiny, ultra-low-latency streaming English TTS with 26 packaged voices.".into(),
        standard: pocket_var.clone(),
        uncensored: pocket_var,
    };

    let qwen3_tts_var = CatalogVariant {
        repo: "audio-cpp/audio.cpp-gguf".into(),
        publisher: "audio-cpp".into(),
        variant_label: "Qwen3-TTS-12Hz (official GGUF)".into(),
        variant_note: "High-quality multilingual TTS: CustomVoice (built-in speakers), Base (voice cloning), VoiceDesign (prompted voices).".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: vec![
            make_audio_quant("Qwen3-TTS-12Hz-0.6B-Base", "0.6B-Base · Q8_0", "Compact Clone", vec![cf("Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf", 1_991_217_728, Some("Qwen3-TTS-12Hz-0.6B-Base/qwen3-tts-12hz-0.6b-base-q8_0.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-0.6B-Base", "0.6B-Base · BF16", "Full Precision", vec![cf("Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf", 2_516_161_088, Some("Qwen3-TTS-12Hz-0.6B-Base/qwen3-tts-12hz-0.6b-base-bf16.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-Base", "1.7B-Base · Q8_0", "Voice Clone", vec![cf("Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf", 2_695_186_240, Some("Qwen3-TTS-12Hz-1.7B-Base/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-Base", "1.7B-Base · BF16", "Full Precision", vec![cf("Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf", 4_203_169_600, Some("Qwen3-TTS-12Hz-1.7B-Base/qwen3-tts-12hz-1.7b-base-bf16.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-CustomVoice", "1.7B-Custom · Q8_0", "Recommended", vec![cf("Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf", 2_817_055_200, Some("Qwen3-TTS-12Hz-1.7B-CustomVoice/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"), None)], true, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-CustomVoice", "1.7B-Custom · BF16", "Full Precision", vec![cf("Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf", 4_179_155_488, Some("Qwen3-TTS-12Hz-1.7B-CustomVoice/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-VoiceDesign", "1.7B-Design · Q8_0", "Prompt Voice", vec![cf("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf", 2_817_000_064, Some("Qwen3-TTS-12Hz-1.7B-VoiceDesign/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf"), None)], false, None),
            make_audio_quant("Qwen3-TTS-12Hz-1.7B-VoiceDesign", "1.7B-Design · BF16", "Full Precision", vec![cf("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf", 4_179_100_352, Some("Qwen3-TTS-12Hz-1.7B-VoiceDesign/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf"), None)], false, None),
        ],
    };
    let qwen3_tts = CatalogFamily {
        id: "qwen3-tts-12hz".into(),
        name: "Qwen3-TTS-12Hz".into(),
        category: EngineCategory::Tts,
        category_key: "tts".into(),
        target_engine: Some(EngineKind::AudioCpp),
        has_uncensored_variant: false,
        architecture: "qwen3_tts".into(),
        arch_summary: "12Hz Neural Codec Autoregressive TTS".into(),
        params_summary: "0.6B – 1.7B (multilingual)".into(),
        native_context: 0,
        native_context_label: "Streaming".into(),
        default_ctx_size: 4096,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 0.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Saved to ~/cobalt-server/models/audiocpp/Qwen3-TTS-12Hz-*/.".into(),
        thinking_summary: "No".into(),
        looping_summary: "No".into(),
        tool_calling: false,
        license: "Apache 2.0".into(),
        recommended_engines: "audio.cpp".into(),
        summary: "Expressive Qwen3-TTS GGUFs (CustomVoice, Base cloning, and VoiceDesign).".into(),
        standard: qwen3_tts_var.clone(),
        uncensored: qwen3_tts_var,
    };

    let higgs_files = vec![
        cf(
            "config.json",
            1_096,
            Some("higgs-audio-v2-generation-3B-base/config.json"),
            None,
        ),
        cf(
            "generation_config.json",
            351,
            Some("higgs-audio-v2-generation-3B-base/generation_config.json"),
            None,
        ),
        cf(
            "model.safetensors",
            11_542_613_696,
            Some("higgs-audio-v2-generation-3B-base/model.safetensors"),
            None,
        ),
        cf(
            "processor_config.json",
            682,
            Some("higgs-audio-v2-generation-3B-base/processor_config.json"),
            None,
        ),
        cf(
            "special_tokens_map.json",
            301,
            Some("higgs-audio-v2-generation-3B-base/special_tokens_map.json"),
            None,
        ),
        cf(
            "tokenizer.json",
            17_209_675,
            Some("higgs-audio-v2-generation-3B-base/tokenizer.json"),
            None,
        ),
        cf(
            "tokenizer_config.json",
            405,
            Some("higgs-audio-v2-generation-3B-base/tokenizer_config.json"),
            None,
        ),
        // Auto-paired BosonAI audio tokenizer
        cf(
            "config.json",
            2_531,
            Some("higgs-audio-v2-tokenizer/config.json"),
            Some("bosonai/higgs-audio-v2-tokenizer"),
        ),
        cf(
            "model.safetensors",
            805_665_628,
            Some("higgs-audio-v2-tokenizer/model.safetensors"),
            Some("bosonai/higgs-audio-v2-tokenizer"),
        ),
        cf(
            "preprocessor_config.json",
            206,
            Some("higgs-audio-v2-tokenizer/preprocessor_config.json"),
            Some("bosonai/higgs-audio-v2-tokenizer"),
        ),
    ];
    let higgs_var = CatalogVariant {
        repo: "bosonai/higgs-audio-v2-generation-3B-base".into(),
        publisher: "bosonai".into(),
        variant_label: "Official BosonAI (+Tokenizer)".into(),
        variant_note: "3B expressive TTS & zero-shot voice cloning. Auto-downloads paired bosonai/higgs-audio-v2-tokenizer.".into(),
        is_uncensored: false,
        is_base_model: false,
        companion_loras: Vec::new(),
        quants: vec![
            make_audio_quant("higgs-audio-v2-generation-3B-base", "3B · Safetensors", "Recommended", higgs_files, true, Some("incl. tokenizer")),
        ],
    };
    let higgs_tts = CatalogFamily {
        id: "higgs-audio-v2".into(),
        name: "Higgs Audio v2".into(),
        category: EngineCategory::Tts,
        category_key: "tts".into(),
        target_engine: Some(EngineKind::Higgs),
        has_uncensored_variant: false,
        architecture: "higgs_audio_v2".into(),
        arch_summary: "Expressive Multimodal Audio LLM + Tokenizer".into(),
        params_summary: "3B + 768 MB tokenizer".into(),
        native_context: 0,
        native_context_label: "Expressive".into(),
        default_ctx_size: 4096,
        default_kv_cache: KvCacheType::Fp16,
        kv_mib_per_1k_fp16: 0.0,
        compute_mib_per_1k: 0.0,
        has_ngram_streaming: false,
        ngram_note: "Saved to ~/cobalt-server/models/higgs/ (model + tokenizer).".into(),
        thinking_summary: "No".into(),
        looping_summary: "No".into(),
        tool_calling: false,
        license: "Apache 2.0".into(),
        recommended_engines: "Higgs Audio v2".into(),
        summary: "BosonAI 3B expressive TTS & voice cloning with paired audio tokenizer.".into(),
        standard: higgs_var.clone(),
        uncensored: higgs_var,
    };

    vec![
        qwen4,
        lfm3,
        inkling,
        muse_glimmer,
        loyal_puli,
        cascade3,
        nemochonk,
        whisper_en,
        whisper_multi,
        pocket_tts,
        qwen3_tts,
        higgs_tts,
    ]
}

pub(crate) fn estimate_quant_memory(
    family: &CatalogFamily,
    quant: &CatalogQuant,
    ctx_size: u32,
    kv_cache: KvCacheType,
    kv_offload_ram: bool,
    metrics: &SystemMetrics,
) -> QuantMemEstimate {
    let total_vram_mib: u64 = metrics.gpus.iter().map(|g| g.vram_total_mib).sum();
    let gpu_count = metrics.gpus.len() as u64;
    let overhead_mib = gpu_count.saturating_mul(768);
    let usable_vram_mib = total_vram_mib.saturating_sub(overhead_mib);

    let weights_vram_mib = quant.vram_bytes.div_ceil(MIB_BYTES);
    let nvme_streamed_mib = quant.nvme_bytes.div_ceil(MIB_BYTES);

    let k = f64::from(ctx_size.min(family.native_context)) / 1024.0;
    let kv_per_1k = family.kv_mib_per_1k_fp16 * kv_cache.bytes_ratio();
    let kv_cache_mib = ceil_nonneg_u64(k * kv_per_1k);
    let compute_mib = ceil_nonneg_u64(k * family.compute_mib_per_1k);

    let (gpu_vram_needed_mib, host_ram_needed_mib) = if kv_offload_ram {
        (weights_vram_mib.saturating_add(compute_mib), kv_cache_mib)
    } else {
        (
            weights_vram_mib
                .saturating_add(kv_cache_mib)
                .saturating_add(compute_mib),
            0,
        )
    };

    let mut max_ctx_in_vram = 0u32;
    let per_1k_vram = kv_per_1k + family.compute_mib_per_1k;
    for &stop in CTX_STOPS {
        if stop > family.native_context {
            break;
        }
        let need = weights_vram_mib
            .saturating_add(ceil_nonneg_u64((f64::from(stop) / 1024.0) * per_1k_vram));
        if total_vram_mib > 0 && need <= usable_vram_mib {
            max_ctx_in_vram = stop;
        }
    }

    let (fit, fit_label) = if total_vram_mib == 0 {
        if weights_vram_mib + kv_cache_mib + compute_mib <= metrics.ram_total_mib {
            ("kv_ram", "CPU / RAM".to_string())
        } else {
            ("tight_oom", "Exceeds RAM".to_string())
        }
    } else if gpu_vram_needed_mib <= usable_vram_mib {
        if kv_offload_ram {
            ("kv_ram", "KV→RAM".to_string())
        } else {
            ("fits_vram", "Fits VRAM".to_string())
        }
    } else if weights_vram_mib + compute_mib <= usable_vram_mib {
        ("kv_ram", "Enable KV→RAM".to_string())
    } else {
        ("tight_oom", "Exceeds VRAM".to_string())
    };

    QuantMemEstimate {
        ctx_size: ctx_size.min(family.native_context),
        kv_cache,
        kv_offload_ram,
        weights_vram_mib,
        kv_cache_mib,
        compute_mib,
        nvme_streamed_mib,
        total_vram_needed_mib: gpu_vram_needed_mib,
        total_ram_needed_mib: host_ram_needed_mib,
        usable_vram_mib,
        system_ram_total_mib: metrics.ram_total_mib,
        max_ctx_in_vram,
        fit: fit.to_string(),
        fit_label,
    }
}

/// Check if a catalog quant appears to already be installed locally.
pub(crate) fn is_quant_installed(cfg: &CobaltServerConfig, model_id: &str) -> bool {
    if let Some(saved) = cfg.models.get(model_id) {
        if saved.model_file.exists() {
            return true;
        }
    }
    let mut llm_cfg = cfg.clone();
    if !llm_cfg.engine.is_llm() {
        llm_cfg.engine = EngineKind::Pxa;
        llm_cfg.models_dir = default_models_dir_for_engine(EngineKind::Pxa);
    }
    let lower_id = model_id.to_ascii_lowercase();
    for root in llm_cfg.search_dirs() {
        let folder = root.join(model_id);
        if folder.is_dir() && has_any_gguf(&folder) {
            return true;
        }
        let file = root.join(format!("{model_id}.gguf"));
        if file.is_file() {
            return true;
        }
        if let Ok(rd) = std::fs::read_dir(&root) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let sub_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if sub_name == lower_id && has_any_gguf(&p) {
                        return true;
                    }
                    if matches!(sub_name.as_str(), "both" | "pxa" | "llama" | "ik_llama") {
                        if p.join(model_id).is_dir() && has_any_gguf(&p.join(model_id)) {
                            return true;
                        }
                        if p.join(format!("{model_id}.gguf")).is_file() {
                            return true;
                        }
                    }
                } else if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    if stem.eq_ignore_ascii_case(model_id)
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn has_any_gguf(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
        })
    })
}

pub(crate) fn download_root_for(
    cfg: &CobaltServerConfig,
    category: EngineCategory,
    target_engine: Option<EngineKind>,
) -> PathBuf {
    if let Some(eng) = target_engine {
        if cfg.engine == eng {
            return cfg.models_dir.clone();
        }
        return default_models_dir_for_engine(eng);
    }
    if cfg.engine.category() == category {
        cfg.models_dir.clone()
    } else {
        match category {
            EngineCategory::Llm => default_models_dir_for_engine(EngineKind::Pxa),
            EngineCategory::Stt => default_models_dir_for_engine(EngineKind::Whisper),
            EngineCategory::Tts => default_models_dir_for_engine(EngineKind::AudioCpp),
            EngineCategory::Image => default_models_dir_for_engine(EngineKind::ComfyUi),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DownloadProgress {
    pub active: bool,
    pub family_id: String,
    pub family_name: String,
    pub quant_id: String,
    pub model_id: String,
    pub is_uncensored: bool,
    pub current_file: String,
    pub file_index: usize,
    pub file_count: usize,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub speed_bps: f64,
    pub eta_secs: Option<u64>,
    pub percent: f32,
    pub status: String, // "downloading" | "done" | "cancelled" | "error"
    pub message: String,
    pub started_at_ms: u64,
    pub finished_model_id: Option<String>,
}

pub(crate) struct DownloadManager {
    catalog: RwLock<Vec<CatalogFamily>>,
    progress: RwLock<Option<DownloadProgress>>,
    cancel_flag: RwLock<Option<Arc<AtomicBool>>>,
    client: reqwest::Client,
}

impl DownloadManager {
    pub(crate) fn new() -> Self {
        let client = reqwest::Client::builder()
            .user_agent("cobalt-server/0.1")
            .connect_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            catalog: RwLock::new(default_catalog()),
            progress: RwLock::new(None),
            cancel_flag: RwLock::new(None),
            client,
        }
    }

    pub(crate) fn catalog(&self) -> Vec<CatalogFamily> {
        self.catalog.read().clone()
    }

    pub(crate) fn get_family(&self, family_id: &str) -> Option<CatalogFamily> {
        self.catalog
            .read()
            .iter()
            .find(|f| f.id == family_id)
            .cloned()
    }

    pub(crate) fn progress(&self) -> Option<DownloadProgress> {
        self.progress.read().clone()
    }

    pub(crate) fn is_active(&self) -> bool {
        self.progress.read().as_ref().is_some_and(|p| p.active)
    }

    pub(crate) fn cancel(&self) {
        if let Some(flag) = self.cancel_flag.read().as_ref() {
            flag.store(true, Ordering::SeqCst);
        }
    }

    pub(crate) fn clear_finished(&self) {
        let mut p = self.progress.write();
        if p.as_ref().is_some_and(|d| !d.active) {
            *p = None;
        }
    }

    /// Fetch the latest quant listing for a family variant directly from the Hugging Face API.
    pub(crate) async fn refresh_variant_from_hf(
        &self,
        family_id: &str,
        uncensored: bool,
    ) -> Result<usize> {
        let fam_info = self
            .catalog
            .read()
            .iter()
            .find(|f| f.id == family_id)
            .map(|fam| {
                if fam.category == EngineCategory::Llm {
                    Ok((
                        fam.variant(uncensored).repo.clone(),
                        fam.has_ngram_streaming,
                    ))
                } else {
                    Err(fam.standard.quants.len())
                }
            })
            .context("Unknown model family")?;
        let (repo, has_ngram) = match fam_info {
            Ok(v) => v,
            Err(len) => return Ok(len),
        };

        let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
        let resp = self.client.get(&url).send().await?.error_for_status()?;
        let items: Vec<serde_json::Value> = resp.json().await?;
        let grouped = group_hf_gguf_files(items);

        if grouped.is_empty() {
            bail!("No GGUF files found in {repo}");
        }

        let mut quants = Vec::new();
        for (model_id, mut files) in grouped {
            files.sort_by(|a, b| a.0.cmp(&b.0));
            let n = files.len();
            let quant_id = extract_quant_suffix(&model_id);
            let mapped: Vec<(&str, u64, bool)> = files
                .iter()
                .enumerate()
                .map(|(i, (p, sz))| {
                    let is_ng = has_ngram && n >= 2 && i + 1 == n;
                    (p.as_str(), *sz, is_ng)
                })
                .collect();
            let mut q = make_split_quant(&model_id, &quant_id, mapped, None);
            if model_id.contains("Inkling-2-Mini-Base-Q4_K_M") {
                q.recommended = false;
                q.quality_tag = "Balanced".into();
            }
            quants.push(q);
        }
        quants.sort_by_key(|q| q.vram_bytes);
        let count = quants.len();

        let mut cat = self.catalog.write();
        if let Some(fam) = cat.iter_mut().find(|f| f.id == family_id) {
            if uncensored {
                fam.uncensored.quants = quants;
            } else {
                fam.standard.quants = quants;
            }
        }
        drop(cat);
        Ok(count)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pub(crate) download entry point shared by TUI and webapp callers"
    )]
    pub(crate) fn start_download<F>(
        self: &Arc<Self>,
        cfg: &CobaltServerConfig,
        family_id: &str,
        uncensored: bool,
        quant_id: &str,
        ctx_size: u32,
        kv_cache: KvCacheType,
        kv_offload_ram: bool,
        on_complete: F,
    ) -> Result<()>
    where
        F: FnOnce(SavedModelConfig) + Send + 'static,
    {
        if self.is_active() {
            bail!("A download is already in progress. Wait for it to finish or cancel it first.");
        }

        let family = self.get_family(family_id).context("Unknown model family")?;
        let variant = family.variant(uncensored).clone();
        let quant = variant
            .quants
            .iter()
            .find(|q| q.quant_id == quant_id)
            .cloned()
            .context("Unknown quantization")?;

        let dest_root = download_root_for(cfg, family.category, family.target_engine);
        let (jobs, lora_paths, primary_file) =
            build_download_jobs(&family, &variant, &quant, &dest_root)?;

        let total_bytes: u64 = jobs.iter().map(|j| j.size_bytes).sum();
        let file_count = jobs.len();
        let cancel = Arc::new(AtomicBool::new(false));
        *self.cancel_flag.write() = Some(cancel.clone());

        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));

        *self.progress.write() = Some(DownloadProgress {
            active: true,
            family_id: family.id.clone(),
            family_name: family.name.clone(),
            quant_id: quant.quant_id.clone(),
            model_id: quant.model_id.clone(),
            is_uncensored: uncensored,
            current_file: jobs.first().map_or_default(|j| j.label.clone()),
            file_index: 1,
            file_count,
            bytes_downloaded: 0,
            total_bytes,
            speed_bps: 0.0,
            eta_secs: None,
            percent: 0.0,
            status: "downloading".into(),
            message: format!("Starting download of {}...", quant.model_id),
            started_at_ms: now_ms,
            finished_model_id: None,
        });

        let target_ctx = if family.native_context >= 2048 {
            ctx_size.clamp(2048, family.native_context)
        } else {
            ctx_size.max(2048)
        };
        let task = DownloadTaskContext {
            jobs,
            total_bytes,
            cancel,
            primary_file,
            lora_paths,
            target_ctx,
            kv_cache,
            kv_offload_ram,
            is_ngram_folder: family.has_ngram_streaming,
            has_companion_loras: !variant.companion_loras.is_empty(),
            target_engine: family.target_engine,
            model_id: quant.model_id,
        };
        let mgr = Arc::clone(self);
        tokio::spawn(Self::run_download_task(mgr, task, on_complete));

        Ok(())
    }

    async fn run_download_task<F>(mgr: Arc<Self>, task: DownloadTaskContext, on_complete: F)
    where
        F: FnOnce(SavedModelConfig) + Send + 'static,
    {
        let mut transfer = TransferState {
            completed_bytes: 0,
            total_bytes: task.total_bytes,
            samples_bytes: 0,
            last_tick: Instant::now(),
            smooth_speed: 0.0,
        };

        for (idx, job) in task.jobs.iter().enumerate() {
            if task.cancel.load(Ordering::SeqCst) {
                mgr.finish_cancelled(&task.model_id);
                return;
            }
            match mgr
                .download_single_file(job, idx + 1, &task.cancel, &mut transfer)
                .await
            {
                FileDownloadOutcome::Finished => {}
                FileDownloadOutcome::Cancelled => {
                    mgr.finish_cancelled(&task.model_id);
                    return;
                }
                FileDownloadOutcome::Failed(err) => {
                    mgr.finish_error(err);
                    return;
                }
            }
        }

        let saved = SavedModelConfig {
            id: task.model_id.clone(),
            model_file: task.primary_file,
            is_ngram_folder: task.is_ngram_folder,
            engram_table_file: None,
            ngram_storage: NgramStorageMode::Nvme,
            ctx_size: task.target_ctx,
            kv_offload_ram: task.kv_offload_ram,
            kv_cache_type: Some(task.kv_cache),
            n_gpu_layers: "auto".into(),
            engine: task.target_engine,
            reasoning_effort: None,
            loop_count: None,
            extra_args: Vec::new(),
            lora_adapters: task.lora_paths.into_iter().filter(|p| p.exists()).collect(),
            audio_cpu_only: false,
            audio_vram_limit_mib: None,
            audio_ram_limit_mib: None,
            confirmed: true,
        };
        on_complete(saved);

        let mut p = mgr.progress.write();
        if let Some(st) = p.as_mut() {
            st.active = false;
            st.bytes_downloaded = task.total_bytes;
            st.percent = 100.0;
            st.eta_secs = Some(0);
            st.status = "done".into();
            st.finished_model_id = Some(task.model_id.clone());
            st.message = if task.is_ngram_folder && task.has_companion_loras {
                format!(
                    "Downloaded {} — NVMe n-gram streaming & Repair LoRA enabled!",
                    task.model_id
                )
            } else if task.is_ngram_folder {
                format!(
                    "Downloaded {} — NVMe/SSD n-gram streaming enabled!",
                    task.model_id
                )
            } else {
                format!("Downloaded {} — ready to launch!", task.model_id)
            };
        }
        drop(p);
        *mgr.cancel_flag.write() = None;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "cohesive single-file HTTP download/resume state machine"
    )]
    async fn download_single_file(
        &self,
        job: &DownloadJobFile,
        file_index: usize,
        cancel: &AtomicBool,
        transfer: &mut TransferState,
    ) -> FileDownloadOutcome {
        if let Some(parent) = job.dest.parent() {
            if let Err(e) = tokio::fs::create_dir_all(parent).await {
                return FileDownloadOutcome::Failed(format!("Failed to create directory: {e}"));
            }
        }

        // Skip if final file already exists with exact expected size.
        if let Ok(meta) = tokio::fs::metadata(&job.dest).await {
            if meta.is_file() && meta.len() == job.size_bytes && job.size_bytes > 0 {
                transfer.completed_bytes = transfer.completed_bytes.saturating_add(job.size_bytes);
                self.update_progress(
                    file_index,
                    &job.label,
                    transfer.completed_bytes,
                    transfer.total_bytes,
                    transfer.smooth_speed,
                    format!("Already downloaded {}", job.label),
                );
                return FileDownloadOutcome::Finished;
            }
        }

        let part_path = PathBuf::from(format!("{}.part", job.dest.display()));
        let existing_part = tokio::fs::metadata(&part_path)
            .await
            .ok()
            .filter(|m| m.is_file() && m.len() < job.size_bytes)
            .map_or(0, |m| m.len());

        let mut req = self.client.get(&job.url);
        if existing_part > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_part}-"));
        }

        let resp = match req.send().await {
            Ok(r)
                if r.status().is_success()
                    || r.status() == reqwest::StatusCode::PARTIAL_CONTENT =>
            {
                r
            }
            Ok(r) => {
                return FileDownloadOutcome::Failed(format!(
                    "HTTP {} downloading {}",
                    r.status(),
                    job.label
                ));
            }
            Err(e) => {
                return FileDownloadOutcome::Failed(format!(
                    "Network error downloading {}: {}",
                    job.label, e
                ));
            }
        };

        let (mut file, mut file_pos) = match open_part_file(&resp, &part_path, existing_part).await
        {
            Ok(v) => v,
            Err(e) => return FileDownloadOutcome::Failed(e.to_string()),
        };

        self.update_progress(
            file_index,
            &job.label,
            transfer.completed_bytes.saturating_add(file_pos),
            transfer.total_bytes,
            transfer.smooth_speed,
            if file_pos > 0 {
                format!("Resuming {}...", job.label)
            } else {
                format!("Downloading {}...", job.label)
            },
        );

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            if cancel.load(Ordering::SeqCst) {
                drop(file);
                let _unused = tokio::fs::remove_file(&part_path).await;
                return FileDownloadOutcome::Cancelled;
            }
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(e) => {
                    return FileDownloadOutcome::Failed(format!(
                        "Stream error on {}: {}",
                        job.label, e
                    ));
                }
            };
            if let Err(e) = file.write_all(&chunk).await {
                return FileDownloadOutcome::Failed(format!("Disk write error: {e}"));
            }
            let n = chunk.len() as u64;
            file_pos = file_pos.saturating_add(n);
            if transfer.record_chunk(n) {
                self.update_progress(
                    file_index,
                    &job.label,
                    transfer.completed_bytes.saturating_add(file_pos),
                    transfer.total_bytes,
                    transfer.smooth_speed,
                    format!("Downloading {}...", job.label),
                );
            }
        }

        if let Err(e) = file.flush().await {
            return FileDownloadOutcome::Failed(format!("Disk flush error: {e}"));
        }
        drop(file);

        if let Err(e) = tokio::fs::rename(&part_path, &job.dest).await {
            return FileDownloadOutcome::Failed(format!("Failed to finalize {}: {}", job.label, e));
        }
        transfer.completed_bytes = transfer
            .completed_bytes
            .saturating_add(file_pos.max(job.size_bytes));
        FileDownloadOutcome::Finished
    }

    fn update_progress(
        &self,
        file_index: usize,
        label: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
        speed_bps: f64,
        message: String,
    ) {
        let mut p = self.progress.write();
        if let Some(st) = p.as_mut() {
            st.file_index = file_index;
            st.current_file = label.to_string();
            st.bytes_downloaded = bytes_downloaded.min(total_bytes);
            st.total_bytes = total_bytes;
            st.speed_bps = speed_bps;
            st.percent = progress_percent(st.bytes_downloaded, total_bytes);
            st.eta_secs = if speed_bps > 1024.0 && total_bytes > st.bytes_downloaded {
                Some(estimate_eta_secs(
                    total_bytes - st.bytes_downloaded,
                    speed_bps,
                ))
            } else {
                None
            };
            st.message = message;
        }
    }

    fn finish_cancelled(&self, model_id: &str) {
        let mut p = self.progress.write();
        if let Some(st) = p.as_mut() {
            st.active = false;
            st.status = "cancelled".into();
            st.message = format!("Cancelled download of {model_id}.");
        }
        drop(p);
        *self.cancel_flag.write() = None;
    }

    fn finish_error(&self, msg: String) {
        let mut p = self.progress.write();
        if let Some(st) = p.as_mut() {
            st.active = false;
            st.status = "error".into();
            st.message = msg;
        }
        drop(p);
        *self.cancel_flag.write() = None;
    }
}

struct DownloadJobFile {
    url: String,
    dest: PathBuf,
    label: String,
    size_bytes: u64,
}

struct DownloadTaskContext {
    jobs: Vec<DownloadJobFile>,
    total_bytes: u64,
    cancel: Arc<AtomicBool>,
    primary_file: PathBuf,
    lora_paths: Vec<PathBuf>,
    target_ctx: u32,
    kv_cache: KvCacheType,
    kv_offload_ram: bool,
    is_ngram_folder: bool,
    has_companion_loras: bool,
    target_engine: Option<EngineKind>,
    model_id: String,
}

struct TransferState {
    completed_bytes: u64,
    total_bytes: u64,
    samples_bytes: u64,
    last_tick: Instant,
    smooth_speed: f64,
}

impl TransferState {
    fn record_chunk(&mut self, n: u64) -> bool {
        self.samples_bytes = self.samples_bytes.saturating_add(n);
        let elapsed = self.last_tick.elapsed();
        if elapsed >= Duration::from_millis(180) {
            let inst_speed = calc_speed_bps(self.samples_bytes, elapsed);
            self.smooth_speed = if self.smooth_speed <= 1.0 {
                inst_speed
            } else {
                inst_speed.mul_add(0.3, self.smooth_speed * 0.7)
            };
            self.samples_bytes = 0;
            self.last_tick = Instant::now();
            true
        } else {
            false
        }
    }
}

enum FileDownloadOutcome {
    Finished,
    Cancelled,
    Failed(String),
}

fn group_hf_gguf_files(items: Vec<serde_json::Value>) -> BTreeMap<String, Vec<(String, u64)>> {
    let mut grouped: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for item in items {
        if item.get("type").and_then(|v| v.as_str()) != Some("file") {
            continue;
        }
        let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = path.to_ascii_lowercase();
        if !Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        if lower.contains("mmproj")
            || lower.contains("lora")
            || lower.contains("imatrix")
            || lower.contains("dspark")
            || lower.contains("dflash")
            || lower.starts_with("mtp/")
            || lower.starts_with("recompute-")
            || lower.starts_with("old_support/")
            || lower.starts_with("mainline_support/")
            || lower.starts_with("engram/")
        {
            continue;
        }
        let size = item
            .get("size")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                item.get("lfs")
                    .and_then(|l| l.get("size"))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0);
        if size < 100_000_000 {
            continue;
        }
        let fname = path.rsplit('/').next().unwrap_or(path);
        let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
        let model_id = stem
            .split_once("-0000")
            .filter(|(_, tail)| tail.contains("-of-"))
            .map_or(stem, |(prefix, _)| prefix);
        grouped
            .entry(model_id.to_string())
            .or_default()
            .push((path.to_string(), size));
    }
    grouped
}

fn build_download_jobs(
    family: &CatalogFamily,
    variant: &CatalogVariant,
    quant: &CatalogQuant,
    dest_root: &Path,
) -> Result<(Vec<DownloadJobFile>, Vec<PathBuf>, PathBuf)> {
    let lora_dir = default_lora_adapters_dir();
    let has_explicit_dest = quant.files.iter().any(|f| f.dest_rel.is_some());
    let use_folder = !has_explicit_dest && (family.has_ngram_streaming || quant.files.len() > 1);
    let model_dir = if use_folder || has_explicit_dest {
        dest_root.join(&quant.model_id)
    } else {
        dest_root.to_path_buf()
    };

    let mut jobs = Vec::new();
    for f in &quant.files {
        let repo = f.repo_override.as_deref().unwrap_or(&variant.repo);
        let dest = f
            .dest_rel
            .as_ref()
            .map_or_else(|| model_dir.join(&f.filename), |rel| dest_root.join(rel));
        jobs.push(DownloadJobFile {
            url: format!(
                "https://huggingface.co/{}/resolve/main/{}?download=true",
                repo, f.repo_path
            ),
            dest,
            label: f.filename.clone(),
            size_bytes: f.size_bytes,
        });
    }
    let mut lora_paths = Vec::new();
    for lora in &variant.companion_loras {
        let dest = lora_dir.join(&lora.filename);
        lora_paths.push(dest.clone());
        jobs.push(DownloadJobFile {
            url: format!(
                "https://huggingface.co/{}/resolve/main/{}?download=true",
                variant.repo, lora.repo_path
            ),
            dest,
            label: format!("{} (LoRA)", lora.filename),
            size_bytes: lora.size_bytes,
        });
    }

    let primary_file = match family.target_engine {
        Some(EngineKind::AudioCpp | EngineKind::Higgs) => dest_root.join(&quant.model_id),
        _ => jobs
            .first()
            .map(|j| j.dest.clone())
            .context("Quant has no files")?,
    };
    Ok((jobs, lora_paths, primary_file))
}

async fn open_part_file(
    resp: &reqwest::Response,
    part_path: &Path,
    existing_part: u64,
) -> Result<(tokio::fs::File, u64)> {
    if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT && existing_part > 0 {
        let f = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .await
            .with_context(|| format!("Failed to open {}", part_path.display()))?;
        Ok((f, existing_part))
    } else {
        let f = tokio::fs::File::create(part_path)
            .await
            .with_context(|| format!("Failed to create {}", part_path.display()))?;
        Ok((f, 0u64))
    }
}

fn extract_quant_suffix(model_id: &str) -> String {
    for prefix in [
        "Qwen4-35B-A3B-Uncensored-",
        "Qwen4-35B-A3B-",
        "LFM3-1.7B-Uncensored-",
        "LFM3-1.7B-",
        "Inkling-2-Mini-Base-",
        "Inkling-2-Mini-",
        "Muse-Glimmer-1.5-30B-Uncensored-",
        "Muse-Glimmer-1.5-30B-",
        "Nemotron-Labs-Cascade-3-30B-A3B-",
        "NemoChonk-Nano-95B-A7B-Preview-",
    ] {
        if let Some(rest) = model_id.strip_prefix(prefix) {
            return rest.to_string();
        }
    }
    model_id.rsplit('-').next().unwrap_or(model_id).to_string()
}

pub(crate) fn is_quant_installed_for(
    cfg: &CobaltServerConfig,
    family: &CatalogFamily,
    quant: &CatalogQuant,
) -> bool {
    if family.category == EngineCategory::Llm {
        return is_quant_installed(cfg, &quant.model_id);
    }
    let root = download_root_for(cfg, family.category, family.target_engine);
    if family.category == EngineCategory::Stt {
        if let Some(first) = quant.files.first() {
            if root.join(&first.filename).is_file() {
                return true;
            }
            let legacy = crate::config::home_dir()
                .join("Models/whisper")
                .join(&first.filename);
            if legacy.is_file() {
                return true;
            }
        }
        return false;
    }
    // TTS: verify the primary weight file exists at its destination path.
    if let Some(first) = quant.files.iter().max_by_key(|f| f.size_bytes) {
        let p = first.dest_rel.as_ref().map_or_else(
            || root.join(&quant.model_id).join(&first.filename),
            |rel| root.join(rel),
        );
        return p.is_file();
    }
    false
}

pub(crate) fn installed_map_for_catalog(
    cfg: &CobaltServerConfig,
    catalog: &[CatalogFamily],
) -> HashMap<String, bool> {
    let mut map = HashMap::new();
    for fam in catalog {
        for q in &fam.standard.quants {
            let ok = is_quant_installed_for(cfg, fam, q);
            map.insert(format!("{}::{}", fam.id, q.quant_id), ok);
            if fam.category == EngineCategory::Llm {
                map.insert(q.model_id.clone(), ok);
            }
        }
        if fam.has_uncensored_variant {
            for q in &fam.uncensored.quants {
                let ok = is_quant_installed_for(cfg, fam, q);
                map.insert(format!("{}::{}", fam.id, q.quant_id), ok);
                if fam.category == EngineCategory::Llm {
                    map.insert(q.model_id.clone(), ok);
                }
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_three_categories_and_qwen4_repair_lora() {
        let cat = default_catalog();
        assert_eq!(cat.len(), 11);
        assert_eq!(
            cat.iter()
                .filter(|f| f.category == EngineCategory::Llm)
                .count(),
            6
        );
        assert_eq!(
            cat.iter()
                .filter(|f| f.category == EngineCategory::Stt)
                .count(),
            2
        );
        assert_eq!(
            cat.iter()
                .filter(|f| f.category == EngineCategory::Tts)
                .count(),
            3
        );
        assert_eq!(cat[0].id, "qwen4-35b-a3b");
        assert_eq!(cat[1].id, "lfm3-1.7b");
        assert_eq!(cat[2].id, "inkling-2-mini");
        assert_eq!(cat[3].id, "muse-glimmer-1.5-30b");
        assert_eq!(cat[4].id, "nemotron-labs-cascade-3-30b-a3b");
        assert_eq!(cat[5].id, "nemochonk-nano-95b-a7b");
        assert!(cat[0].has_ngram_streaming);
        assert!(!cat[1].has_ngram_streaming);
        assert!(!cat[2].has_ngram_streaming);
        assert!(!cat[3].has_ngram_streaming);
        assert_eq!(cat[0].uncensored.companion_loras.len(), 1);
        assert_eq!(
            cat[0].uncensored.companion_loras[0].filename,
            "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
        );
        let q4 = cat[0]
            .standard
            .quants
            .iter()
            .find(|q| q.quant_id == "UD-Q4_K_M")
            .unwrap();
        assert!(q4.size_label.contains("SSD/NVMe Streamed"));
        assert_eq!(q4.files.len(), 2);
        assert!(!q4.files[0].is_ngram_table);
        assert!(q4.files[1].is_ngram_table);
    }

    #[test]
    fn family_matchers_are_variant_agnostic() {
        for name in [
            "Qwen4-35B-A3B-UD-Q4_K_M",
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M",
            "qwen-4-35b-a3b-abliterated",
            "qwen_4_35B",
        ] {
            assert!(crate::config::is_qwen4_model(name), "failed on {name}");
        }
        for name in [
            "LFM3-1.7B-Q4_K_M",
            "LFM3-1.7B-Uncensored-AD-Q6_K",
            "lfm-3-1.7b",
            "lfm_3_instruct",
        ] {
            assert!(crate::config::is_lfm3_model(name), "failed on {name}");
        }
        for name in [
            "Inkling-2-Mini-UD-Q4_K_M",
            "Inkling-2-Mini-Base-AD-Q4_K",
            "inkling2_mini",
        ] {
            assert!(crate::config::is_inkling2_model(name), "failed on {name}");
        }
        for name in [
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
            "muse_glimmer_1_5_30b",
        ] {
            assert!(
                crate::config::is_muse_glimmer_model(name),
                "failed on {name}"
            );
        }
        for name in [
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M",
            "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q4_K_XL",
            "nemotron_cascade_3_30b",
            "cascade-3-30b-a3b",
        ] {
            assert!(
                crate::config::is_nemotron_cascade3_model(name),
                "failed on {name}"
            );
        }
        for name in [
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL",
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS",
            "mistral-5-nano-preview",
            "nemochonk_95b",
        ] {
            assert!(
                crate::config::is_nemochonk_model(name),
                "failed on {name}"
            );
        }
    }
}
