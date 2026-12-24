use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::{state_dir, EngineCategory, EngineKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HardwareTier {
    /// NVIDIA Tesla P100 (`sm_60`) (no Tensor Cores, 2:1 FP16 HBM2).
    PascalP100,
    /// NVIDIA Pascal `sm_61` (Tesla P40/P4/P6, GTX 10-series, Titan Xp, Quadro P-series).
    PascalSm61,
    /// NVIDIA Volta `sm_70` (Tesla V100, Quadro GV100, Titan V).
    VoltaSm70,
    /// NVIDIA A100 / H100 / H200 / B100 / L40 datacenter Tensor Core GPUs (`sm_80`+).
    VoltaDataCenter,
    /// NVIDIA RTX 20/30/40/50-series consumer Tensor Core GPUs (> 8 GB VRAM; `sm_75`, `sm_86`, `sm_89`, `sm_120`).
    RtxTensor,
    /// NVIDIA GPU with <= 8 GB VRAM (e.g. RTX 4060/3070/2070 8GB, GTX 1070/1080 8GB, Quadro P4000).
    NvidiaLowVram,
    /// Modern AMD (RDNA 3/4, RX 7000/9000, Strix Halo, Instinct) — `ROCm` primary + Vulkan.
    AmdRocm,
    /// AMD Polaris (RX 400/500/580), Vega, RDNA 1 (RX 5000), or older discrete AMD — Vulkan.
    AmdVulkan,
    /// Intel Arc / Data Center discrete GPUs — Vulkan.
    IntelGpu,
    /// Apple Silicon (M1/M2/M3/M4) unified memory + MLX.
    AppleSilicon,
    /// CPU / System RAM bound, integrated graphics, or GPU with < 4 GiB VRAM.
    CpuRamBound,
}

#[derive(Debug, Clone)]
pub(crate) struct CatalogEngineEntry {
    pub kind: EngineKind,
    pub recommended: bool,
    pub reason: &'static str,
    pub size_gb: f32,
}

const fn default_catalog_meta(kind: EngineKind) -> (&'static str, f32) {
    match kind {
        EngineKind::Pxa => ("PXA — CUDA / sm_60/sm_61/sm_70 optimized llama-server", 2.0),
        EngineKind::Scream => ("Scream-P100 — Strata split engine (2× Tesla P100)", 0.5),
        EngineKind::Llama => ("llama.cpp — standard CUDA / CPU server", 0.3),
        EngineKind::LlamaVulkan => ("llama.cpp-vulkan — Vulkan GPU acceleration", 0.3),
        EngineKind::LlamaRocm => ("llama.cpp-rocm — AMD ROCm/HIP acceleration", 0.5),
        EngineKind::IkLlama => ("ik_llama.cpp — optimized CPU & CUDA+CPU hybrid server", 0.3),
        EngineKind::Mlx => ("Apple MLX — native Metal (macOS Apple Silicon)", 0.6),
        EngineKind::Whisper => ("whisper.cpp — native STT (CUDA / Metal / CPU)", 0.2),
        EngineKind::AudioCpp => ("audio.cpp — native C++/GGML TTS/STT/audio (no Python)", 0.4),
        EngineKind::Higgs => ("Boson AI Higgs Audio v2 (3B + 16 voices)", 14.5),
        EngineKind::Xtts => ("Coqui XTTS-v2 multilingual voice cloning", 5.5),
        EngineKind::ComfyUi => (
            "ComfyUI — node-based image generation (SD1.5 / SDXL / Flux)",
            3.5,
        ),
        EngineKind::Forge => (
            "Stable Diffusion WebUI Forge — Gradio + /sdapi/v1 image gen",
            4.5,
        ),
        EngineKind::SdCpp => (
            "stable-diffusion.cpp — native C++/GGML image gen (no Python)",
            0.3,
        ),
    }
}

impl HardwareTier {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::PascalP100 => "pascal_p100",
            Self::PascalSm61 => "pascal_sm61",
            Self::VoltaSm70 => "volta_sm70",
            Self::VoltaDataCenter => "volta_datacenter",
            Self::RtxTensor => "rtx_tensor",
            Self::NvidiaLowVram => "nvidia_low_vram",
            Self::AmdRocm => "amd_rocm",
            Self::AmdVulkan => "amd_vulkan",
            Self::IntelGpu => "intel_gpu",
            Self::AppleSilicon => "apple_silicon",
            Self::CpuRamBound => "cpu_ram_bound",
        }
    }

    pub(crate) fn from_str(s: &str) -> Self {
        match s {
            "pascal_p100" => Self::PascalP100,
            "pascal_sm61" => Self::PascalSm61,
            "volta_sm70" => Self::VoltaSm70,
            "volta_datacenter" => Self::VoltaDataCenter,
            "rtx_tensor" => Self::RtxTensor,
            "nvidia_low_vram" => Self::NvidiaLowVram,
            "amd_rocm" => Self::AmdRocm,
            "amd_vulkan" => Self::AmdVulkan,
            "intel_gpu" => Self::IntelGpu,
            "apple_silicon" => Self::AppleSilicon,
            _ => Self::CpuRamBound,
        }
    }

    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::PascalP100 => "NVIDIA Tesla P100 (sm_60 · HBM2 FP16)",
            Self::PascalSm61 => "NVIDIA Pascal (sm_61 · P40 / GTX 10 / Titan Xp / Quadro P)",
            Self::VoltaSm70 => "NVIDIA Volta (sm_70 · Tesla V100 / Quadro GV100)",
            Self::VoltaDataCenter => "NVIDIA Datacenter Tensor Core (A100 / H100 / L40)",
            Self::RtxTensor => "NVIDIA RTX 20/30/40/50 Tensor Core",
            Self::NvidiaLowVram => "NVIDIA GPU (≤ 8 GB VRAM · CUDA + CPU Hybrid)",
            Self::AmdRocm => "AMD Modern GPU (RDNA 3/4 · RX 7000/9000 · Strix Halo)",
            Self::AmdVulkan => "AMD GPU (Polaris / Vega / RDNA 1 · Vulkan)",
            Self::IntelGpu => "Intel Arc / Data Center GPU (Vulkan)",
            Self::AppleSilicon => "Apple Silicon (Unified Memory · MLX)",
            Self::CpuRamBound => "CPU / Integrated Graphics (RAM Bound)",
        }
    }

    pub(crate) const fn summary_blurb(self) -> &'static str {
        match self {
            Self::PascalP100 => {
                "No Tensor Cores, fast 2:1 FP16 + HBM2. PXA & Scream-P100 are specifically recommended for Tesla P100s."
            }
            Self::PascalSm61 => {
                "Pascal sm_61 (Tesla P40, GTX 10-series, Titan Xp, Quadro P-series). PXA is recommended."
            }
            Self::VoltaSm70 => {
                "Volta sm_70 Tensor Cores (Tesla V100, Quadro GV100). PXA is recommended."
            }
            Self::VoltaDataCenter => {
                "Datacenter Tensor Cores (sm_80+). llama.cpp CUDA excels on A100/H100/L40."
            }
            Self::RtxTensor => {
                "Modern RTX Tensor Cores (sm_75+, >8 GB VRAM). Full GPU offload via llama.cpp CUDA or PXA."
            }
            Self::NvidiaLowVram => {
                "NVIDIA GPU with ≤8 GB VRAM. ik_llama.cpp (CUDA + CPU) is recommended for hybrid GPU/CPU offload."
            }
            Self::AmdRocm => {
                "Modern AMD (RDNA 3/4, RX 7000/9000, Strix Halo). llama.cpp (ROCm) is default; Vulkan is also recommended."
            }
            Self::AmdVulkan => {
                "AMD Polaris (RX 580), Vega, or RDNA 1. llama.cpp-vulkan is recommended."
            }
            Self::IntelGpu => {
                "Intel Arc discrete GPU. llama.cpp-vulkan is recommended."
            }
            Self::AppleSilicon => {
                "Apple Silicon unified memory. Apple MLX is recommended."
            }
            Self::CpuRamBound => {
                "CPU-only or integrated graphics. ik_llama.cpp is recommended for fast CPU inference."
            }
        }
    }

    /// Ordered recommended engines for a given category on this hardware tier.
    #[expect(
        clippy::too_many_lines,
        reason = "Cohesive hardware-tier to recommended-engine lookup table"
    )]
    pub(crate) fn recommended_engines(
        self,
        category: EngineCategory,
    ) -> Vec<(EngineKind, &'static str, f32)> {
        // Tuple: (EngineKind, recommendation reason, estimated installed size in GB)
        match category {
            EngineCategory::Llm => match self {
                Self::PascalP100 => vec![
                    (
                        EngineKind::Pxa,
                        "Recommended — native sm_60 FP16 kernels, MTP & Flash-Next",
                        2.0,
                    ),
                    (
                        EngineKind::Scream,
                        "Recommended — Strata split engine built for Tesla P100s",
                        0.5,
                    ),
                    (EngineKind::Llama, "Standard llama.cpp (CUDA / CPU)", 0.3),
                ],
                Self::PascalSm61 => vec![
                    (
                        EngineKind::Pxa,
                        "Recommended — optimized for Pascal sm_61 (P40 / GTX 10 / Titan Xp / Quadro P)",
                        2.0,
                    ),
                    (EngineKind::Llama, "Standard llama.cpp (CUDA / CPU)", 0.3),
                ],
                Self::VoltaSm70 => vec![
                    (
                        EngineKind::Pxa,
                        "Recommended — optimized for Volta sm_70 (Tesla V100 / Quadro GV100)",
                        2.0,
                    ),
                    (EngineKind::Llama, "Standard llama.cpp (CUDA / CPU)", 0.3),
                ],
                Self::VoltaDataCenter => vec![
                    (
                        EngineKind::Llama,
                        "Recommended for A100/H100+ (llama.cpp CUDA)",
                        0.3,
                    ),
                    (EngineKind::Pxa, "PXA (CUDA)", 2.0),
                ],
                Self::RtxTensor => vec![
                    (
                        EngineKind::Llama,
                        "Recommended — llama.cpp CUDA with Tensor Cores",
                        0.3,
                    ),
                    (EngineKind::Pxa, "PXA (supports RTX 30/40 sm_86/sm_89)", 2.0),
                ],
                Self::NvidiaLowVram => vec![
                    (
                        EngineKind::IkLlama,
                        "Recommended — ik_llama.cpp (CUDA + CPU hybrid offload for ≤8 GB VRAM)",
                        0.3,
                    ),
                    (EngineKind::Llama, "Standard llama.cpp (CUDA / CPU)", 0.3),
                ],
                Self::AmdRocm => vec![
                    (
                        EngineKind::LlamaRocm,
                        "Recommended — llama.cpp with ROCm/HIP (default for RDNA 3/4 & Strix Halo)",
                        0.5,
                    ),
                    (
                        EngineKind::LlamaVulkan,
                        "Recommended — llama.cpp-vulkan (great cross-driver alternative)",
                        0.3,
                    ),
                ],
                Self::AmdVulkan => vec![(
                    EngineKind::LlamaVulkan,
                    "Recommended — llama.cpp-vulkan (best for Polaris / Vega / RDNA 1)",
                    0.3,
                )],
                Self::IntelGpu => vec![(
                    EngineKind::LlamaVulkan,
                    "Recommended — llama.cpp-vulkan (Intel Arc)",
                    0.3,
                )],
                Self::AppleSilicon => vec![(
                    EngineKind::Mlx,
                    "Recommended — Apple MLX (native Metal)",
                    0.6,
                )],
                Self::CpuRamBound => vec![(
                    EngineKind::IkLlama,
                    "Recommended — ik_llama.cpp (CPU / integrated graphics)",
                    0.3,
                )],
            },
            EngineCategory::Stt => vec![
                (
                    EngineKind::Whisper,
                    "Recommended — whisper.cpp (CUDA / Metal / CPU)",
                    0.2,
                ),
                (
                    EngineKind::AudioCpp,
                    "Recommended — audio.cpp (native C++/GGML, Metal / CUDA / CPU, no Python)",
                    0.4,
                ),
            ],
            EngineCategory::Tts => vec![
                (
                    EngineKind::AudioCpp,
                    "Recommended — audio.cpp (native C++/GGML, Metal / CUDA / CPU, 100+ TTS/STT models, no Python)",
                    0.4,
                ),
                (
                    EngineKind::Higgs,
                    "Boson AI Higgs Audio v2 (3B + 16 voices)",
                    14.5,
                ),
                (EngineKind::Xtts, "Coqui XTTS-v2 multilingual voice cloning", 5.5),
            ],
            EngineCategory::Image => match self {
                Self::CpuRamBound => vec![
                    (
                        EngineKind::SdCpp,
                        "Recommended — stable-diffusion.cpp (native C++/GGML, CPU/Vulkan, no Python)",
                        0.3,
                    ),
                    (
                        EngineKind::ComfyUi,
                        "ComfyUI — node-based diffusion server (SD1.5 / SDXL / Flux)",
                        3.5,
                    ),
                    (
                        EngineKind::Forge,
                        "Stable Diffusion WebUI Forge — /sdapi/v1 image generation",
                        4.5,
                    ),
                ],
                _ => vec![
                    (
                        EngineKind::ComfyUi,
                        "Recommended — ComfyUI (flexible node-based diffusion, SD1.5 / SDXL / Flux)",
                        3.5,
                    ),
                    (
                        EngineKind::SdCpp,
                        "Recommended — stable-diffusion.cpp (native C++/GGML, fast & lightweight, no Python)",
                        0.3,
                    ),
                    (
                        EngineKind::Forge,
                        "Stable Diffusion WebUI Forge — /sdapi/v1 & Gradio WebUI",
                        4.5,
                    ),
                ],
            },
        }
    }

    /// Full list of supported engines for `category`, with hardware-recommended entries first.
    pub(crate) fn catalog_engines(self, category: EngineCategory) -> Vec<CatalogEngineEntry> {
        let mut out = Vec::new();
        for (kind, reason, size_gb) in self.recommended_engines(category) {
            out.push(CatalogEngineEntry {
                kind,
                recommended: reason.starts_with("Recommended"),
                reason,
                size_gb,
            });
        }
        for &kind in EngineKind::all() {
            if kind.category() != category {
                continue;
            }
            if out.iter().any(|e| e.kind == kind) {
                continue;
            }
            let (reason, size_gb) = default_catalog_meta(kind);
            out.push(CatalogEngineEntry {
                kind,
                recommended: false,
                reason,
                size_gb,
            });
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent hardware capability flags serialized directly in HardwareProfile"
)]
pub(crate) struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub has_neon: bool,
    pub ram_total_mib: u64,
    pub gpu_count: u32,
    pub gpu_names: Vec<String>,
    #[serde(default)]
    pub gpu_vendor: String,
    #[serde(default)]
    pub gpu_detect_source: String,
    pub total_vram_mib: u64,
    pub max_single_gpu_vram_mib: u64,
    pub max_compute_cap: String,
    pub has_vulkan: bool,
    pub tier: HardwareTier,
}

impl HardwareProfile {
    /// Human-readable one-line GPU summary shared by CLI, TUI, and `WebApp`.
    pub(crate) fn gpu_summary_line(&self) -> String {
        if self.gpu_names.is_empty() {
            return format!(
                "None detected (Vulkan: {})",
                if self.has_vulkan { "yes" } else { "no" }
            );
        }
        let first = self.gpu_names.first().map_or("GPU", String::as_str);
        let label = if self.gpu_names.iter().all(|n| n == first) {
            format!("{}× {}", self.gpu_count, first)
        } else {
            self.gpu_names.join(", ")
        };
        let mut meta = Vec::new();
        if self.total_vram_mib > 0 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "Display-only GiB formatting; VRAM in MiB is well within f64 exact integer range"
            )]
            let total_gib = self.total_vram_mib as f64 / 1024.0;
            meta.push(format!("{total_gib:.1} GiB total"));
        } else {
            meta.push("VRAM unknown".to_string());
        }
        if !self.max_compute_cap.trim().is_empty() {
            meta.push(format!("sm_{}", self.max_compute_cap.replace('.', "")));
        }
        if !self.gpu_detect_source.trim().is_empty() {
            meta.push(format!("via {}", self.gpu_detect_source));
        }
        format!("{} ({})", label, meta.join(", "))
    }

    /// True for NVIDIA Pascal (`sm_60` P100, `sm_61` P40/GTX 10/Titan Xp/Quadro P)
    /// and Volta (`sm_70` V100/GV100/Titan V) GPUs, including <= 8 GiB Pascal cards
    /// bucketed under `NvidiaLowVram`.
    pub(crate) fn is_pascal_or_volta(&self) -> bool {
        if matches!(
            self.tier,
            HardwareTier::PascalP100 | HardwareTier::PascalSm61 | HardwareTier::VoltaSm70
        ) {
            return true;
        }
        let cap = self.max_compute_cap.trim();
        self.gpu_vendor.eq_ignore_ascii_case("nvidia") && (cap.starts_with("6.") || cap == "7.0")
    }

    /// True for Pascal/Volta GPUs with fast native FP16 (P100 `sm_60` 2:1 FP16 and
    /// V100 `sm_70` Tensor Core FP16). False for Pascal `sm_61` (P40 / GTX 10-series),
    /// which has 1:64 FP16 throughput and should keep native `q8_0`/`f32` weights.
    pub(crate) fn has_fast_fp16_pascal_volta(&self) -> bool {
        if matches!(
            self.tier,
            HardwareTier::PascalP100 | HardwareTier::VoltaSm70
        ) {
            return true;
        }
        let cap = self.max_compute_cap.trim();
        self.gpu_vendor.eq_ignore_ascii_case("nvidia") && (cap == "6.0" || cap == "7.0")
    }

    /// Preferred `audio.cpp --backend` value for this host's detected hardware.
    pub(crate) fn audiocpp_backend(&self) -> &'static str {
        if self.os == "macos" {
            // audio.cpp supports Metal on Apple Silicon (arm64) and CPU on Intel Macs (x86_64).
            return if self.arch == "aarch64" || self.tier == HardwareTier::AppleSilicon {
                "metal"
            } else {
                "cpu"
            };
        }
        match self.tier {
            HardwareTier::AppleSilicon => "metal",
            HardwareTier::PascalP100
            | HardwareTier::PascalSm61
            | HardwareTier::VoltaSm70
            | HardwareTier::VoltaDataCenter
            | HardwareTier::RtxTensor
            | HardwareTier::NvidiaLowVram => "cuda",
            HardwareTier::AmdRocm => {
                if self.gpu_detect_source == "amd-smi" || self.gpu_detect_source == "rocm-smi" {
                    "hip"
                } else if self.has_vulkan {
                    "vulkan"
                } else {
                    "cpu"
                }
            }
            HardwareTier::AmdVulkan | HardwareTier::IntelGpu | HardwareTier::CpuRamBound => {
                if self.has_vulkan {
                    "vulkan"
                } else {
                    "cpu"
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AudioCppTuning {
    pub backend: String,
    pub threads: u32,
    pub session_options: Vec<(String, String)>,
    pub note: Option<String>,
}

/// Hardware-aware `audio.cpp` launch defaults tuned for NVIDIA Pascal (`sm_60/sm_61`)
/// and Volta (`sm_70`) GPUs based on the 17-task Tesla P100 benchmark sweep (2026-12-18).
///
/// Key rules when `hw.is_pascal_or_volta()` is true:
/// - Leave `GGML_CUDA_GRAPHS_PRE_AMPERE` unset (1-3% slower on `sm_60` even on warm runs).
/// - Run tiny models on CPU (`micro_wake_word` -> 1 thread; `firered_vad`/`ced`/`smart_turn` -> physical cores).
/// - Use physical-core `--threads` on CUDA for hybrid CPU/GPU models (`sortformer`, `htdemucs`, `dettato`).
/// - Enable prefixed `omnivoice.perf_mode=flash_attention` (unprefixed is silently ignored),
///   plus `omnivoice.weight_type=f16` only on fast-FP16 cards (P100 `sm_60` / V100 `sm_70`, not `sm_61`).
/// - Set `graph_capacity_mode=grow` for `sortformer` so clips longer than the default fixed window succeed,
///   and never force `weight_type=f16` on `sortformer` (aborts/segfaults).
#[expect(
    clippy::too_many_lines,
    reason = "Cohesive Pascal/Volta audio.cpp per-model tuning decision table"
)]
pub(crate) fn recommended_audiocpp_tuning(
    hw: &HardwareProfile,
    model_hint: &str,
    default_threads: u32,
) -> AudioCppTuning {
    let base_backend = hw.audiocpp_backend().to_string();
    let base_threads = default_threads.max(1);
    if !hw.is_pascal_or_volta() {
        return AudioCppTuning {
            backend: base_backend,
            threads: base_threads,
            session_options: Vec::new(),
            note: None,
        };
    }

    let phys = if hw.physical_cores > 0 {
        hw.physical_cores
    } else {
        base_threads
    };
    let lower = model_hint.to_ascii_lowercase();
    let fast_fp16 = hw.has_fast_fp16_pascal_volta();

    // 1. Tiny models: faster on CPU than launching tiny kernels on Pascal/Volta (also saves VRAM).
    if lower.contains("micro_wake_word")
        || lower.contains("micro-wake-word")
        || lower.contains("microwakeword")
    {
        return AudioCppTuning {
            backend: "cpu".into(),
            threads: 1,
            session_options: Vec::new(),
            note: Some("Pascal/Volta: micro_wake_word runs ~3.1x faster on 1 CPU thread than CUDA (avoids OpenMP & kernel launch overhead)".into()),
        };
    }
    if lower.contains("firered_vad")
        || lower.contains("firered-vad")
        || lower.contains("fireredvad")
        || lower.contains("smart_turn")
        || lower.contains("smart-turn")
        || lower.contains("smartturn")
        || lower.contains("ced_")
        || lower.contains("ced-")
        || lower == "ced"
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "ced")
    {
        return AudioCppTuning {
            backend: "cpu".into(),
            threads: phys,
            session_options: Vec::new(),
            note: Some(format!(
                "Pascal/Volta: tiny model runs faster on CPU ({phys} physical cores) than CUDA and saves VRAM"
            )),
        };
    }

    // 2. OmniVoice: prefixed FlashAttention (+ f16 weights on fast-FP16 P100/V100 only).
    if lower.contains("omnivoice") || lower.contains("omni_voice") || lower.contains("omni-voice") {
        let mut opts = vec![("omnivoice.perf_mode".into(), "flash_attention".into())];
        let note = if fast_fp16 {
            opts.push(("omnivoice.weight_type".into(), "f16".into()));
            "P100/V100: prefixed omnivoice.perf_mode=flash_attention + omnivoice.weight_type=f16 (-15% to -17% latency, native FP16)"
        } else {
            "Pascal sm_61: prefixed omnivoice.perf_mode=flash_attention (skipping weight_type=f16 due to 1:64 sm_61 FP16)"
        };
        return AudioCppTuning {
            backend: "cuda".into(),
            threads: base_threads.max(4),
            session_options: opts,
            note: Some(note.into()),
        };
    }

    // 2b. Qwen3-TTS: cuda_perf enables packing, optimized KV write, F16 KV & F16 conv weights (+25% on P100).
    if lower.contains("qwen3_tts") || lower.contains("qwen3-tts") {
        let (mode, note) = if fast_fp16 {
            (
                "cuda_perf",
                "P100/V100: qwen3_tts.perf_mode=cuda_perf (+25% on P100 1.7B-CustomVoice: packed projections, F16 KV & conv)",
            )
        } else {
            (
                "flash_attention",
                "Pascal sm_61: qwen3_tts.perf_mode=flash_attention (avoids F16 KV/conv from cuda_perf on 1:64 sm_61 FP16)",
            )
        };
        return AudioCppTuning {
            backend: "cuda".into(),
            threads: phys,
            session_options: vec![("qwen3_tts.perf_mode".into(), mode.into())],
            note: Some(note.into()),
        };
    }

    // 3. Sortformer diarization: hybrid CPU/GPU needs physical cores + dynamic graph capacity.
    if lower.contains("sortformer") {
        return AudioCppTuning {
            backend: "cuda".into(),
            threads: phys,
            session_options: vec![("graph_capacity_mode".into(), "grow".into())],
            note: Some(format!(
                "Pascal/Volta: sortformer uses CUDA + {phys} physical threads + graph_capacity_mode=grow (keep default f32 weights; weight_type=f16 crashes)"
            )),
        };
    }

    // 4. Hybrid CPU/GPU CUDA models that scale strongly with CPU threads (htdemucs, dettato).
    if lower.contains("htdemucs") || lower.contains("demucs") || lower.contains("dettato") {
        return AudioCppTuning {
            backend: "cuda".into(),
            threads: phys,
            session_options: Vec::new(),
            note: Some(format!(
                "Pascal/Volta: hybrid CUDA model uses {phys} physical CPU threads for host-side ops (+5-11% vs 4t, up to 2.17x vs 1t)"
            )),
        };
    }

    // 5. Default Pascal/Volta CUDA: keep physical cores (never hurts pure-GPU models, helps CPU fallback ops).
    AudioCppTuning {
        backend: base_backend,
        threads: phys,
        session_options: Vec::new(),
        note: Some(format!(
            "Pascal/Volta: CUDA with {phys} physical CPU threads (CUDA graphs kept off; sm_60 already uses cuBLAS/MMVQ & FP16 compute)"
        )),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ModelHwDefaults {
    pub single_gpu: bool,
    pub cpu_only: bool,
    pub gpu_layers: Option<String>,
    pub extra_args: Vec<String>,
    #[expect(
        dead_code,
        reason = "retained for diagnostic Debug output and DB schema parity"
    )]
    pub note: String,
}

pub(crate) fn hw_db_path() -> PathBuf {
    state_dir().join("hardware_profiles.db")
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn open_hw_db() -> Result<Connection> {
    let path = hw_db_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(&path)?;
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS hardware_profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            os TEXT NOT NULL,
            arch TEXT NOT NULL,
            cpu_model TEXT NOT NULL,
            physical_cores INTEGER NOT NULL,
            logical_cores INTEGER NOT NULL,
            has_avx2 INTEGER NOT NULL,
            has_avx512 INTEGER NOT NULL,
            has_neon INTEGER NOT NULL,
            ram_total_mib INTEGER NOT NULL,
            gpu_count INTEGER NOT NULL,
            gpu_names TEXT NOT NULL,
            gpu_vendor TEXT NOT NULL DEFAULT '',
            gpu_detect_source TEXT NOT NULL DEFAULT '',
            total_vram_mib INTEGER NOT NULL,
            max_single_gpu_vram_mib INTEGER NOT NULL,
            max_compute_cap TEXT NOT NULL,
            has_vulkan INTEGER NOT NULL,
            tier TEXT NOT NULL,
            scanned_at INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS model_hw_rules (
            model_pattern TEXT NOT NULL,
            tier TEXT NOT NULL,
            engine TEXT NOT NULL DEFAULT '*',
            single_gpu INTEGER NOT NULL,
            cpu_only INTEGER NOT NULL DEFAULT 0,
            gpu_layers TEXT NOT NULL DEFAULT '999',
            extra_args TEXT NOT NULL,
            note TEXT NOT NULL,
            updated_at INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (model_pattern, tier, engine)
        );
        ",
    )?;
    // Safe additive migration for existing SQLite databases created before multi-vendor GPU detection.
    let _unused = conn.execute(
        "ALTER TABLE hardware_profile ADD COLUMN gpu_vendor TEXT NOT NULL DEFAULT ''",
        [],
    );
    let _unused = conn.execute(
        "ALTER TABLE hardware_profile ADD COLUMN gpu_detect_source TEXT NOT NULL DEFAULT ''",
        [],
    );
    migrate_model_hw_rules(&conn)?;
    seed_hw_rules(&conn)?;
    Ok(conn)
}

fn migrate_model_hw_rules(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(model_hw_rules)")?;
    let cols: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(std::result::Result::ok)
        .collect();
    drop(stmt);
    if cols.iter().any(|c| c == "engine") {
        return Ok(());
    }
    conn.execute_batch(
        "
        ALTER TABLE model_hw_rules RENAME TO model_hw_rules_old;
        CREATE TABLE model_hw_rules (
            model_pattern TEXT NOT NULL,
            tier TEXT NOT NULL,
            engine TEXT NOT NULL DEFAULT '*',
            single_gpu INTEGER NOT NULL,
            cpu_only INTEGER NOT NULL DEFAULT 0,
            gpu_layers TEXT NOT NULL DEFAULT '999',
            extra_args TEXT NOT NULL,
            note TEXT NOT NULL,
            updated_at INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (model_pattern, tier, engine)
        );
        INSERT OR IGNORE INTO model_hw_rules
            (model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note, updated_at)
        SELECT model_pattern, tier, '*', single_gpu, 0, '999', extra_args, note, 0
        FROM model_hw_rules_old;
        DROP TABLE model_hw_rules_old;
        ",
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Static table of benchmarked hardware tuning rules seeded into SQLite"
)]
fn seed_hw_rules(conn: &Connection) -> Result<()> {
    let now = now_unix();
    // (model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note)
    let rules = [
        (
            "inkling-2",
            "pascal_p100",
            "pxa",
            1,
            0,
            "999",
            "-b 4096 -ub 2048 -fa on",
            "Benchmarked PXA 2×P100: 1 GPU + FA on (317 tok/s pp, 28.6 decode; avoids -40% FA-off & -58% layer-split drop)",
        ),
        (
            "inkling2",
            "pascal_p100",
            "pxa",
            1,
            0,
            "999",
            "-b 4096 -ub 2048 -fa on",
            "Benchmarked PXA 2×P100: 1 GPU + FA on (317 tok/s pp, 28.6 decode)",
        ),
        (
            "inkling-2",
            "pascal_p100",
            "*",
            1,
            0,
            "999",
            "-b 4096 -ub 2048 -fa on",
            "Tesla P100: 1 GPU + FA on (avoids PCIe loop hops & -40% FA-off drop)",
        ),
        (
            "qwen4",
            "pascal_p100",
            "scream",
            0,
            0,
            "999",
            "",
            "Benchmarked Scream-P100 engine-q4e 2×P100 150W (Q4E_TABLES_RAM=0, -c 65536): 118.6 tok/s decode / 2,048 tok/s prefill (4096 tok), warm load 22.1 s, 1.70 GB free VRAM per card",
        ),
        (
            "qwen4",
            "pascal_p100",
            "pxa",
            0,
            0,
            "999",
            "-b 4096 -ub 4096 -ts 0.45,0.55",
            "Benchmarked PXA 2×P100: 2.5× prefill vs auto -ub 256 (582 tok/s pp2k, 87.5 decode with q8_0 KV + FA on)",
        ),
        (
            "*",
            "pascal_p100",
            "comfyui",
            1,
            0,
            "999",
            "--force-fp16 --fp32-vae --use-pytorch-cross-attention",
            "Benchmarked P100 ComfyUI + torch 2.7.1+cu126 (sm_60): 6.11s / 3.27 it/s on 20-step 512x512 SD1.5 (avoids -19% split & -13% quad attention penalty)",
        ),
        (
            "*",
            "pascal_sm61",
            "comfyui",
            1,
            0,
            "999",
            "--fp32-vae --use-pytorch-cross-attention",
            "Pascal sm_61 (P40/GTX 10-series) ComfyUI + torch 2.7.1+cu126: skips --force-fp16 (1:64 FP16), keeps FP32 VAE + PyTorch SDPA",
        ),
        (
            "*",
            "volta_sm70",
            "comfyui",
            1,
            0,
            "999",
            "--force-fp16 --fp32-vae --use-pytorch-cross-attention",
            "Volta sm_70 (V100/Titan V) ComfyUI + torch 2.7.1+cu126: fast Tensor Core FP16 + FP32 VAE + PyTorch SDPA",
        ),
        (
            "qwen-4",
            "pascal_p100",
            "pxa",
            0,
            0,
            "999",
            "-b 4096 -ub 4096 -ts 0.45,0.55",
            "Benchmarked PXA 2×P100: 2.5× prefill vs auto -ub 256",
        ),
        (
            "qwen4",
            "pascal_p100",
            "*",
            0,
            0,
            "999",
            "-b 4096 -ub 4096 -ts 0.45,0.55",
            "2× P100: large ubatch for 256-expert MoE prefill",
        ),
        (
            "muse-glimmer",
            "pascal_p100",
            "scream",
            0,
            0,
            "999",
            "",
            "Benchmarked Scream-P100 engine-mg (8eb0e49f) 2×P100 150W (Muse Glimmer 1.5 30B pure Q4_K + DFlash 2 drafter, auto --drafter dflash*.gguf, -c 65536..1048576): 99.05 tok/s prose / 161.12 tok/s code / 475.93 pp, 142.20 tg on 6.3k prompt, 18.5 GiB VRAM (9,467/9,463 MiB), warm load 9.8s",
        ),
        (
            "loyal-puli",
            "pascal_p100",
            "scream",
            0,
            0,
            "999",
            "",
            "2×P100 150W (engine-mg + DFlash 2, Q4_K_M load-time Q6_K->Q4_K, -c 131072): 479.1 tok/s pp / 95.3–130.6 tok/s tg, 19.3 GiB VRAM, 15.0s load. 1×P100 150W (mg-puli --gpus 1, 6.9 GB ternary): 74.3 tok/s pp / 14.0 tok/s tg, 7.71 GiB VRAM",
        ),
        (
            "nemotron-labs-cascade-3",
            "pascal_p100",
            "pxa",
            0,
            0,
            "999",
            "-b 2048 -ub 1024 -fa on",
            "2× P100 PXA (nemotron_h_moe): Q4_K_M (24.5 GB) / LayerFit-Q4_K_XL (22.8 GB) fit fully in 32 GiB VRAM with tiny 6-attn-layer KV cache",
        ),
        (
            "nemotron-labs-cascade-3",
            "pascal_p100",
            "*",
            0,
            0,
            "999",
            "-b 2048 -ub 1024 -fa on",
            "2× P100: hybrid Mamba-2 + MoE with FA on",
        ),
        (
            "nemotron-labs-cascade-3",
            "cpu_ram_bound",
            "ik_llama",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on -rtr",
            "CPU/RAM optimal for Nemotron-Labs-Cascade-3-30B-A3B on ik_llama.cpp (-rtr AVX2 repack + FA on)",
        ),
        (
            "nemotron-labs-cascade-3",
            "cpu_ram_bound",
            "*",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on",
            "CPU/RAM optimal batching for Nemotron-Labs-Cascade-3-30B-A3B",
        ),
        (
            "nemochonk",
            "pascal_p100",
            "ik_llama",
            0,
            0,
            "999",
            "-t 24 -fa on -b 2048 -ub 1024 -ts 0.45,0.55 -rtr -mqkv -ot blk\\.(17|18|19|20|34|36|37)\\.ffn_.*_exps\\.=CPU --chat-template chatml",
            "Benchmarked ik_llama.cpp (ce8b921, CUDA 12.8 sm_60) 2×P100 UD-Q2_K_XL: 179.80 tok/s pp617 / 22.41 tok/s tg64, 15,333/14,595 MiB VRAM, 11.1 GiB RAM (21/28 MoE layers in VRAM, 7 on CPU via -ot; -rtr +9.1% tg, -t 24 +2% pp/tg vs -t 14, -mqkv enabled)",
        ),
        (
            "nemochonk",
            "pascal_p100",
            "*",
            0,
            0,
            "999",
            "-b 2048 -ub 1024 -fa on",
            "2× P100 (nemochonk): requires ik_llama.cpp (ce8b921+) or llama.cpp b8cf501a3+ (PXA v5.1.0 lacks nemochonk). UD-IQ2_XXS (26.8 GB) fits in 32 GiB VRAM; UD-Q2_K_XL (38.3 GB) partially offloads MoE experts to RAM",
        ),
        (
            "nemochonk",
            "cpu_ram_bound",
            "ik_llama",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on -rtr",
            "CPU/RAM optimal for NemoChonk-Nano-95B-A7B-Preview on ik_llama.cpp (-rtr AVX2 repack + FA on)",
        ),
        (
            "nemochonk",
            "cpu_ram_bound",
            "*",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on",
            "CPU/RAM optimal batching for NemoChonk-Nano-95B-A7B-Preview",
        ),
        (
            "lfm3",
            "pascal_p100",
            "pxa",
            1,
            0,
            "999",
            "-b 4096 -ub 2048 -fa on",
            "Benchmarked PXA 1×P100: 3,556 tok/s pp2k, 207.5 decode, 2.3 GiB VRAM (f16 KV)",
        ),
        (
            "lfm3",
            "pascal_p100",
            "*",
            1,
            0,
            "999",
            "-b 4096 -ub 2048 -fa on",
            "1× P100: single GPU + FA on (f16 KV)",
        ),
        (
            "lfm3",
            "cpu_ram_bound",
            "llama",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on",
            "Benchmarked llama.cpp CPU: 116.5 tok/s pp2k, 18.2 decode (auto -tb = logical cores)",
        ),
        (
            "lfm3",
            "cpu_ram_bound",
            "ik_llama",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on -rtr",
            "Benchmarked ik_llama.cpp CPU: 325.8 tok/s pp2k (2.8× vs llama.cpp), 18.8 decode (-rtr repack)",
        ),
        (
            "lfm3",
            "cpu_ram_bound",
            "*",
            0,
            1,
            "0",
            "-b 2048 -ub 512 -fa on",
            "CPU/RAM optimal batching for LFM3",
        ),
        // audio.cpp benchmarked Pascal/Volta (P100 sm_60, Pascal sm_61, V100 sm_70) rules (2026-12-18).
        (
            "micro_wake_word",
            "pascal_p100",
            "audiocpp",
            1,
            1,
            "0",
            "--backend cpu --threads 1",
            "Benchmarked P100 vs Xeon: CPU 1t is 76 ms (185x RT) vs CUDA 239 ms (3.1x faster)",
        ),
        (
            "firered_vad",
            "pascal_p100",
            "audiocpp",
            1,
            1,
            "0",
            "--backend cpu",
            "Benchmarked P100 vs Xeon: CPU 14t is 34.5 ms (408x RT) vs CUDA 40.9 ms (1.19x faster)",
        ),
        (
            "ced",
            "pascal_p100",
            "audiocpp",
            1,
            1,
            "0",
            "--backend cpu",
            "Benchmarked P100 vs Xeon: CPU 14t is 52.5 ms (268x RT) vs CUDA 64.7 ms (1.23x faster)",
        ),
        (
            "smart_turn",
            "pascal_p100",
            "audiocpp",
            1,
            1,
            "0",
            "--backend cpu",
            "Benchmarked P100 vs Xeon: CPU 14t is 41.3 ms (144x RT) vs CUDA 52.7 ms (1.28x faster)",
        ),
        (
            "omnivoice",
            "pascal_p100",
            "audiocpp",
            1,
            0,
            "999",
            "--backend cuda --session-option omnivoice.perf_mode=flash_attention --session-option omnivoice.weight_type=f16",
            "Benchmarked P100: prefixed FA + native f16 cuts latency 15-17% (unprefixed perf_mode is ignored)",
        ),
        (
            "omnivoice",
            "volta_sm70",
            "audiocpp",
            1,
            0,
            "999",
            "--backend cuda --session-option omnivoice.perf_mode=flash_attention --session-option omnivoice.weight_type=f16",
            "V100 sm_70 (fast Tensor Core FP16): prefixed FA + f16 weights",
        ),
        (
            "omnivoice",
            "pascal_sm61",
            "audiocpp",
            1,
            0,
            "999",
            "--backend cuda --session-option omnivoice.perf_mode=flash_attention",
            "Pascal sm_61: prefixed FA only (skip weight_type=f16 due to 1:64 sm_61 FP16)",
        ),
        (
            "sortformer",
            "pascal_p100",
            "audiocpp",
            1,
            0,
            "999",
            "--backend cuda --session-option graph_capacity_mode=grow",
            "Benchmarked P100: CUDA 14t is 96.1 ms (291.5x RT); keep default f32 weights (weight_type=f16 crashes)",
        ),
    ];
    for (pat, tier, engine, single, cpu_only, ngl, args, note) in rules {
        conn.execute(
            "INSERT OR IGNORE INTO model_hw_rules
             (model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![pat, tier, engine, single, cpu_only, ngl, args, note, now],
        )?;
    }
    Ok(())
}

/// Save or update a per-(model_pattern, tier, engine) optimized launch configuration in SQLite.
#[expect(
    dead_code,
    reason = "Retained as the SQLite persistence helper for custom model_hw_rules"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Maps 1-to-1 to the model_hw_rules SQLite table columns"
)]
pub(crate) fn save_model_hw_rule(
    model_pattern: &str,
    tier: &str,
    engine: &str,
    single_gpu: bool,
    cpu_only: bool,
    gpu_layers: &str,
    extra_args: &str,
    note: &str,
) -> Result<()> {
    let conn = open_hw_db()?;
    conn.execute(
        "INSERT OR REPLACE INTO model_hw_rules
         (model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            model_pattern.to_ascii_lowercase(),
            tier,
            engine,
            i64::from(single_gpu),
            i64::from(cpu_only),
            gpu_layers,
            extra_args,
            note,
            now_unix(),
        ],
    )?;
    Ok(())
}

/// Return the number of stored model × hardware-tier × engine tuning rules in SQLite.
pub(crate) fn count_model_hw_rules() -> usize {
    let Ok(conn) = open_hw_db() else { return 0 };
    conn.query_row("SELECT COUNT(*) FROM model_hw_rules", [], |r| {
        r.get::<_, i64>(0)
    })
    .ok()
    .and_then(|n| usize::try_from(n).ok())
    .unwrap_or(0)
}

fn lookup_model_hw_rule(
    model_id: &str,
    tier: HardwareTier,
    engine: EngineKind,
) -> Option<ModelHwDefaults> {
    let conn = open_hw_db().ok()?;
    let tier_s = tier.as_str();
    let eng_s = engine.as_str();
    let mut stmt = conn
        .prepare(
            "SELECT model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note
             FROM model_hw_rules
             WHERE (tier = ?1 OR tier = '*') AND (engine = ?2 OR engine = '*')",
        )
        .ok()?;
    let norm_id: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    let lower_id = model_id.to_ascii_lowercase();
    let mut best: Option<((u8, u8, usize), ModelHwDefaults)> = None;
    let rows = stmt
        .query_map(params![tier_s, eng_s], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)? != 0,
                r.get::<_, i64>(4)? != 0,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
            ))
        })
        .ok()?;
    for row in rows.flatten() {
        let (pat, r_tier, r_eng, single_gpu, cpu_only, gpu_layers, args_str, note) = row;
        let pat_lower = pat.to_ascii_lowercase();
        let pat_norm: String = pat
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
            .flat_map(char::to_lowercase)
            .collect();
        if pat_lower != "*" && !lower_id.contains(&pat_lower) && !norm_id.contains(&pat_norm) {
            continue;
        }
        let tier_exact = u8::from(r_tier == tier_s);
        let eng_exact = u8::from(r_eng == eng_s);
        let pat_len = if pat_lower == "*" { 0 } else { pat_lower.len() };
        let score = (tier_exact, eng_exact, pat_len);
        let extra_args: Vec<String> = args_str
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        let candidate = ModelHwDefaults {
            single_gpu,
            cpu_only,
            gpu_layers: Some(gpu_layers),
            extra_args,
            note,
        };
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, candidate));
        }
    }
    best.map(|(_, d)| d)
}

/// Fast read of the cached hardware profile from SQLite (or scan + persist on first run).
pub(crate) fn load_or_scan_hardware() -> HardwareProfile {
    if let Some(cached) = get_cached_hardware() {
        return cached;
    }
    scan_and_save_hardware()
}

pub(crate) fn get_cached_hardware() -> Option<HardwareProfile> {
    let conn = open_hw_db().ok()?;
    let mut stmt = conn
        .prepare(
            "SELECT os, arch, cpu_model, physical_cores, logical_cores,
                    has_avx2, has_avx512, has_neon, ram_total_mib,
                    gpu_count, gpu_names, total_vram_mib, max_single_gpu_vram_mib,
                    max_compute_cap, has_vulkan, tier, gpu_vendor, gpu_detect_source
             FROM hardware_profile WHERE id = 1",
        )
        .ok()?;
    stmt.query_row([], |row| {
        let names_str: String = row.get(10)?;
        let gpu_names: Vec<String> = if names_str.trim().is_empty() {
            Vec::new()
        } else {
            names_str.split('|').map(ToString::to_string).collect()
        };
        let tier_str: String = row.get(15)?;
        Ok(HardwareProfile {
            os: row.get(0)?,
            arch: row.get(1)?,
            cpu_model: row.get(2)?,
            physical_cores: u32::try_from(row.get::<_, i64>(3)?).unwrap_or(0),
            logical_cores: u32::try_from(row.get::<_, i64>(4)?).unwrap_or(0),
            has_avx2: row.get::<_, i64>(5)? != 0,
            has_avx512: row.get::<_, i64>(6)? != 0,
            has_neon: row.get::<_, i64>(7)? != 0,
            ram_total_mib: u64::try_from(row.get::<_, i64>(8)?).unwrap_or(0),
            gpu_count: u32::try_from(row.get::<_, i64>(9)?).unwrap_or(0),
            gpu_names,
            gpu_vendor: row.get::<_, String>(16).unwrap_or_default(),
            gpu_detect_source: row.get::<_, String>(17).unwrap_or_default(),
            total_vram_mib: u64::try_from(row.get::<_, i64>(11)?).unwrap_or(0),
            max_single_gpu_vram_mib: u64::try_from(row.get::<_, i64>(12)?).unwrap_or(0),
            max_compute_cap: row.get(13)?,
            has_vulkan: row.get::<_, i64>(14)? != 0,
            tier: HardwareTier::from_str(&tier_str),
        })
    })
    .ok()
}

pub(crate) fn scan_and_save_hardware() -> HardwareProfile {
    let hw = scan_hardware();
    if let Ok(conn) = open_hw_db() {
        let _unused = conn.execute(
            "INSERT OR REPLACE INTO hardware_profile
             (id, os, arch, cpu_model, physical_cores, logical_cores,
              has_avx2, has_avx512, has_neon, ram_total_mib,
              gpu_count, gpu_names, gpu_vendor, gpu_detect_source,
              total_vram_mib, max_single_gpu_vram_mib,
              max_compute_cap, has_vulkan, tier, scanned_at)
             VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                hw.os,
                hw.arch,
                hw.cpu_model,
                i64::from(hw.physical_cores),
                i64::from(hw.logical_cores),
                i64::from(hw.has_avx2),
                i64::from(hw.has_avx512),
                i64::from(hw.has_neon),
                i64::try_from(hw.ram_total_mib).unwrap_or(i64::MAX),
                i64::from(hw.gpu_count),
                hw.gpu_names.join("|"),
                hw.gpu_vendor,
                hw.gpu_detect_source,
                i64::try_from(hw.total_vram_mib).unwrap_or(i64::MAX),
                i64::try_from(hw.max_single_gpu_vram_mib).unwrap_or(i64::MAX),
                hw.max_compute_cap,
                i64::from(hw.has_vulkan),
                hw.tier.as_str(),
                now_unix(),
            ],
        );
    }
    hw
}

pub(crate) fn scan_hardware() -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let logical_cores = std::thread::available_parallelism()
        .map_or(4, |n| u32::try_from(n.get()).unwrap_or(u32::MAX));

    let (cpu_model, physical_cores, has_avx2, has_avx512, has_neon, ram_total_mib) =
        if os == "macos" {
            scan_macos_cpu_ram(logical_cores)
        } else {
            scan_linux_cpu_ram(logical_cores)
        };

    let gpu_scan = scan_all_gpus(&os, &arch);

    let has_vulkan = Command::new("vulkaninfo")
        .arg("--summary")
        .output()
        .is_ok_and(|o| o.status.success());

    let tier = classify_tier(
        &os,
        &arch,
        &gpu_scan.names,
        &gpu_scan.vendor,
        gpu_scan.max_single_vram_mib,
        gpu_scan.max_cc_num,
    );

    HardwareProfile {
        os,
        arch,
        cpu_model,
        physical_cores,
        logical_cores,
        has_avx2,
        has_avx512,
        has_neon,
        ram_total_mib,
        gpu_count: u32::try_from(gpu_scan.names.len()).unwrap_or(u32::MAX),
        gpu_names: gpu_scan.names,
        gpu_vendor: gpu_scan.vendor,
        gpu_detect_source: gpu_scan.source,
        total_vram_mib: gpu_scan.total_vram_mib,
        max_single_gpu_vram_mib: gpu_scan.max_single_vram_mib,
        max_compute_cap: gpu_scan.max_cc_str,
        has_vulkan,
        tier,
    }
}

#[derive(Default)]
struct GpuScanResult {
    names: Vec<String>,
    vendor: String,
    source: String,
    total_vram_mib: u64,
    max_single_vram_mib: u64,
    max_cc_str: String,
    max_cc_num: f32,
}

fn scan_all_gpus(os: &str, arch: &str) -> GpuScanResult {
    if os == "macos" {
        let mac = scan_macos_gpus(arch);
        if !mac.names.is_empty() {
            return mac;
        }
        return GpuScanResult::default();
    }

    let mut all_names = Vec::new();
    let mut sources = Vec::new();
    let mut primary_vendor = String::new();
    let mut total_vram = 0u64;
    let mut max_single = 0u64;
    let mut max_cc_str = String::new();
    let mut max_cc_num = 0.0f32;

    let mut merge = |res: GpuScanResult| {
        if res.names.is_empty() {
            return;
        }
        if primary_vendor.is_empty() {
            primary_vendor = res.vendor;
        }
        if !res.source.is_empty() && !sources.contains(&res.source) {
            sources.push(res.source);
        }
        all_names.extend(res.names);
        total_vram += res.total_vram_mib;
        max_single = max_single.max(res.max_single_vram_mib);
        if res.max_cc_num > max_cc_num {
            max_cc_num = res.max_cc_num;
            max_cc_str = res.max_cc_str;
        }
    };

    merge(scan_nvidia_gpus());
    merge(scan_amd_gpus());
    merge(scan_intel_gpus());
    drop(merge);

    // Only fall back to PCI inspection (lspci + sysfs) when no vendor driver CLI reported a GPU.
    // This avoids polluting compute GPU counts with secondary display-only adapters, while still
    // accurately identifying GPUs before vendor drivers are installed.
    if all_names.is_empty() && os == "linux" {
        return scan_lspci_gpus();
    }

    GpuScanResult {
        names: all_names,
        vendor: primary_vendor,
        source: sources.join("+"),
        total_vram_mib: total_vram,
        max_single_vram_mib: max_single,
        max_cc_str,
        max_cc_num,
    }
}

/// Match an uppercase token such as `P100` or `P40` on alphanumeric boundaries so `P100` does not
/// match `Quadro P1000` and `P4` does not match `P40` or `P4000`.
fn contains_gpu_token(haystack_upper: &str, token_upper: &str) -> bool {
    let bytes = haystack_upper.as_bytes();
    let tbytes = token_upper.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack_upper
        .get(start..)
        .and_then(|s| s.find(token_upper))
    {
        let abs = start + pos;
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let after = abs + tbytes.len();
        let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        let step = haystack_upper
            .get(abs..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        start = abs + step;
    }
    false
}

fn is_pascal_p100_name(upper: &str) -> bool {
    contains_gpu_token(upper, "P100") || upper.contains("GP100")
}

fn is_volta_sm70_name(upper: &str) -> bool {
    contains_gpu_token(upper, "V100")
        || contains_gpu_token(upper, "V100S")
        || contains_gpu_token(upper, "GV100")
        || upper.contains("TITAN V")
}

fn is_pascal_sm61_name(upper: &str) -> bool {
    contains_gpu_token(upper, "P40")
        || contains_gpu_token(upper, "P4")
        || contains_gpu_token(upper, "P6")
        || upper.contains("TITAN XP")
        || (upper.contains("TITAN X") && upper.contains("PASCAL"))
        || upper.contains("GTX 10")
        || upper.contains("GTX10")
        || [
            "P400", "P600", "P620", "P1000", "P2000", "P2200", "P3000", "P3200", "P4000", "P4200",
            "P5000", "P5200", "P6000",
        ]
        .iter()
        .any(|m| upper.contains("QUADRO") && contains_gpu_token(upper, m))
        || upper.contains("GP102")
        || upper.contains("GP104")
        || upper.contains("GP106")
        || upper.contains("GP107")
        || upper.contains("GP108")
}

fn infer_compute_cap_from_name(upper: &str) -> Option<(&'static str, f32)> {
    if is_pascal_p100_name(upper) {
        Some(("6.0", 6.0))
    } else if is_pascal_sm61_name(upper) {
        Some(("6.1", 6.1))
    } else if is_volta_sm70_name(upper) {
        Some(("7.0", 7.0))
    } else if contains_gpu_token(upper, "T4")
        || upper.contains("RTX 20")
        || upper.contains("GTX 16")
    {
        Some(("7.5", 7.5))
    } else if contains_gpu_token(upper, "A100") {
        Some(("8.0", 8.0))
    } else if upper.contains("RTX 30")
        || contains_gpu_token(upper, "A10")
        || contains_gpu_token(upper, "A40")
    {
        Some(("8.6", 8.6))
    } else if upper.contains("RTX 40")
        || contains_gpu_token(upper, "L40")
        || contains_gpu_token(upper, "L4")
    {
        Some(("8.9", 8.9))
    } else if contains_gpu_token(upper, "H100") || contains_gpu_token(upper, "H200") {
        Some(("9.0", 9.0))
    } else if contains_gpu_token(upper, "B100") || contains_gpu_token(upper, "B200") {
        Some(("10.0", 10.0))
    } else if upper.contains("RTX 50") {
        Some(("12.0", 12.0))
    } else {
        None
    }
}

fn is_modern_amd_rocm_name(upper: &str) -> bool {
    // RDNA 3 (RX 7000 / Navi 3x / W7xxx / gfx110x), RDNA 4 (RX 9000 / Navi 4x / gfx120x),
    // Strix Halo (Radeon 8060S/8050S/8040S / Ryzen AI Max / gfx1151), and Instinct (MI100/200/300).
    upper.contains("STRIX HALO")
        || upper.contains("RYZEN AI MAX")
        || upper.contains("8060S")
        || upper.contains("8050S")
        || upper.contains("8040S")
        || upper.contains("GFX1151")
        || upper.contains("RX 7")
        || upper.contains("RX 9")
        || upper.contains("RADEON PRO W7")
        || upper.contains("RADEON PRO W9")
        || upper.contains("NAVI 31")
        || upper.contains("NAVI 32")
        || upper.contains("NAVI 33")
        || upper.contains("NAVI 44")
        || upper.contains("NAVI 48")
        || upper.contains("GFX1100")
        || upper.contains("GFX1101")
        || upper.contains("GFX1102")
        || upper.contains("GFX1200")
        || upper.contains("GFX1201")
        || upper.contains("INSTINCT")
}

fn is_legacy_amd_vulkan_name(upper: &str) -> bool {
    // Polaris (RX 400/500, RX 580, Ellesmere/Baffin/Lexa, gfx803),
    // Vega (Vega 56/64/VII/Frontier, gfx900/gfx906),
    // RDNA 1 (RX 5000 / Navi 10/12/14, gfx101x),
    // and RDNA 2 (RX 6000 / Navi 2x, gfx103x).
    upper.contains("POLARIS")
        || upper.contains("ELLESMERE")
        || upper.contains("BAFFIN")
        || upper.contains("RX 460")
        || upper.contains("RX 470")
        || upper.contains("RX 480")
        || upper.contains("RX 550")
        || upper.contains("RX 560")
        || upper.contains("RX 570")
        || upper.contains("RX 580")
        || upper.contains("RX 590")
        || upper.contains("VEGA")
        || upper.contains("RADEON VII")
        || upper.contains("RX 5300")
        || upper.contains("RX 5500")
        || upper.contains("RX 5600")
        || upper.contains("RX 5700")
        || upper.contains("RX 6")
        || upper.contains("NAVI 10")
        || upper.contains("NAVI 12")
        || upper.contains("NAVI 14")
        || upper.contains("NAVI 2")
        || upper.contains("GFX803")
        || upper.contains("GFX900")
        || upper.contains("GFX906")
        || upper.contains("GFX1010")
        || upper.contains("GFX1011")
        || upper.contains("GFX1012")
        || upper.contains("GFX103")
}

pub(crate) fn classify_tier(
    os: &str,
    arch: &str,
    gpu_names: &[String],
    gpu_vendor: &str,
    max_single_vram_mib: u64,
    max_cc_num: f32,
) -> HardwareTier {
    if os == "macos" && arch == "aarch64" {
        return HardwareTier::AppleSilicon;
    }
    if os == "macos" {
        // Intel Macs (x86_64) cannot run Apple MLX (Apple Silicon only); use ik_llama.cpp.
        return HardwareTier::CpuRamBound;
    }
    if gpu_names.is_empty() {
        return HardwareTier::CpuRamBound;
    }

    let joined = gpu_names.join(" ").to_ascii_uppercase();
    let low_known_vram = max_single_vram_mib > 0 && max_single_vram_mib < 4096;
    let is_nvidia = gpu_vendor.eq_ignore_ascii_case("nvidia")
        || joined.contains("NVIDIA")
        || joined.contains("GEFORCE")
        || joined.contains("TESLA")
        || joined.contains("QUADRO")
        || joined.contains("TITAN")
        || max_cc_num > 0.0;

    // 1. Tesla P100 (sm_60) -> PXA + Scream-P100
    if is_pascal_p100_name(&joined) || (max_cc_num > 0.0 && (max_cc_num - 6.0).abs() < 0.05) {
        return HardwareTier::PascalP100;
    }

    // 2. Volta sm_70 (Tesla V100, Quadro GV100, Titan V) -> PXA
    if is_volta_sm70_name(&joined) || (max_cc_num > 0.0 && (max_cc_num - 7.0).abs() < 0.05) {
        return HardwareTier::VoltaSm70;
    }

    // 3. NVIDIA GPUs with <= 8 GB VRAM (4–8 GB) -> ik_llama.cpp (CUDA + CPU hybrid)
    if is_nvidia && (4096..=8500).contains(&max_single_vram_mib) {
        return HardwareTier::NvidiaLowVram;
    }

    // 4. Pascal sm_61 (> 8 GB or unknown VRAM from lspci: Tesla P40, GTX 1080 Ti, Titan Xp, Quadro P5000/P6000) -> PXA
    if is_pascal_sm61_name(&joined) || (max_cc_num > 6.05 && max_cc_num < 7.0) {
        if low_known_vram {
            return HardwareTier::CpuRamBound;
        }
        return HardwareTier::PascalSm61;
    }

    if low_known_vram && !is_modern_amd_rocm_name(&joined) {
        return HardwareTier::CpuRamBound;
    }

    // 5. Datacenter Tensor Core GPUs: A100 (8.0), H100/H200 (9.0), B100/B200 (10.0), L40/A40/A10/T4
    let is_datacenter_name = contains_gpu_token(&joined, "A100")
        || contains_gpu_token(&joined, "H100")
        || contains_gpu_token(&joined, "H200")
        || contains_gpu_token(&joined, "B100")
        || contains_gpu_token(&joined, "B200")
        || contains_gpu_token(&joined, "L40")
        || contains_gpu_token(&joined, "L40S")
        || contains_gpu_token(&joined, "A40")
        || contains_gpu_token(&joined, "A10")
        || contains_gpu_token(&joined, "T4");
    if is_datacenter_name || (max_cc_num - 8.0).abs() < 0.05 || (9.0..12.0).contains(&max_cc_num) {
        return HardwareTier::VoltaDataCenter;
    }

    // 6. Consumer RTX 20/30/40/50 (> 8 GB VRAM; sm_75, sm_86, sm_89, sm_120)
    if max_cc_num >= 7.5 || joined.contains("RTX") {
        return HardwareTier::RtxTensor;
    }

    // 7. AMD GPUs (Modern RDNA 3/4 + Strix Halo + Instinct -> ROCm + Vulkan; Polaris/Vega/RDNA 1 -> Vulkan)
    let is_amd = gpu_vendor.eq_ignore_ascii_case("amd")
        || joined.contains("RADEON")
        || joined.contains("INSTINCT")
        || joined.contains("AMD");
    if is_amd {
        if is_modern_amd_rocm_name(&joined) {
            return HardwareTier::AmdRocm;
        }
        if is_legacy_amd_vulkan_name(&joined)
            || max_single_vram_mib >= 4096
            || joined.contains("RADEON RX")
            || joined.contains("RADEON PRO")
        {
            return HardwareTier::AmdVulkan;
        }
        return HardwareTier::CpuRamBound;
    }

    // 8. Intel discrete GPUs (Arc / Data Center GPU -> llama.cpp-vulkan)
    let is_intel = gpu_vendor.eq_ignore_ascii_case("intel") || joined.contains("INTEL");
    if is_intel
        && (joined.contains("ARC ")
            || joined.contains("ARC(TM)")
            || joined.contains("DATA CENTER GPU")
            || joined.contains("FLEX ")
            || joined.contains("MAX "))
    {
        return HardwareTier::IntelGpu;
    }

    HardwareTier::CpuRamBound
}

fn scan_nvidia_gpus() -> GpuScanResult {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return GpuScanResult::default();
    };
    if !out.status.success() {
        return GpuScanResult::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = GpuScanResult {
        vendor: "nvidia".to_string(),
        source: "nvidia-smi".to_string(),
        ..Default::default()
    };

    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            res.names.push(parts[0].to_string());
            let vram = parts[1].parse::<u64>().unwrap_or(0);
            res.total_vram_mib += vram;
            res.max_single_vram_mib = res.max_single_vram_mib.max(vram);
            if let Ok(cc) = parts[2].parse::<f32>() {
                if cc > res.max_cc_num {
                    res.max_cc_num = cc;
                    res.max_cc_str = parts[2].to_string();
                }
            }
        }
    }
    res
}

fn scan_amd_gpus() -> GpuScanResult {
    // 1. Prefer `amd-smi static --json` (ROCm 6+)
    if let Ok(out) = Command::new("amd-smi").args(["static", "--json"]).output() {
        if out.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                let entries = val
                    .get("gpu_data")
                    .and_then(|v| v.as_array())
                    .or_else(|| val.as_array());
                if let Some(arr) = entries {
                    let mut res = GpuScanResult {
                        vendor: "amd".to_string(),
                        source: "amd-smi".to_string(),
                        ..Default::default()
                    };
                    for item in arr {
                        let name = item
                            .pointer("/asic/market_name")
                            .or_else(|| item.pointer("/asic/vendor_name"))
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let Some(mut name) = name else { continue };
                        if let Some(gfx) = item
                            .pointer("/asic/target_graphics_version")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty() && !name.contains(s))
                        {
                            name = format!("{name} ({gfx})");
                        }
                        let vram_val = item
                            .pointer("/vram/size/value")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0);
                        let vram_unit = item
                            .pointer("/vram/size/unit")
                            .and_then(|v| v.as_str())
                            .unwrap_or("MB");
                        let vram_mib = match vram_unit.to_ascii_uppercase().as_str() {
                            "B" => vram_val / (1024 * 1024),
                            "KB" | "KIB" => vram_val / 1024,
                            "GB" | "GIB" => vram_val * 1024,
                            _ => vram_val,
                        };
                        res.names.push(name);
                        res.total_vram_mib += vram_mib;
                        res.max_single_vram_mib = res.max_single_vram_mib.max(vram_mib);
                    }
                    if !res.names.is_empty() {
                        return res;
                    }
                }
            }
        }
    }

    // 2. Fallback to `rocm-smi --showproductname --showmeminfo vram --json`
    if let Ok(out) = Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--json"])
        .output()
    {
        if out.status.success() {
            if let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(&out.stdout) {
                let mut res = GpuScanResult {
                    vendor: "amd".to_string(),
                    source: "rocm-smi".to_string(),
                    ..Default::default()
                };
                for (key, item) in map {
                    if !key.to_ascii_lowercase().starts_with("card") {
                        continue;
                    }
                    let Some(obj) = item.as_object() else {
                        continue;
                    };
                    let name = obj
                        .get("Card Series")
                        .or_else(|| obj.get("Card Model"))
                        .or_else(|| obj.get("Marketing Name"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let Some(name) = name else { continue };
                    let vram_bytes = obj
                        .get("VRAM Total Memory (B)")
                        .and_then(|v| {
                            v.as_u64()
                                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                        })
                        .unwrap_or(0);
                    let vram_mib = vram_bytes / (1024 * 1024);
                    res.names.push(name);
                    res.total_vram_mib += vram_mib;
                    res.max_single_vram_mib = res.max_single_vram_mib.max(vram_mib);
                }
                if !res.names.is_empty() {
                    return res;
                }
            }
        }
    }

    GpuScanResult::default()
}

fn scan_intel_gpus() -> GpuScanResult {
    // 1. Prefer `xpu-smi discovery -j` (Intel XPU Manager)
    if let Ok(out) = Command::new("xpu-smi").args(["discovery", "-j"]).output() {
        if out.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                if let Some(arr) = val.get("device_list").and_then(|v| v.as_array()) {
                    let mut res = GpuScanResult {
                        vendor: "intel".to_string(),
                        source: "xpu-smi".to_string(),
                        ..Default::default()
                    };
                    for item in arr {
                        let Some(name) = item
                            .get("device_name")
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };
                        res.names.push(name);
                    }
                    if !res.names.is_empty() {
                        return res;
                    }
                }
            }
        }
    }

    // 2. Fallback to `sycl-ls` (oneAPI / Level Zero GPU entries)
    if let Ok(out) = Command::new("sycl-ls").output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut res = GpuScanResult {
                vendor: "intel".to_string(),
                source: "sycl-ls".to_string(),
                ..Default::default()
            };
            for line in text.lines() {
                if !line.contains(":gpu:") {
                    continue;
                }
                if let Some((_, rest)) = line.split_once(']') {
                    let name = rest.split(',').nth(1).unwrap_or(rest).trim().to_string();
                    if !name.is_empty() && !res.names.contains(&name) {
                        res.names.push(name);
                    }
                }
            }
            if !res.names.is_empty() {
                return res;
            }
        }
    }

    GpuScanResult::default()
}

fn scan_macos_gpus(arch: &str) -> GpuScanResult {
    let Ok(out) = Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output()
    else {
        return GpuScanResult::default();
    };
    if !out.status.success() {
        return GpuScanResult::default();
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
        return GpuScanResult::default();
    };
    let Some(arr) = val.get("SPDisplaysDataType").and_then(|v| v.as_array()) else {
        return GpuScanResult::default();
    };
    let mut res = GpuScanResult {
        vendor: if arch == "aarch64" { "apple" } else { "" }.to_string(),
        source: "system_profiler".to_string(),
        ..Default::default()
    };
    for item in arr {
        if let Some(name) = item
            .get("sppci_model")
            .or_else(|| item.get("spdisplays_model"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            if res.vendor.is_empty() {
                let u = name.to_ascii_uppercase();
                if u.contains("AMD") || u.contains("RADEON") {
                    res.vendor = "amd".to_string();
                } else if u.contains("INTEL") {
                    res.vendor = "intel".to_string();
                } else if u.contains("APPLE") {
                    res.vendor = "apple".to_string();
                }
            }
            res.names.push(name);
        }
    }
    res
}

fn scan_lspci_gpus() -> GpuScanResult {
    let Ok(out) = Command::new("lspci").arg("-nn").output() else {
        return GpuScanResult::default();
    };
    if !out.status.success() {
        return GpuScanResult::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = GpuScanResult {
        source: "lspci".to_string(),
        ..Default::default()
    };

    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if !lower.contains("vga compatible controller")
            && !lower.contains("3d controller")
            && !lower.contains("display controller")
        {
            continue;
        }
        let Some((slot_and_class, desc_raw)) = line.split_once(": ") else {
            continue;
        };
        let slot = slot_and_class.split_whitespace().next().unwrap_or("");
        let desc = desc_raw.trim();
        let vendor = if lower.contains("[10de:") {
            "nvidia"
        } else if lower.contains("[1002:") {
            "amd"
        } else if lower.contains("[8086:") {
            "intel"
        } else {
            ""
        };
        if vendor.is_empty() {
            continue;
        }
        if res.vendor.is_empty() || (vendor == "nvidia" && res.vendor != "nvidia") {
            res.vendor = vendor.to_string();
        }

        // Strip trailing PCI ID bracket "[10de:15f8] (rev a1)" for cleaner display.
        let clean_name = desc
            .split(" (rev ")
            .next()
            .unwrap_or(desc)
            .trim()
            .to_string();
        let upper = clean_name.to_ascii_uppercase();

        if let Some((cc_str, cc_num)) = infer_compute_cap_from_name(&upper) {
            if cc_num > res.max_cc_num {
                res.max_cc_num = cc_num;
                res.max_cc_str = cc_str.to_string();
            }
        }

        // Best-effort VRAM from sysfs (AMD `mem_info_vram_total`, Intel `lmem_total_bytes`).
        let mut vram_mib = 0u64;
        if !slot.is_empty() {
            let pci_dir = format!("/sys/bus/pci/devices/0000:{slot}");
            for file in ["mem_info_vram_total", "lmem_total_bytes"] {
                if let Ok(s) = std::fs::read_to_string(format!("{pci_dir}/{file}")) {
                    if let Ok(bytes) = s.trim().parse::<u64>() {
                        vram_mib = bytes / (1024 * 1024);
                        break;
                    }
                }
            }
        }
        // Fallback: parse explicit "16GB" / "24GB" / "32GB" token from PCI product string.
        if vram_mib == 0 {
            for tok in upper.split(|c: char| !c.is_ascii_alphanumeric()) {
                if let Some(num_s) = tok.strip_suffix("GB") {
                    if let Ok(gb) = num_s.parse::<u64>() {
                        if (4..=256).contains(&gb) {
                            vram_mib = gb * 1024;
                            break;
                        }
                    }
                }
            }
        }

        res.names.push(clean_name);
        res.total_vram_mib += vram_mib;
        res.max_single_vram_mib = res.max_single_vram_mib.max(vram_mib);
    }

    res
}

fn scan_linux_cpu_ram(logical: u32) -> (String, u32, bool, bool, bool, u64) {
    let mut cpu_model = "Unknown CPU".to_string();
    let mut has_avx2 = false;
    let mut has_avx512 = false;
    let mut has_neon = false;
    let mut core_ids = std::collections::BTreeSet::new();

    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        let mut cur_phys = 0u32;
        for line in cpuinfo.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim();
                let v = v.trim();
                if k == "model name" && cpu_model == "Unknown CPU" {
                    cpu_model = v.to_string();
                } else if k == "flags" || k == "Features" {
                    if v.split_whitespace().any(|f| f == "avx2") {
                        has_avx2 = true;
                    }
                    if v.split_whitespace().any(|f| f == "avx512f") {
                        has_avx512 = true;
                    }
                    if v.split_whitespace().any(|f| f == "asimd" || f == "neon") {
                        has_neon = true;
                    }
                } else if k == "physical id" {
                    cur_phys = v.parse().unwrap_or(0);
                } else if k == "core id" {
                    if let Ok(cid) = v.parse::<u32>() {
                        core_ids.insert((cur_phys, cid));
                    }
                }
            }
        }
    }
    let physical = if core_ids.is_empty() {
        (logical / 2).max(1)
    } else {
        u32::try_from(core_ids.len()).unwrap_or(u32::MAX)
    };

    let mut ram_total_mib = 0u64;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                ram_total_mib = kb / 1024;
                break;
            }
        }
    }
    (
        cpu_model,
        physical,
        has_avx2,
        has_avx512,
        has_neon,
        ram_total_mib,
    )
}

fn scan_macos_cpu_ram(logical: u32) -> (String, u32, bool, bool, bool, u64) {
    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple Silicon".to_string());
    let phys = Command::new("sysctl")
        .args(["-n", "hw.physicalcpu"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u32>()
                .ok()
        })
        .unwrap_or(logical);
    let mem_bytes = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u64>()
                .ok()
        })
        .unwrap_or(0);
    let has_neon = std::env::consts::ARCH == "aarch64";
    (
        brand,
        phys,
        false,
        false,
        has_neon,
        mem_bytes / (1024 * 1024),
    )
}

/// Compute hardware-aware default launch settings for a model + engine from the SQLite rules DB,
/// falling back to heuristic rules when no saved/seeded entry matches.
pub(crate) fn recommended_model_defaults(
    hw: &HardwareProfile,
    engine: EngineKind,
    model_id: &str,
    model_size_bytes: u64,
) -> ModelHwDefaults {
    if let Some(rule) = lookup_model_hw_rule(model_id, hw.tier, engine) {
        return rule;
    }
    let lower = model_id.to_ascii_lowercase();
    let model_mib = model_size_bytes / (1024 * 1024);

    if hw.tier == HardwareTier::CpuRamBound {
        return ModelHwDefaults {
            single_gpu: false,
            cpu_only: !hw.has_vulkan,
            gpu_layers: Some(if hw.has_vulkan { "999" } else { "0" }.to_string()),
            extra_args: vec![
                "-b".into(),
                "512".into(),
                "-ub".into(),
                "512".into(),
                "-fa".into(),
                "on".into(),
            ],
            note: "CPU/RAM optimal batching & threads".into(),
        };
    }

    // Inkling 2 Mini on Tesla P100 (or any GPU with >12 GiB VRAM): run on 1 GPU to avoid PCIe loop hops.
    if (lower.contains("inkling-2") || lower.contains("inkling2"))
        && (hw.tier == HardwareTier::PascalP100 || hw.max_single_gpu_vram_mib > 12_288)
    {
        return ModelHwDefaults {
            single_gpu: true,
            cpu_only: false,
            gpu_layers: Some("999".to_string()),
            extra_args: vec![
                "-b".into(),
                "4096".into(),
                "-ub".into(),
                "2048".into(),
                "-fa".into(),
                "on".into(),
            ],
            note: "1 GPU (>12GB VRAM): eliminates PCIe loop hops on Inkling 2 Mini & locks Flash Attention on".into(),
        };
    }

    // Qwen4-35B-A3B on 2x P100: optimal MoE ubatch + balanced tensor split
    if crate::config::is_qwen4_model(model_id)
        && hw.tier == HardwareTier::PascalP100
        && hw.gpu_count >= 2
    {
        return ModelHwDefaults {
            single_gpu: false,
            cpu_only: false,
            gpu_layers: Some("999".to_string()),
            extra_args: vec![
                "-b".into(),
                "4096".into(),
                "-ub".into(),
                "4096".into(),
                "-ts".into(),
                "0.45,0.55".into(),
            ],
            note: "2x P100 MoE prefill optimization (~3x prefill)".into(),
        };
    }

    // Any model that comfortably fits on a single >12 GiB GPU: stream off 1 GPU by default.
    if hw.max_single_gpu_vram_mib > 12_288
        && model_mib > 0
        && model_mib + 2048 < hw.max_single_gpu_vram_mib
    {
        return ModelHwDefaults {
            single_gpu: true,
            cpu_only: false,
            gpu_layers: Some("999".to_string()),
            extra_args: Vec::new(),
            note: "Fits on single >12GB GPU — running on GPU 0".into(),
        };
    }

    ModelHwDefaults {
        single_gpu: false,
        cpu_only: false,
        gpu_layers: Some("999".to_string()),
        extra_args: Vec::new(),
        note: "Standard GPU offload".into(),
    }
}

/// Ranked inference engine option presented to the user after selecting a model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModelEngineOption {
    pub engine: EngineKind,
    pub display_name: String,
    pub installed: bool,
    pub recommended: bool,
    pub reason: String,
    pub flags_summary: String,
}

fn format_flags_summary(
    engine: EngineKind,
    model_id: &str,
    defaults: &ModelHwDefaults,
) -> String {
    if engine == EngineKind::Scream {
        if crate::config::is_inkling2_model(model_id) {
            let loops = crate::config::default_loop_count_for_model(model_id).unwrap_or(3);
            return format!("engine-inkling2/run.sh · INK2_LOOPS={loops} · Strata split");
        }
        return "Strata split engine · NVMe PLE streaming".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if defaults.single_gpu {
        parts.push("1 GPU".to_string());
    } else if defaults.cpu_only {
        parts.push("CPU".to_string());
    }
    if let Some(ref ngl) = defaults.gpu_layers {
        parts.push(format!("-ngl {ngl}"));
    }
    if !defaults.extra_args.is_empty() {
        parts.push(defaults.extra_args.join(" "));
    }
    if parts.is_empty() {
        defaults.note.clone()
    } else {
        format!("{} · {}", parts.join(" "), defaults.note)
    }
}

/// Return compatible LLM engines ordered with the best recommended engine at index 0.
///
/// Centralized here so future PXA / Scream-P100 updates only need changes in one place:
/// - **Inkling-2-Mini** & **Muse-Glimmer-1.5 (pure Q4_K)** → **Scream-P100** first (when installed / for Scream folders).
/// - **Most other LLMs** → **PXA** first on NVIDIA/CUDA/Pascal/Volta (or tier default).
pub(crate) fn recommended_engines_for_model(
    hw: &HardwareProfile,
    model_id: &str,
    model_path: &Path,
    model_size_bytes: u64,
    detected: &[crate::engines::DetectedEngine],
) -> Vec<ModelEngineOption> {
    let lower_id = model_id.to_ascii_lowercase();
    let lower_path = model_path.to_string_lossy().to_ascii_lowercase();
    let is_inkling2 = crate::config::is_inkling2_model(model_id)
        || crate::config::is_inkling2_model(&lower_path);
    let is_muse_glimmer = crate::config::is_muse_glimmer_model(model_id)
        || crate::config::is_muse_glimmer_model(&lower_path);
    let is_mistral5_nano = crate::config::is_nemochonk_model(model_id)
        || crate::config::is_nemochonk_model(&lower_path);
    let is_qwen4 = crate::config::is_qwen4_model(model_id)
        || crate::config::is_qwen4_model(&lower_path);
    let is_scream_dir = model_path.is_dir()
        && (model_path.join("profile.json").is_file()
            || (model_path.join("scales.st").is_file() && model_path.join("layer-00.st").is_file())
            || lower_path.contains("/scream/")
            || lower_id.contains("nvfp4"));
    let is_scream_compat = is_inkling2
        || is_muse_glimmer
        || is_mistral5_nano
        || is_qwen4
        || is_scream_dir
        || lower_id.contains("qwen3.5")
        || lower_id.contains("qwen3_5")
        || lower_id.contains("q35");

    let is_installed = |eng: EngineKind| detected.iter().any(|d| d.kind == eng && d.installed);

    let mut candidates: Vec<(EngineKind, String)> = Vec::new();
    let mut push_unique = |eng: EngineKind, reason: &str| {
        if !candidates.iter().any(|(e, _)| *e == eng) {
            candidates.push((eng, reason.to_string()));
        }
    };

    if is_scream_dir {
        push_unique(
            EngineKind::Scream,
            "Optimized Scream-P100 engine for this model directory",
        );
    } else if is_inkling2 {
        push_unique(
            EngineKind::Scream,
            "Optimized Strata / Inkling-2 engine for Inkling-2-Mini",
        );
        push_unique(
            EngineKind::Pxa,
            "PXA fallback with single-GPU Flash Attention tuning",
        );
        for (eng, reason, _) in hw.tier.recommended_engines(EngineCategory::Llm) {
            push_unique(eng, reason);
        }
    } else if is_qwen4 && hw.tier == HardwareTier::PascalP100 {
        if hw.gpu_count >= 2 {
            push_unique(
                EngineKind::Scream,
                "Recommended Scream-P100 engine-q4e for Qwen4-35B-A3B (2× P100: 118.6 tok/s decode, 2,048 tok/s prefill)",
            );
            push_unique(
                EngineKind::Pxa,
                "PXA fallback for Qwen4-35B-A3B (supports runtime LoRA & 1× P100 offload)",
            );
        } else {
            push_unique(
                EngineKind::Pxa,
                "Recommended PXA for Qwen4-35B-A3B on 1× P100 (-ot blk.(20-39).ffn_.*_exps.=CPU, 128K ctx, q8_0 KV)",
            );
            push_unique(
                EngineKind::Scream,
                "Scream-P100 engine-q4e (requires 2× P100)",
            );
        }
        for (eng, reason, _) in hw.tier.recommended_engines(EngineCategory::Llm) {
            push_unique(eng, reason);
        }
    } else if is_muse_glimmer && hw.tier == HardwareTier::PascalP100 {
        if hw.gpu_count >= 2 {
            push_unique(
                EngineKind::Scream,
                "Recommended Scream-P100 engine-mg + DFlash 2 (2× P100: Q4_K / Q4_K_M, 479 pp / 95–173 tg)",
            );
        } else {
            push_unique(
                EngineKind::Scream,
                "Scream-P100 mg-puli --gpus 1 for 6.9 GB ternary Loyal Puli 1.5 (74.3 pp / 14.0 tg, 7.71 GiB VRAM)",
            );
            push_unique(
                EngineKind::IkLlama,
                "ik_llama.cpp fallback for Q4_K / Q4_K_M on 1× P100 (engine-mg requires 2 GPUs)",
            );
        }
        for (eng, reason, _) in hw.tier.recommended_engines(EngineCategory::Llm) {
            if eng == EngineKind::Pxa {
                continue;
            }
            push_unique(eng, reason);
        }
    } else {
        // Default: PXA first on NVIDIA/CUDA tiers, otherwise follow hardware tier order.
        if matches!(
            hw.tier,
            HardwareTier::PascalP100
                | HardwareTier::PascalSm61
                | HardwareTier::VoltaSm70
                | HardwareTier::VoltaDataCenter
                | HardwareTier::RtxTensor
                | HardwareTier::NvidiaLowVram
        ) {
            push_unique(
                EngineKind::Pxa,
                "Best optimized CUDA / sm_60+ engine for most LLMs",
            );
        }
        for (eng, reason, _) in hw.tier.recommended_engines(EngineCategory::Llm) {
            if eng == EngineKind::Scream && !is_scream_compat {
                continue;
            }
            push_unique(eng, reason);
        }
        for eng in [
            EngineKind::Pxa,
            EngineKind::Llama,
            EngineKind::IkLlama,
            EngineKind::LlamaVulkan,
            EngineKind::LlamaRocm,
        ] {
            push_unique(eng, "Compatible LLM inference engine");
        }
        if hw.tier == HardwareTier::AppleSilicon {
            push_unique(EngineKind::Mlx, "Apple MLX (native Metal on Apple Silicon)");
        }
        if is_scream_compat {
            let reason = if is_muse_glimmer {
                "Scream-P100 engine-mg for Muse Glimmer 1.5 (requires pure Q4_K GGUF)"
            } else if is_mistral5_nano {
                "Scream-P100 engine-m5n for Mistral 5 Nano (MXFP4, requires >=52 GB RAM)"
            } else {
                "Scream-P100 Strata split engine (experimental)"
            };
            push_unique(EngineKind::Scream, reason);
        }
    }

    // Keep installed engines first (while preserving priority order), falling back to all candidates
    // if none are installed.
    let mut ordered: Vec<(EngineKind, String, bool)> = candidates
        .into_iter()
        .map(|(e, r)| {
            let inst = is_installed(e);
            (e, r, inst)
        })
        .filter(|(e, _, inst)| *inst || (is_scream_dir && *e == EngineKind::Scream))
        .collect();

    if ordered.is_empty() {
        let (fallback_eng, fallback_reason) = hw
            .tier
            .recommended_engines(EngineCategory::Llm)
            .into_iter()
            .next()
            .map_or(
                (
                    EngineKind::Pxa,
                    "Recommended LLM engine (install via Hardware & Install Engines)",
                ),
                |(e, r, _)| (e, r),
            );
        ordered.push((fallback_eng, fallback_reason.to_string(), false));
    }

    ordered
        .into_iter()
        .enumerate()
        .map(|(idx, (engine, reason, installed))| {
            let defaults = recommended_model_defaults(hw, engine, model_id, model_size_bytes);
            ModelEngineOption {
                engine,
                display_name: engine.display_name().to_string(),
                installed,
                recommended: idx == 0,
                reason,
                flags_summary: format_flags_summary(engine, model_id, &defaults),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tier_for(name: &str, vendor: &str, vram_mib: u64, cc: f32) -> HardwareTier {
        classify_tier("linux", "x86_64", &[name.to_string()], vendor, vram_mib, cc)
    }

    fn recommended_llm(tier: HardwareTier) -> Vec<EngineKind> {
        tier.recommended_engines(EngineCategory::Llm)
            .into_iter()
            .filter(|(_, reason, _)| reason.starts_with("Recommended"))
            .map(|(k, _, _)| k)
            .collect()
    }

    #[test]
    fn p100_recommends_pxa_and_scream() {
        let t = tier_for("Tesla P100-PCIE-16GB", "nvidia", 16384, 6.0);
        assert_eq!(t, HardwareTier::PascalP100);
        assert_eq!(
            recommended_llm(t),
            vec![EngineKind::Pxa, EngineKind::Scream]
        );
    }

    #[test]
    fn volta_sm70_recommends_pxa() {
        for (name, cc) in [
            ("Tesla V100-SXM2-16GB", 7.0),
            ("Tesla V100S-PCIE-32GB", 7.0),
            ("Quadro GV100", 7.0),
            ("TITAN V", 7.0),
            ("NVIDIA Unknown Volta", 7.0),
        ] {
            let t = tier_for(name, "nvidia", 16384, cc);
            assert_eq!(t, HardwareTier::VoltaSm70, "failed for {name}");
            assert_eq!(
                recommended_llm(t),
                vec![EngineKind::Pxa],
                "wrong recs for {name}"
            );
        }
    }

    #[test]
    fn pascal_sm61_over_8gb_recommends_pxa_not_scream() {
        for (name, vram, cc) in [
            ("Tesla P40", 24576, 6.1),
            ("NVIDIA GeForce GTX 1080 Ti", 11264, 6.1),
            ("TITAN Xp", 12288, 6.1),
            ("Quadro P6000", 24576, 6.1),
            ("Quadro P5000", 16384, 6.1),
            ("NVIDIA Corporation GP102 [GeForce GTX 1080 Ti]", 0, 0.0),
            ("Quadro P1000", 0, 0.0), // ensure P1000 does not match P100
        ] {
            let t = tier_for(name, "nvidia", vram, cc);
            assert_eq!(t, HardwareTier::PascalSm61, "failed for {name}");
            assert_eq!(
                recommended_llm(t),
                vec![EngineKind::Pxa],
                "wrong recs for {name}"
            );
        }
    }

    #[test]
    fn nvidia_8gb_recommends_ik_llama() {
        for (name, vram, cc) in [
            ("NVIDIA GeForce RTX 4060", 8188, 8.9),
            ("NVIDIA GeForce RTX 3070", 8192, 8.6),
            ("NVIDIA GeForce GTX 1080", 8192, 6.1),
            ("Quadro P4000", 8192, 6.1),
            ("NVIDIA GeForce GTX 1060 6GB", 6144, 6.1),
        ] {
            let t = tier_for(name, "nvidia", vram, cc);
            assert_eq!(t, HardwareTier::NvidiaLowVram, "failed for {name}");
            assert_eq!(
                recommended_llm(t),
                vec![EngineKind::IkLlama],
                "wrong recs for {name}"
            );
        }
    }

    #[test]
    fn amd_vulkan_vs_rocm_and_intel_arc() {
        for (name, vram) in [
            ("AMD Radeon RX 580 Series", 8192),
            ("AMD Radeon RX 480", 8192),
            ("AMD Radeon RX Vega 64", 8192),
            ("AMD Radeon VII", 16384),
            ("AMD Radeon RX 5700 XT", 8192),
        ] {
            let t = tier_for(name, "amd", vram, 0.0);
            assert_eq!(t, HardwareTier::AmdVulkan, "failed for {name}");
            assert_eq!(
                recommended_llm(t),
                vec![EngineKind::LlamaVulkan],
                "wrong recs for {name}"
            );
        }

        let arc = tier_for("Intel(R) Arc(TM) A770 Graphics", "intel", 16384, 0.0);
        assert_eq!(arc, HardwareTier::IntelGpu);
        assert_eq!(recommended_llm(arc), vec![EngineKind::LlamaVulkan]);

        for (name, vram) in [
            ("AMD Radeon RX 7900 XTX", 24576),
            ("AMD Radeon RX 9070 XT", 16384),
            ("AMD Radeon 8060S Graphics (gfx1151)", 0),
            ("AMD Ryzen AI Max+ 395 Strix Halo", 0),
        ] {
            let t = tier_for(name, "amd", vram, 0.0);
            assert_eq!(t, HardwareTier::AmdRocm, "failed for {name}");
            assert_eq!(
                recommended_llm(t),
                vec![EngineKind::LlamaRocm, EngineKind::LlamaVulkan],
                "wrong recs for {name}"
            );
        }
    }

    #[test]
    fn cpu_igpu_recommends_ik_llama_and_mac_recommends_only_mlx() {
        let cpu = classify_tier("linux", "x86_64", &[], "", 0, 0.0);
        assert_eq!(cpu, HardwareTier::CpuRamBound);
        assert_eq!(recommended_llm(cpu), vec![EngineKind::IkLlama]);

        let igpu = tier_for("Intel(R) UHD Graphics 770", "intel", 512, 0.0);
        assert_eq!(igpu, HardwareTier::CpuRamBound);
        assert_eq!(recommended_llm(igpu), vec![EngineKind::IkLlama]);

        let mac = classify_tier(
            "macos",
            "aarch64",
            &["Apple M3 Max".into()],
            "apple",
            0,
            0.0,
        );
        assert_eq!(mac, HardwareTier::AppleSilicon);
        let mac_all: Vec<EngineKind> = mac
            .recommended_engines(EngineCategory::Llm)
            .into_iter()
            .map(|(k, _, _)| k)
            .collect();
        assert_eq!(mac_all, vec![EngineKind::Mlx]);
    }

    #[test]
    fn datacenter_rtx_amd_intel_tiers() {
        assert_eq!(
            tier_for("NVIDIA A100-SXM4-80GB", "nvidia", 81920, 8.0),
            HardwareTier::VoltaDataCenter
        );
        assert_eq!(
            tier_for("NVIDIA GeForce RTX 4090", "nvidia", 24576, 8.9),
            HardwareTier::RtxTensor
        );
        assert_eq!(
            tier_for("AMD Radeon RX 7900 XTX", "amd", 24576, 0.0),
            HardwareTier::AmdRocm
        );
        assert_eq!(
            tier_for("Intel(R) Arc(TM) A770 Graphics", "intel", 16384, 0.0),
            HardwareTier::IntelGpu
        );
    }

    #[test]
    fn audiocpp_listed_in_stt_and_tts() {
        assert!(HardwareTier::PascalP100
            .recommended_engines(EngineCategory::Stt)
            .into_iter()
            .any(|(k, _, _)| k == EngineKind::AudioCpp));
        assert!(HardwareTier::PascalP100
            .recommended_engines(EngineCategory::Tts)
            .into_iter()
            .any(|(k, _, _)| k == EngineKind::AudioCpp));
    }

    #[test]
    fn audiocpp_macos_apple_silicon_and_intel() {
        let mut m_series = mock_hw(HardwareTier::AppleSilicon, "apple", "", 10);
        m_series.os = "macos".into();
        m_series.arch = "aarch64".into();
        assert_eq!(m_series.audiocpp_backend(), "metal");
        let tts_m: Vec<EngineKind> = m_series
            .tier
            .recommended_engines(EngineCategory::Tts)
            .into_iter()
            .map(|(e, _, _)| e)
            .collect();
        assert_eq!(tts_m.first(), Some(&EngineKind::AudioCpp));

        let mut intel_mac = mock_hw(HardwareTier::CpuRamBound, "intel", "", 6);
        intel_mac.os = "macos".into();
        intel_mac.arch = "x86_64".into();
        intel_mac.has_vulkan = true; // even if MoltenVK/Vulkan present
        assert_eq!(intel_mac.audiocpp_backend(), "cpu");
        let tts_i: Vec<EngineKind> = intel_mac
            .tier
            .recommended_engines(EngineCategory::Tts)
            .into_iter()
            .map(|(e, _, _)| e)
            .collect();
        assert_eq!(tts_i.first(), Some(&EngineKind::AudioCpp));
    }

    #[test]
    fn image_generation_engines_listed_and_comfyui_recommended() {
        let p100_img: Vec<EngineKind> = HardwareTier::PascalP100
            .recommended_engines(EngineCategory::Image)
            .into_iter()
            .map(|(e, _, _)| e)
            .collect();
        assert_eq!(p100_img.first(), Some(&EngineKind::ComfyUi));
        assert!(p100_img.contains(&EngineKind::Forge));
        assert!(p100_img.contains(&EngineKind::SdCpp));
    }

    #[test]
    fn catalog_includes_all_llm_engines_and_recommended_first() {
        let cat = HardwareTier::PascalP100.catalog_engines(EngineCategory::Llm);
        assert!(cat.len() >= 6);
        assert!(cat[0].recommended);
        assert_eq!(cat[0].kind, EngineKind::Pxa);
        assert!(cat.iter().any(|e| e.kind == EngineKind::IkLlama));
        assert!(cat.iter().any(|e| e.kind == EngineKind::LlamaVulkan));
        assert!(cat.iter().any(|e| e.kind == EngineKind::LlamaRocm));
    }

    fn mock_hw(tier: HardwareTier, vendor: &str, cap: &str, phys: u32) -> HardwareProfile {
        HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_model: "test".into(),
            physical_cores: phys,
            logical_cores: phys * 2,
            has_avx2: true,
            has_avx512: false,
            has_neon: false,
            ram_total_mib: 65536,
            gpu_count: 1,
            gpu_names: vec!["GPU".into()],
            gpu_vendor: vendor.into(),
            gpu_detect_source: "nvidia-smi".into(),
            total_vram_mib: 16384,
            max_single_gpu_vram_mib: 16384,
            max_compute_cap: cap.into(),
            has_vulkan: true,
            tier,
        }
    }

    #[test]
    fn muse_glimmer_p100_scream_rule_is_selected() {
        let mut p100 = mock_hw(HardwareTier::PascalP100, "nvidia", "6.0", 14);
        p100.gpu_count = 2;
        p100.total_vram_mib = 32768;
        let d = recommended_model_defaults(
            &p100,
            EngineKind::Scream,
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K",
            15_686_273_536,
        );
        assert!(!d.single_gpu);
        assert!(!d.cpu_only);
        assert_eq!(d.gpu_layers.as_deref(), Some("999"));
        assert!(d.extra_args.is_empty());

        let opts = recommended_engines_for_model(
            &p100,
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K",
            Path::new("/home/albert/Models/SCREAM/Muse-Glimmer-1.5-30B-Uncensored-Q4_K.gguf"),
            15_686_273_536,
            &[],
        );
        assert_eq!(opts.first().map(|o| o.engine), Some(EngineKind::Scream));
        assert!(!opts.iter().any(|o| o.engine == EngineKind::Pxa));
    }

    #[test]
    fn cascade3_and_nemochonk_p100_rules_are_selected() {
        let mut p100 = mock_hw(HardwareTier::PascalP100, "nvidia", "6.0", 14);
        p100.gpu_count = 2;
        p100.total_vram_mib = 32768;

        let c3 = recommended_model_defaults(
            &p100,
            EngineKind::Pxa,
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M",
            24_515_137_664,
        );
        assert!(!c3.single_gpu);
        assert!(!c3.cpu_only);
        assert_eq!(c3.gpu_layers.as_deref(), Some("999"));
        assert_eq!(c3.extra_args, vec!["-b", "2048", "-ub", "1024", "-fa", "on"]);

        let nc_ik = recommended_model_defaults(
            &p100,
            EngineKind::IkLlama,
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL",
            38_325_811_744,
        );
        assert!(!nc_ik.single_gpu);
        assert!(!nc_ik.cpu_only);
        assert_eq!(nc_ik.gpu_layers.as_deref(), Some("999"));
        assert!(nc_ik.extra_args.contains(&"-rtr".to_string()));
        assert!(nc_ik.extra_args.contains(&"-mqkv".to_string()));
        assert!(nc_ik.extra_args.contains(&"-ot".to_string()));

        let nc = recommended_model_defaults(
            &p100,
            EngineKind::Llama,
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL",
            38_325_811_744,
        );
        assert!(!nc.single_gpu);
        assert!(!nc.cpu_only);
        assert_eq!(nc.gpu_layers.as_deref(), Some("999"));
        assert_eq!(nc.extra_args, vec!["-b", "2048", "-ub", "1024", "-fa", "on"]);

        let cpu = mock_hw(HardwareTier::CpuRamBound, "cpu", "", 14);
        let nc_cpu_ik = recommended_model_defaults(
            &cpu,
            EngineKind::IkLlama,
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL",
            38_325_811_744,
        );
        assert!(nc_cpu_ik.cpu_only);
        assert_eq!(nc_cpu_ik.gpu_layers.as_deref(), Some("0"));
        assert_eq!(
            nc_cpu_ik.extra_args,
            vec!["-b", "2048", "-ub", "512", "-fa", "on", "-rtr"]
        );

        let c3_cpu_llama = recommended_model_defaults(
            &cpu,
            EngineKind::Llama,
            "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M",
            24_515_137_664,
        );
        assert!(c3_cpu_llama.cpu_only);
        assert_eq!(c3_cpu_llama.gpu_layers.as_deref(), Some("0"));
        assert_eq!(
            c3_cpu_llama.extra_args,
            vec!["-b", "2048", "-ub", "512", "-fa", "on"]
        );
    }

    #[test]
    fn audiocpp_pascal_volta_tuning_rules() {
        let p100 = mock_hw(HardwareTier::PascalP100, "nvidia", "6.0", 14);
        let p40 = mock_hw(HardwareTier::PascalSm61, "nvidia", "6.1", 12);
        let v100 = mock_hw(HardwareTier::VoltaSm70, "nvidia", "7.0", 16);
        let gtx1080 = mock_hw(HardwareTier::NvidiaLowVram, "nvidia", "6.1", 8);
        let rtx3060 = mock_hw(HardwareTier::NvidiaLowVram, "nvidia", "8.6", 8);
        let rtx4090 = mock_hw(HardwareTier::RtxTensor, "nvidia", "8.9", 16);

        assert!(p100.is_pascal_or_volta() && p100.has_fast_fp16_pascal_volta());
        assert!(v100.is_pascal_or_volta() && v100.has_fast_fp16_pascal_volta());
        assert!(p40.is_pascal_or_volta() && !p40.has_fast_fp16_pascal_volta());
        assert!(gtx1080.is_pascal_or_volta() && !gtx1080.has_fast_fp16_pascal_volta());
        assert!(!rtx3060.is_pascal_or_volta());
        assert!(!rtx4090.is_pascal_or_volta());

        let wake = recommended_audiocpp_tuning(&p100, "micro_wake_word", 4);
        assert_eq!(wake.backend, "cpu");
        assert_eq!(wake.threads, 1);

        let vad = recommended_audiocpp_tuning(&p100, "firered_vad", 4);
        assert_eq!(vad.backend, "cpu");
        assert_eq!(vad.threads, 14);

        let omni_p100 = recommended_audiocpp_tuning(&p100, "omnivoice", 4);
        assert_eq!(omni_p100.backend, "cuda");
        assert!(omni_p100
            .session_options
            .contains(&("omnivoice.perf_mode".into(), "flash_attention".into())));
        assert!(omni_p100
            .session_options
            .contains(&("omnivoice.weight_type".into(), "f16".into())));

        let volta_omni = recommended_audiocpp_tuning(&v100, "omnivoice", 4);
        assert!(volta_omni
            .session_options
            .contains(&("omnivoice.weight_type".into(), "f16".into())));

        let omni_p40 = recommended_audiocpp_tuning(&p40, "omnivoice", 4);
        assert!(omni_p40
            .session_options
            .contains(&("omnivoice.perf_mode".into(), "flash_attention".into())));
        assert!(!omni_p40
            .session_options
            .iter()
            .any(|(k, _)| k.contains("weight_type")));

        let sort = recommended_audiocpp_tuning(&p100, "sortformer_diar", 4);
        assert_eq!(sort.backend, "cuda");
        assert_eq!(sort.threads, 14);
        assert!(sort
            .session_options
            .contains(&("graph_capacity_mode".into(), "grow".into())));

        let rtx = recommended_audiocpp_tuning(&rtx4090, "omnivoice", 4);
        assert_eq!(rtx.backend, "cuda");
        assert_eq!(rtx.threads, 4);
        assert_eq!(rtx.session_options.len(), 0);
    }
}
