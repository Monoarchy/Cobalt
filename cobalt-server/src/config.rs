use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Resolves the running executable path, stripping Linux's `" (deleted)"` suffix when the binary
/// was replaced in-place (e.g. by `./install.sh`) and the original path exists on disk.
pub(crate) fn current_exe_path() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("Failed to locate current executable")?;
    if let Some(raw) = exe.to_str() {
        if let Some(stripped) = raw.strip_suffix(" (deleted)") {
            let candidate = PathBuf::from(stripped);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    Ok(exe)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub(crate) enum EngineCategory {
    Llm,
    Stt,
    Tts,
    Image,
}

impl EngineCategory {
    pub(crate) const fn all() -> [Self; 4] {
        [Self::Llm, Self::Stt, Self::Tts, Self::Image]
    }

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Llm => 0,
            Self::Stt => 1,
            Self::Tts => 2,
            Self::Image => 3,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "LLM",
            Self::Stt => "STT",
            Self::Tts => "TTS",
            Self::Image => "Image Generation",
        }
    }

    pub(crate) const fn as_lower(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Stt => "stt",
            Self::Tts => "tts",
            Self::Image => "image",
        }
    }

    pub(crate) fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" | "chat" | "text" | "8080" => Some(Self::Llm),
            "stt" | "sst" | "asr" | "whisper" | "transcription" | "8081" => Some(Self::Stt),
            "tts" | "speech" | "audio" | "voice" | "8082" => Some(Self::Tts),
            "image" | "img" | "images" | "image-gen" | "diffusion" | "sd" | "8083" => {
                Some(Self::Image)
            }
            _ => None,
        }
    }

    pub(crate) const fn badge(self) -> &'static str {
        match self {
            Self::Llm => "[LLM]",
            Self::Stt => "[STT]",
            Self::Tts => "[TTS]",
            Self::Image => "[IMG]",
        }
    }

    /// Public serving port by engine category: LLM=8080, STT=8081, TTS=8082, Image=8083.
    pub(crate) const fn default_port(self) -> u16 {
        match self {
            Self::Llm => 8080,
            Self::Stt => 8081,
            Self::Tts => 8082,
            Self::Image => 8083,
        }
    }

    /// Internal loopback backend port by category so LLM, STT, TTS, and Image never collide.
    pub(crate) const fn internal_backend_port(self) -> u16 {
        match self {
            Self::Llm => 18080,
            Self::Stt => 18081,
            Self::Tts => 18082,
            Self::Image => 18083,
        }
    }
}

/// Top-level category cards shown on the Cobalt Server home screen.
///
/// Maps onto the 4 underlying `EngineCategory` slots while promoting ComfyUI
/// to its own first-class category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HomeCategory {
    Llm,
    Tts,
    Stt,
    ComfyUi,
    Image,
}

impl HomeCategory {
    pub(crate) const fn all() -> [Self; 5] {
        [
            Self::Llm,
            Self::Tts,
            Self::Stt,
            Self::ComfyUi,
            Self::Image,
        ]
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "LLMs",
            Self::Tts => "Text-to-Speech",
            Self::Stt => "Speech-to-Text",
            Self::ComfyUi => "ComfyUI",
            Self::Image => "Image Generation",
        }
    }

    pub(crate) const fn as_lower(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Tts => "tts",
            Self::Stt => "stt",
            Self::ComfyUi => "comfy_ui",
            Self::Image => "image",
        }
    }

    pub(crate) const fn display_name(self) -> &'static str {
        self.as_str()
    }

    pub(crate) const fn subtitle(self) -> &'static str {
        match self {
            Self::Llm => "Large language models (model-first with recommended engine)",
            Self::Tts => "PocketTTS, Qwen3-TTS, Higgs Audio v2, XTTS",
            Self::Stt => "Whisper.cpp transcription & voice input",
            Self::ComfyUi => "Node-based diffusion server & workflows",
            Self::Image => "Forge & stable-diffusion.cpp checkpoints",
        }
    }

    pub(crate) const fn port(self) -> u16 {
        self.engine_category().default_port()
    }

    pub(crate) const fn engine_category(self) -> EngineCategory {
        match self {
            Self::Llm => EngineCategory::Llm,
            Self::Tts => EngineCategory::Tts,
            Self::Stt => EngineCategory::Stt,
            Self::ComfyUi | Self::Image => EngineCategory::Image,
        }
    }

    pub(crate) fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" | "llms" | "chat" | "text" => Some(Self::Llm),
            "tts" | "speech" | "voice" | "text-to-speech" | "text_to_speech" => Some(Self::Tts),
            "stt" | "sst" | "asr" | "whisper" | "speech-to-text" | "speech_to_text" => {
                Some(Self::Stt)
            }
            "comfy_ui" | "comfyui" | "comfy" | "comfy-ui" => Some(Self::ComfyUi),
            "image" | "img" | "images" | "image-gen" | "image_gen" | "diffusion" | "forge"
            | "sdcpp" => Some(Self::Image),
            _ => None,
        }
    }

    pub(crate) const fn from_engine(engine: EngineKind) -> Self {
        match engine {
            EngineKind::ComfyUi => Self::ComfyUi,
            _ => match engine.category() {
                EngineCategory::Llm => Self::Llm,
                EngineCategory::Tts => Self::Tts,
                EngineCategory::Stt => Self::Stt,
                EngineCategory::Image => Self::Image,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum EngineKind {
    Pxa,
    Scream,
    Llama,
    LlamaVulkan,
    LlamaRocm,
    IkLlama,
    Mlx,
    Whisper,
    Higgs,
    Xtts,
    AudioCpp,
    ComfyUi,
    Forge,
    SdCpp,
}

impl EngineKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Pxa => "pxa",
            Self::Scream => "scream",
            Self::Llama => "llama",
            Self::LlamaVulkan => "llama-vulkan",
            Self::LlamaRocm => "llama-rocm",
            Self::IkLlama => "ik_llama",
            Self::Mlx => "mlx",
            Self::Whisper => "whisper",
            Self::Higgs => "higgs",
            Self::Xtts => "xtts",
            Self::AudioCpp => "audiocpp",
            Self::ComfyUi => "comfyui",
            Self::Forge => "forge",
            Self::SdCpp => "sdcpp",
        }
    }

    pub(crate) const fn category(self) -> EngineCategory {
        match self {
            Self::Pxa
            | Self::Scream
            | Self::Llama
            | Self::LlamaVulkan
            | Self::LlamaRocm
            | Self::IkLlama
            | Self::Mlx => EngineCategory::Llm,
            Self::Whisper => EngineCategory::Stt,
            Self::Higgs | Self::Xtts | Self::AudioCpp => EngineCategory::Tts,
            Self::ComfyUi | Self::Forge | Self::SdCpp => EngineCategory::Image,
        }
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "Used as a function pointer in Option::filter(&EngineKind) in webchat.rs"
    )]
    pub(crate) fn is_llm(&self) -> bool {
        self.category() == EngineCategory::Llm
    }

    pub(crate) const fn default_port(self) -> u16 {
        self.category().default_port()
    }

    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::Pxa => "PXA (CUDA / sm_60 optimized llama-server)",
            Self::Scream => "Scream-P100 (Strata split engine)",
            Self::Llama => "llama.cpp (llama-server · CUDA / CPU)",
            Self::LlamaVulkan => "llama.cpp-vulkan (llama-server · Vulkan)",
            Self::LlamaRocm => "llama.cpp-rocm (llama-server · ROCm/HIP)",
            Self::IkLlama => "ik_llama.cpp (CUDA + CPU / CPU-only)",
            Self::Mlx => "Apple MLX (mlx-lm · Metal)",
            Self::Whisper => "whisper.cpp (whisper-server)",
            Self::Higgs => "Higgs Audio v2 (Boson AI 3B TTS)",
            Self::Xtts => "XTTS (xtts-api-server / Coqui XTTS-v2)",
            Self::AudioCpp => "audio.cpp (audiocpp_server · GGML TTS/STT/Audio)",
            Self::ComfyUi => "ComfyUI (Node-based Diffusion Server)",
            Self::Forge => "Forge (Stable Diffusion WebUI Forge)",
            Self::SdCpp => "stable-diffusion.cpp (Native C++/GGML)",
        }
    }

    pub(crate) const fn short_name(self) -> &'static str {
        match self {
            Self::Pxa => "pxa",
            Self::Scream => "scream",
            Self::Llama => "llama",
            Self::LlamaVulkan => "llama-vulkan",
            Self::LlamaRocm => "llama-rocm",
            Self::IkLlama => "ik_llama",
            Self::Mlx => "mlx",
            Self::Whisper => "whisper",
            Self::Higgs => "higgs",
            Self::Xtts => "xtts",
            Self::AudioCpp => "audiocpp",
            Self::ComfyUi => "comfyui",
            Self::Forge => "forge",
            Self::SdCpp => "sdcpp",
        }
    }

    pub(crate) const fn all() -> &'static [Self] {
        &[
            Self::Pxa,
            Self::Scream,
            Self::Llama,
            Self::LlamaVulkan,
            Self::LlamaRocm,
            Self::IkLlama,
            Self::Mlx,
            Self::Whisper,
            Self::Higgs,
            Self::Xtts,
            Self::AudioCpp,
            Self::ComfyUi,
            Self::Forge,
            Self::SdCpp,
        ]
    }

    pub(crate) fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pxa" | "pxa-server" => Some(Self::Pxa),
            "scream" | "scream-p100" => Some(Self::Scream),
            "llama" | "llama.cpp" | "llama-server" => Some(Self::Llama),
            "llama-vulkan" | "llama.cpp-vulkan" | "llama-server-vulkan" | "llamavulkan" => {
                Some(Self::LlamaVulkan)
            }
            "llama-rocm" | "llama.cpp-rocm" | "llama-server-rocm" | "llamarocm" | "llama-hip" => {
                Some(Self::LlamaRocm)
            }
            "ik_llama" | "ik-llama" | "ik_llama.cpp" | "ik-llama.cpp" | "ik-llama-server"
            | "ikllama" => Some(Self::IkLlama),
            "mlx" | "mlx-lm" | "mlx_lm" => Some(Self::Mlx),
            "whisper" | "whisper.cpp" | "whisper-server" => Some(Self::Whisper),
            "higgs" | "higgs-v2" | "higgs-audio" | "higgs-server" => Some(Self::Higgs),
            "xtts" | "xtts-v2" | "xtts-api-server" | "coqui-xtts" => Some(Self::Xtts),
            "audiocpp" | "audio.cpp" | "audio_cpp" | "audio-cpp" | "audiocpp_server"
            | "audiocpp-server" => Some(Self::AudioCpp),
            "comfyui" | "comfy" | "comfy-ui" | "comfyui-server" => Some(Self::ComfyUi),
            "forge" | "sd-forge" | "webui-forge" | "forge-server" => Some(Self::Forge),
            "sdcpp" | "sd.cpp" | "sd-cpp" | "stable-diffusion.cpp" | "sd-server" => {
                Some(Self::SdCpp)
            }
            _ => None,
        }
    }
}

/// How ngram / engram embeddings are served. Default is NVMe/SSD direct streaming (NOT RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub(crate) enum NgramStorageMode {
    #[default]
    Nvme,
    Ram,
}

impl NgramStorageMode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Ram => "ram",
        }
    }
}

/// KV cache precision/quantization mode for PXA / llama.cpp backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub(crate) enum KvCacheType {
    #[default]
    Fp16,
    Q8,
    Q4,
}

impl KvCacheType {
    pub(crate) const fn all() -> &'static [Self] {
        &[Self::Fp16, Self::Q8, Self::Q4]
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }

    pub(crate) const fn cli_value(self) -> &'static str {
        match self {
            Self::Fp16 => "f16",
            Self::Q8 => "q8_0",
            Self::Q4 => "q4_0",
        }
    }

    /// Relative KV cache byte size compared to fp16 (32-element block sizes for `q8_0/q4_0`).
    pub(crate) fn bytes_ratio(self) -> f64 {
        match self {
            Self::Fp16 => 1.0,
            Self::Q8 => 34.0 / 64.0,
            Self::Q4 => 18.0 / 64.0,
        }
    }

    pub(crate) const fn next(self) -> Self {
        match self {
            Self::Fp16 => Self::Q8,
            Self::Q8 => Self::Q4,
            Self::Q4 => Self::Fp16,
        }
    }

    pub(crate) const fn prev(self) -> Self {
        match self {
            Self::Fp16 => Self::Q4,
            Self::Q8 => Self::Fp16,
            Self::Q4 => Self::Q8,
        }
    }

    /// PXA's measured default KV type for a given model ID.
    pub(crate) fn default_for_model(model_id: &str) -> Self {
        let lower = model_id.to_ascii_lowercase();
        if is_qwen4_model(model_id) || lower.contains("flash-next") || lower.contains("flashnext") {
            Self::Q8
        } else {
            Self::Fp16
        }
    }
}

/// Saved per-model configuration (persisted so users don't get re-prompted).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SavedModelConfig {
    /// Clean model ID (file stem or folder name).
    pub id: String,
    /// Path to the primary model file (or folder if single-entry).
    pub model_file: PathBuf,
    /// Whether this model was detected as an ngram/engram folder model.
    #[serde(default)]
    pub is_ngram_folder: bool,
    /// Optional path to the engram / ngram embedding table file (NOT the model).
    #[serde(default)]
    pub engram_table_file: Option<PathBuf>,
    /// Where ngram embeddings run: NVMe/SSD by default (NOT RAM).
    #[serde(default)]
    pub ngram_storage: NgramStorageMode,
    /// Context size override (default 8192).
    #[serde(default = "default_ctx_size")]
    pub ctx_size: u32,
    /// Offload KV cache to system RAM when context exceeds GPU VRAM.
    #[serde(default)]
    pub kv_offload_ram: bool,
    /// KV cache quantization (`fp16`, `q8`, `q4`). None = model/engine default.
    #[serde(default)]
    pub kv_cache_type: Option<KvCacheType>,
    /// GPU layers override (`auto`, `all`, `0`, or a number).
    #[serde(default = "default_gpu_layers")]
    pub n_gpu_layers: String,
    /// Engine override for this model (if any).
    #[serde(default)]
    pub engine: Option<EngineKind>,
    /// Extra args appended to engine invocation.
    #[serde(default)]
    pub extra_args: Vec<String>,
    /// Optional default thinking/reasoning effort for this model (e.g. "off", "low", "high", "xhigh").
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional recurrent loop count override for looped models (e.g. Inkling 2 Mini: 1..=6).
    #[serde(default)]
    pub loop_count: Option<u32>,
    /// Selected `LoRA` adapter GGUF paths to pass via `--lora`.
    #[serde(default)]
    pub lora_adapters: Vec<PathBuf>,
    /// Run STT/TTS model on CPU / System RAM only (keeps 100% of GPU VRAM free for LLMs).
    #[serde(default)]
    pub audio_cpu_only: bool,
    /// Optional GPU VRAM allocation budget in MiB for STT/TTS (`None` = auto).
    #[serde(default)]
    pub audio_vram_limit_mib: Option<u64>,
    /// Optional System RAM allocation budget in MiB for STT/TTS (`None` = auto).
    #[serde(default)]
    pub audio_ram_limit_mib: Option<u64>,
    /// Whether the user has explicitly confirmed/saved this model's engram config.
    #[serde(default)]
    pub confirmed: bool,
}

pub(crate) fn default_lora_adapters_dir() -> PathBuf {
    home_dir().join("cobalt-server").join("lora-adapters")
}

pub(crate) fn discover_lora_adapters(cfg: &CobaltServerConfig) -> Vec<PathBuf> {
    let default_dir = default_lora_adapters_dir();
    let _unused = std::fs::create_dir_all(&default_dir);

    let mut search_dirs: Vec<PathBuf> = vec![default_dir];
    let models_dir = cfg.models_dir.clone();
    if let Some(parent) = models_dir.parent() {
        let sibling = parent.join("lora-adapters");
        if sibling.is_dir() && !search_dirs.contains(&sibling) {
            search_dirs.push(sibling);
        }
    }
    let child = models_dir.join("lora-adapters");
    if child.is_dir() && !search_dirs.contains(&child) {
        search_dirs.push(child);
    }
    let legacy = home_dir().join("Models").join("lora-adapters");
    if legacy.is_dir() && !search_dirs.contains(&legacy) {
        search_dirs.push(legacy);
    }

    let mut adapters: Vec<PathBuf> = Vec::new();
    for dir in search_dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && !adapters.contains(&path)
                {
                    adapters.push(path);
                }
            }
        }
    }
    adapters.sort();
    adapters
}

pub(crate) fn is_qwen4_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("qwen4")
}

pub(crate) fn is_lfm3_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("lfm3")
}

pub(crate) fn is_qwen4_loop_model(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("qwen4exp") || lower.contains("pxa-loop")
}

pub(crate) fn is_inkling2_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("inkling2")
}

pub(crate) fn is_muse_glimmer_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("museglimmer") || norm.contains("glimmer15") || norm.contains("loyalpuli")
}

pub(crate) fn is_nemotron_cascade3_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("nemotronlabscascade3")
        || norm.contains("nemotroncascade3")
        || norm.contains("cascade330b")
}

pub(crate) fn is_nemochonk_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect();
    norm.contains("nemochonk") || norm.contains("mistral5nano") || norm.contains("m5n")
}

pub(crate) fn supports_looping(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    is_inkling2_model(model_id)
        || is_qwen4_loop_model(model_id)
        || lower.contains("luceloop")
        || lower.contains("sensenova_loop")
        || lower.contains("loop-9b")
}

pub(crate) fn supported_loops_for_model(model_id: &str) -> Vec<u32> {
    if supports_looping(model_id) {
        vec![1, 2, 3, 4, 5, 6]
    } else {
        Vec::new()
    }
}

pub(crate) fn default_loop_count_for_model(model_id: &str) -> Option<u32> {
    if is_inkling2_model(model_id) {
        Some(3)
    } else if supports_looping(model_id) {
        Some(2)
    } else {
        None
    }
}

pub(crate) fn supported_efforts_for_model(model_id: &str) -> Vec<&'static str> {
    if is_qwen4_model(model_id) {
        vec!["off", "low", "high", "xhigh"]
    } else if is_inkling2_model(model_id) {
        vec!["off", "minimal", "low", "medium", "high", "xhigh"]
    } else if is_muse_glimmer_model(model_id) {
        vec!["low", "medium", "high", "xhigh"]
    } else if is_nemochonk_model(model_id) {
        vec!["low", "high", "max"]
    } else {
        vec!["off", "low", "medium", "high", "xhigh"]
    }
}

pub(crate) fn normalize_effort_for_model(model_id: &str, effort: &str) -> String {
    let lower = effort.trim().to_ascii_lowercase();
    if is_qwen4_model(model_id) {
        match lower.as_str() {
            "off" | "none" | "0" => "off".to_string(),
            "minimal" | "low" => "low".to_string(),
            "xhigh" | "max" => "xhigh".to_string(),
            // "medium" | "med" | "high" and unrecognized values map to "high"
            _ => "high".to_string(),
        }
    } else if is_inkling2_model(model_id) {
        match lower.as_str() {
            "off" | "none" => "off".to_string(),
            "minimal" => "minimal".to_string(),
            "low" => "low".to_string(),
            "medium" | "med" => "medium".to_string(),
            "high" => "high".to_string(),
            "xhigh" | "max" => "xhigh".to_string(),
            other => other.to_string(),
        }
    } else if is_muse_glimmer_model(model_id) {
        match lower.as_str() {
            "off" | "none" | "0" | "minimal" | "low" => "low".to_string(),
            "medium" | "med" => "medium".to_string(),
            "high" => "high".to_string(),
            // "xhigh" | "max" and unrecognized values map to Muse Glimmer 1.5's default "xhigh"
            _ => "xhigh".to_string(),
        }
    } else if is_nemochonk_model(model_id) {
        match lower.as_str() {
            "off" | "none" | "0" | "minimal" | "low" => "low".to_string(),
            "xhigh" | "max" => "max".to_string(),
            // default High for Mistral 5 Nano Preview
            _ => "high".to_string(),
        }
    } else {
        match lower.as_str() {
            "none" => "off".to_string(),
            "max" => "xhigh".to_string(),
            other => other.to_string(),
        }
    }
}

const fn default_ctx_size() -> u32 {
    8192
}

fn default_gpu_layers() -> String {
    "auto".to_string()
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}

const fn default_port() -> u16 {
    8080
}

fn default_threads() -> u32 {
    std::thread::available_parallelism().map_or(8, |n| {
        u32::try_from((n.get() / 2).max(1)).unwrap_or(u32::MAX)
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CobaltServerConfig {
    #[serde(default)]
    pub setup_complete: bool,
    pub engine: EngineKind,
    /// Configured models directory (defaults to `~/cobalt-server/models/<engine>`).
    pub models_dir: PathBuf,
    /// Optional additional model search directories (e.g. legacy `~/Models`).
    #[serde(default)]
    pub extra_model_dirs: Vec<PathBuf>,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_ctx_size")]
    pub ctx_size: u32,
    /// Default KV cache RAM offloading when context exceeds GPU VRAM.
    #[serde(default)]
    pub kv_offload_ram: bool,
    /// Last user-selected total GPU VRAM budget (MiB) used to auto-recalibrate context on remote model switch.
    #[serde(default)]
    pub target_vram_mib: Option<u64>,
    /// Last user-selected RAM offload budget (MiB) used to auto-recalibrate context on remote model switch.
    #[serde(default)]
    pub target_ram_offload_mib: u64,
    #[serde(default = "default_threads")]
    pub threads: u32,
    #[serde(default = "default_gpu_layers")]
    pub n_gpu_layers: String,
    /// Optional Bearer API key (empty = open LAN access, default).
    #[serde(default)]
    pub api_key: String,
    /// Last active model ID.
    #[serde(default)]
    pub active_model: Option<String>,
    /// Custom binary paths (optional overrides).
    #[serde(default)]
    pub pxa_bin: Option<PathBuf>,
    #[serde(default)]
    pub scream_dir: Option<PathBuf>,
    #[serde(default)]
    pub llama_bin: Option<PathBuf>,
    #[serde(default)]
    pub llama_vulkan_bin: Option<PathBuf>,
    #[serde(default)]
    pub llama_rocm_bin: Option<PathBuf>,
    #[serde(default)]
    pub ik_llama_bin: Option<PathBuf>,
    #[serde(default)]
    pub mlx_bin: Option<PathBuf>,
    #[serde(default)]
    pub whisper_bin: Option<PathBuf>,
    #[serde(default)]
    pub higgs_bin: Option<PathBuf>,
    #[serde(default)]
    pub xtts_bin: Option<PathBuf>,
    #[serde(default)]
    pub audiocpp_bin: Option<PathBuf>,
    #[serde(default)]
    pub comfyui_bin: Option<PathBuf>,
    #[serde(default)]
    pub forge_bin: Option<PathBuf>,
    #[serde(default)]
    pub sdcpp_bin: Option<PathBuf>,
    /// Default ngram storage mode (NVMe/SSD by default, NOT RAM).
    #[serde(default)]
    pub default_ngram_storage: NgramStorageMode,
    /// Saved per-model configs keyed by model ID.
    #[serde(default)]
    pub models: BTreeMap<String, SavedModelConfig>,
}

impl Default for CobaltServerConfig {
    fn default() -> Self {
        let engine = EngineKind::Pxa;
        Self {
            setup_complete: false,
            engine,
            models_dir: default_models_dir_for_engine(engine),
            extra_model_dirs: Vec::new(),
            host: default_host(),
            port: default_port(),
            ctx_size: default_ctx_size(),
            kv_offload_ram: false,
            target_vram_mib: None,
            target_ram_offload_mib: 0,
            threads: default_threads(),
            n_gpu_layers: default_gpu_layers(),
            api_key: String::new(),
            active_model: None,
            pxa_bin: None,
            scream_dir: None,
            llama_bin: None,
            llama_vulkan_bin: None,
            llama_rocm_bin: None,
            ik_llama_bin: None,
            mlx_bin: None,
            whisper_bin: None,
            higgs_bin: None,
            xtts_bin: None,
            audiocpp_bin: None,
            comfyui_bin: None,
            forge_bin: None,
            sdcpp_bin: None,
            default_ngram_storage: NgramStorageMode::Nvme,
            models: BTreeMap::new(),
        }
    }
}

pub(crate) fn home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub(crate) fn config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| home_dir().join(".config"))
        .join("cobalt-server")
        .join("config.toml")
}

pub(crate) fn state_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local/share"))
        .join("cobalt-server")
}

/// Default models directory starts at home: `~/cobalt-server/models/<engine>` (shared `image/` for Image Generation engines)
pub(crate) fn default_models_dir_for_engine(engine: EngineKind) -> PathBuf {
    let sub = if engine.category() == EngineCategory::Image {
        "image"
    } else {
        engine.short_name()
    };
    home_dir().join("cobalt-server").join("models").join(sub)
}

pub(crate) fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        return home_dir();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    PathBuf::from(trimmed)
}

impl CobaltServerConfig {
    pub(crate) fn load() -> Result<Self> {
        let path = config_path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        let cfg: Self =
            toml::from_str(&text).with_context(|| format!("failed parsing {}", path.display()))?;
        Ok(cfg)
    }

    pub(crate) fn save(&self) -> Result<()> {
        let path = config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text)
            .with_context(|| format!("failed writing {}", path.display()))?;
        Ok(())
    }

    pub(crate) fn ensure_models_dir(&self) -> Result<()> {
        std::fs::create_dir_all(&self.models_dir)?;
        Ok(())
    }

    pub(crate) fn search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![self.models_dir.clone()];
        for d in &self.extra_model_dirs {
            if !dirs.contains(d) {
                dirs.push(d.clone());
            }
        }
        let legacy = home_dir().join("Models");
        match self.engine.category() {
            EngineCategory::Llm => {
                // Only standard llama.cpp/PXA-compatible engines scan the shared BOTH folder.
                // Scream-P100 only supports its own compiled engines (Inkling-2-Mini / Qwen3.5).
                if self.engine != EngineKind::Scream {
                    if let Some(parent) = self.models_dir.parent() {
                        let both = parent.join("BOTH");
                        if both.is_dir() && !dirs.contains(&both) {
                            dirs.push(both);
                        }
                    }
                }
                if legacy.is_dir() && !dirs.contains(&legacy) {
                    dirs.push(legacy);
                }
            }
            EngineCategory::Stt => {
                for sub in ["WHISPER", "whisper"] {
                    let candidate = legacy.join(sub);
                    if candidate.is_dir() && !dirs.contains(&candidate) {
                        dirs.push(candidate);
                    }
                }
            }
            EngineCategory::Tts => {
                let subs: &[&str] = match self.engine {
                    EngineKind::Higgs => &["HIGGS", "higgs"],
                    EngineKind::Xtts => &["XTTS", "xtts"],
                    EngineKind::AudioCpp => &[
                        "AUDIOCPP",
                        "audiocpp",
                        "AUDIO.CPP",
                        "audio.cpp",
                        "AUDIO",
                        "audio",
                    ],
                    _ => &[],
                };
                for sub in subs {
                    let candidate = legacy.join(sub);
                    if candidate.is_dir() && !dirs.contains(&candidate) {
                        dirs.push(candidate);
                    }
                }
            }
            EngineCategory::Image => {
                let shared = home_dir().join("cobalt-server/models/image");
                if shared.is_dir() && !dirs.contains(&shared) {
                    dirs.push(shared);
                }
                for extra in [
                    home_dir().join("ComfyUI/models/checkpoints"),
                    home_dir().join("stable-diffusion-webui-forge/models/Stable-diffusion"),
                    legacy.join("IMAGE"),
                    legacy.join("image"),
                ] {
                    if extra.is_dir() && !dirs.contains(&extra) {
                        dirs.push(extra);
                    }
                }
            }
        }
        dirs
    }

    pub(crate) fn get_or_create_model_config(
        &self,
        model_id: &str,
        model_file: &Path,
        is_ngram_folder: bool,
    ) -> SavedModelConfig {
        if let Some(existing) = self.models.get(model_id) {
            return existing.clone();
        }
        SavedModelConfig {
            id: model_id.to_string(),
            model_file: model_file.to_path_buf(),
            is_ngram_folder,
            engram_table_file: None,
            ngram_storage: self.default_ngram_storage,
            ctx_size: self.ctx_size,
            kv_offload_ram: self.kv_offload_ram,
            kv_cache_type: None,
            n_gpu_layers: self.n_gpu_layers.clone(),
            engine: Some(self.engine),
            extra_args: Vec::new(),
            reasoning_effort: None,
            loop_count: None,
            lora_adapters: Vec::new(),
            audio_cpu_only: false,
            audio_vram_limit_mib: None,
            audio_ram_limit_mib: None,
            confirmed: !is_ngram_folder,
        }
    }
}
