use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum EngineCategory {
    Llm,
    Stt,
    Tts,
    Image,
}

impl EngineCategory {
    pub const fn all() -> [EngineCategory; 4] {
        [
            EngineCategory::Llm,
            EngineCategory::Stt,
            EngineCategory::Tts,
            EngineCategory::Image,
        ]
    }

    pub const fn index(self) -> usize {
        match self {
            EngineCategory::Llm => 0,
            EngineCategory::Stt => 1,
            EngineCategory::Tts => 2,
            EngineCategory::Image => 3,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            EngineCategory::Llm => "LLM",
            EngineCategory::Stt => "STT",
            EngineCategory::Tts => "TTS",
            EngineCategory::Image => "Image Generation",
        }
    }

    pub fn as_lower(&self) -> &'static str {
        match self {
            EngineCategory::Llm => "llm",
            EngineCategory::Stt => "stt",
            EngineCategory::Tts => "tts",
            EngineCategory::Image => "image",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" | "chat" | "text" | "8080" => Some(EngineCategory::Llm),
            "stt" | "sst" | "asr" | "whisper" | "transcription" | "8081" => Some(EngineCategory::Stt),
            "tts" | "speech" | "audio" | "voice" | "8082" => Some(EngineCategory::Tts),
            "image" | "img" | "images" | "image-gen" | "diffusion" | "sd" | "8083" => {
                Some(EngineCategory::Image)
            }
            _ => None,
        }
    }

    pub fn badge(&self) -> &'static str {
        match self {
            EngineCategory::Llm => "[LLM]",
            EngineCategory::Stt => "[STT]",
            EngineCategory::Tts => "[TTS]",
            EngineCategory::Image => "[IMG]",
        }
    }

    /// Public serving port by engine category: LLM=8080, STT=8081, TTS=8082, Image=8083.
    pub fn default_port(&self) -> u16 {
        match self {
            EngineCategory::Llm => 8080,
            EngineCategory::Stt => 8081,
            EngineCategory::Tts => 8082,
            EngineCategory::Image => 8083,
        }
    }

    /// Internal loopback backend port by category so LLM, STT, TTS, and Image never collide.
    pub fn internal_backend_port(&self) -> u16 {
        match self {
            EngineCategory::Llm => 18080,
            EngineCategory::Stt => 18081,
            EngineCategory::Tts => 18082,
            EngineCategory::Image => 18083,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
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
    pub fn as_str(&self) -> &'static str {
        match self {
            EngineKind::Pxa => "pxa",
            EngineKind::Scream => "scream",
            EngineKind::Llama => "llama",
            EngineKind::LlamaVulkan => "llama-vulkan",
            EngineKind::LlamaRocm => "llama-rocm",
            EngineKind::IkLlama => "ik_llama",
            EngineKind::Mlx => "mlx",
            EngineKind::Whisper => "whisper",
            EngineKind::Higgs => "higgs",
            EngineKind::Xtts => "xtts",
            EngineKind::AudioCpp => "audiocpp",
            EngineKind::ComfyUi => "comfyui",
            EngineKind::Forge => "forge",
            EngineKind::SdCpp => "sdcpp",
        }
    }

    pub fn category(&self) -> EngineCategory {
        match self {
            EngineKind::Pxa
            | EngineKind::Scream
            | EngineKind::Llama
            | EngineKind::LlamaVulkan
            | EngineKind::LlamaRocm
            | EngineKind::IkLlama
            | EngineKind::Mlx => {
                EngineCategory::Llm
            }
            EngineKind::Whisper => EngineCategory::Stt,
            EngineKind::Higgs | EngineKind::Xtts | EngineKind::AudioCpp => EngineCategory::Tts,
            EngineKind::ComfyUi | EngineKind::Forge | EngineKind::SdCpp => EngineCategory::Image,
        }
    }

    pub fn is_llm(&self) -> bool {
        self.category() == EngineCategory::Llm
    }

    pub fn default_port(&self) -> u16 {
        self.category().default_port()
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            EngineKind::Pxa => "PXA (CUDA / sm_60 optimized llama-server)",
            EngineKind::Scream => "Scream-P100 (Strata split engine)",
            EngineKind::Llama => "llama.cpp (llama-server · CUDA / CPU)",
            EngineKind::LlamaVulkan => "llama.cpp-vulkan (llama-server · Vulkan)",
            EngineKind::LlamaRocm => "llama.cpp-rocm (llama-server · ROCm/HIP)",
            EngineKind::IkLlama => "ik_llama.cpp (CUDA + CPU / CPU-only)",
            EngineKind::Mlx => "Apple MLX (mlx-lm · Metal)",
            EngineKind::Whisper => "whisper.cpp (whisper-server)",
            EngineKind::Higgs => "Higgs Audio v2 (Boson AI 3B TTS)",
            EngineKind::Xtts => "XTTS (xtts-api-server / Coqui XTTS-v2)",
            EngineKind::AudioCpp => "audio.cpp (audiocpp_server · GGML TTS/STT/Audio)",
            EngineKind::ComfyUi => "ComfyUI (Node-based Diffusion Server)",
            EngineKind::Forge => "Forge (Stable Diffusion WebUI Forge)",
            EngineKind::SdCpp => "stable-diffusion.cpp (Native C++/GGML)",
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            EngineKind::Pxa => "pxa",
            EngineKind::Scream => "scream",
            EngineKind::Llama => "llama",
            EngineKind::LlamaVulkan => "llama-vulkan",
            EngineKind::LlamaRocm => "llama-rocm",
            EngineKind::IkLlama => "ik_llama",
            EngineKind::Mlx => "mlx",
            EngineKind::Whisper => "whisper",
            EngineKind::Higgs => "higgs",
            EngineKind::Xtts => "xtts",
            EngineKind::AudioCpp => "audiocpp",
            EngineKind::ComfyUi => "comfyui",
            EngineKind::Forge => "forge",
            EngineKind::SdCpp => "sdcpp",
        }
    }

    pub fn all() -> &'static [EngineKind] {
        &[
            EngineKind::Pxa,
            EngineKind::Scream,
            EngineKind::Llama,
            EngineKind::LlamaVulkan,
            EngineKind::LlamaRocm,
            EngineKind::IkLlama,
            EngineKind::Mlx,
            EngineKind::Whisper,
            EngineKind::Higgs,
            EngineKind::Xtts,
            EngineKind::AudioCpp,
            EngineKind::ComfyUi,
            EngineKind::Forge,
            EngineKind::SdCpp,
        ]
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pxa" | "pxa-server" => Some(EngineKind::Pxa),
            "scream" | "scream-p100" => Some(EngineKind::Scream),
            "llama" | "llama.cpp" | "llama-server" => Some(EngineKind::Llama),
            "llama-vulkan" | "llama.cpp-vulkan" | "llama-server-vulkan" | "llamavulkan" => {
                Some(EngineKind::LlamaVulkan)
            }
            "llama-rocm" | "llama.cpp-rocm" | "llama-server-rocm" | "llamarocm" | "llama-hip" => {
                Some(EngineKind::LlamaRocm)
            }
            "ik_llama" | "ik-llama" | "ik_llama.cpp" | "ik-llama.cpp" | "ik-llama-server"
            | "ikllama" => Some(EngineKind::IkLlama),
            "mlx" | "mlx-lm" | "mlx_lm" => Some(EngineKind::Mlx),
            "whisper" | "whisper.cpp" | "whisper-server" => Some(EngineKind::Whisper),
            "higgs" | "higgs-v2" | "higgs-audio" | "higgs-server" => Some(EngineKind::Higgs),
            "xtts" | "xtts-v2" | "xtts-api-server" | "coqui-xtts" => Some(EngineKind::Xtts),
            "audiocpp" | "audio.cpp" | "audio_cpp" | "audio-cpp" | "audiocpp_server"
            | "audiocpp-server" => Some(EngineKind::AudioCpp),
            "comfyui" | "comfy" | "comfy-ui" | "comfyui-server" => Some(EngineKind::ComfyUi),
            "forge" | "sd-forge" | "webui-forge" | "forge-server" => Some(EngineKind::Forge),
            "sdcpp" | "sd.cpp" | "sd-cpp" | "stable-diffusion.cpp" | "sd-server" => {
                Some(EngineKind::SdCpp)
            }
            _ => None,
        }
    }
}

/// How ngram / engram embeddings are served. Default is NVMe/SSD direct streaming (NOT RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NgramStorageMode {
    Nvme,
    Ram,
}

impl Default for NgramStorageMode {
    fn default() -> Self {
        NgramStorageMode::Nvme
    }
}

impl NgramStorageMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            NgramStorageMode::Nvme => "nvme",
            NgramStorageMode::Ram => "ram",
        }
    }
}

/// KV cache precision/quantization mode for PXA / llama.cpp backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvCacheType {
    Fp16,
    Q8,
    Q4,
}

impl Default for KvCacheType {
    fn default() -> Self {
        KvCacheType::Fp16
    }
}

impl KvCacheType {
    pub fn all() -> &'static [KvCacheType] {
        &[KvCacheType::Fp16, KvCacheType::Q8, KvCacheType::Q4]
    }

    pub fn label(&self) -> &'static str {
        match self {
            KvCacheType::Fp16 => "fp16",
            KvCacheType::Q8 => "q8",
            KvCacheType::Q4 => "q4",
        }
    }

    pub fn cli_value(&self) -> &'static str {
        match self {
            KvCacheType::Fp16 => "f16",
            KvCacheType::Q8 => "q8_0",
            KvCacheType::Q4 => "q4_0",
        }
    }

    /// Relative KV cache byte size compared to fp16 (32-element block sizes for q8_0/q4_0).
    pub fn bytes_ratio(&self) -> f64 {
        match self {
            KvCacheType::Fp16 => 1.0,
            KvCacheType::Q8 => 34.0 / 64.0,
            KvCacheType::Q4 => 18.0 / 64.0,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            KvCacheType::Fp16 => KvCacheType::Q8,
            KvCacheType::Q8 => KvCacheType::Q4,
            KvCacheType::Q4 => KvCacheType::Fp16,
        }
    }

    pub fn prev(&self) -> Self {
        match self {
            KvCacheType::Fp16 => KvCacheType::Q4,
            KvCacheType::Q8 => KvCacheType::Fp16,
            KvCacheType::Q4 => KvCacheType::Q8,
        }
    }

    /// PXA's measured default KV type for a given model ID.
    pub fn default_for_model(model_id: &str) -> Self {
        let lower = model_id.to_ascii_lowercase();
        if is_qwen4_model(model_id) || lower.contains("flash-next") || lower.contains("flashnext") {
            KvCacheType::Q8
        } else {
            KvCacheType::Fp16
        }
    }
}

/// Saved per-model configuration (persisted so users don't get re-prompted).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedModelConfig {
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
    /// Selected LoRA adapter GGUF paths to pass via `--lora`.
    #[serde(default)]
    pub lora_adapters: Vec<PathBuf>,
    /// Whether the user has explicitly confirmed/saved this model's engram config.
    #[serde(default)]
    pub confirmed: bool,
}

pub fn default_lora_adapters_dir() -> PathBuf {
    home_dir().join("cobalt-server").join("lora-adapters")
}

pub fn discover_lora_adapters(cfg: &CobaltServerConfig) -> Vec<PathBuf> {
    let default_dir = default_lora_adapters_dir();
    let _ = std::fs::create_dir_all(&default_dir);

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
                        .map(|e| e.eq_ignore_ascii_case("gguf"))
                        .unwrap_or(false)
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

pub fn is_qwen4_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(|c| c.to_lowercase())
        .collect();
    norm.contains("qwen4")
}

pub fn is_lfm3_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(|c| c.to_lowercase())
        .collect();
    norm.contains("lfm3")
}

pub fn is_qwen4_loop_model(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("qwen4exp") || lower.contains("pxa-loop")
}

pub fn is_inkling2_model(model_id: &str) -> bool {
    let norm: String = model_id
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '.'))
        .flat_map(|c| c.to_lowercase())
        .collect();
    norm.contains("inkling2")
}

pub fn supports_looping(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    is_inkling2_model(model_id)
        || is_qwen4_loop_model(model_id)
        || lower.contains("luceloop")
        || lower.contains("sensenova_loop")
        || lower.contains("loop-9b")
}

pub fn supported_loops_for_model(model_id: &str) -> Vec<u32> {
    if supports_looping(model_id) {
        vec![1, 2, 3, 4, 5, 6]
    } else {
        Vec::new()
    }
}

pub fn default_loop_count_for_model(model_id: &str) -> Option<u32> {
    if is_inkling2_model(model_id) {
        Some(3)
    } else if supports_looping(model_id) {
        Some(2)
    } else {
        None
    }
}

pub fn supported_efforts_for_model(model_id: &str) -> Vec<&'static str> {
    if is_qwen4_model(model_id) {
        vec!["off", "low", "high", "xhigh"]
    } else if is_inkling2_model(model_id) {
        vec!["off", "minimal", "low", "medium", "high", "xhigh"]
    } else {
        vec!["off", "low", "medium", "high", "xhigh"]
    }
}

pub fn normalize_effort_for_model(model_id: &str, effort: &str) -> String {
    let lower = effort.trim().to_ascii_lowercase();
    if is_qwen4_model(model_id) {
        match lower.as_str() {
            "off" | "none" | "0" => "off".to_string(),
            "minimal" | "low" => "low".to_string(),
            "medium" | "med" | "high" => "high".to_string(),
            "xhigh" | "max" => "xhigh".to_string(),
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
    } else {
        match lower.as_str() {
            "none" => "off".to_string(),
            "max" => "xhigh".to_string(),
            other => other.to_string(),
        }
    }
}

fn default_ctx_size() -> u32 {
    8192
}

fn default_gpu_layers() -> String {
    "auto".to_string()
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}

fn default_port() -> u16 {
    8080
}

fn default_threads() -> u32 {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1) as u32)
        .unwrap_or(8)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CobaltServerConfig {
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

pub fn home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub fn config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| home_dir().join(".config"))
        .join("cobalt-server")
        .join("config.toml")
}

pub fn state_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local/share"))
        .join("cobalt-server")
}

/// Default models directory starts at home: `~/cobalt-server/models/<engine>` (shared `image/` for Image Generation engines)
pub fn default_models_dir_for_engine(engine: EngineKind) -> PathBuf {
    let sub = if engine.category() == EngineCategory::Image {
        "image"
    } else {
        engine.short_name()
    };
    home_dir().join("cobalt-server").join("models").join(sub)
}

pub fn expand_tilde(raw: &str) -> PathBuf {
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
    pub fn load() -> Result<Self> {
        let path = config_path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        let cfg: Self = toml::from_str(&text)
            .with_context(|| format!("failed parsing {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self) -> Result<()> {
        let path = config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text)
            .with_context(|| format!("failed writing {}", path.display()))?;
        Ok(())
    }

    pub fn ensure_models_dir(&self) -> Result<()> {
        std::fs::create_dir_all(&self.models_dir)?;
        Ok(())
    }

    pub fn search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![self.models_dir.clone()];
        for d in &self.extra_model_dirs {
            if !dirs.contains(d) {
                dirs.push(d.clone());
            }
        }
        let legacy = home_dir().join("Models");
        match self.engine.category() {
            EngineCategory::Llm => {
                // Also check common sibling BOTH folder and legacy ~/Models for LLM engines
                if let Some(parent) = self.models_dir.parent() {
                    let both = parent.join("BOTH");
                    if both.is_dir() && !dirs.contains(&both) {
                        dirs.push(both);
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
                    EngineKind::AudioCpp => {
                        &["AUDIOCPP", "audiocpp", "AUDIO.CPP", "audio.cpp", "AUDIO", "audio"]
                    }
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

    pub fn get_or_create_model_config(&self, model_id: &str, model_file: &Path, is_ngram_folder: bool) -> SavedModelConfig {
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
            confirmed: !is_ngram_folder,
        }
    }
}
