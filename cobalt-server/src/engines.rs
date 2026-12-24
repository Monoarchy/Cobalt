use anyhow::{bail, Context, Result};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::config::{
    home_dir, CobaltServerConfig, EngineCategory, EngineKind, KvCacheType, NgramStorageMode,
    SavedModelConfig,
};

/// Directory where llama.cpp / PXA binary KV-cache slot snapshots (`.kvbin`) are stored.
pub(crate) fn kv_cache_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local/share"))
        .join("cobalt-server")
        .join("kv-cache")
}

/// Returns true if this inference engine speaks the llama.cpp `/slots/{id}?action=...` API.
pub(crate) const fn engine_supports_kv_slots(engine: EngineKind) -> bool {
    matches!(
        engine,
        EngineKind::Pxa
            | EngineKind::Llama
            | EngineKind::LlamaVulkan
            | EngineKind::LlamaRocm
            | EngineKind::IkLlama
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DetectedEngine {
    pub kind: EngineKind,
    pub installed: bool,
    pub binary_path: Option<PathBuf>,
    pub detail: String,
}

fn make_detected(kind: EngineKind, bin: Option<PathBuf>, missing: &str) -> DetectedEngine {
    let detail = bin
        .as_ref()
        .map_or_else(|| missing.to_string(), |p| p.display().to_string());
    DetectedEngine {
        kind,
        installed: bin.is_some(),
        detail,
        binary_path: bin,
    }
}

pub(crate) fn detect_engines(cfg: &CobaltServerConfig) -> Vec<DetectedEngine> {
    vec![
        make_detected(
            EngineKind::Pxa,
            resolve_pxa_bin(cfg),
            "Not found (install in ~/PXA/current/bin/pxa-server)",
        ),
        make_detected(
            EngineKind::Scream,
            resolve_scream_bin(cfg),
            "Not found (install in ~/scream-p100)",
        ),
        make_detected(
            EngineKind::Llama,
            resolve_llama_bin(cfg),
            "Not found (install llama-server on PATH)",
        ),
        make_detected(
            EngineKind::LlamaVulkan,
            resolve_llama_vulkan_bin(cfg),
            "Not found (install llama-server-vulkan or ~/llama.cpp-vulkan)",
        ),
        make_detected(
            EngineKind::LlamaRocm,
            resolve_llama_rocm_bin(cfg),
            "Not found (install llama-server-rocm or ~/llama.cpp-rocm)",
        ),
        make_detected(
            EngineKind::IkLlama,
            resolve_ik_llama_bin(cfg),
            "Not found (install ik-llama-server or ~/ik_llama.cpp)",
        ),
        make_detected(
            EngineKind::Mlx,
            resolve_mlx_bin(cfg),
            "Not found (macOS Apple Silicon: pip install mlx-lm)",
        ),
        make_detected(
            EngineKind::Whisper,
            resolve_whisper_bin(cfg),
            "Not found (install whisper-server on PATH or ~/whisper.cpp)",
        ),
        make_detected(
            EngineKind::Higgs,
            resolve_higgs_bin(cfg),
            "Not found (install higgs-server on PATH or ~/higgs-audio)",
        ),
        make_detected(
            EngineKind::Xtts,
            resolve_xtts_bin(cfg),
            "Not found (install xtts-api-server on PATH or ~/xtts)",
        ),
        make_detected(
            EngineKind::AudioCpp,
            resolve_audiocpp_bin(cfg),
            "Not found (install audiocpp_server on PATH or ~/audio.cpp)",
        ),
        make_detected(
            EngineKind::ComfyUi,
            resolve_comfyui_bin(cfg),
            "Not found (install ComfyUI in ~/ComfyUI)",
        ),
        make_detected(
            EngineKind::Forge,
            resolve_forge_bin(cfg),
            "Not found (install Forge in ~/stable-diffusion-webui-forge)",
        ),
        make_detected(
            EngineKind::SdCpp,
            resolve_sdcpp_bin(cfg),
            "Not found (install sd-server on PATH or ~/stable-diffusion.cpp)",
        ),
    ]
}

fn is_executable_file(p: &Path) -> bool {
    p.is_file()
}

fn which(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

pub(crate) fn resolve_pxa_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.pxa_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("PXA_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    let home = home_dir();
    for candidate in [
        home.join("PXA/current/bin/pxa-server"),
        home.join("PXA/current/bin/llama-server"),
        home.join(".local/bin/pxa-server"),
    ] {
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    which("pxa-server")
}

pub(crate) fn resolve_scream_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    let base = cfg
        .scream_dir
        .clone()
        .or_else(|| std::env::var("SCREAM_DIR").ok().map(PathBuf::from))
        .unwrap_or_else(|| home_dir().join("scream-p100"));

    let run_sh = base.join("run.sh");
    if is_executable_file(&run_sh) {
        return Some(run_sh);
    }
    for rel in [
        "build-32g/split/strata-split-2",
        "build-32g/strata-server",
        "build/strata-server",
    ] {
        let candidate = base.join(rel);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

pub(crate) fn resolve_llama_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.llama_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Some(p) = which("llama-server") {
        return Some(p);
    }
    if let Some(p) = which("llama") {
        return Some(p);
    }
    let home = home_dir();
    let fallback = home.join("PXA/current/bin/llama-server");
    if is_executable_file(&fallback) {
        return Some(fallback);
    }
    None
}

pub(crate) fn resolve_llama_vulkan_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.llama_vulkan_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("LLAMA_VULKAN_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("llama-server-vulkan") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/llama-server-vulkan"),
        home.join("llama.cpp-vulkan/build/bin/llama-server"),
        home.join("llama.cpp/build-vulkan/bin/llama-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_llama_rocm_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.llama_rocm_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("LLAMA_ROCM_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("llama-server-rocm") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/llama-server-rocm"),
        home.join("llama.cpp-rocm/build/bin/llama-server"),
        home.join("llama.cpp/build-rocm/bin/llama-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_ik_llama_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.ik_llama_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("IK_LLAMA_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("ik-llama-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/ik-llama-server"),
        home.join("ik_llama.cpp/build/bin/llama-server"),
        home.join("ik_llama.cpp/build/bin/ik-llama-server"),
        home.join("ik_llama.cpp/llama-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_mlx_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.mlx_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("MLX_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("mlx_lm.server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/mlx_lm.server"),
        home.join("mlx/venv/bin/mlx_lm.server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

const INSTALL_AUDIOCPP_SCRIPT: &str = "if [ \"$(uname -s)\" = \"Darwin\" ]; then \
   mkdir -p ~/.local/bin && \
   if command -v brew >/dev/null 2>&1 && brew tap 0xShug0/audio-cpp && brew install audio-cpp; then \
     BREW_BIN=\"$(brew --prefix)/bin\" && \
     [ -x \"$BREW_BIN/audiocpp_server\" ] && ln -sf \"$BREW_BIN/audiocpp_server\" ~/.local/bin/audiocpp_server; \
     [ -x \"$BREW_BIN/audiocpp_cli\" ] && ln -sf \"$BREW_BIN/audiocpp_cli\" ~/.local/bin/audiocpp_cli; \
   else \
     if [ ! -d ~/audio.cpp ]; then git clone --depth 1 https://github.com/0xShug0/audio.cpp.git ~/audio.cpp; fi && \
     cd ~/audio.cpp && \
     if [ \"$(uname -m)\" = \"arm64\" ]; then BDIR=build/macos-metal-release; METAL=ON; else BDIR=build/macos-cpu-release; METAL=OFF; fi && \
     cmake -S . -B \"$BDIR\" -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_METAL=\"$METAL\" -DAUDIOCPP_DEPLOYMENT_BUILD=ON -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON && \
     cmake --build \"$BDIR\" --parallel \"$(sysctl -n hw.logicalcpu)\" --target audiocpp_cli audiocpp_server && \
     ln -sf \"$HOME/audio.cpp/$BDIR/bin/audiocpp_server\" ~/.local/bin/audiocpp_server && \
     ln -sf \"$HOME/audio.cpp/$BDIR/bin/audiocpp_cli\" ~/.local/bin/audiocpp_cli; \
   fi; \
 else \
   if [ ! -d ~/audio.cpp ]; then git clone --depth 1 https://github.com/0xShug0/audio.cpp.git ~/audio.cpp; fi && \
   cd ~/audio.cpp && \
   BACKEND=cpu; if command -v nvcc >/dev/null 2>&1; then BACKEND=cuda; elif command -v hipcc >/dev/null 2>&1; then BACKEND=hip; elif command -v vulkaninfo >/dev/null 2>&1; then BACKEND=vulkan; fi && \
   scripts/build_linux.sh --deployment-build --native-model-manager --backend \"$BACKEND\" --target audiocpp_cli --target audiocpp_server && \
   mkdir -p ~/.local/bin && \
   ln -sf \"$HOME/audio.cpp/build/linux-${BACKEND}-release/bin/audiocpp_server\" ~/.local/bin/audiocpp_server && \
   ln -sf \"$HOME/audio.cpp/build/linux-${BACKEND}-release/bin/audiocpp_cli\" ~/.local/bin/audiocpp_cli; \
 fi";

const INSTALL_COMFYUI_SCRIPT: &str = "if [ ! -d ~/ComfyUI ]; then git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI; fi && \
 cd ~/ComfyUI && \
 if command -v uv >/dev/null 2>&1; then uv venv --python 3.11 venv; else python3 -m venv venv; fi && \
 if command -v nvidia-smi >/dev/null 2>&1; then \
   CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' '); \
   if [ \"$CC\" = \"6.0\" ] || [ \"$CC\" = \"6.1\" ] || [ \"$CC\" = \"7.0\" ]; then \
     uv pip install --python venv/bin/python torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126 2>/dev/null || venv/bin/pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126; \
   else \
     uv pip install --python venv/bin/python torch torchvision torchaudio 2>/dev/null || venv/bin/pip install torch torchvision torchaudio; \
   fi; \
 else \
   uv pip install --python venv/bin/python torch torchvision torchaudio 2>/dev/null || venv/bin/pip install torch torchvision torchaudio; \
 fi && \
 (uv pip install --python venv/bin/python -r requirements.txt 2>/dev/null || venv/bin/pip install -r requirements.txt) && \
 if [ ! -d custom_nodes/ComfyUI-GGUF ]; then git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git custom_nodes/ComfyUI-GGUF; fi && \
 (uv pip install --python venv/bin/python -r custom_nodes/ComfyUI-GGUF/requirements.txt 2>/dev/null || venv/bin/pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt) && \
 mkdir -p ~/.local/bin && \
 printf '#!/usr/bin/env bash\\nexec \"$HOME/ComfyUI/venv/bin/python\" \"$HOME/ComfyUI/main.py\" \"$@\"\\n' > ~/.local/bin/comfyui-server && \
 chmod +x ~/.local/bin/comfyui-server";

const INSTALL_SDCPP_SCRIPT: &str = "if [ ! -d ~/stable-diffusion.cpp ]; then git clone --recursive --depth 1 https://github.com/leejet/stable-diffusion.cpp.git ~/stable-diffusion.cpp; fi && \
 cd ~/stable-diffusion.cpp && \
 if [ \"$(uname -s)\" = \"Darwin\" ] && [ \"$(uname -m)\" = \"arm64\" ]; then \
   cmake -B build -DSD_METAL=ON -DCMAKE_BUILD_TYPE=Release; \
 elif command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then \
   cmake -B build -DSD_CUDA=ON -DCMAKE_BUILD_TYPE=Release; \
 elif command -v vulkaninfo >/dev/null 2>&1; then \
   cmake -B build -DSD_VULKAN=ON -DCMAKE_BUILD_TYPE=Release; \
 else \
   cmake -B build -DCMAKE_BUILD_TYPE=Release; \
 fi && \
 cmake --build build --config Release -j\"$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)\" && \
 mkdir -p ~/.local/bin && \
 [ -x build/bin/sd-server ] && ln -sf \"$HOME/stable-diffusion.cpp/build/bin/sd-server\" ~/.local/bin/sd-server; \
 [ -x build/bin/sd-cli ] && ln -sf \"$HOME/stable-diffusion.cpp/build/bin/sd-cli\" ~/.local/bin/sd-cli";

/// Returns a shell command to install the chosen inference engine on this host.
pub(crate) fn install_engine_script(engine: EngineKind) -> String {
    match engine {
        EngineKind::Pxa => {
            "mkdir -p ~/PXA && echo 'Install PXA release tarball from https://github.com/poisonxa16/pxa/releases into ~/PXA/current'".into()
        }
        EngineKind::Scream => {
            "if [ ! -d ~/scream-p100 ]; then git clone --depth 1 https://github.com/Megla123/Scream-P100.git ~/scream-p100; fi && cd ~/scream-p100 && bash build.sh".into()
        }
        EngineKind::Llama => {
            "if [ ! -d ~/llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp; fi && cd ~/llama.cpp && if command -v nvcc >/dev/null 2>&1; then cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release; else cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release; fi && cmake --build build -j$(nproc) --target llama-server && mkdir -p ~/.local/bin && ln -sf ~/llama.cpp/build/bin/llama-server ~/.local/bin/llama-server".into()
        }
        EngineKind::LlamaVulkan => {
            "if [ ! -d ~/llama.cpp-vulkan ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp-vulkan; fi && cd ~/llama.cpp-vulkan && cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc) --target llama-server && mkdir -p ~/.local/bin && ln -sf ~/llama.cpp-vulkan/build/bin/llama-server ~/.local/bin/llama-server-vulkan".into()
        }
        EngineKind::LlamaRocm => {
            "if [ ! -d ~/llama.cpp-rocm ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp-rocm; fi && cd ~/llama.cpp-rocm && HIPCXX=\"$(hipconfig -l)/clang\" HIP_PATH=\"$(hipconfig -R)\" cmake -B build -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc) --target llama-server && mkdir -p ~/.local/bin && ln -sf ~/llama.cpp-rocm/build/bin/llama-server ~/.local/bin/llama-server-rocm".into()
        }
        EngineKind::IkLlama => {
            "if [ ! -d ~/ik_llama.cpp ]; then git clone --depth 1 https://github.com/ikawrakow/ik_llama.cpp.git ~/ik_llama.cpp; fi && cd ~/ik_llama.cpp && CURL_FLAG=$(pkg-config --exists libcurl 2>/dev/null && echo ON || echo OFF) && NVCC_BIN=$(command -v nvcc || ls /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -n1 || true) && if [ -n \"$NVCC_BIN\" ]; then export PATH=\"$(dirname \"$NVCC_BIN\"):$PATH\"; CC=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ' || true); if [ \"$CC\" = \"6.0\" ]; then EXTRA_COMPAT=\"\"; [ -d \"$HOME/scream-p100/.glibc241-compat\" ] && EXTRA_COMPAT=\"-DCMAKE_CUDA_FLAGS=-I$HOME/scream-p100/.glibc241-compat\"; cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_F16=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_IQK_FORCE_BF16=OFF -DGGML_IQK_FA_ALL_QUANTS=ON $EXTRA_COMPAT -DLLAMA_CURL=$CURL_FLAG -DCMAKE_BUILD_TYPE=Release; else cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_IQK_FA_ALL_QUANTS=ON -DLLAMA_CURL=$CURL_FLAG -DCMAKE_BUILD_TYPE=Release; fi; else cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_IQK_FA_ALL_QUANTS=ON -DLLAMA_CURL=$CURL_FLAG -DCMAKE_BUILD_TYPE=Release; fi && cmake --build build --config Release -j$(nproc) --target llama-server && mkdir -p ~/.local/bin && ln -sf ~/ik_llama.cpp/build/bin/llama-server ~/.local/bin/ik-llama-server".into()
        }
        EngineKind::Mlx => {
            "python3 -m venv ~/mlx/venv && ~/mlx/venv/bin/pip install -U mlx-lm && ln -sf ~/mlx/venv/bin/mlx_lm.server ~/.local/bin/mlx_lm.server".into()
        }
        EngineKind::Whisper => {
            "if [ ! -d ~/whisper.cpp ]; then git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git ~/whisper.cpp; fi && cd ~/whisper.cpp && cmake -B build -DWHISPER_BUILD_SERVER=ON && cmake --build build -j$(nproc) --target whisper-server && ln -sf ~/whisper.cpp/build/bin/whisper-server ~/.local/bin/whisper-server".into()
        }
        EngineKind::Higgs => {
            "if [ ! -d ~/higgs-audio ]; then git clone --depth 1 https://github.com/boson-ai/higgs-audio.git ~/higgs-audio; fi && echo 'Run Higgs Audio v2 installer in ~/higgs-audio'".into()
        }
        EngineKind::Xtts => {
            "mkdir -p ~/xtts && python3 -m venv ~/xtts/venv && ~/xtts/venv/bin/pip install coqui-tts fastapi uvicorn && ~/xtts/venv/bin/pip install --no-deps xtts-api-server".into()
        }
        EngineKind::AudioCpp => INSTALL_AUDIOCPP_SCRIPT.into(),
        EngineKind::ComfyUi => INSTALL_COMFYUI_SCRIPT.into(),
        EngineKind::Forge => {
            "if [ ! -d ~/stable-diffusion-webui-forge ]; then git clone --depth 1 https://github.com/lllyasviel/stable-diffusion-webui-forge.git ~/stable-diffusion-webui-forge; fi && \
             cd ~/stable-diffusion-webui-forge && \
             if command -v uv >/dev/null 2>&1; then uv venv --python 3.11 venv; else python3 -m venv venv; fi && \
             mkdir -p ~/.local/bin && \
             printf '#!/usr/bin/env bash\\ncd \"$HOME/stable-diffusion-webui-forge\" && exec \"$HOME/stable-diffusion-webui-forge/venv/bin/python\" launch.py \"$@\"\\n' > ~/.local/bin/forge-server && \
             chmod +x ~/.local/bin/forge-server".into()
        }
        EngineKind::SdCpp => INSTALL_SDCPP_SCRIPT.into(),
    }
}

/// Information about an installed engine and its disk footprint (for Uninstall Engine UI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct InstalledEngineInfo {
    pub kind: EngineKind,
    pub display_name: String,
    pub category: String,
    pub category_key: String,
    pub size_bytes: u64,
    pub paths: Vec<PathBuf>,
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() || meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

fn is_safe_engine_delete_path(path: &Path) -> bool {
    let home = home_dir();
    if path == home || !path.starts_with(&home) {
        return false;
    }
    let forbidden = [
        home.join("Models"),
        home.join("models"),
        home.join("cobalt-server"),
        home.join("cobalt-server/models"),
        home.join("cobalt-server/voices"),
        home.join("Work"),
        home.join(".local"),
        home.join(".local/bin"),
    ];
    !forbidden.iter().any(|f| path == f)
}

/// Candidate installation directories and wrapper symlinks for each engine under `$HOME`.
/// Never includes user model directories (`~/Models` or `~/cobalt-server/models`).
pub(crate) fn engine_install_paths(engine: EngineKind, _cfg: &CobaltServerConfig) -> Vec<PathBuf> {
    let home = home_dir();
    let bin = home.join(".local/bin");
    let candidates: Vec<PathBuf> = match engine {
        EngineKind::Pxa => vec![home.join("PXA"), bin.join("pxa-server")],
        EngineKind::Scream => vec![home.join("scream-p100")],
        EngineKind::Llama => vec![home.join("llama.cpp"), bin.join("llama-server")],
        EngineKind::LlamaVulkan => {
            vec![
                home.join("llama.cpp-vulkan"),
                bin.join("llama-server-vulkan"),
            ]
        }
        EngineKind::LlamaRocm => vec![home.join("llama.cpp-rocm"), bin.join("llama-server-rocm")],
        EngineKind::IkLlama => vec![home.join("ik_llama.cpp"), bin.join("ik-llama-server")],
        EngineKind::Mlx => vec![home.join("mlx"), bin.join("mlx_lm.server")],
        EngineKind::Whisper => vec![
            home.join("whisper.cpp"),
            bin.join("whisper-server"),
            bin.join("whisper-cli"),
        ],
        EngineKind::Higgs => vec![home.join("higgs-audio"), bin.join("higgs-server")],
        EngineKind::Xtts => vec![home.join("xtts"), bin.join("xtts-api-server")],
        EngineKind::AudioCpp => vec![
            home.join("audio.cpp"),
            bin.join("audiocpp_server"),
            bin.join("audiocpp_cli"),
        ],
        EngineKind::ComfyUi => vec![home.join("ComfyUI"), bin.join("comfyui-server")],
        EngineKind::Forge => vec![
            home.join("stable-diffusion-webui-forge"),
            bin.join("forge-server"),
        ],
        EngineKind::SdCpp => vec![
            home.join("stable-diffusion.cpp"),
            bin.join("sd-server"),
            bin.join("sd-cli"),
        ],
    };
    let mut out = Vec::new();
    for p in candidates {
        if is_safe_engine_delete_path(&p)
            && std::fs::symlink_metadata(&p).is_ok()
            && !out.contains(&p)
        {
            out.push(p);
        }
    }
    out
}

/// List all installed engines with their exact on-disk size (bytes) and removable paths.
pub(crate) fn list_uninstallable_engines(cfg: &CobaltServerConfig) -> Vec<InstalledEngineInfo> {
    let mut out = Vec::new();
    for det in detect_engines(cfg) {
        let paths = engine_install_paths(det.kind, cfg);
        if paths.is_empty() && !det.installed {
            continue;
        }
        let size_bytes: u64 = paths.iter().map(|p| dir_size_bytes(p)).sum();
        let cat = det.kind.category();
        let cat_key = match cat {
            EngineCategory::Llm => "llm",
            EngineCategory::Stt => "stt",
            EngineCategory::Tts => "tts",
            EngineCategory::Image => "image",
        };
        out.push(InstalledEngineInfo {
            kind: det.kind,
            display_name: det.kind.display_name().to_string(),
            category: cat.badge().to_string(),
            category_key: cat_key.to_string(),
            size_bytes,
            paths,
        });
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.size_bytes));
    out
}

/// Remove an engine's installation directories and `~/.local/bin` symlinks (never touches models).
/// Returns `(removed_path_count, freed_bytes)`.
pub(crate) fn uninstall_engine(
    engine: EngineKind,
    cfg: &CobaltServerConfig,
) -> Result<(usize, u64)> {
    let paths = engine_install_paths(engine, cfg);
    if paths.is_empty() {
        bail!(
            "No removable local install directory or symlink found for {} (system-installed binaries must be removed via your package manager).",
            engine.display_name()
        );
    }
    let mut removed = 0usize;
    let mut freed = 0u64;
    for p in paths {
        if !is_safe_engine_delete_path(&p) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        let sz = dir_size_bytes(&p);
        if meta.file_type().is_symlink() || meta.is_file() {
            std::fs::remove_file(&p)
                .with_context(|| format!("failed to remove file/symlink {}", p.display()))?;
        } else if meta.is_dir() {
            std::fs::remove_dir_all(&p)
                .with_context(|| format!("failed to remove directory {}", p.display()))?;
        }
        removed += 1;
        freed = freed.saturating_add(sz);
    }
    Ok((removed, freed))
}

pub(crate) fn resolve_whisper_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.whisper_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("WHISPER_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("whisper-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join("whisper.cpp/build/bin/whisper-server"),
        home.join("whisper.cpp/whisper-server"),
        home.join(".local/bin/whisper-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_higgs_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.higgs_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("HIGGS_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("higgs-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/higgs-server"),
        home.join("higgs-audio/higgs_server.py"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_xtts_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.xtts_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("XTTS_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("xtts-api-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/xtts-api-server"),
        home.join("xtts/venv/bin/xtts-api-server"),
        home.join("xtts-api-server/venv/bin/xtts-api-server"),
        home.join("XTTS/venv/bin/xtts-api-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_audiocpp_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.audiocpp_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    for var in ["AUDIOCPP_BIN", "AUDIO_CPP_BIN"] {
        if let Ok(env_p) = std::env::var(var) {
            let p = PathBuf::from(env_p);
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    for name in ["audiocpp_server", "audiocpp-server"] {
        if let Some(p) = which(name) {
            return Some(p);
        }
    }
    let home = home_dir();
    [
        home.join(".local/bin/audiocpp_server"),
        PathBuf::from("/opt/homebrew/bin/audiocpp_server"),
        PathBuf::from("/usr/local/bin/audiocpp_server"),
        home.join("audio.cpp/current/bin/audiocpp_server"),
        home.join("audio.cpp/build/bin/audiocpp_server"),
        home.join("audio.cpp/build/linux-cuda-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/linux-hip-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/linux-vulkan-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/linux-cpu-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/macos-metal-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/macos-cpu-release/bin/audiocpp_server"),
        home.join("audio.cpp/build/debug/bin/audiocpp_server"),
        home.join("audio.cpp/audiocpp_server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

/// Locate the `audiocpp_cli` executable for isolated one-shot TTS Studio demo runs
/// (does not touch the running `audiocpp_server` on port 8082).
pub(crate) fn resolve_audiocpp_cli_bin() -> Option<PathBuf> {
    for name in ["audiocpp_cli", "audiocpp-cli"] {
        if let Some(p) = which(name) {
            return Some(p);
        }
    }
    let home = home_dir();
    [
        home.join(".local/bin/audiocpp_cli"),
        PathBuf::from("/opt/homebrew/bin/audiocpp_cli"),
        PathBuf::from("/usr/local/bin/audiocpp_cli"),
        home.join("audio.cpp/current/bin/audiocpp_cli"),
        home.join("audio.cpp/build/bin/audiocpp_cli"),
        home.join("audio.cpp/build/linux-cuda-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/linux-hip-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/linux-vulkan-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/linux-cpu-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/macos-metal-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/macos-cpu-release/bin/audiocpp_cli"),
        home.join("audio.cpp/build/debug/bin/audiocpp_cli"),
        home.join("audio.cpp/audiocpp_cli"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

/// Build the `audiocpp_server` launch command for a single audio.cpp model.
///
/// Shared by the Cobalt TTS slot (:8082) and the always-on CHIM addon (:8086) so both
/// use the same family detection, Pascal/Volta tuning, voice library, and streaming flags.
#[expect(
    clippy::too_many_lines,
    reason = "cohesive audio.cpp command builder shared by TTS slot and CHIM addon"
)]
pub(crate) fn build_audiocpp_command(
    cfg: &CobaltServerConfig,
    model: &SavedModelConfig,
    bin: &Path,
    backend_port: u16,
    logs: &mut Vec<String>,
) -> Command {
    let hw = crate::hwdb::load_or_scan_hardware();
    let has_flag = |flag: &str| {
        let prefix = format!("{flag}=");
        model
            .extra_args
            .iter()
            .any(|a| a == flag || a.starts_with(&prefix))
    };
    let has_session_opt = |key: &str| {
        let short = key.rsplit('.').next().unwrap_or(key);
        let mut iter = model.extra_args.iter();
        while let Some(arg) = iter.next() {
            let val = if arg == "--session-option" {
                iter.next().map(String::as_str)
            } else {
                arg.strip_prefix("--session-option=")
            };
            if let Some(v) = val {
                if let Some(k) = v.split('=').next() {
                    if k == key || k == short {
                        return true;
                    }
                }
            }
        }
        false
    };
    let family_arg = {
        let mut found = None;
        let mut iter = model.extra_args.iter();
        while let Some(arg) = iter.next() {
            if arg == "--family" {
                found = iter.next().cloned();
                break;
            } else if let Some(v) = arg.strip_prefix("--family=") {
                found = Some(v.to_string());
                break;
            }
        }
        found
    };
    let detected_meta = detect_audiocpp_meta(&model.model_file);
    let detected_family = family_arg.or_else(|| detected_meta.as_ref().map(|m| m.family.clone()));
    let supports_streaming = detected_meta.as_ref().is_some_and(|m| m.supports_streaming);
    let model_hint = detected_family.as_ref().map_or_else(
        || {
            let fname = model
                .model_file
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            format!("{} {fname}", model.id)
        },
        |fam| format!("{fam} {}", model.id),
    );
    let tuning = crate::hwdb::recommended_audiocpp_tuning(&hw, &model_hint, cfg.threads);

    let mut c = Command::new(bin);
    c.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(backend_port.to_string());
    if !has_flag("--threads") {
        c.arg("--threads").arg(tuning.threads.to_string());
    }
    if !has_flag("--backend") {
        if model.audio_cpu_only {
            c.arg("--backend").arg("cpu");
            logs.push(
                "[cobalt-server] audio.cpp running in CPU-only mode (System RAM; GPU VRAM untouched)."
                    .to_string(),
            );
        } else {
            c.arg("--backend").arg(&tuning.backend);
        }
    }
    if !model.audio_cpu_only {
        for (k, v) in &tuning.session_options {
            if !has_session_opt(k) {
                c.arg("--session-option").arg(format!("{k}={v}"));
            }
        }
        if let Some(note) = &tuning.note {
            logs.push(format!("[cobalt-server] audio.cpp auto-tuning: {note}"));
        }
    }
    if !model.audio_cpu_only
        && hw.is_pascal_or_volta()
        && std::env::var_os("GGML_CUDA_GRAPHS_PRE_AMPERE").is_some()
    {
        logs.push(
            "[cobalt-server] warning: GGML_CUDA_GRAPHS_PRE_AMPERE is set; Pascal/Volta benchmarks show CUDA graphs are 1-3% slower on sm_60 (unset it for best throughput).".to_string(),
        );
    }
    let voices_dir = home_dir().join("cobalt-server/voices");
    if voices_dir.is_dir() && !has_flag("--voice-dir") {
        c.arg("--voice-dir").arg(&voices_dir);
    }
    if !has_flag("--models-root") {
        c.arg("--models-root").arg(&cfg.models_dir);
    }

    let is_json = model
        .model_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let dir_server_json =
        model.model_file.is_dir() && model.model_file.join("server.json").is_file();

    if !has_flag("--config") {
        if is_json {
            c.arg("--config").arg(&model.model_file);
        } else if dir_server_json {
            c.arg("--config").arg(model.model_file.join("server.json"));
        } else if let Some(fam) = &detected_family {
            if !has_flag("--family") {
                c.arg("--family").arg(fam);
                logs.push(format!(
                    "[cobalt-server] audio.cpp auto-detected family='{}' from GGUF metadata for '{}'",
                    fam, model.id
                ));
            }
            if !has_flag("--model") {
                c.arg("--model").arg(&model.model_file);
            }
            if !has_flag("--model-id") {
                c.arg("--model-id").arg(&model.id);
            }
            if !has_flag("--mode") && supports_streaming {
                c.arg("--mode").arg("streaming");
            }
            if !has_flag("--ui") && !has_flag("--no-ui") {
                c.arg("--no-ui");
            }
        } else if !has_flag("--ui") {
            c.arg("--ui").arg("--ui-management");
            logs.push(format!(
                "[cobalt-server] audio.cpp starting in managed UI mode (models_root={}). Provide server.json or add --family <name> in extra_args to load a single model directly.",
                cfg.models_dir.display()
            ));
        }
    }

    c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    for extra in &model.extra_args {
        c.arg(extra);
    }
    c
}

pub(crate) fn resolve_comfyui_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.comfyui_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("COMFYUI_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("comfyui-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/comfyui-server"),
        home.join("ComfyUI/main.py"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_forge_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.forge_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("FORGE_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = which("forge-server") {
        return Some(p);
    }
    let home = home_dir();
    [
        home.join(".local/bin/forge-server"),
        home.join("stable-diffusion-webui-forge/launch.py"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) fn resolve_sdcpp_bin(cfg: &CobaltServerConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.sdcpp_bin {
        if is_executable_file(p) {
            return Some(p.clone());
        }
    }
    if let Ok(env_p) = std::env::var("SDCPP_BIN") {
        let p = PathBuf::from(env_p);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    for name in ["sd-server", "sd_server"] {
        if let Some(p) = which(name) {
            return Some(p);
        }
    }
    let home = home_dir();
    [
        home.join(".local/bin/sd-server"),
        home.join("stable-diffusion.cpp/build/bin/sd-server"),
        home.join("stable-diffusion.cpp/build/sd-server"),
    ]
    .into_iter()
    .find(|candidate| is_executable_file(candidate))
}

pub(crate) struct AudioCppMeta {
    pub family: String,
    pub supports_streaming: bool,
}

/// Read `audiocpp.model_spec.family` and `audiocpp.model_spec.json` (modes) directly from
/// a GGUF v2/v3 file header (or the first `.gguf` inside `path`). Zero subprocesses, < 1 ms.
pub(crate) fn detect_audiocpp_meta(path: &Path) -> Option<AudioCppMeta> {
    if path.is_file() {
        return read_audiocpp_gguf_meta(path);
    }
    if path.is_dir() {
        let mut ggufs = Vec::new();
        if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    ggufs.push(p);
                } else if p.is_dir() {
                    if let Ok(sub) = std::fs::read_dir(&p) {
                        for se in sub.flatten() {
                            let sp = se.path();
                            if sp.is_file()
                                && sp
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                            {
                                ggufs.push(sp);
                            }
                        }
                    }
                }
            }
        }
        ggufs.sort();
        for g in ggufs {
            if let Some(meta) = read_audiocpp_gguf_meta(&g) {
                return Some(meta);
            }
        }
    }
    None
}

fn read_u32_le<R: std::io::Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64_le<R: std::io::Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

enum GgufStr {
    Value(String),
    Skipped,
}

fn read_gguf_str<R: std::io::Read + std::io::Seek>(r: &mut R, max_len: u64) -> Option<GgufStr> {
    let len = read_u64_le(r)?;
    if len > max_len {
        let offset = i64::try_from(len).ok()?;
        r.seek(std::io::SeekFrom::Current(offset)).ok()?;
        return Some(GgufStr::Skipped);
    }
    let buf_len = usize::try_from(len).ok()?;
    let mut buf = vec![0u8; buf_len];
    r.read_exact(&mut buf).ok()?;
    Some(GgufStr::Value(String::from_utf8_lossy(&buf).into_owned()))
}

fn skip_gguf_value<R: std::io::Read + std::io::Seek>(
    r: &mut R,
    vtype: u32,
    depth: u8,
) -> Option<()> {
    if depth > 4 {
        return None;
    }
    let fixed: Option<i64> = match vtype {
        0 | 1 | 7 => Some(1), // uint8, int8, bool
        2 | 3 => Some(2),     // uint16, int16
        4..=6 => Some(4),     // uint32, int32, float32
        10..=12 => Some(8),   // uint64, int64, float64
        _ => None,
    };
    if let Some(n) = fixed {
        r.seek(std::io::SeekFrom::Current(n)).ok()?;
        return Some(());
    }
    match vtype {
        8 => {
            let len = read_u64_le(r)?;
            let offset = i64::try_from(len).ok()?;
            r.seek(std::io::SeekFrom::Current(offset)).ok()?;
            Some(())
        }
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if count > 1_000_000 {
                return None;
            }
            for _ in 0..count {
                skip_gguf_value(r, elem_type, depth + 1)?;
            }
            Some(())
        }
        _ => None,
    }
}

fn read_audiocpp_gguf_meta(path: &Path) -> Option<AudioCppMeta> {
    let f = std::fs::File::open(path).ok()?;
    let mut r = std::io::BufReader::new(f);
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut r, &mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32_le(&mut r)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64_le(&mut r)?;
    // audiocpp.model_spec.* always appear in the first ~10 KVs before large tokenizer arrays.
    let kv_count = read_u64_le(&mut r)?.min(32);
    let mut family: Option<String> = None;
    let mut supports_streaming = false;
    let mut saw_spec = false;
    for _ in 0..kv_count {
        let Some(key) = read_gguf_str(&mut r, 512) else {
            break;
        };
        let Some(vtype) = read_u32_le(&mut r) else {
            break;
        };
        let key_str = match &key {
            GgufStr::Value(s) => Some(s.as_str()),
            GgufStr::Skipped => None,
        };
        if key_str == Some("audiocpp.model_spec.family") && vtype == 8 {
            if let Some(GgufStr::Value(val)) = read_gguf_str(&mut r, 256) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    family = Some(trimmed.to_string());
                }
            }
        } else if key_str == Some("audiocpp.model_spec.json") && vtype == 8 {
            if let Some(GgufStr::Value(val)) = read_gguf_str(&mut r, 256 * 1024) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&val) {
                    if let Some(modes) = v.get("modes").and_then(|m| m.as_array()) {
                        supports_streaming = modes.iter().any(|m| m.as_str() == Some("streaming"));
                    }
                    if family.is_none() {
                        if let Some(fam) = v.get("family").and_then(|f| f.as_str()) {
                            if !fam.trim().is_empty() {
                                family = Some(fam.trim().to_string());
                            }
                        }
                    }
                }
                saw_spec = true;
            }
        } else if skip_gguf_value(&mut r, vtype, 0).is_none() {
            break;
        }
        if family.is_some() && saw_spec {
            break;
        }
    }
    family.map(|fam| AudioCppMeta {
        family: fam,
        supports_streaming,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BackendState {
    pub running: bool,
    pub engine: EngineKind,
    pub model_id: Option<String>,
    pub model_file: Option<PathBuf>,
    pub engram_table_file: Option<PathBuf>,
    pub ngram_storage: NgramStorageMode,
    pub backend_port: u16,
    pub is_inkling2: bool,
    pub last_error: Option<String>,
}

struct EngineSlot {
    child: Mutex<Option<Child>>,
    adopted_pid: RwLock<Option<u32>>,
    state: RwLock<BackendState>,
}

impl EngineSlot {
    fn new(category: EngineCategory, default_engine: EngineKind) -> Self {
        Self {
            child: Mutex::new(None),
            adopted_pid: RwLock::new(None),
            state: RwLock::new(BackendState {
                running: false,
                engine: default_engine,
                model_id: None,
                model_file: None,
                engram_table_file: None,
                ngram_storage: NgramStorageMode::Nvme,
                backend_port: category.internal_backend_port(),
                is_inkling2: false,
                last_error: None,
            }),
        }
    }
}

pub(crate) struct EngineSupervisor {
    slots: [EngineSlot; 4],
    pub active_category: RwLock<EngineCategory>,
    pub logs: Arc<RwLock<VecDeque<String>>>,
}

impl EngineSupervisor {
    pub(crate) fn new(engine: EngineKind) -> Self {
        let llm_eng = if engine.category() == EngineCategory::Llm {
            engine
        } else {
            EngineKind::Pxa
        };
        let stt_eng = if engine.category() == EngineCategory::Stt {
            engine
        } else {
            EngineKind::Whisper
        };
        let tts_eng = if engine.category() == EngineCategory::Tts {
            engine
        } else {
            EngineKind::AudioCpp
        };
        let img_eng = if engine.category() == EngineCategory::Image {
            engine
        } else {
            EngineKind::ComfyUi
        };
        Self {
            slots: [
                EngineSlot::new(EngineCategory::Llm, llm_eng),
                EngineSlot::new(EngineCategory::Stt, stt_eng),
                EngineSlot::new(EngineCategory::Tts, tts_eng),
                EngineSlot::new(EngineCategory::Image, img_eng),
            ],
            active_category: RwLock::new(engine.category()),
            logs: Arc::new(RwLock::new(VecDeque::with_capacity(500))),
        }
    }

    const fn slot(&self, cat: EngineCategory) -> &EngineSlot {
        &self.slots[cat.index()]
    }

    pub(crate) fn state_for(&self, cat: EngineCategory) -> BackendState {
        self.slot(cat).state.read().clone()
    }

    pub(crate) fn set_engine_for(&self, engine: EngineKind) {
        let cat = engine.category();
        {
            let mut st = self.slot(cat).state.write();
            if !st.running {
                st.engine = engine;
                st.backend_port = cat.internal_backend_port();
            }
        }
        *self.active_category.write() = cat;
    }

    pub(crate) fn running_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state.read().running).count()
    }

    pub(crate) fn pid_for(&self, cat: EngineCategory) -> Option<u32> {
        *self.slot(cat).adopted_pid.read()
    }

    pub(crate) fn backend_base_url_for(&self, cat: EngineCategory) -> String {
        let port = self.slot(cat).state.read().backend_port;
        format!("http://127.0.0.1:{port}")
    }

    pub(crate) fn snapshot_all_slots(&self) -> Vec<(BackendState, Option<u32>)> {
        EngineCategory::all()
            .into_iter()
            .map(|cat| (self.state_for(cat), self.pid_for(cat)))
            .collect()
    }

    /// Reconcile `state.running` with actual OS process liveness across all engine slots,
    /// reaping any finished child process so it does not stay `<defunct>`.
    pub(crate) fn refresh_running_status(&self) {
        for cat in EngineCategory::all() {
            let slot = self.slot(cat);
            let running = slot.state.read().running;
            if !running {
                continue;
            }
            let mut exited_info: Option<(Option<u32>, String)> = None;
            if let Ok(mut child_guard) = slot.child.try_lock() {
                if let Some(child) = child_guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        let pid = child.id().or_else(|| *slot.adopted_pid.read());
                        *child_guard = None;
                        exited_info = Some((pid, format!("exited with {status}")));
                    }
                }
            }
            if exited_info.is_none() {
                let pid_opt = *slot.adopted_pid.read();
                if let Some(pid) = pid_opt {
                    if !crate::session::is_pid_alive(pid) {
                        exited_info = Some((Some(pid), "exited unexpectedly".to_string()));
                    }
                }
            }
            if let Some((pid_opt, reason)) = exited_info {
                *slot.adopted_pid.write() = None;
                let pid_str = pid_opt.map_or_else(String::new, |p| format!(" (PID {p})"));
                let mut st = slot.state.write();
                st.running = false;
                st.last_error = Some(format!(
                    "{} engine process{} {} — see logs",
                    cat.as_str(),
                    pid_str,
                    reason
                ));
                drop(st);
                self.push_log(format!(
                    "[cobalt-server] {} engine process{} {}.",
                    cat.badge(),
                    pid_str,
                    reason
                ));
            }
        }
    }

    /// Detach all running backend children without killing them so another process (e.g. TUI)
    /// can adopt the exact same live multi-engine session.
    pub(crate) async fn detach_all_for_handoff(
        &self,
    ) -> (Vec<(BackendState, Option<u32>)>, Vec<String>) {
        let mut out = Vec::with_capacity(3);
        for cat in EngineCategory::all() {
            let slot = self.slot(cat);
            let child = slot.child.lock().await.take();
            let pid = child
                .as_ref()
                .and_then(Child::id)
                .or_else(|| *slot.adopted_pid.read());
            // Dropping tokio::process::Child does NOT kill the child when kill_on_drop is false (default).
            drop(child);
            let backend = slot.state.read().clone();
            out.push((backend, pid));
        }
        let logs = self.recent_logs(500);
        (out, logs)
    }

    /// Restore backend states, logs, and optionally adopt live engine PIDs from a handed-off session.
    pub(crate) fn adopt_all_sessions(
        &self,
        entries: Vec<(BackendState, Option<u32>)>,
        logs: Vec<String>,
    ) {
        {
            let mut log_buf = self.logs.write();
            log_buf.clear();
            for line in logs {
                if log_buf.len() >= 500 {
                    log_buf.pop_front();
                }
                log_buf.push_back(line);
            }
        }
        for (mut backend, pid) in entries {
            let cat = backend.engine.category();
            let slot = self.slot(cat);
            if let Some(p) = pid {
                if crate::session::is_pid_alive(p) {
                    *slot.adopted_pid.write() = Some(p);
                    backend.running = true;
                } else {
                    *slot.adopted_pid.write() = None;
                    backend.running = false;
                }
            } else {
                *slot.adopted_pid.write() = None;
                backend.running = false;
            }
            if backend.backend_port == 0 {
                backend.backend_port = cat.internal_backend_port();
            }
            *slot.state.write() = backend;
        }
    }

    pub(crate) fn push_log(&self, line: impl Into<String>) {
        let msg = line.into();
        if crate::logger::is_sensitive_audio_log_line(&msg) {
            return;
        }
        let mut logs = self.logs.write();
        if logs.len() >= 500 {
            logs.pop_front();
        }
        logs.push_back(msg);
    }

    pub(crate) fn clear_logs(&self) {
        self.logs.write().clear();
    }

    pub(crate) fn recent_logs(&self, max: usize) -> Vec<String> {
        let logs = self.logs.read();
        let start = logs.len().saturating_sub(max);
        logs.iter().skip(start).cloned().collect()
    }

    pub(crate) async fn stop_category(&self, cat: EngineCategory) {
        let slot = self.slot(cat);
        let child = slot.child.lock().await.take();
        let stopped_any = if let Some(mut child) = child {
            self.push_log(format!(
                "[cobalt-server] {} Stopping inference engine...",
                cat.badge()
            ));
            if let Some(pid) = child.id() {
                // Send SIGTERM to wrapper and any child processes (e.g., Scream's run.sh -> ink2_server.py + ink2_v1)
                // so ports/VRAM are released cleanly before falling back to SIGKILL.
                let pid_str = pid.to_string();
                let _unused = std::process::Command::new("pkill")
                    .args(["-TERM", "-P", &pid_str])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                let _unused = std::process::Command::new("kill")
                    .args(["-TERM", &pid_str])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                if tokio::time::timeout(std::time::Duration::from_secs(3), child.wait())
                    .await
                    .is_err()
                {
                    let _unused = std::process::Command::new("pkill")
                        .args(["-KILL", "-P", &pid_str])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    let _unused = child.start_kill();
                    let _unused =
                        tokio::time::timeout(std::time::Duration::from_secs(2), child.wait()).await;
                }
            } else {
                let _unused = child.start_kill();
                let _unused =
                    tokio::time::timeout(std::time::Duration::from_secs(3), child.wait()).await;
            }
            true
        } else {
            false
        };
        let adopted = slot.adopted_pid.write().take();
        if let Some(pid) = adopted {
            if !stopped_any && crate::session::is_pid_alive(pid) {
                self.push_log(format!(
                    "[cobalt-server] {} Stopping adopted inference engine (PID {})...",
                    cat.badge(),
                    pid
                ));
                tokio::task::spawn_blocking(move || {
                    crate::session::kill_pid_graceful(pid);
                })
                .await
                .ok();
            }
        }
        let mut st = slot.state.write();
        st.running = false;
    }

    pub(crate) async fn stop_all(&self) {
        for cat in EngineCategory::all() {
            self.stop_category(cat).await;
        }
    }

    pub(crate) async fn stop(&self) {
        self.stop_all().await;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "cohesive per-engine command builder and process supervisor covering all 14 backends"
    )]
    pub(crate) async fn start_model(
        &self,
        cfg: &CobaltServerConfig,
        model: &SavedModelConfig,
    ) -> Result<()> {
        let engine = model.engine.unwrap_or(cfg.engine);
        let category = engine.category();
        // Only stop any existing engine in the SAME category so LLM (:8080), STT (:8081),
        // and TTS (:8082) can run concurrently in separate OS processes / memory spaces.
        self.stop_category(category).await;

        let backend_port = category.internal_backend_port();
        let bin = match engine {
            EngineKind::Pxa => resolve_pxa_bin(cfg)
                .context("PXA binary not found (expected ~/PXA/current/bin/pxa-server)")?,
            EngineKind::Llama => resolve_llama_bin(cfg)
                .context("llama-server binary not found on PATH")?,
            EngineKind::LlamaVulkan => resolve_llama_vulkan_bin(cfg)
                .context("llama-server-vulkan binary not found (install ~/llama.cpp-vulkan or on PATH)")?,
            EngineKind::LlamaRocm => resolve_llama_rocm_bin(cfg)
                .context("llama-server-rocm binary not found (install ~/llama.cpp-rocm or on PATH)")?,
            EngineKind::IkLlama => resolve_ik_llama_bin(cfg)
                .context("ik-llama-server binary not found (install ~/ik_llama.cpp or on PATH)")?,
            EngineKind::Mlx => resolve_mlx_bin(cfg)
                .context("mlx_lm.server binary not found (install mlx-lm on macOS Apple Silicon)")?,
            EngineKind::Scream => {
                let p = resolve_scream_bin(cfg)
                    .context("Scream-P100 not found (expected ~/scream-p100)")?;
                if p.is_dir() {
                    bail!(
                        "Scream-P100 source found at {}, but no compiled server binary was found yet",
                        p.display()
                    );
                }
                p
            }
            EngineKind::Whisper => resolve_whisper_bin(cfg)
                .context("whisper-server binary not found (install whisper.cpp on PATH or ~/whisper.cpp)")?,
            EngineKind::Higgs => resolve_higgs_bin(cfg)
                .context("higgs-server binary not found (install Higgs Audio v2 in ~/higgs-audio)")?,
            EngineKind::Xtts => resolve_xtts_bin(cfg)
                .context("xtts-api-server binary not found (install xtts-api-server on PATH or ~/xtts)")?,
            EngineKind::AudioCpp => resolve_audiocpp_bin(cfg)
                .context("audiocpp_server binary not found (install audio.cpp on PATH or ~/audio.cpp)")?,
            EngineKind::ComfyUi => resolve_comfyui_bin(cfg)
                .context("ComfyUI not found (install ComfyUI in ~/ComfyUI or comfyui-server on PATH)")?,
            EngineKind::Forge => resolve_forge_bin(cfg)
                .context("Forge not found (install stable-diffusion-webui-forge in ~/stable-diffusion-webui-forge)")?,
            EngineKind::SdCpp => resolve_sdcpp_bin(cfg)
                .context("sd-server binary not found (install stable-diffusion.cpp in ~/stable-diffusion.cpp)")?,
        };

        if !model.model_file.exists() {
            bail!("Model file does not exist: {}", model.model_file.display());
        }

        let is_inkling2 = crate::config::is_inkling2_model(&model.id)
            || crate::config::is_inkling2_model(&model.model_file.to_string_lossy());
        let is_muse_glimmer = crate::config::is_muse_glimmer_model(&model.id)
            || crate::config::is_muse_glimmer_model(&model.model_file.to_string_lossy());
        let is_mistral5_nano = crate::config::is_nemochonk_model(&model.id)
            || crate::config::is_nemochonk_model(&model.model_file.to_string_lossy());

        let mut cmd = if engine == EngineKind::Scream {
            let scream_base = bin
                .parent()
                .map_or_else(|| home_dir().join("scream-p100"), Path::to_path_buf);
            let scream_py = || -> PathBuf {
                if let Some(p) = std::env::var_os("SCREAM_PY") {
                    let pb = PathBuf::from(p);
                    if is_executable_file(&pb) {
                        return pb;
                    }
                }
                let comfy_py = home_dir().join("ComfyUI/venv/bin/python");
                if is_executable_file(&comfy_py) {
                    return comfy_py;
                }
                which("python3").unwrap_or_else(|| PathBuf::from("python3"))
            };
            let data_dir = if model.model_file.is_dir() {
                model.model_file.clone()
            } else {
                model
                    .model_file
                    .parent()
                    .map_or_else(|| model.model_file.clone(), Path::to_path_buf)
            };
            let ink2_run_sh = if is_inkling2 {
                Some(scream_base.join("engine-inkling2").join("run.sh"))
                    .filter(|p| is_executable_file(p))
            } else {
                None
            };
            let mg_run_sh = if is_muse_glimmer
                && is_executable_file(&scream_base.join("engine-mg").join("mg"))
            {
                Some(scream_base.join("engine-mg").join("serve").join("run_server.sh"))
                    .filter(|p| is_executable_file(p))
            } else {
                None
            };
            let m5n_run_sh = if is_mistral5_nano
                && is_executable_file(&scream_base.join("engine-m5n").join("m5n"))
            {
                Some(scream_base.join("engine-m5n").join("serve").join("run_server.sh"))
                    .filter(|p| is_executable_file(p))
            } else {
                None
            };
            let is_qwen4 = crate::config::is_qwen4_model(&model.id)
                || crate::config::is_qwen4_model(&model.model_file.to_string_lossy());
            let q4e_run_sh = if is_qwen4
                && is_executable_file(&scream_base.join("engine-q4e").join("build").join("q4e"))
            {
                Some(scream_base.join("engine-q4e").join("serve").join("run_server.sh"))
                    .filter(|p| is_executable_file(p))
            } else {
                None
            };
            #[expect(
                clippy::option_if_let_else,
                reason = "multi-step command builder is clearer as if-let"
            )]
            if let Some(run_sh) = q4e_run_sh {
                // Scream-P100 Qwen4-35B-A3B uses engine-q4e/serve/run_server.sh
                let first_shard = if model.model_file.is_dir() {
                    std::fs::read_dir(&model.model_file)
                        .ok()
                        .and_then(|rd| {
                            let mut files: Vec<PathBuf> = rd
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| {
                                    p.extension().and_then(|x| x.to_str()) == Some("gguf")
                                })
                                .collect();
                            files.sort();
                            files
                                .iter()
                                .find(|p| p.to_string_lossy().contains("-00001-of-"))
                                .cloned()
                                .or_else(|| files.into_iter().next())
                        })
                        .unwrap_or_else(|| model.model_file.clone())
                } else {
                    model.model_file.clone()
                };
                let ctx_arg = if model.ctx_size > 0 {
                    model.ctx_size.to_string()
                } else {
                    "65536".to_string()
                };
                let mut c = Command::new("bash");
                c.arg(&run_sh)
                    .arg("--model")
                    .arg(&first_shard)
                    .arg("--alias")
                    .arg(&model.id)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(backend_port.to_string())
                    .arg("-c")
                    .arg(&ctx_arg);
                c.env("PY", scream_py());
                c
            } else if let Some(run_sh) = mg_run_sh {
                // Scream-P100 Muse Glimmer 1.5 uses engine-mg/serve/run_server.sh
                let ctx_arg = if model.ctx_size > 0 {
                    model.ctx_size.to_string()
                } else {
                    "262144".to_string()
                };
                let mut c = Command::new("bash");
                c.arg(&run_sh)
                    .arg("--model")
                    .arg(&model.model_file)
                    .arg("--alias")
                    .arg(&model.id)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(backend_port.to_string())
                    .arg("-c")
                    .arg(&ctx_arg);
                c.env("PY", scream_py());
                // Forward reasoning_effort to MG_EFFORT when configured (normalize med -> medium).
                if let Some(ref eff) = model.reasoning_effort {
                    let norm = match eff.trim().to_ascii_lowercase().as_str() {
                        "low" => Some("low"),
                        "med" | "medium" => Some("medium"),
                        "high" => Some("high"),
                        "xhigh" | "max" => Some("xhigh"),
                        _ => None,
                    };
                    if let Some(mg_eff) = norm {
                        c.env("MG_EFFORT", mg_eff);
                    }
                }
                // Auto-detect a DFlash 2 drafter GGUF beside the model if present
                if let Ok(entries) = std::fs::read_dir(&data_dir) {
                    if let Some(drafter) = entries.flatten().map(|e| e.path()).find(|p| {
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| {
                                    let l = n.to_ascii_lowercase();
                                    l.starts_with("dflash") && l.ends_with(".gguf")
                                })
                    }) {
                        c.arg("--drafter").arg(drafter);
                    }
                }
                // Auto-detect mmproj*.gguf beside the model only if engine-mg/serve/mg_vis is built
                let mg_vis = scream_base.join("engine-mg").join("serve").join("mg_vis");
                if is_executable_file(&mg_vis) {
                    if let Ok(entries) = std::fs::read_dir(&data_dir) {
                        if let Some(mmproj) = entries.flatten().map(|e| e.path()).find(|p| {
                            p.is_file()
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| {
                                        let l = n.to_ascii_lowercase();
                                        l.starts_with("mmproj") && l.ends_with(".gguf")
                                    })
                        }) {
                            c.arg("--mmproj").arg(mmproj);
                        }
                    }
                }
                for extra in &model.extra_args {
                    c.arg(extra);
                }
                c
            } else if let Some(run_sh) = m5n_run_sh {
                // Scream-P100 Mistral 5 Nano uses engine-m5n/serve/run_server.sh
                let ctx_arg = if model.ctx_size > 0 {
                    model.ctx_size.to_string()
                } else {
                    "131072".to_string()
                };
                let mut c = Command::new("bash");
                c.arg(&run_sh)
                    .arg("--model")
                    .arg(&model.model_file)
                    .arg("--alias")
                    .arg(&model.id)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(backend_port.to_string())
                    .arg("-c")
                    .arg(&ctx_arg);
                c.env("PY", scream_py());
                for extra in &model.extra_args {
                    c.arg(extra);
                }
                c
            } else if let Some(run_sh) = ink2_run_sh {
                // Scream-P100 Inkling 2 Mini uses its dedicated engine-inkling2/run.sh:
                // `bash engine-inkling2/run.sh <DATA_DIR> <CTX> <PORT>` with `INK2_LOOPS=1..6`.
                let ctx_arg = if model.ctx_size > 0 {
                    model.ctx_size.to_string()
                } else {
                    "262144".to_string()
                };
                let mut c = Command::new("bash");
                c.arg(&run_sh)
                    .arg(&data_dir)
                    .arg(&ctx_arg)
                    .arg(backend_port.to_string());
                if let Some(loops) = model.loop_count.filter(|&n| n >= 1) {
                    c.env("INK2_LOOPS", loops.clamp(1, 6).to_string());
                }
                // Keep RAM checkpoint/park pools safe on 32 GB hosts unless overridden
                if std::env::var_os("INK2_CKPT_MB").is_none() {
                    c.env("INK2_CKPT_MB", "8192");
                }
                if std::env::var_os("INK2_PARK_MB").is_none() {
                    c.env("INK2_PARK_MB", "8192");
                }
                for extra in &model.extra_args {
                    c.arg(extra);
                }
                c
            } else {
                // Scream-P100 strata-split-2 is driven via `bash run.sh <DATA_DIR> --host 127.0.0.1 --port <PORT>`
                // where <DATA_DIR> contains `profile.json`.
                let mut c = Command::new("bash");
                c.arg(&bin)
                    .arg(&data_dir)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(backend_port.to_string());
                match model.ngram_storage {
                    NgramStorageMode::Nvme => {
                        c.env("FNX_PLE_RAM", "0");
                    }
                    NgramStorageMode::Ram => {
                        c.env("FNX_PLE_RAM", "1");
                    }
                }
                if let Some(loops) = model.loop_count.filter(|&n| n >= 1) {
                    if is_inkling2 {
                        c.arg("--override-kv")
                            .arg(format!("inkling2_loop.loop.count=int:{loops}"));
                    } else if crate::config::is_qwen4_loop_model(&model.id) {
                        c.arg("--loop-depth").arg(loops.to_string());
                    }
                }

                for lora in &model.lora_adapters {
                    if lora.exists() {
                        c.arg("--lora").arg(lora);
                    }
                }

                for extra in &model.extra_args {
                    c.arg(extra);
                }
                c
            }
        } else if engine == EngineKind::Mlx {
            let mut c = Command::new(&bin);
            c.arg("--model")
                .arg(&model.model_file)
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string());
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::Whisper {
            // whisper.cpp server: `whisper-server -m <model.bin> --host 127.0.0.1 --port <PORT> -t <threads>`
            let mut c = Command::new(&bin);
            c.arg("-m")
                .arg(&model.model_file)
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string())
                .arg("-t")
                .arg(cfg.threads.to_string());
            let has_ng = model.extra_args.iter().any(|a| a == "-ng" || a == "--no-gpu");
            if model.audio_cpu_only && !has_ng {
                c.arg("-ng");
            }
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::Higgs {
            let model_dir = if model.model_file.is_dir() {
                model.model_file.clone()
            } else {
                model
                    .model_file
                    .parent()
                    .map_or_else(|| model.model_file.clone(), Path::to_path_buf)
            };
            let tokenizer_dir = model_dir
                .parent()
                .map(|p| p.join("higgs-audio-v2-tokenizer"))
                .filter(|p| p.is_dir())
                .unwrap_or_else(|| {
                    home_dir().join("cobalt-server/models/higgs/higgs-audio-v2-tokenizer")
                });
            let voices_dir = home_dir().join("cobalt-server/voices");
            let mut c = Command::new(&bin);
            c.arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string())
                .arg("--model")
                .arg(&model_dir)
                .arg("--tokenizer")
                .arg(&tokenizer_dir)
                .arg("--voices-dir")
                .arg(&voices_dir);
            if model.audio_cpu_only {
                c.arg("--device").arg("cpu").arg("--dtype").arg("float32");
            } else {
                c.arg("--device").arg("cuda").arg("--dtype").arg("float16");
                c.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
            }
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::Xtts {
            // Coqui XTTS API server: `xtts-api-server -o <output> -mf <model_dir> --host 127.0.0.1 --port <PORT> -d cuda|cpu`
            let model_dir = if model.model_file.is_dir() {
                model.model_file.clone()
            } else {
                model
                    .model_file
                    .parent()
                    .map_or_else(|| model.model_file.clone(), Path::to_path_buf)
            };
            let mut c = Command::new(&bin);
            c.arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string())
                .arg("-mf")
                .arg(&model_dir)
                .arg("-d")
                .arg(if model.audio_cpu_only { "cpu" } else { "cuda" });
            if !model.audio_cpu_only {
                c.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
            }
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::AudioCpp {
            let mut logs = Vec::new();
            let c = build_audiocpp_command(cfg, model, &bin, backend_port, &mut logs);
            for line in logs {
                self.push_log(line);
            }
            c
        } else if engine == EngineKind::ComfyUi {
            // Write an extra_model_paths.yaml so ComfyUI always sees ~/cobalt-server/models/image
            // (and the parent folder of the selected checkpoint).
            let shared_img_dir = home_dir().join("cobalt-server/models/image");
            let model_parent = model
                .model_file
                .parent()
                .map_or_else(|| shared_img_dir.clone(), Path::to_path_buf);
            let mut ckpt_dirs = vec![shared_img_dir.display().to_string()];
            let mp_str = model_parent.display().to_string();
            if !ckpt_dirs.contains(&mp_str) {
                ckpt_dirs.push(mp_str);
            }
            let yaml_path = std::env::temp_dir().join("cobalt-comfyui-paths.yaml");
            let dirs_yaml = ckpt_dirs
                .iter()
                .map(|d| format!("        {d}"))
                .collect::<Vec<_>>()
                .join("\n");
            let clip_dir = shared_img_dir.join("clip");
            let vae_dir = shared_img_dir.join("vae");
            let yaml_body = format!(
                "cobalt:\n    base_path: /\n    checkpoints: |\n{0}\n    unet: |\n{0}\n    diffusion_models: |\n{0}\n    clip: |\n{0}\n        {1}\n    text_encoders: |\n{0}\n        {1}\n    vae: |\n{0}\n        {2}\n",
                dirs_yaml,
                clip_dir.display(),
                vae_dir.display()
            );
            let _unused = std::fs::write(&yaml_path, yaml_body);

            let hw = crate::hwdb::load_or_scan_hardware();
            let mut c = if bin.extension().and_then(|e| e.to_str()) == Some("py") {
                let venv_py = home_dir().join("ComfyUI/venv/bin/python");
                let mut p = Command::new(if venv_py.is_file() {
                    venv_py
                } else {
                    PathBuf::from("python3")
                });
                p.arg(&bin);
                p
            } else {
                Command::new(&bin)
            };
            c.arg("--listen")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string())
                .arg("--extra-model-paths-config")
                .arg(&yaml_path);
            let has_extra = |flag: &str| model.extra_args.iter().any(|a| a == flag);
            if hw.has_fast_fp16_pascal_volta() {
                // Pascal P100 (sm_60, 2:1 native FP16) & Volta V100/Titan V (sm_70, Tensor Core FP16)
                // on torch 2.7.1+cu126: fast FP16 UNet/CLIP + FP32 VAE (no NaN black frames) + PyTorch SDPA.
                if !has_extra("--force-fp16") && !has_extra("--force-fp32") {
                    c.arg("--force-fp16");
                }
                if !has_extra("--fp32-vae") && !has_extra("--fp16-vae") {
                    c.arg("--fp32-vae");
                }
                if !has_extra("--use-pytorch-cross-attention")
                    && !has_extra("--use-split-cross-attention")
                    && !has_extra("--use-quad-cross-attention")
                {
                    c.arg("--use-pytorch-cross-attention");
                }
            } else if hw.is_pascal_or_volta() {
                // Pascal sm_61 (P40, GTX 10-series, Titan Xp — incl. <=8GB NvidiaLowVram):
                // 1:64 slow FP16, so avoid --force-fp16; keep FP32 VAE + PyTorch SDPA.
                if !has_extra("--fp32-vae") && !has_extra("--fp16-vae") {
                    c.arg("--fp32-vae");
                }
                if !has_extra("--use-pytorch-cross-attention")
                    && !has_extra("--use-split-cross-attention")
                    && !has_extra("--use-quad-cross-attention")
                {
                    c.arg("--use-pytorch-cross-attention");
                }
            }
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::Forge {
            let shared_img_dir = home_dir().join("cobalt-server/models/image");
            let hw = crate::hwdb::load_or_scan_hardware();
            let mut c = if bin.extension().and_then(|e| e.to_str()) == Some("py") {
                let venv_py = home_dir().join("stable-diffusion-webui-forge/venv/bin/python");
                let mut p = Command::new(if venv_py.is_file() {
                    venv_py
                } else {
                    PathBuf::from("python3")
                });
                p.current_dir(home_dir().join("stable-diffusion-webui-forge"));
                p.arg(&bin);
                p
            } else {
                Command::new(&bin)
            };
            c.arg("--port")
                .arg(backend_port.to_string())
                .arg("--api")
                .arg("--nowebui")
                .arg("--skip-torch-cuda-test")
                .arg("--ckpt")
                .arg(&model.model_file)
                .arg("--ckpt-dir")
                .arg(&shared_img_dir);
            if hw.tier == crate::hwdb::HardwareTier::PascalP100
                || hw.tier == crate::hwdb::HardwareTier::PascalSm61
            {
                c.arg("--no-half-vae");
            }
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else if engine == EngineKind::SdCpp {
            let mut c = Command::new(&bin);
            c.arg("-m")
                .arg(&model.model_file)
                .arg("--listen-ip")
                .arg("127.0.0.1")
                .arg("--listen-port")
                .arg(backend_port.to_string());
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        } else {
            let hw = crate::hwdb::load_or_scan_hardware();
            let model_size_bytes = model.model_file.metadata().map_or(0, |m| m.len());
            let total_model_bytes = if model.is_ngram_folder {
                model
                    .model_file
                    .parent()
                    .and_then(|dir| std::fs::read_dir(dir).ok())
                    .map(|entries| {
                        entries
                            .flatten()
                            .filter(|e| {
                                e.path()
                                    .extension()
                                    .and_then(|x| x.to_str())
                                    .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
                            })
                            .filter_map(|e| e.metadata().ok())
                            .map(|m| m.len())
                            .sum::<u64>()
                    })
                    .filter(|&s| s > 0)
                    .unwrap_or(model_size_bytes)
            } else {
                model_size_bytes
            };
            let hw_defaults =
                crate::hwdb::recommended_model_defaults(&hw, engine, &model.id, model_size_bytes);
            let has_active_lora = model.lora_adapters.iter().any(|p| p.exists());
            let kv_type = model
                .kv_cache_type
                .unwrap_or_else(|| KvCacheType::default_for_model(&model.id));
            let effective_ctx = if has_active_lora {
                let metrics = crate::monitor::sample_metrics();
                let safe_ctx = crate::memdb::max_safe_lora_ctx(
                    model.ctx_size,
                    &model.id,
                    total_model_bytes,
                    kv_type,
                    &metrics,
                );
                if safe_ctx < model.ctx_size {
                    eprintln!(
                        "[cobalt-server] LoRA attached (Flash Attention disabled, V=f16): clamping ctx_size {} -> {} to prevent CUDA OOM",
                        model.ctx_size, safe_ctx
                    );
                }
                safe_ctx
            } else {
                model.ctx_size
            };

            let mut c = Command::new(&bin);
            c.arg("-m")
                .arg(&model.model_file)
                .arg("--alias")
                .arg(&model.id)
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(backend_port.to_string())
                .arg("-c")
                .arg(effective_ctx.to_string())
                .arg("-t")
                .arg(cfg.threads.to_string());

            // GPU layers (hardware-aware when set to "auto")
            let ngl_raw = model.n_gpu_layers.trim().to_ascii_lowercase();
            let ngl = match ngl_raw.as_str() {
                "auto" | "" => hw_defaults
                    .gpu_layers
                    .clone()
                    .unwrap_or_else(|| "999".to_string()),
                "all" => "999".to_string(),
                other => other.to_string(),
            };
            c.arg("-ngl").arg(&ngl);

            // On CPU-only runs, use physical cores for decode (-t) and logical cores for batch/prefill (-tb)
            // unless the user explicitly provided -tb / --threads-batch (benchmarked +12% pp2k on LFM3).
            if hw_defaults.cpu_only || ngl == "0" {
                let has_tb = model.extra_args.iter().any(|a| {
                    a == "-tb" || a == "--threads-batch" || a.starts_with("--threads-batch=")
                });
                if !has_tb && hw.logical_cores > cfg.threads {
                    c.arg("-tb").arg(hw.logical_cores.to_string());
                }
            }

            // Split mode: honor hardware profile (e.g. single GPU on Tesla P100 / >12GB for Inkling 2 Mini)
            // unless user explicitly overrides --split-mode / -sm in extra_args.
            let has_split_mode = model
                .extra_args
                .iter()
                .any(|a| a == "--split-mode" || a == "-sm" || a.starts_with("--split-mode="));
            if !has_split_mode {
                if hw_defaults.single_gpu {
                    c.arg("--split-mode").arg("none");
                    c.env("CUDA_VISIBLE_DEVICES", "0");
                } else {
                    c.arg("--split-mode").arg("layer");
                }
            }

            // Apply hardware-recommended batch/ubatch flags when user didn't override them in extra_args.
            if !hw_defaults.extra_args.is_empty() && model.extra_args.is_empty() {
                for arg in &hw_defaults.extra_args {
                    c.arg(arg);
                }
            }

            // Disable disk trace logging (prevents creating/appending llama.log) unless explicitly enabled.
            let wants_log_file = model.extra_args.iter().any(|a| {
                a == "--log-enable"
                    || a == "--log-file"
                    || a.starts_with("--log-file=")
                    || a == "--logdir"
                    || a == "-ld"
            });
            if !wants_log_file {
                c.arg("--log-disable");
            }

            // Jinja enabled for non-Inkling2 models (Inkling2 template is rendered in our Rust proxy).
            if !is_inkling2 {
                c.arg("--jinja");
            }

            // Enable binary KV-cache slot snapshots (`--slot-save-path`) so conversations can be
            // saved to disk when closed/switched and restored without re-running prompt prefill.
            let has_slot_save_path = model
                .extra_args
                .iter()
                .any(|a| a == "--slot-save-path" || a.starts_with("--slot-save-path="));
            if !has_slot_save_path && engine_supports_kv_slots(engine) {
                let cache_dir = kv_cache_dir();
                if std::fs::create_dir_all(&cache_dir).is_ok() {
                    c.arg("--slot-save-path").arg(&cache_dir);
                }
            }

            // Default PXA / NVMe ngram embedding settings (SSD/NVMe by default, NOT RAM).
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            c.env("PXA_SWA_KV", "1");
            c.env("PXA_SWA_KV_SLACK", "2");

            match model.ngram_storage {
                NgramStorageMode::Nvme => {
                    c.env("PXA_PLE_DIRECT", "1");
                    c.env("PXA_PLE_DIRECT_CACHE_MIB", "256");
                    c.env("PXA_PLE_MMAP", "2");
                    // Keep per-layer n-gram embedding table out of VRAM so PXA_PLE_DIRECT streams off SSD/NVMe.
                    c.arg("--cache-ram").arg("4096");
                    c.arg("-ot").arg(r"per_layer_token_embd\.weight=CPU");
                }
                NgramStorageMode::Ram => {
                    c.env("PXA_PLE_DIRECT", "0");
                    c.env("PXA_PLE_MMAP", "0");
                }
            }

            if let Some(engram_path) = &model.engram_table_file {
                c.env("COBALT_ENGRAM_TABLE", engram_path);
                c.env("PXA_PLE_TABLE", engram_path);
            }

            // KV cache quantization is controlled strictly by the user's launch setting (-ctk / -ctv).
            // Disable PXA's automatic KV cache override so nothing changes it behind the user's back.
            c.env("PXA_KV_AUTO_OFF", "1");
            let kv_type = model
                .kv_cache_type
                .unwrap_or_else(|| KvCacheType::default_for_model(&model.id));
            let explicit_key_cache = model
                .extra_args
                .iter()
                .any(|a| a == "-ctk" || a == "--cache-type-k" || a.starts_with("--cache-type-k="));
            let explicit_val_cache = model
                .extra_args
                .iter()
                .any(|a| a == "-ctv" || a == "--cache-type-v" || a.starts_with("--cache-type-v="));
            let has_fa = model
                .extra_args
                .iter()
                .any(|a| a == "-fa" || a == "--flash-attn" || a.starts_with("--flash-attn="));
            let has_active_lora = model.lora_adapters.iter().any(|p| p.exists());
            let kv_val = kv_type.cli_value();
            if !explicit_key_cache {
                c.arg("-ctk").arg(kv_val);
            }
            if !explicit_val_cache {
                // llama.cpp / pxa disables flash attention when --lora is attached, and
                // quantized V cache throws "Quantized V cache cannot be used without flash attention".
                let ctv_val = if has_active_lora && kv_type != KvCacheType::Fp16 {
                    "f16"
                } else {
                    kv_val
                };
                c.arg("-ctv").arg(ctv_val);
            }
            if kv_type != KvCacheType::Fp16 && !has_fa && !has_active_lora {
                c.arg("-fa").arg("on");
            }

            if model.kv_offload_ram {
                let has_nkvo = model
                    .extra_args
                    .iter()
                    .any(|a| a == "--no-kv-offload" || a == "-nkvo");
                if !has_nkvo {
                    c.arg("--no-kv-offload");
                }
            }

            if let Some(loops) = model.loop_count.filter(|&n| n >= 1) {
                if is_inkling2 {
                    c.arg("--override-kv")
                        .arg(format!("inkling2_loop.loop.count=int:{loops}"));
                } else if crate::config::is_qwen4_loop_model(&model.id) {
                    c.arg("--loop-depth").arg(loops.to_string());
                }
            }

            for lora in &model.lora_adapters {
                if lora.exists() {
                    c.arg("--lora").arg(lora);
                }
            }

            for extra in &model.extra_args {
                c.arg(extra);
            }
            c
        };

        cmd.stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null());

        let cat_badge = category.badge();
        let is_audio_cat = matches!(category, EngineCategory::Stt | EngineCategory::Tts);

        if is_audio_cat {
            cmd.env(
                "COBALT_AUDIO_CPU_ONLY",
                if model.audio_cpu_only { "1" } else { "0" },
            );
            if !model.audio_cpu_only {
                if let Some(vram) = model.audio_vram_limit_mib.filter(|&v| v > 0) {
                    cmd.env("COBALT_VRAM_BUDGET_MIB", vram.to_string());
                }
            }
            if let Some(ram) = model.audio_ram_limit_mib.filter(|&r| r > 0) {
                cmd.env("COBALT_RAM_BUDGET_MIB", ram.to_string());
            }
            let ram_lbl = model
                .audio_ram_limit_mib
                .filter(|&r| r > 0)
                .map_or_else(|| "Auto".to_string(), |r| format!("{r} MiB"));
            if model.audio_cpu_only {
                cmd.env("CUDA_VISIBLE_DEVICES", "");
                self.push_log(format!(
                    "[cobalt-server] {cat_badge} Compute mode: CPU Only (System RAM budget: {ram_lbl}, GPU VRAM untouched)"
                ));
            } else {
                let vram_lbl = model
                    .audio_vram_limit_mib
                    .filter(|&v| v > 0)
                    .map_or_else(|| "Auto".to_string(), |v| format!("{v} MiB"));
                self.push_log(format!(
                    "[cobalt-server] {cat_badge} Compute mode: GPU (VRAM budget: {vram_lbl}, RAM budget: {ram_lbl})"
                ));
            }
        }

        // On multi-GPU hosts, place single-GPU STT/TTS/Image engines on the GPU with the most free VRAM
        // (breaking ties toward the highest GPU index so GPU 0 stays open for LLMs).
        // Skip entirely when CPU-only mode is requested for STT/TTS.
        if !engine.is_llm()
            && engine != EngineKind::Mlx
            && !model.audio_cpu_only
            && std::env::var_os("CUDA_VISIBLE_DEVICES").is_none()
        {
            let metrics = crate::monitor::sample_metrics();
            if metrics.gpus.len() > 1 {
                let req_vram = model.audio_vram_limit_mib.unwrap_or(0);
                if let Some(best) = metrics.gpus.iter().max_by_key(|g| {
                    let free = g.vram_total_mib.saturating_sub(g.vram_used_mib);
                    let fits = req_vram == 0 || free >= req_vram;
                    // Prefer GPUs that fit the requested VRAM budget, then bucketed free VRAM,
                    // breaking ties toward higher GPU index so GPU 0 stays open for LLMs.
                    (fits, free / 256, g.index)
                }) {
                    let free = best.vram_total_mib.saturating_sub(best.vram_used_mib);
                    cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
                    cmd.env("CUDA_VISIBLE_DEVICES", best.index.to_string());
                    self.push_log(format!(
                        "[cobalt-server] {} Auto-selected GPU{} ({}, {} MiB free VRAM) for {}",
                        cat_badge,
                        best.index,
                        best.name,
                        free,
                        engine.as_str()
                    ));
                }
            }
        }

        self.push_log(format!(
            "[cobalt-server] {} Launching {} ({}) model={} port=:{} (backend 127.0.0.1:{}) ngram_storage={}",
            cat_badge,
            engine.as_str(),
            bin.display(),
            model.id,
            if category == EngineCategory::Llm { cfg.port } else { category.default_port() },
            backend_port,
            model.ngram_storage.as_str()
        ));

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn {}", bin.display()))?;

        let mem_tracker = Arc::new(RwLock::new(crate::memdb::MemorySample {
            model_id: model.id.clone(),
            ctx_size: model.ctx_size,
            model_vram_mib: 0.0,
            kv_vram_mib: 0.0,
            compute_vram_mib: 0.0,
            total_vram_mib: 0.0,
            host_ram_mib: 0.0,
        }));
        let other_slot_running = self.running_count() > 0;
        let allow_mem_calibration = engine.is_llm()
            && !other_slot_running
            && !model.lora_adapters.iter().any(|p| p.exists())
            && model
                .kv_cache_type
                .is_none_or(|k| k == KvCacheType::default_for_model(&model.id));
        let mem_recorded = Arc::new(std::sync::atomic::AtomicBool::new(!allow_mem_calibration));

        let parse_mem_line =
            |line: &str,
             tracker: &Arc<RwLock<crate::memdb::MemorySample>>,
             recorded: &Arc<std::sync::atomic::AtomicBool>| {
                if let Some(mib) = crate::memdb::parse_mib_from_line(line) {
                    let mut t = tracker.write();
                    if line.contains("llm_load_tensors:")
                        && line.contains("CUDA")
                        && !line.contains("CUDA_Host")
                    {
                        t.model_vram_mib += mib;
                    } else if line.contains("llama_kv_cache_init:")
                        && line.contains("KV buffer size")
                    {
                        t.kv_vram_mib += mib;
                    } else if line.contains("llama_init_from_model:")
                        && line.contains("compute buffer size")
                        && !line.contains("CUDA_Host")
                    {
                        t.compute_vram_mib += mib;
                    } else if line.contains("CUDA_Host") && line.contains("buffer size") {
                        t.host_ram_mib += mib;
                    }
                }
                if (line.contains("initializing slots") || line.contains("server is listening"))
                    && !recorded.swap(true, std::sync::atomic::Ordering::SeqCst)
                {
                    let mut sample = tracker.read().clone();
                    let metrics = crate::monitor::sample_metrics();
                    let gpu_used_mib: u64 = metrics.gpus.iter().map(|g| g.vram_used_mib).sum();
                    let gpu_used = f64::from(u32::try_from(gpu_used_mib).unwrap_or(u32::MAX));
                    if gpu_used > 0.0 {
                        sample.total_vram_mib = gpu_used;
                    } else {
                        sample.total_vram_mib =
                            sample.model_vram_mib + sample.kv_vram_mib + sample.compute_vram_mib;
                    }
                    let _unused = crate::memdb::record_sample(&sample);
                }
            };

        let logs_out = self.logs.clone();
        let tracker_out = mem_tracker.clone();
        let recorded_out = mem_recorded.clone();
        if let Some(stdout) = child.stdout.take() {
            tokio::spawn(async move {
                let mut reader = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    parse_mem_line(&line, &tracker_out, &recorded_out);
                    if crate::logger::is_sensitive_audio_log_line(&line) {
                        continue;
                    }
                    let entry = format!("{cat_badge} {line}");
                    let mut logs = logs_out.write();
                    if logs.len() >= 500 {
                        logs.pop_front();
                    }
                    logs.push_back(entry);
                    drop(logs);
                }
            });
        }

        let logs_err = self.logs.clone();
        let tracker_err = mem_tracker.clone();
        let recorded_err = mem_recorded.clone();
        let err_engine_name = engine.as_str().to_string();
        let err_model_id = model.id.clone();
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    parse_mem_line(&line, &tracker_err, &recorded_err);
                    if crate::logger::is_sensitive_audio_log_line(&line) {
                        continue;
                    }
                    if crate::logger::looks_like_error_line(&line) {
                        crate::logger::record_error(
                            "engine/stderr",
                            "ERROR",
                            Some(&err_engine_name),
                            Some(&err_model_id),
                            None,
                            &line,
                            None,
                        );
                    }
                    let entry = format!("{cat_badge} {line}");
                    let mut logs = logs_err.write();
                    if logs.len() >= 500 {
                        logs.pop_front();
                    }
                    logs.push_back(entry);
                    drop(logs);
                }
            });
        }

        let spawned_pid = child.id();
        let slot = self.slot(category);
        *slot.child.lock().await = Some(child);
        *slot.adopted_pid.write() = spawned_pid;
        {
            let mut st = slot.state.write();
            st.running = true;
            st.engine = engine;
            st.backend_port = backend_port;
            st.model_id = Some(model.id.clone());
            st.model_file = Some(model.model_file.clone());
            st.engram_table_file.clone_from(&model.engram_table_file);
            st.ngram_storage = model.ngram_storage;
            st.is_inkling2 = is_inkling2;
            st.last_error = None;
        }
        *self.active_category.write() = category;

        Ok(())
    }

    pub(crate) async fn wait_until_healthy_for(
        &self,
        cat: EngineCategory,
        timeout_secs: u64,
    ) -> Result<()> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()?;
        let slot = self.slot(cat);
        let engine = slot.state.read().engine;
        let base_url = self.backend_base_url_for(cat);
        let probe_urls: Vec<String> = match engine {
            EngineKind::Whisper => vec![format!("{}/health", base_url), format!("{}/", base_url)],
            EngineKind::Xtts => vec![
                format!("{}/docs", base_url),
                format!("{}/speakers_list", base_url),
                format!("{}/health", base_url),
            ],
            EngineKind::ComfyUi => vec![format!("{}/system_stats", base_url)],
            EngineKind::Forge => vec![format!("{}/sdapi/v1/sd-models", base_url)],
            EngineKind::SdCpp => vec![
                format!("{}/v1/models", base_url),
                format!("{}/health", base_url),
                format!("{}/", base_url),
            ],
            _ => vec![format!("{}/health", base_url)],
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
        while std::time::Instant::now() < deadline {
            // Check if child exited early
            {
                let mut guard = slot.child.lock().await;
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        let msg = format!(
                            "{} engine exited early with status: {}",
                            cat.as_str(),
                            status
                        );
                        slot.state.write().running = false;
                        slot.state.write().last_error = Some(msg.clone());
                        bail!(msg);
                    }
                }
            }
            for url in &probe_urls {
                if let Ok(resp) = client.get(url).send().await {
                    if resp.status().is_success() {
                        self.push_log(format!(
                            "[cobalt-server] {} Engine health check OK and ready!",
                            cat.badge()
                        ));
                        return Ok(());
                    }
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        }
        bail!(
            "Timed out after {}s waiting for {} engine health check",
            timeout_secs,
            cat.as_str()
        )
    }
}
