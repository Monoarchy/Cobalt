use anyhow::{Context, Result};
use axum::{
    body::{Body, Bytes},
    extract::{
        ws::{Message as AxumWsMsg, WebSocket as AxumWebSocket, WebSocketUpgrade},
        DefaultBodyLimit, Path as AxumPath, State,
    },
    http::{header, HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use crate::addons::{
    addons_config_dir, addons_data_dir, is_whisper_addon_running, WHISPER_ADDON_INTERNAL_PORT,
};
use crate::config::{home_dir, CobaltServerConfig};
use crate::engines::{detect_audiocpp_meta, resolve_audiocpp_cli_bin};
use crate::hwdb::{load_or_scan_hardware, recommended_audiocpp_tuning};

pub(crate) const EMBEDDED_WEBCHAT_HTML: &str =
    include_str!("../../cobalt-addons/webchat/webchat.html");
pub(crate) const EMBEDDED_WEBCHAT_MANIFEST: &str =
    include_str!("../../cobalt-addons/webchat/addon.json");
pub(crate) const EMBEDDED_WEBCHAT_LAN_SCRIPT: &str =
    include_str!("../../cobalt-addons/webchat/setup-lan-hostname.sh");

pub(crate) const QWEN3_CUSTOM_SPEAKERS: &[&str] = &[
    "ryan", "vivian", "serena", "aiden", "dylan", "eric", "ono_anna", "sohee", "uncle_fu",
];

pub(crate) const POCKET_BUILTIN_VOICES: &[&str] = &[
    "alba", "azelma", "cosette", "eponine", "fantine", "javert", "jean", "marius",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct WebchatAddonConfig {
    pub host: String,
    pub port: u16,
    pub https: bool,
    pub llm_url: String,
    pub model_id: String,
    pub api_key: String,
    pub system_prompt: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub tts_language: String,
    pub whisper_url: String,
    /// Optional LAN mDNS hostname (blank = auto `chat.<hostname>.local`, e.g. `chat.debian.local`).
    #[serde(default)]
    pub lan_hostname: String,
    /// LLM engine to auto-launch when starting `WebChat` (blank = Cobalt Server's active LLM engine).
    #[serde(default)]
    pub llm_engine: String,
    /// LLM model ID to auto-launch on :8080 when starting `WebChat` (blank = active/first LLM model).
    #[serde(default)]
    pub llm_model: String,
    /// Dedicated VRAM pool (MiB) reserved for Whisper STT + audio.cpp TTS (default 2560 MiB).
    #[serde(default = "default_voice_vram_reserve_mb")]
    pub voice_vram_reserve_mb: u32,
    /// Dedicated GPU index for Whisper + TTS (-1 = Auto: last GPU on multi-GPU rigs, else GPU 0).
    #[serde(default = "default_voice_gpu_device")]
    pub voice_gpu_device: i32,
    /// Route WebChat web searches & fetches through the isolated Mullvad VPN HTTP proxy (fail-closed).
    #[serde(default)]
    pub vpn_enabled: bool,
    /// HTTP proxy URL inside the isolated `cobalt-vpn` network namespace.
    #[serde(default = "default_vpn_proxy_url")]
    pub vpn_proxy_url: String,
    /// Sandboxed headless Chromium daemon URL inside the isolated `cobalt-vpn` network namespace.
    #[serde(default = "default_vpn_browser_url")]
    pub vpn_browser_url: String,
}

const fn default_voice_vram_reserve_mb() -> u32 {
    2560
}

const fn default_voice_gpu_device() -> i32 {
    -1
}

fn default_vpn_proxy_url() -> String {
    "http://10.200.200.2:8118".to_string()
}

fn default_vpn_browser_url() -> String {
    "http://10.200.200.2:8119".to_string()
}

impl Default for WebchatAddonConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8084,
            https: false,
            llm_url: "http://127.0.0.1:8080/v1".to_string(),
            model_id: String::new(),
            api_key: String::new(),
            system_prompt: "You are a helpful, concise AI assistant.".to_string(),
            tts_model: "Qwen3-TTS-12Hz-0.6B-Base".to_string(),
            tts_voice: "en_woman".to_string(),
            tts_language: "en".to_string(),
            whisper_url: String::new(),
            lan_hostname: String::new(),
            llm_engine: String::new(),
            llm_model: String::new(),
            voice_vram_reserve_mb: default_voice_vram_reserve_mb(),
            voice_gpu_device: default_voice_gpu_device(),
            vpn_enabled: false,
            vpn_proxy_url: default_vpn_proxy_url(),
            vpn_browser_url: default_vpn_browser_url(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct VoiceLlmVramPlan {
    pub gpu_count: usize,
    pub voice_gpu: usize,
    pub voice_reserve_mib: u64,
    pub total_vram_mib: u64,
    pub llm_vram_budget_mib: u64,
    pub tensor_split: Option<String>,
}

/// Computes the dedicated Voice VRAM pool (Whisper STT + audio.cpp TTS) and the remaining
/// VRAM budget + per-GPU tensor-split for the LLM on `:8080`.
pub(crate) fn compute_voice_and_llm_vram_plan(wcfg: &WebchatAddonConfig) -> VoiceLlmVramPlan {
    let metrics = crate::monitor::sample_metrics();
    let gpu_count = metrics.gpus.len();
    let voice_reserve_mib = u64::from(wcfg.voice_vram_reserve_mb.max(512));

    if gpu_count == 0 {
        return VoiceLlmVramPlan {
            gpu_count: 0,
            voice_gpu: 0,
            voice_reserve_mib,
            total_vram_mib: 0,
            llm_vram_budget_mib: 0,
            tensor_split: None,
        };
    }

    // Multi-GPU default: put Whisper + TTS on the last GPU so GPU 0 stays wide open for LLM
    let voice_gpu = usize::try_from(wcfg.voice_gpu_device).map_or_else(
        |_| if gpu_count >= 2 { gpu_count - 1 } else { 0 },
        |dev| dev.min(gpu_count - 1),
    );

    let mut total_vram_mib = 0u64;
    let mut llm_per_gpu: Vec<u64> = Vec::with_capacity(gpu_count);
    for (idx, g) in metrics.gpus.iter().enumerate() {
        let g_tot = g.vram_total_mib;
        total_vram_mib += g_tot;
        let avail = if idx == voice_gpu {
            g_tot.saturating_sub(voice_reserve_mib)
        } else {
            g_tot
        };
        llm_per_gpu.push(avail);
    }

    let llm_sum: u64 = llm_per_gpu.iter().sum();
    // Leave 512 MiB headroom for CUDA context / driver overhead
    let llm_vram_budget_mib = llm_sum.saturating_sub(512);

    let tensor_split = if gpu_count >= 2 && llm_sum > 0 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "VRAM MiB ratios fit well within f64 mantissa for tensor split formatting"
        )]
        let llm_sum_f64 = llm_sum as f64;
        let parts: Vec<String> = llm_per_gpu
            .iter()
            .map(|&v| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "VRAM MiB ratios fit well within f64 mantissa for tensor split formatting"
                )]
                let ratio = (v as f64) / llm_sum_f64;
                format!("{ratio:.2}")
            })
            .collect();
        Some(parts.join(","))
    } else {
        None
    };

    VoiceLlmVramPlan {
        gpu_count,
        voice_gpu,
        voice_reserve_mib,
        total_vram_mib,
        llm_vram_budget_mib,
        tensor_split,
    }
}

pub(crate) fn webchat_config_path() -> PathBuf {
    addons_config_dir().join("webchat.toml")
}

pub(crate) fn webchat_chats_dir() -> PathBuf {
    addons_data_dir().join("webchat").join("chats")
}

impl WebchatAddonConfig {
    pub(crate) fn load() -> Self {
        let p = webchat_config_path();
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(cfg) = toml::from_str::<Self>(&s) {
                return cfg;
            }
        }
        Self::default()
    }

    pub(crate) fn save(&self) -> Result<()> {
        let dir = addons_config_dir();
        std::fs::create_dir_all(&dir)?;
        let text = toml::to_string_pretty(self)?;
        std::fs::write(webchat_config_path(), text)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct InstalledAudioCppModel {
    pub id: String,
    pub filename: String,
    pub path: String,
    pub family: String,
    pub size_bytes: u64,
}

/// Securely wipe any legacy server-side WebChat JSON files and remove the empty folder.
fn purge_legacy_server_chats() -> usize {
    let dir = webchat_chats_dir();
    if !dir.exists() {
        return 0;
    }
    let mut wiped = 0usize;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && secure_wipe_file(&p).is_ok() {
                wiped += 1;
            }
        }
    }
    let _unused = std::fs::remove_dir_all(&dir);
    wiped
}

/// Sanitize a chat ID so path traversal is impossible.
pub(crate) fn sanitize_chat_id(raw: &str) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if clean.is_empty() || clean.len() > 80 {
        None
    } else {
        Some(clean)
    }
}

/// Permanently and unrecoverably wipe a file from disk:
/// 1) Overwrite full length with random bytes + fsync
/// 2) Overwrite full length with zeroes + fsync
/// 3) Truncate to 0 bytes + fsync
/// 4) Rename to a random filename in the same directory (scrubs dirent name)
/// 5) Remove file + fsync parent directory
pub(crate) fn secure_wipe_file(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    if let Ok(meta) = std::fs::metadata(path) {
        let len = meta.len();
        if let Ok(mut f) = OpenOptions::new().write(true).open(path) {
            if len > 0 {
                // Pass 1: random bytes
                let mut rem = len;
                let mut buf = [0u8; 4096];
                while rem > 0 {
                    let chunk_u64 = rem.min(4096);
                    let chunk = usize::try_from(chunk_u64).unwrap_or(buf.len());
                    for slot in buf[..chunk].chunks_mut(16) {
                        let rb = *Uuid::new_v4().as_bytes();
                        slot.copy_from_slice(&rb[..slot.len()]);
                    }
                    let _unused = f.write_all(&buf[..chunk]);
                    rem -= chunk_u64;
                }
                let _unused = f.sync_all();

                // Pass 2: zeroes
                let _unused = f.seek(SeekFrom::Start(0));
                buf.fill(0);
                let mut rem2 = len;
                while rem2 > 0 {
                    let chunk_u64 = rem2.min(4096);
                    let chunk = usize::try_from(chunk_u64).unwrap_or(buf.len());
                    let _unused = f.write_all(&buf[..chunk]);
                    rem2 -= chunk_u64;
                }
                let _unused = f.sync_all();
            }
            let _unused = f.set_len(0);
            let _unused = f.sync_all();
        }
    }

    let parent = path.parent().map(Path::to_path_buf);
    let final_path = parent.as_ref().map_or_else(
        || path.to_path_buf(),
        |dir| {
            let scrambled = dir.join(format!(".wipe-{}", Uuid::new_v4().simple()));
            if std::fs::rename(path, &scrambled).is_ok() {
                scrambled
            } else {
                path.to_path_buf()
            }
        },
    );

    if final_path.exists() {
        std::fs::remove_file(&final_path)
            .with_context(|| format!("Failed to unlink {}", final_path.display()))?;
    }

    if let Some(dir) = parent {
        if let Ok(d) = File::open(&dir) {
            let _unused = d.sync_all();
        }
    }
    Ok(())
}

/// Scan `~/cobalt-server/models/audiocpp/` for installed GGUF TTS models.
pub(crate) fn list_installed_audiocpp_models() -> Vec<InstalledAudioCppModel> {
    let root = home_dir().join("cobalt-server/models/audiocpp");
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if name != "embeddings" && !name.starts_with('.') {
                    stack.push(p);
                }
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext != "gguf" {
                continue;
            }
            let fname = p
                .file_name()
                .map_or_default(|s| s.to_string_lossy().to_string());
            let parent_name = p
                .parent()
                .and_then(|pr| pr.file_name())
                .map_or_default(|s| s.to_string_lossy().to_string());
            let id = if !parent_name.is_empty() && !parent_name.eq_ignore_ascii_case("audiocpp") {
                parent_name
            } else {
                p.file_stem()
                    .map_or_else(|| fname.clone(), |s| s.to_string_lossy().to_string())
            };
            let family = detect_audiocpp_meta(&p).map_or_else(
                || {
                    let lo = id.to_ascii_lowercase();
                    if lo.contains("pocket") {
                        "pocket_tts".to_string()
                    } else {
                        "qwen3_tts".to_string()
                    }
                },
                |m| m.family,
            );
            let size_bytes = std::fs::metadata(&p).map_or(0, |m| m.len());
            out.push(InstalledAudioCppModel {
                id,
                filename: fname,
                path: p.display().to_string(),
                family,
                size_bytes,
            });
        }
    }
    out.sort_by(|a, b| {
        let score = |m: &InstalledAudioCppModel| -> u8 {
            let lo = m.id.to_ascii_lowercase();
            if lo.contains("qwen3") && lo.contains("0.6b") {
                0
            } else if lo.contains("qwen3") {
                1
            } else {
                2
            }
        };
        score(a)
            .cmp(&score(b))
            .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
    });
    out
}

pub(crate) fn list_custom_wav_voices() -> Vec<String> {
    let voices_dir = home_dir().join("cobalt-server/voices");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
            {
                if let Some(stem) = p.file_stem().and_then(|x| x.to_str()) {
                    out.push(stem.to_string());
                }
            }
        }
    }
    out.sort();
    out
}

pub(crate) fn list_voices_for_model(model: &InstalledAudioCppModel) -> Vec<String> {
    let lo = model.id.to_ascii_lowercase();
    if lo.contains("customvoice") || lo.contains("custom_voice") || lo.contains("custom-voice") {
        return QWEN3_CUSTOM_SPEAKERS
            .iter()
            .map(ToString::to_string)
            .collect();
    }
    if model.family == "pocket_tts" || lo.contains("pocket") {
        let mut voices: Vec<String> = Vec::new();
        if let Some(parent) = Path::new(&model.path).parent() {
            let emb_dir = parent.join("embeddings");
            if let Ok(rd) = std::fs::read_dir(&emb_dir) {
                for e in rd.flatten() {
                    if let Some(stem) = e.path().file_stem().and_then(|s| s.to_str()) {
                        voices.push(stem.to_string());
                    }
                }
            }
        }
        if voices.is_empty() {
            voices = POCKET_BUILTIN_VOICES
                .iter()
                .map(ToString::to_string)
                .collect();
        }
        for w in list_custom_wav_voices() {
            if !voices.iter().any(|x| x.eq_ignore_ascii_case(&w)) {
                voices.push(w);
            }
        }
        voices.sort();
        return voices;
    }
    // Qwen3-TTS Base (including 0.6B-Base): uses reference WAV voices from ~/cobalt-server/voices
    let mut wavs = list_custom_wav_voices();
    if wavs.is_empty() {
        wavs = QWEN3_CUSTOM_SPEAKERS
            .iter()
            .map(ToString::to_string)
            .collect();
    }
    wavs
}

fn map_qwen3_language(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "zh" | "chinese" => "chinese",
        "ja" | "japanese" => "japanese",
        "ko" | "korean" => "korean",
        "de" | "german" => "german",
        "fr" | "french" => "french",
        "ru" | "russian" => "russian",
        "pt" | "portuguese" => "portuguese",
        "es" | "spanish" => "spanish",
        "it" | "italian" => "italian",
        _ => "english",
    }
}

const LOCAL_BROWSER_URL: &str = "http://127.0.0.1:8120";

struct WebchatState {
    client: reqwest::Client,
    server_cfg: CobaltServerConfig,
    cfg: RwLock<WebchatAddonConfig>,
    /// In-memory ephemeral browser screenshots keyed by `chat_id` -> (`shot_id` -> JPEG bytes).
    /// Never written to disk; purged on context clear, chat delete, wipe-all, or shutdown.
    screenshots: RwLock<HashMap<String, HashMap<String, Vec<u8>>>>,
    /// On-demand local headless Chromium helper (`vpn_browser.py`) used only when VPN is OFF.
    local_browser_child: parking_lot::Mutex<Option<std::process::Child>>,
}

impl Drop for WebchatState {
    fn drop(&mut self) {
        if let Some(mut child) = self.local_browser_child.lock().take() {
            let _unused = child.kill();
            let _unused = child.wait();
        }
    }
}

async fn handle_index() -> Response {
    let custom_html = addons_data_dir().join("webchat").join("webchat.html");
    let html =
        std::fs::read_to_string(&custom_html).unwrap_or_else(|_| EMBEDDED_WEBCHAT_HTML.to_string());
    Html(html).into_response()
}

const LLM_8080_BASE: &str = "http://127.0.0.1:8080";

/// Query Cobalt Server on `:8080` for whatever LLM is currently loaded.
/// Falls back to `/v1/models` if a non-Cobalt `OpenAI` server is bound to `:8080`.
async fn resolve_active_llm_on_8080(
    client: &reqwest::Client,
    api_key: &str,
) -> (bool, Option<String>) {
    let mut req = client
        .get(format!("{LLM_8080_BASE}/api/v1/cobalt/status"))
        .timeout(Duration::from_secs(2));
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>().await {
                let llm_running = v
                    .pointer("/backends/llm/running")
                    .and_then(Value::as_bool)
                    .or_else(|| v.pointer("/backend/running").and_then(Value::as_bool))
                    .unwrap_or(false);
                let llm_model = v
                    .pointer("/backends/llm/model_id")
                    .and_then(|x| x.as_str())
                    .or_else(|| v.pointer("/backend/model_id").and_then(|x| x.as_str()))
                    .map(String::from);
                return (llm_running, llm_model);
            }
        }
    }
    // Fallback for any generic OpenAI-compatible server on :8080
    let mut mreq = client
        .get(format!("{LLM_8080_BASE}/v1/models"))
        .timeout(Duration::from_secs(2));
    if !api_key.trim().is_empty() {
        mreq = mreq.bearer_auth(api_key.trim());
    }
    if let Ok(resp) = mreq.send().await {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>().await {
                let first = v
                    .pointer("/data/0/id")
                    .and_then(|x| x.as_str())
                    .map(String::from);
                if first.is_some() {
                    return (true, first);
                }
            }
        }
    }
    (false, None)
}

async fn handle_health(State(st): State<Arc<WebchatState>>) -> Json<Value> {
    let wcfg = st.cfg.read().clone();
    let whisper_running = is_whisper_addon_running();
    let audiocpp_available =
        resolve_audiocpp_cli_bin().is_some() && !list_installed_audiocpp_models().is_empty();
    let key = if wcfg.api_key.trim().is_empty() {
        st.server_cfg.api_key.as_str()
    } else {
        wcfg.api_key.as_str()
    };
    let (llm_running, active_model) = resolve_active_llm_on_8080(&st.client, key).await;

    Json(json!({
        "status": "ok",
        "server": "cobalt-server",
        "addon": "webchat",
        "port": wcfg.port,
        "https": wcfg.https,
        "llm_port": 8080,
        "llm_reachable": llm_running,
        "active_model": active_model,
        "whisper_running": whisper_running,
        "audiocpp_available": audiocpp_available,
        "web_research_api": true,
        "vpn_enabled": wcfg.vpn_enabled,
    }))
}

async fn handle_config_get(State(st): State<Arc<WebchatState>>) -> Json<WebchatAddonConfig> {
    Json(st.cfg.read().clone())
}

async fn handle_config_post(
    State(st): State<Arc<WebchatState>>,
    Json(new_cfg): Json<WebchatAddonConfig>,
) -> Response {
    if let Err(e) = new_cfg.save() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response();
    }
    *st.cfg.write() = new_cfg.clone();
    Json(json!({ "ok": true, "config": new_cfg })).into_response()
}

async fn handle_models(State(st): State<Arc<WebchatState>>) -> Response {
    let wcfg = st.cfg.read().clone();
    let key = if wcfg.api_key.trim().is_empty() {
        st.server_cfg.api_key.as_str()
    } else {
        wcfg.api_key.as_str()
    };
    let (running, active_model) = resolve_active_llm_on_8080(&st.client, key).await;
    let data: Vec<Value> = match &active_model {
        Some(id) if running => vec![json!({ "id": id, "object": "model", "loaded": true })],
        _ => Vec::new(),
    };
    Json(json!({
        "object": "list",
        "port": 8080,
        "running": running,
        "active_model": active_model,
        "data": data,
    }))
    .into_response()
}

fn resolve_webchat_api_key(st: &WebchatState) -> String {
    let wcfg = st.cfg.read();
    if wcfg.api_key.trim().is_empty() {
        st.server_cfg.api_key.clone()
    } else {
        wcfg.api_key.clone()
    }
}

fn webchat_session_id(chat_id: &str) -> Option<String> {
    let trimmed = chat_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let bare = trimmed.strip_prefix("webchat-").unwrap_or(trimmed);
    sanitize_chat_id(bare).map(|c| format!("webchat-{c}"))
}

async fn forward_llm_context_post(
    st: &WebchatState,
    endpoint: &str,
    payload: Value,
) -> (StatusCode, Value) {
    let key = resolve_webchat_api_key(st);
    let url = format!("{LLM_8080_BASE}{endpoint}");
    let mut req = st
        .client
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(30));
    if !key.trim().is_empty() {
        req = req.bearer_auth(key.trim());
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let val = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
            (status, val)
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            json!({ "ok": false, "error": format!("Failed to reach {}: {}", url, e) }),
        ),
    }
}

async fn handle_llm_status(State(st): State<Arc<WebchatState>>) -> Response {
    let key = resolve_webchat_api_key(&st);
    let url = format!("{LLM_8080_BASE}/api/v1/cobalt/status");
    let mut req = st.client.get(&url).timeout(Duration::from_secs(5));
    if !key.trim().is_empty() {
        req = req.bearer_auth(key.trim());
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            (status, Json(body)).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to reach cobalt-server status: {e}") })),
        )
            .into_response(),
    }
}

async fn handle_llm_effort(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<Value>,
) -> Response {
    let key = resolve_webchat_api_key(&st);
    let (_, active_model) = resolve_active_llm_on_8080(&st.client, &key).await;
    let model_id = req
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or(active_model);
    let Some(model_id) = model_id else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "No active LLM loaded on cobalt-server (:8080)" })),
        )
            .into_response();
    };
    let effort = req
        .get("reasoning_effort")
        .or_else(|| req.get("effort"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let url = format!("{LLM_8080_BASE}/api/v1/cobalt/modelconfig");
    let mut r = st
        .client
        .post(&url)
        .json(&json!({
            "id": model_id,
            "reasoning_effort": effort,
            "reload": false,
        }))
        .timeout(Duration::from_secs(15));
    if !key.trim().is_empty() {
        r = r.bearer_auth(key.trim());
    }
    match r.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            (status, Json(body)).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to update effort: {e}") })),
        )
            .into_response(),
    }
}

async fn handle_llm_loop(State(st): State<Arc<WebchatState>>, Json(req): Json<Value>) -> Response {
    let key = resolve_webchat_api_key(&st);
    let (_, active_model) = resolve_active_llm_on_8080(&st.client, &key).await;
    let model_id = req
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or(active_model);
    let Some(model_id) = model_id else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "No active LLM loaded on cobalt-server (:8080)" })),
        )
            .into_response();
    };
    let loop_count = req.get("loop_count").and_then(Value::as_u64).unwrap_or(0);
    let url = format!("{LLM_8080_BASE}/api/v1/cobalt/modelconfig");
    let mut r = st
        .client
        .post(&url)
        .json(&json!({
            "id": model_id,
            "loop_count": loop_count,
            "reload": true,
        }))
        .timeout(Duration::from_secs(120));
    if !key.trim().is_empty() {
        r = r.bearer_auth(key.trim());
    }
    match r.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            (status, Json(body)).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to update loop count: {e}") })),
        )
            .into_response(),
    }
}

async fn handle_chat_stream(
    State(st): State<Arc<WebchatState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let key = resolve_webchat_api_key(&st);

    // Extract WebChat session/chat ID and web-tools toggle from header or request body
    // (strip Cobalt-specific fields before forwarding to OpenAI /v1/chat/completions).
    let header_sid = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .and_then(webchat_session_id);
    let body_sid = body
        .as_object_mut()
        .and_then(|obj| obj.remove("chat_id"))
        .and_then(|v| v.as_str().map(str::to_string))
        .and_then(|s| webchat_session_id(&s));
    let enable_web_tools = body
        .as_object_mut()
        .and_then(|obj| obj.remove("enable_web_tools"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let session_id = header_sid.or(body_sid);

    // Always use whatever LLM is currently loaded on port :8080.
    let (running, active_model) = resolve_active_llm_on_8080(&st.client, &key).await;
    if !running {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": "No LLM is currently loaded on port :8080. Start a model in Cobalt Server first."
            })),
        )
            .into_response();
    }
    if let (Some(obj), Some(mid)) = (body.as_object_mut(), active_model) {
        obj.insert("model".to_string(), json!(mid));
    }

    if enable_web_tools {
        return run_tool_calling_stream(st, body, key, session_id);
    }

    let url = format!("{LLM_8080_BASE}/v1/chat/completions");
    let mut req = st
        .client
        .post(&url)
        .json(&body)
        .timeout(Duration::from_secs(600));
    if !key.trim().is_empty() {
        req = req.bearer_auth(key.trim());
    }
    if let Some(ref sid) = session_id {
        req = req.header("X-Session-ID", sid);
    }

    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("text/event-stream")
                .to_string();
            let stream = resp.bytes_stream();
            Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, ct)
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to reach LLM endpoint {}: {}", url, e) })),
        )
            .into_response(),
    }
}

fn server_chat_storage_disabled() -> Response {
    (
        StatusCode::GONE,
        Json(json!({
            "ok": false,
            "storage": "browser",
            "error": "Server-side WebChat storage is disabled; conversations are stored only in the user's browser.",
        })),
    )
        .into_response()
}

#[expect(clippy::unused_async, reason = "axum handler signature")]
async fn handle_chats_list() -> Json<Value> {
    Json(json!({ "chats": [], "storage": "browser" }))
}

#[expect(clippy::unused_async, reason = "axum handler signature")]
async fn handle_chats_create() -> Response {
    server_chat_storage_disabled()
}

#[expect(clippy::unused_async, reason = "axum handler signature")]
async fn handle_chat_get(AxumPath(_id): AxumPath<String>) -> Response {
    server_chat_storage_disabled()
}

#[expect(clippy::unused_async, reason = "axum handler signature")]
async fn handle_chat_put(AxumPath(_id): AxumPath<String>) -> Response {
    server_chat_storage_disabled()
}

#[derive(Debug, Deserialize, Default)]
struct WebchatContextClearReq {
    #[serde(default)]
    chat_id: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "accepted for wire compatibility; raw KV snapshots are not saved to disk"
    )]
    save: bool,
    #[serde(default)]
    delete_cache: bool,
    #[serde(default)]
    only_if_active: bool,
}

async fn handle_context_clear(State(st): State<Arc<WebchatState>>, body: Bytes) -> Response {
    let req: WebchatContextClearReq = if body.is_empty() {
        WebchatContextClearReq::default()
    } else {
        serde_json::from_slice(&body).unwrap_or_default()
    };
    if let Some(ref raw_cid) = req.chat_id {
        if let Some(clean_cid) = sanitize_chat_id(raw_cid) {
            purge_chat_screenshots(&st, &clean_cid).await;
        }
    }
    let sid = req.chat_id.as_deref().and_then(webchat_session_id);
    let payload = json!({
        "session_id": sid,
        "save": false,
        "delete_cache": req.delete_cache,
        "only_if_active": req.only_if_active,
    });
    let (status, val) = forward_llm_context_post(&st, "/v1/context/clear", payload).await;
    (status, Json(val)).into_response()
}

#[derive(Debug, Deserialize)]
struct WebchatContextRestoreReq {
    chat_id: String,
    #[serde(default = "default_restore_save_prev")]
    #[expect(
        dead_code,
        reason = "accepted for wire compatibility; raw KV snapshots are not saved to disk"
    )]
    save_previous: bool,
}

const fn default_restore_save_prev() -> bool {
    false
}

async fn handle_context_restore(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<WebchatContextRestoreReq>,
) -> Response {
    let Some(sid) = webchat_session_id(&req.chat_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Invalid chat_id" })),
        )
            .into_response();
    };
    let payload = json!({
        "session_id": sid,
        "save_previous": false,
    });
    let (status, val) = forward_llm_context_post(&st, "/v1/context/restore", payload).await;
    (status, Json(val)).into_response()
}

async fn handle_chat_delete(
    State(st): State<Arc<WebchatState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let Some(clean) = sanitize_chat_id(&id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Invalid chat id" })),
        )
            .into_response();
    };
    // Conversations are browser-only; only clear live LLM KV tokens and ephemeral screenshots for this chat id.
    purge_chat_screenshots(&st, &clean).await;
    let sid = format!("webchat-{clean}");
    let (_, ctx_val) = forward_llm_context_post(
        &st,
        "/v1/context/clear",
        json!({
            "session_id": sid,
            "save": false,
            "delete_cache": true,
            "only_if_active": true,
        }),
    )
    .await;
    Json(json!({ "ok": true, "storage": "browser", "id": clean, "context": ctx_val }))
        .into_response()
}

async fn handle_chats_wipe_all(State(st): State<Arc<WebchatState>>) -> Response {
    let wiped = purge_legacy_server_chats();
    purge_all_screenshots(&st).await;
    let (_, ctx_val) = forward_llm_context_post(
        &st,
        "/v1/context/clear",
        json!({
            "save": false,
            "wipe_prefix": "webchat-",
        }),
    )
    .await;
    Json(json!({ "ok": true, "wiped_count": wiped, "context": ctx_val })).into_response()
}

async fn handle_stt_transcribe(
    State(st): State<Arc<WebchatState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let wcfg = st.cfg.read().clone();
    let url = if !wcfg.whisper_url.trim().is_empty() {
        wcfg.whisper_url.trim().to_string()
    } else if is_whisper_addon_running() {
        format!("http://127.0.0.1:{WHISPER_ADDON_INTERNAL_PORT}/inference")
    } else {
        "http://127.0.0.1:8081/v1/audio/transcriptions".to_string()
    };

    let mut req = st
        .client
        .post(&url)
        .body(body)
        .timeout(Duration::from_secs(60));
    if let Some(ct) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    {
        req = req.header(header::CONTENT_TYPE, ct);
    }

    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [(header::CONTENT_TYPE, ct)], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "error": format!("Whisper addon unreachable at {} ({}). Start it with `cobalt-server -a whisper -start`.", url, e)
            })),
        )
            .into_response(),
    }
}

async fn handle_tts_voices() -> Json<Value> {
    let models = list_installed_audiocpp_models();
    let default_model = models
        .first()
        .map_or_else(|| "Qwen3-TTS-12Hz-0.6B-Base".to_string(), |m| m.id.clone());
    let mut voices_by_model: HashMap<String, Vec<String>> = HashMap::new();
    for m in &models {
        voices_by_model.insert(m.id.clone(), list_voices_for_model(m));
    }
    Json(json!({
        "default_model": default_model,
        "models": models,
        "voices_by_model": voices_by_model,
        "cli_available": resolve_audiocpp_cli_bin().is_some(),
    }))
}

#[derive(Deserialize)]
struct TtsSpeakReq {
    text: String,
    #[serde(default)]
    model_id: String,
    #[serde(default)]
    voice: String,
    #[serde(default)]
    language: String,
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler synthesizing TTS audio via audio.cpp CLI"
)]
async fn handle_tts_speak(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<TtsSpeakReq>,
) -> Response {
    let text = req.text.trim();
    if text.is_empty() {
        return (StatusCode::BAD_REQUEST, "Empty text").into_response();
    }

    let Some(cli_bin) = resolve_audiocpp_cli_bin() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "audiocpp_cli not found. Install audio.cpp in Cobalt Server Hardware & Install Engines.",
        )
            .into_response();
    };

    let installed = list_installed_audiocpp_models();
    let cfg_tts = st.cfg.read().tts_model.trim().to_string();
    let want = if req.model_id.trim().is_empty() {
        cfg_tts.as_str()
    } else {
        req.model_id.trim()
    };
    let chosen = if want.is_empty() {
        installed.first()
    } else {
        installed
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(want))
            .or_else(|| {
                let lo = want.to_ascii_lowercase();
                installed
                    .iter()
                    .find(|m| m.id.to_ascii_lowercase().contains(&lo))
            })
            .or_else(|| installed.first())
    };

    let Some(model) = chosen else {
        return (
            StatusCode::NOT_FOUND,
            "No audio.cpp TTS models found in ~/cobalt-server/models/audiocpp/. Download Qwen3-TTS-12Hz-0.6B-Base first.",
        )
            .into_response();
    };

    let hw = load_or_scan_hardware();
    let default_threads = st.server_cfg.threads;
    let hint = format!("{} {}", model.family, model.id);
    let tuning = recommended_audiocpp_tuning(&hw, &hint, default_threads);
    let out_path = PathBuf::from(format!(
        "/tmp/cobalt-webchat-tts-{}.wav",
        Uuid::new_v4().simple()
    ));

    let mut cmd = tokio::process::Command::new(&cli_bin);
    cmd.arg("--task")
        .arg("tts")
        .arg("--family")
        .arg(&model.family)
        .arg("--model")
        .arg(&model.path)
        .arg("--backend")
        .arg(&tuning.backend)
        .arg("--threads")
        .arg(tuning.threads.to_string())
        .arg("--text")
        .arg(text)
        .arg("--out")
        .arg(&out_path);

    if tuning.backend == "cuda" {
        let wcfg_now = st.cfg.read().clone();
        let voice_gpu = compute_voice_and_llm_vram_plan(&wcfg_now).voice_gpu;
        cmd.arg("--device").arg(voice_gpu.to_string());
    }
    for (k, v) in &tuning.session_options {
        cmd.arg("--session-option").arg(format!("{k}={v}"));
    }

    let mid_lower = model.id.to_ascii_lowercase();
    let is_qwen3 = model.family == "qwen3_tts" || mid_lower.contains("qwen3");
    let is_qwen3_custom = is_qwen3
        && (mid_lower.contains("customvoice")
            || mid_lower.contains("custom_voice")
            || mid_lower.contains("custom-voice"));
    if is_qwen3 {
        let lang = if req.language.trim().is_empty() {
            "en"
        } else {
            req.language.trim()
        };
        cmd.arg("--language").arg(map_qwen3_language(lang));
    }

    let voices_dir = home_dir().join("cobalt-server/voices");
    let voice = req.voice.trim();
    if is_qwen3_custom {
        let spk = if QWEN3_CUSTOM_SPEAKERS
            .iter()
            .any(|s| s.eq_ignore_ascii_case(voice))
        {
            voice.to_ascii_lowercase()
        } else {
            "ryan".to_string()
        };
        cmd.arg("--speaker").arg(spk);
    } else if !voice.is_empty() && !voice.eq_ignore_ascii_case("none") {
        let wav_ref = voices_dir.join(format!("{voice}.wav"));
        if wav_ref.is_file() {
            cmd.arg("--voice-ref").arg(&wav_ref);
            let txt_ref = voices_dir.join(format!("{voice}.txt"));
            if let Ok(txt) = std::fs::read_to_string(&txt_ref) {
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    cmd.arg("--reference-text").arg(trimmed);
                }
            }
        } else {
            cmd.arg("--voice-id").arg(voice);
        }
    }

    let res = cmd.output().await;
    match res {
        Ok(out) if out.status.success() => {
            let wav_bytes = std::fs::read(&out_path).ok();
            let _unused = secure_wipe_file(&out_path);
            match wav_bytes {
                Some(bytes) if bytes.len() > 44 => (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, "audio/wav"),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                    bytes,
                )
                    .into_response(),
                _ => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "audio.cpp produced an empty WAV file",
                )
                    .into_response(),
            }
        }
        Ok(out) => {
            let _unused = secure_wipe_file(&out_path);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let combined = format!("{}\n{}", stdout.trim(), stderr.trim());
            let last = combined
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("audiocpp_cli failed");
            (StatusCode::INTERNAL_SERVER_ERROR, last.to_string()).into_response()
        }
        Err(e) => {
            let _unused = secure_wipe_file(&out_path);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to execute audiocpp_cli: {e}"),
            )
                .into_response()
        }
    }
}

pub(crate) fn build_webchat_router(
    server_cfg: CobaltServerConfig,
    wcfg: WebchatAddonConfig,
) -> Router {
    let state = Arc::new(WebchatState {
        client: reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new()),
        server_cfg,
        cfg: RwLock::new(wcfg),
        screenshots: RwLock::new(HashMap::new()),
        local_browser_child: parking_lot::Mutex::new(None),
    });

    Router::new()
        .route("/", get(handle_index))
        .route("/health", get(handle_health))
        .route(
            "/api/config",
            get(handle_config_get).post(handle_config_post),
        )
        .route("/api/vpn/status", get(handle_vpn_status))
        .route("/api/vpn/toggle", post(handle_vpn_toggle))
        .route("/api/models", get(handle_models))
        .route("/api/llm/status", get(handle_llm_status))
        .route("/api/llm/effort", post(handle_llm_effort))
        .route("/api/llm/loop", post(handle_llm_loop))
        .route("/api/chat/stream", post(handle_chat_stream))
        .route("/api/context/clear", post(handle_context_clear))
        .route("/api/context/restore", post(handle_context_restore))
        .route(
            "/api/chats",
            get(handle_chats_list).post(handle_chats_create),
        )
        .route("/api/chats/wipe-all", post(handle_chats_wipe_all))
        .route(
            "/api/chats/{id}",
            get(handle_chat_get)
                .put(handle_chat_put)
                .delete(handle_chat_delete),
        )
        .route("/api/stt/transcribe", post(handle_stt_transcribe))
        .route("/api/tts/voices", get(handle_tts_voices))
        .route("/api/tts/speak", post(handle_tts_speak))
        .route("/api/call/status", get(handle_call_status))
        .route("/api/call/ws", get(handle_call_ws))
        .route("/api/web/search", post(handle_web_search))
        .route("/api/web/fetch", post(handle_web_fetch))
        .route("/api/web/research", post(handle_web_research))
        .route(
            "/api/web/screenshot/{chat_id}/{shot_id}",
            get(handle_web_screenshot),
        )
        .route(
            "/api/web/datetime",
            get(handle_web_datetime_get).post(handle_web_datetime_post),
        )
        .layer(DefaultBodyLimit::max(100 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Strip any existing `-ts` / `--tensor-split` flag pair from `extra_args`.
fn strip_tensor_split_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-ts" || a == "--tensor-split" {
            i += 2;
            continue;
        }
        if a.starts_with("--tensor-split=") || a.starts_with("-ts=") {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

/// Automatically configures the chosen LLM model for the VRAM remaining after the dedicated
/// Voice VRAM pool (Whisper + TTS) and launches it on `:8080` if not already running.
async fn auto_launch_llm_for_webchat(server_cfg: CobaltServerConfig, wcfg: WebchatAddonConfig) {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
    else {
        return;
    };

    // Check if Cobalt Server :8080 is reachable and whether an LLM is already loaded.
    let (already_running, current_model) = resolve_active_llm_on_8080(&client, &wcfg.api_key).await;

    let want_model = wcfg.llm_model.trim().to_string();
    if already_running
        && (want_model.is_empty()
            || current_model
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case(&want_model)))
    {
        return;
    }

    // Pick target engine
    let default_engine = if server_cfg.engine.is_llm() {
        server_cfg.engine
    } else {
        crate::config::EngineKind::Pxa
    };
    let target_engine = Some(wcfg.llm_engine.trim())
        .filter(|s| !s.is_empty())
        .and_then(crate::config::EngineKind::from_str_loose)
        .filter(crate::config::EngineKind::is_llm)
        .unwrap_or(default_engine);

    let mut disc_cfg = server_cfg.clone();
    disc_cfg.engine = target_engine;
    let discovered = crate::models::discover_models(&disc_cfg);

    // Pick target model: explicit WebChat config -> Cobalt Server active_model -> first discovered LLM
    let chosen = if !want_model.is_empty() {
        discovered
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(&want_model))
    } else if let Some(active) = server_cfg.active_model.as_deref() {
        discovered
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(active))
            .or_else(|| discovered.first())
    } else {
        discovered.first()
    };

    let Some(model) = chosen else { return };

    // Compute remaining LLM VRAM pool after subtracting the dedicated Voice VRAM pool
    let plan = compute_voice_and_llm_vram_plan(&wcfg);
    let metrics = crate::monitor::sample_metrics();
    let ram_budget = server_cfg.target_ram_offload_mib;
    let (recal_ctx, recal_ram_offload) = if plan.llm_vram_budget_mib > 0 {
        crate::memdb::recalibrate_ctx_for_budget(
            &model.id,
            Some(model.size_bytes),
            plan.llm_vram_budget_mib,
            ram_budget,
            &metrics,
        )
    } else {
        (model.config.ctx_size, model.config.kv_offload_ram)
    };

    // Preserve user's existing extra_args while updating `-ts` to leave Voice GPU pool free
    let mut extra_args = strip_tensor_split_args(&model.config.extra_args);
    let supports_ts = matches!(
        target_engine,
        crate::config::EngineKind::Pxa
            | crate::config::EngineKind::IkLlama
            | crate::config::EngineKind::Llama
            | crate::config::EngineKind::LlamaVulkan
            | crate::config::EngineKind::LlamaRocm
    );
    if supports_ts {
        if let Some(ref ts) = plan.tensor_split {
            extra_args.extend(["-ts".to_string(), ts.clone()]);
        }
    }

    let mut req_cfg = client
        .post(format!("{LLM_8080_BASE}/api/v1/cobalt/modelconfig"))
        .json(&json!({
            "id": model.id,
            "engine": target_engine.as_str(),
            "ctx_size": recal_ctx,
            "kv_offload_ram": recal_ram_offload,
            "extra_args": extra_args,
        }));
    if !wcfg.api_key.trim().is_empty() {
        req_cfg = req_cfg.bearer_auth(wcfg.api_key.trim());
    }
    let _unused = req_cfg.send().await;

    let mut req_sw = client
        .post(format!("{LLM_8080_BASE}/api/v1/cobalt/switch"))
        .json(&json!({
            "id": model.id,
            "engine": target_engine.as_str(),
        }));
    if !wcfg.api_key.trim().is_empty() {
        req_sw = req_sw.bearer_auth(wcfg.api_key.trim());
    }
    let _unused = req_sw.send().await;
}

const PIPECAT_CALL_PORT: u16 = 18085;

fn pipecat_venv_python() -> PathBuf {
    PathBuf::from("/home/albert/Work/pipecat/.venv/bin/python")
}

fn pipecat_server_script() -> PathBuf {
    addons_data_dir()
        .join("webchat")
        .join("pipecat_call_server.py")
}

async fn is_pipecat_running(client: &reqwest::Client) -> bool {
    client
        .get(format!("http://127.0.0.1:{PIPECAT_CALL_PORT}/health"))
        .timeout(Duration::from_millis(800))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

async fn ensure_pipecat_server_running() {
    let client = reqwest::Client::new();
    if is_pipecat_running(&client).await {
        return;
    }
    let py = pipecat_venv_python();
    let script = pipecat_server_script();
    if !py.is_file() || !script.is_file() {
        return;
    }
    let _spawned = tokio::process::Command::new(py)
        .arg(script)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

async fn handle_call_status(State(st): State<Arc<WebchatState>>) -> Response {
    let pipecat_running = is_pipecat_running(&st.client).await;
    let whisper_running = is_whisper_addon_running();
    let tts_available =
        resolve_audiocpp_cli_bin().is_some() && !list_installed_audiocpp_models().is_empty();
    Json(json!({
        "ok": pipecat_running,
        "pipecat_running": pipecat_running,
        "whisper_running": whisper_running,
        "tts_available": tts_available,
        "framework": "pipecat",
    }))
    .into_response()
}

async fn handle_call_ws(ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(proxy_call_websocket)
}

async fn proxy_call_websocket(client_ws: AxumWebSocket) {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message as TMsg;

    let url = format!("ws://127.0.0.1:{PIPECAT_CALL_PORT}/ws");
    let Ok((upstream_ws, _)) = tokio_tungstenite::connect_async(&url).await else {
        let mut c = client_ws;
        let _unused = c
            .send(AxumWsMsg::Text(
                json!({
                    "type": "error",
                    "error": "Pipecat call server is offline (127.0.0.1:18085)."
                })
                .to_string()
                .into(),
            ))
            .await;
        let _unused = c.close().await;
        return;
    };

    let (mut c_tx, mut c_rx) = client_ws.split();
    let (mut u_tx, mut u_rx) = upstream_ws.split();

    let c_to_u = async {
        while let Some(Ok(msg)) = c_rx.next().await {
            let mapped = match msg {
                AxumWsMsg::Text(t) => Some(TMsg::Text(t.as_str().into())),
                AxumWsMsg::Binary(b) => Some(TMsg::Binary(b)),
                AxumWsMsg::Ping(p) => Some(TMsg::Ping(p)),
                AxumWsMsg::Pong(p) => Some(TMsg::Pong(p)),
                AxumWsMsg::Close(_) => break,
            };
            if let Some(m) = mapped {
                if u_tx.send(m).await.is_err() {
                    break;
                }
            }
        }
        let _unused = u_tx.close().await;
    };

    let u_to_c = async {
        while let Some(Ok(msg)) = u_rx.next().await {
            let mapped = match msg {
                TMsg::Text(t) => Some(AxumWsMsg::Text(t.as_str().into())),
                TMsg::Binary(b) => Some(AxumWsMsg::Binary(b)),
                TMsg::Ping(p) => Some(AxumWsMsg::Ping(p)),
                TMsg::Pong(p) => Some(AxumWsMsg::Pong(p)),
                TMsg::Close(_) => break,
                TMsg::Frame(_) => None,
            };
            if let Some(m) = mapped {
                if c_tx.send(m).await.is_err() {
                    break;
                }
            }
        }
        let _unused = c_tx.close().await;
    };

    tokio::select! {
        () = c_to_u => {},
        () = u_to_c => {},
    }
}

pub(crate) async fn serve_webchat(
    server_cfg: CobaltServerConfig,
    wcfg: WebchatAddonConfig,
) -> Result<()> {
    let _wiped = purge_legacy_server_chats();
    let _unused = std::fs::remove_dir_all(webchat_screenshots_dir());
    let app = build_webchat_router(server_cfg.clone(), wcfg.clone());
    tokio::spawn(auto_launch_llm_for_webchat(server_cfg, wcfg.clone()));
    tokio::spawn(ensure_pipecat_server_running());
    let bind_addr: std::net::SocketAddr = format!("{}:{}", wcfg.host, wcfg.port)
        .parse()
        .with_context(|| format!("Invalid webchat bind address {}:{}", wcfg.host, wcfg.port))?;

    if wcfg.https {
        #[expect(
            deprecated,
            reason = "ring crypto provider intentionally used to avoid aws-lc-sys cmake dependency"
        )]
        drop(rustls::crypto::ring::default_provider().install_default());
        let hostname = std::fs::read_to_string("/etc/hostname")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "localhost".to_string());
        let (cert_path, key_path) = crate::webapp::ensure_self_signed_tls(&hostname)?;
        let tls_cfg = axum_server::tls_rustls::RustlsConfig::from_pem_file(&cert_path, &key_path)
            .await
            .context("Failed to load TLS cert for webchat")?;
        let handle = axum_server::Handle::new();
        let h_shutdown = handle.clone();
        tokio::spawn(async move {
            wait_for_shutdown_signal().await;
            h_shutdown.graceful_shutdown(Some(Duration::from_secs(2)));
        });
        let std_listener = crate::webapp::bind_dual_stack_tcp(bind_addr)?;
        axum_server::from_tcp_rustls(std_listener, tls_cfg)
            .handle(handle)
            .serve(app.into_make_service())
            .await
            .context("Webchat HTTPS server error")?;
    } else {
        let std_listener = crate::webapp::bind_dual_stack_tcp(bind_addr)?;
        std_listener
            .set_nonblocking(true)
            .with_context(|| format!("Failed to set nonblocking on {bind_addr}"))?;
        let listener = tokio::net::TcpListener::from_std(std_listener)
            .with_context(|| format!("Failed to bind webchat on {bind_addr}"))?;
        axum::serve(listener, app)
            .with_graceful_shutdown(wait_for_shutdown_signal())
            .await
            .context("Webchat HTTP server error")?;
    }
    let _unused = std::fs::remove_dir_all(webchat_screenshots_dir());
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _unused = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = term => {},
    }
}

// ── Mullvad VPN Isolation & Ephemeral Screenshots ──

fn webchat_screenshots_dir() -> PathBuf {
    std::env::temp_dir().join("cobalt-webchat-screenshots")
}

fn sanitize_shot_id(raw: &str) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .collect();
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut iter = bytes.chunks_exact(4);
    for chunk in &mut iter {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = val(chunk[2])?;
        let d = val(chunk[3])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
    }
    let rem = iter.remainder();
    if rem.len() == 2 {
        let a = val(rem[0])?;
        let b = val(rem[1])?;
        out.push((a << 2) | (b >> 4));
    } else if rem.len() == 3 {
        let a = val(rem[0])?;
        let b = val(rem[1])?;
        let c = val(rem[2])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    } else if rem.len() == 1 {
        return None;
    }
    Some(out)
}

fn save_temp_screenshot(st: &WebchatState, chat_id: &str, jpeg_bytes: Vec<u8>) -> String {
    let clean_chat = sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string());
    let shot_id = format!("shot-{}", Uuid::new_v4().simple());
    let mut all = st.screenshots.write();
    let per_chat = all.entry(clean_chat).or_default();
    if per_chat.len() >= 20 {
        if let Some(evict_key) = per_chat.keys().next().cloned() {
            per_chat.remove(&evict_key);
        }
    }
    per_chat.insert(shot_id.clone(), jpeg_bytes);
    shot_id
}

async fn purge_chat_screenshots(st: &WebchatState, chat_id: &str) {
    if let Some(clean_chat) = sanitize_chat_id(chat_id) {
        st.screenshots.write().remove(&clean_chat);
        let dir = webchat_screenshots_dir().join(&clean_chat);
        let _unused = std::fs::remove_dir_all(&dir);
        let browser_url = st.cfg.read().vpn_browser_url.trim_end_matches('/').to_string();
        if !browser_url.is_empty() {
            let _unused = st
                .client
                .post(format!("{browser_url}/session/close"))
                .json(&json!({ "session_id": clean_chat }))
                .timeout(Duration::from_secs(2))
                .send()
                .await;
        }
        let has_local = st.local_browser_child.lock().is_some();
        if has_local {
            let _unused = st
                .client
                .post(format!("{LOCAL_BROWSER_URL}/session/close"))
                .json(&json!({ "session_id": clean_chat }))
                .timeout(Duration::from_secs(2))
                .send()
                .await;
        }
    }
}

async fn purge_all_screenshots(st: &WebchatState) {
    st.screenshots.write().clear();
    let _unused = std::fs::remove_dir_all(webchat_screenshots_dir());
    let browser_url = st.cfg.read().vpn_browser_url.trim_end_matches('/').to_string();
    if !browser_url.is_empty() {
        let _unused = st
            .client
            .post(format!("{browser_url}/session/close_all"))
            .json(&json!({}))
            .timeout(Duration::from_secs(2))
            .send()
            .await;
    }
    let has_local = st.local_browser_child.lock().is_some();
    if has_local {
        let _unused = st
            .client
            .post(format!("{LOCAL_BROWSER_URL}/session/close_all"))
            .json(&json!({}))
            .timeout(Duration::from_secs(2))
            .send()
            .await;
    }
}

async fn handle_web_screenshot(
    State(st): State<Arc<WebchatState>>,
    AxumPath((chat_id, shot_id)): AxumPath<(String, String)>,
) -> Response {
    let (Some(clean_chat), Some(clean_shot)) =
        (sanitize_chat_id(&chat_id), sanitize_shot_id(&shot_id))
    else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let bytes = st
        .screenshots
        .read()
        .get(&clean_chat)
        .and_then(|m| m.get(&clean_shot).cloned());
    match bytes {
        Some(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "image/jpeg")
            .header(header::CACHE_CONTROL, "no-store")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn build_vpn_http_client(proxy_url: &str, timeout_secs: u64) -> Result<reqwest::Client, String> {
    let trimmed = proxy_url.trim();
    if trimmed.is_empty() {
        return Err("VPN proxy URL is empty".to_string());
    }
    let proxy = reqwest::Proxy::all(trimmed)
        .map_err(|e| format!("Invalid Mullvad VPN proxy URL '{trimmed}': {e}"))?;
    reqwest::Client::builder()
        .proxy(proxy)
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .map_err(|e| format!("Failed to build Mullvad VPN HTTP client: {e}"))
}

fn web_http_client(st: &WebchatState) -> Result<(reqwest::Client, bool), String> {
    let wcfg = st.cfg.read().clone();
    if wcfg.vpn_enabled {
        let client = build_vpn_http_client(&wcfg.vpn_proxy_url, 20)?;
        Ok((client, true))
    } else {
        Ok((st.client.clone(), false))
    }
}

async fn probe_vpn_status(st: &WebchatState) -> Value {
    let wcfg = st.cfg.read().clone();
    let proxy_url = wcfg.vpn_proxy_url.clone();
    let browser_url = wcfg.vpn_browser_url.trim_end_matches('/').to_string();

    let browser_ready = if browser_url.is_empty() {
        false
    } else {
        st.client
            .get(format!("{browser_url}/health"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    };

    let host_ip: Option<String> = match st
        .client
        .get("https://am.i.mullvad.net/ip")
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r
            .text()
            .await
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        _ => None,
    };

    let mut connected = false;
    let mut mullvad_exit_ip = false;
    let mut ip: Option<String> = None;
    let mut country: Option<String> = None;
    let mut city: Option<String> = None;
    let mut hostname: Option<String> = None;
    let mut organization: Option<String> = None;
    let mut provider: Option<String> = None;
    let mut error: Option<String> = None;

    match build_vpn_http_client(&proxy_url, 4) {
        Ok(vpn_client) => match vpn_client
            .get("https://am.i.mullvad.net/json")
            .timeout(Duration::from_secs(4))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(v) = resp.json::<Value>().await {
                    mullvad_exit_ip = v
                        .get("mullvad_exit_ip")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    ip = v.get("ip").and_then(Value::as_str).map(String::from);
                    country = v.get("country").and_then(Value::as_str).map(String::from);
                    city = v.get("city").and_then(Value::as_str).map(String::from);
                    hostname = v
                        .get("mullvad_exit_ip_hostname")
                        .and_then(Value::as_str)
                        .map(String::from);
                    organization = v
                        .get("organization")
                        .and_then(Value::as_str)
                        .map(String::from);

                    connected = mullvad_exit_ip
                        || ip
                            .as_deref()
                            .is_some_and(|p| !p.is_empty() && host_ip.as_deref() != Some(p));

                    provider = if mullvad_exit_ip {
                        Some("Mullvad".to_string())
                    } else if organization
                        .as_deref()
                        .is_some_and(|o| o.to_ascii_lowercase().contains("proton"))
                    {
                        Some("Proton VPN".to_string())
                    } else if connected {
                        organization
                            .clone()
                            .filter(|s| !s.trim().is_empty())
                            .or_else(|| Some("WireGuard VPN".to_string()))
                    } else {
                        None
                    };

                    if !connected {
                        error = Some(
                            "Proxy reachable, but exit IP matches host IP (VPN tunnel not active)."
                                .to_string(),
                        );
                    }
                } else {
                    error = Some("Invalid response from VPN IP check".to_string());
                }
            }
            Ok(resp) => {
                error = Some(format!(
                    "VPN check returned HTTP {}",
                    resp.status().as_u16()
                ));
            }
            Err(e) => {
                error = Some(format!("VPN proxy unreachable: {e}"));
            }
        },
        Err(e) => {
            error = Some(e);
        }
    }

    json!({
        "enabled": wcfg.vpn_enabled,
        "proxy_url": proxy_url,
        "browser_url": wcfg.vpn_browser_url,
        "connected": connected,
        "mullvad_exit_ip": mullvad_exit_ip,
        "provider": provider,
        "organization": organization,
        "ip": ip,
        "country": country,
        "city": city,
        "hostname": hostname,
        "browser_ready": browser_ready,
        "error": error,
    })
}

#[derive(Debug, Deserialize)]
struct VpnToggleRequest {
    enabled: bool,
    #[serde(default)]
    proxy_url: Option<String>,
    #[serde(default)]
    browser_url: Option<String>,
}

async fn handle_vpn_status(State(st): State<Arc<WebchatState>>) -> Json<Value> {
    Json(probe_vpn_status(&st).await)
}

async fn handle_vpn_toggle(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<VpnToggleRequest>,
) -> Response {
    let updated = {
        let mut cfg = st.cfg.write();
        cfg.vpn_enabled = req.enabled;
        if let Some(p) = req.proxy_url {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                cfg.vpn_proxy_url = trimmed.to_string();
            }
        }
        if let Some(b) = req.browser_url {
            let trimmed = b.trim();
            if !trimmed.is_empty() {
                cfg.vpn_browser_url = trimmed.to_string();
            }
        }
        cfg.clone()
    };
    if let Err(e) = updated.save() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response();
    }
    Json(probe_vpn_status(&st).await).into_response()
}

// ── Internet Search & Research API (/api/web/search, /api/web/fetch, /api/web/research) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WebSearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Deserialize)]
struct WebSearchRequest {
    query: String,
    #[serde(default = "default_max_results")]
    max_results: usize,
}
const fn default_max_results() -> usize {
    6
}

#[derive(Debug, Deserialize)]
struct WebFetchRequest {
    url: String,
    #[serde(default = "default_fetch_chars")]
    max_chars: usize,
}
const fn default_fetch_chars() -> usize {
    8000
}

#[derive(Debug, Deserialize)]
struct WebResearchRequest {
    query: String,
    #[serde(default = "default_research_results")]
    max_results: usize,
    #[serde(default = "default_research_fetch")]
    fetch_pages: usize,
    #[serde(default = "default_research_chars")]
    max_chars_per_page: usize,
}
const fn default_research_results() -> usize {
    5
}
const fn default_research_fetch() -> usize {
    3
}
const fn default_research_chars() -> usize {
    3500
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                let _unused = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

/// Strip `<script>`, `<style>`, `<noscript>`, `<svg>`, HTML tags, and collapse whitespace.
pub(crate) fn html_to_plain_text(html: &str) -> (String, String) {
    let lower = html.to_ascii_lowercase();
    // Extract <title>...</title>
    let title = lower
        .find("<title")
        .and_then(|ts| {
            let gt = lower.get(ts..)?.find('>')?;
            let start = ts + gt + 1;
            let end_rel = lower.get(start..)?.find("</title>")?;
            html.get(start..start + end_rel)
                .map(|s| decode_html_entities(s.trim()))
        })
        .unwrap_or_default();

    // Drop script/style/noscript/svg blocks
    let mut cleaned = String::with_capacity(html.len());
    let mut i = 0usize;
    let h_bytes = html.as_bytes();
    while i < h_bytes.len() {
        if h_bytes[i] == b'<' {
            let rest_lo = lower.get(i..).unwrap_or("");
            let skip_tag = ["<script", "<style", "<noscript", "<svg", "<title"]
                .iter()
                .find(|t| rest_lo.starts_with(*t));
            if let Some(tag) = skip_tag {
                let close = format!("</{}", tag.trim_start_matches('<'));
                if let Some(end_rel) = rest_lo.find(&close) {
                    let after = i + end_rel + close.len();
                    if let Some(gt) = lower.get(after..).and_then(|s| s.find('>')) {
                        i = after + gt + 1;
                        cleaned.push(' ');
                        continue;
                    }
                }
            }
            if let Some(gt) = html.get(i..).and_then(|s| s.find('>')) {
                let tag_str = lower.get(i..=(i + gt)).unwrap_or("");
                if tag_str.starts_with("<p")
                    || tag_str.starts_with("<br")
                    || tag_str.starts_with("<li")
                    || tag_str.starts_with("<h")
                    || tag_str.starts_with("<div")
                    || tag_str.starts_with("<tr")
                {
                    cleaned.push('\n');
                }
                i += gt + 1;
                continue;
            }
        }
        // Copy next UTF-8 char
        let Some(ch) = html.get(i..).and_then(|s| s.chars().next()) else {
            break;
        };
        cleaned.push(ch);
        i += ch.len_utf8();
    }

    let decoded = decode_html_entities(&cleaned);
    let mut lines = Vec::new();
    for line in decoded.lines() {
        let collapsed: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    (title, lines.join("\n"))
}

/// Basic SSRF guard: only allow public http(s) URLs, rejecting localhost / private LAN / metadata IPs.
pub(crate) fn is_safe_public_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else {
        return false;
    };
    let host_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host_port
        .rsplit_once('@')
        .map_or(host_port, |(_, h)| h)
        .trim_start_matches('[')
        .split([':', ']'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || Path::new(&host)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("local"))
        || host.ends_with(".internal")
        || host == "0.0.0.0"
        || host == "::1"
    {
        return false;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                !(v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_unspecified()
                    || v4.is_broadcast())
            }
            std::net::IpAddr::V6(v6) => !(v6.is_loopback() || v6.is_unspecified()),
        };
    }
    host.contains('.')
}

/// Parse `DuckDuckGo` HTML search results (`class="result__a"` + `class="result__snippet"`).
pub(crate) fn parse_ddg_html(html: &str, max_results: usize) -> Vec<WebSearchResult> {
    let mut results = Vec::new();
    let mut pos = 0usize;
    while results.len() < max_results {
        let Some(rel) = html.get(pos..).and_then(|s| s.find("result__a")) else {
            break;
        };
        let marker = pos + rel;
        let tag_start = html
            .get(..marker)
            .and_then(|s| s.rfind('<'))
            .unwrap_or(marker);
        let Some(tag_end_rel) = html.get(marker..).and_then(|s| s.find('>')) else {
            break;
        };
        let tag_end = marker + tag_end_rel;
        let tag_str = html.get(tag_start..=tag_end).unwrap_or("");
        let mut href = String::new();
        if let Some((_, after_href)) = tag_str.split_once("href=\"") {
            if let Some((raw_href, _)) = after_href.split_once('"') {
                href = decode_html_entities(raw_href);
            }
        }
        // Unwrap DDG redirect URL `//duckduckgo.com/l/?uddg=https%3A%2F%2F...`
        if let Some((_, u_rest)) = href.split_once("uddg=") {
            let u_enc = u_rest.split('&').next().unwrap_or(u_rest);
            href = percent_decode(u_enc);
        } else if href.starts_with("//") {
            href = format!("https:{href}");
        }

        let title_start = tag_end + 1;
        let title_end = html
            .get(title_start..)
            .and_then(|s| s.find("</a>"))
            .map_or(title_start, |r| title_start + r);
        let (_, title_clean) = html_to_plain_text(html.get(title_start..title_end).unwrap_or(""));
        let title = title_clean.replace('\n', " ").trim().to_string();

        // Look ahead for the matching result__snippet before the next result__a
        let next_a = html
            .get(title_end..)
            .and_then(|s| s.find("result__a"))
            .map_or(html.len(), |r| title_end + r);
        let window = html.get(title_end..next_a).unwrap_or("");
        let snippet = window
            .find("result__snippet")
            .and_then(|spos| {
                let sgt = window.get(spos..)?.find('>')?;
                let sstart = spos + sgt + 1;
                let rest = window.get(sstart..)?;
                let send = rest
                    .find("</a>")
                    .or_else(|| rest.find("</div>"))
                    .map_or(window.len(), |r| sstart + r);
                let (_, sc) = html_to_plain_text(window.get(sstart..send)?);
                Some(sc.replace('\n', " ").trim().to_string())
            })
            .unwrap_or_default();

        if !title.is_empty() && is_safe_public_url(&href) {
            results.push(WebSearchResult {
                title,
                url: href,
                snippet,
            });
        }
        pos = title_end.saturating_add(4).min(html.len());
    }
    results
}

async fn perform_web_search(
    client: &reqwest::Client,
    query: &str,
    max_results: usize,
) -> Result<(String, Vec<WebSearchResult>), String> {
    let q_enc = percent_encode(query);
    let ddg_url = format!("https://html.duckduckgo.com/html/?q={q_enc}");
    if let Ok(resp) = client
        .get(&ddg_url)
        .header(
            header::USER_AGENT,
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36",
        )
        .timeout(Duration::from_secs(12))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(html) = resp.text().await {
                let items = parse_ddg_html(&html, max_results);
                if !items.is_empty() {
                    return Ok(("duckduckgo".to_string(), items));
                }
            }
        }
    }

    // Fallback: Wikipedia search API (reliable, zero-key, fast)
    let wiki_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={q_enc}&srlimit={max_results}&utf8=&format=json"
    );
    let resp = client
        .get(&wiki_url)
        .header(
            header::USER_AGENT,
            "CobaltServer/0.1 (https://github.com/Monoarchy/Cobalt)",
        )
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("Web search failed: {e}"))?;
    let v: Value = resp
        .json()
        .await
        .map_err(|e| format!("Search parse failed: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = v.pointer("/query/search").and_then(|a| a.as_array()) {
        for item in arr.iter().take(max_results) {
            let title = item
                .get("title")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string();
            let raw_snip = item.get("snippet").and_then(|s| s.as_str()).unwrap_or("");
            let (_, snip) = html_to_plain_text(raw_snip);
            let slug = title.replace(' ', "_");
            if !title.is_empty() {
                out.push(WebSearchResult {
                    title,
                    url: format!(
                        "https://en.wikipedia.org/wiki/{}",
                        percent_encode(&slug).replace("%5F", "_")
                    ),
                    snippet: snip.replace('\n', " "),
                });
            }
        }
    }
    Ok(("wikipedia".to_string(), out))
}

async fn perform_web_fetch(
    client: &reqwest::Client,
    url: &str,
    max_chars: usize,
) -> Result<(String, String), String> {
    if !is_safe_public_url(url) {
        return Err("Only public http:// and https:// URLs are allowed.".into());
    }
    let resp = client
        .get(url)
        .header(
            header::USER_AGENT,
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36",
        )
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .map_err(|e| format!("Fetch error: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let body = resp.text().await.map_err(|e| format!("Read error: {e}"))?;
    let (title, mut text) = html_to_plain_text(&body);
    if text.chars().count() > max_chars {
        text = text.chars().take(max_chars).collect::<String>() + "…";
    }
    Ok((title, text))
}

async fn handle_web_search(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<WebSearchRequest>,
) -> Response {
    let q = req.query.trim();
    if q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Missing non-empty 'query'" })),
        )
            .into_response();
    }
    let (client, using_vpn) = match web_http_client(&st) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": e, "results": [] })),
            )
                .into_response();
        }
    };
    let limit = req.max_results.clamp(1, 15);
    match perform_web_search(&client, q, limit).await {
        Ok((engine, results)) => Json(json!({
            "ok": true,
            "query": q,
            "engine": engine,
            "vpn": using_vpn,
            "count": results.len(),
            "results": results,
        }))
        .into_response(),
        Err(e) => {
            let msg = if using_vpn {
                format!("{e} (VPN is ON — request blocked to prevent IP/DNS leak)")
            } else {
                e
            };
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": msg, "results": [] })),
            )
                .into_response()
        }
    }
}

async fn handle_web_fetch(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<WebFetchRequest>,
) -> Response {
    let (client, using_vpn) = match web_http_client(&st) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response();
        }
    };
    let max_chars = req.max_chars.clamp(256, 32_000);
    match perform_web_fetch(&client, req.url.trim(), max_chars).await {
        Ok((title, text)) => Json(json!({
            "ok": true,
            "url": req.url.trim(),
            "title": title,
            "vpn": using_vpn,
            "chars": text.len(),
            "text": text,
        }))
        .into_response(),
        Err(e) => {
            let msg = if using_vpn {
                format!("{e} (VPN is ON — request blocked to prevent IP/DNS leak)")
            } else {
                e
            };
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": msg })),
            )
                .into_response()
        }
    }
}

async fn handle_web_research(
    State(st): State<Arc<WebchatState>>,
    Json(req): Json<WebResearchRequest>,
) -> Response {
    let q = req.query.trim();
    if q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Missing non-empty 'query'" })),
        )
            .into_response();
    }
    let (web_client, using_vpn) = match web_http_client(&st) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response();
        }
    };
    let max_results = req.max_results.clamp(1, 10);
    let fetch_n = req.fetch_pages.clamp(0, max_results);
    let max_chars = req.max_chars_per_page.clamp(500, 12_000);

    let (engine, results) = match perform_web_search(&web_client, q, max_results).await {
        Ok(v) => v,
        Err(e) => {
            let msg = if using_vpn {
                format!("{e} (VPN is ON — request blocked to prevent IP/DNS leak)")
            } else {
                e
            };
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": msg })),
            )
                .into_response();
        }
    };

    // Fetch top `fetch_n` pages in parallel for deep research context.
    let futs = results.iter().enumerate().map(|(idx, r)| {
        let client = web_client.clone();
        let url = r.url.clone();
        async move {
            if idx < fetch_n {
                perform_web_fetch(&client, &url, max_chars).await.ok()
            } else {
                None
            }
        }
    });
    let fetched_pages = futures_util::future::join_all(futs).await;

    let mut sources = Vec::new();
    let mut md = format!("### Live Web Research Results for: \"{q}\"\n\n");
    for (i, (r, fetched)) in results.iter().zip(fetched_pages).enumerate() {
        let num = i + 1;
        let (page_title, excerpt, did_fetch) = match fetched {
            Some((t, txt)) if !txt.is_empty() => {
                (if t.is_empty() { r.title.clone() } else { t }, txt, true)
            }
            _ => (r.title.clone(), r.snippet.clone(), false),
        };
        let _unused = write!(
            md,
            "[{num}] **{page_title}**\nURL: {}\n{excerpt}\n\n",
            r.url
        );
        sources.push(json!({
            "index": num,
            "title": page_title,
            "url": r.url,
            "snippet": r.snippet,
            "fetched": did_fetch,
            "content_excerpt": excerpt,
        }));
    }

    Json(json!({
        "ok": true,
        "query": q,
        "engine": engine,
        "source_count": sources.len(),
        "sources": sources,
        "context_markdown": md,
    }))
    .into_response()
}

// ── DateTime & Agentic Web Tool-Calling (web_search, web_fetch, get_datetime) ──

#[derive(Debug, Deserialize, Default)]
struct WebDateTimeRequest {
    #[serde(default)]
    timezone: Option<String>,
}

/// Pure-Rust civil date from Unix days (Howard Hinnant's algorithm) for fallback UTC formatting.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "Howard Hinnant civil date math stays well within i64/u64/u32 bounds"
)]
const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

fn perform_get_datetime(tz_override: Option<&str>) -> Value {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let days = i64::try_from(now_secs / 86_400).unwrap_or(0);
    let rem = now_secs % 86_400;
    let (uy, um, ud) = civil_from_days(days);
    let uh = rem / 3600;
    let umin = (rem % 3600) / 60;
    let usec = rem % 60;
    let utc_iso = format!("{uy:04}-{um:02}-{ud:02}T{uh:02}:{umin:02}:{usec:02}Z");
    let dow_names = [
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
    ];
    let utc_dow = dow_names[usize::try_from(days.rem_euclid(7)).unwrap_or(0)];

    // Use system `date` on Unix to get exact local timezone / requested TZ.
    let tz_clean = tz_override.map(str::trim).filter(|s| {
        !s.is_empty()
            && s.len() <= 64
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '-' | '+' | ':'))
    });
    let mut cmd = std::process::Command::new("date");
    cmd.arg("+%Y-%m-%d|%H:%M:%S|%A|%Z|%z|%Y-%m-%dT%H:%M:%S%:z");
    if let Some(tz) = tz_clean {
        cmd.env("TZ", tz);
    }
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = s.trim().split('|').collect();
            if parts.len() == 6 {
                return json!({
                    "ok": true,
                    "date": parts[0],
                    "time": parts[1],
                    "day_of_week": parts[2],
                    "timezone": format!("{} ({})", parts[3], parts[4]),
                    "requested_timezone": tz_clean,
                    "local_iso": parts[5],
                    "utc_iso": utc_iso,
                    "unix_timestamp": now_secs,
                });
            }
        }
    }

    json!({
        "ok": true,
        "date": format!("{uy:04}-{um:02}-{ud:02}"),
        "time": format!("{uh:02}:{umin:02}:{usec:02}"),
        "day_of_week": utc_dow,
        "timezone": "UTC (+0000)",
        "requested_timezone": tz_clean,
        "local_iso": utc_iso,
        "utc_iso": utc_iso,
        "unix_timestamp": now_secs,
    })
}

async fn handle_web_datetime_get() -> Response {
    Json(perform_get_datetime(None)).into_response()
}

async fn handle_web_datetime_post(Json(req): Json<WebDateTimeRequest>) -> Response {
    Json(perform_get_datetime(req.timezone.as_deref())).into_response()
}

fn webchat_tool_definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live internet for up-to-date information, news, documentation, or facts. Returns titles, URLs, and snippets. Follow up with web_fetch on promising URLs when you need full page details.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (1-10, default 5)",
                            "minimum": 1,
                            "maximum": 10
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch and extract clean plain text from a public HTTP/HTTPS web page URL. Use this to read full articles, documentation, or pages returned by web_search.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Public http:// or https:// URL to fetch"
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "Maximum characters of extracted text to return (500-16000, default 6000)",
                            "minimum": 500,
                            "maximum": 16000
                        }
                    },
                    "required": ["url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "browser_visit",
                "description": "Open any public http/https website inside the sandboxed Mullvad-VPN headless Chromium browser, render JavaScript, capture a visual screenshot, and return the page title, URL, visible text, scroll metrics, links, and screenshot image.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Public http:// or https:// URL to visit"
                        },
                        "viewport_width": {
                            "type": "integer",
                            "description": "Browser viewport width in px (default 1280)"
                        },
                        "viewport_height": {
                            "type": "integer",
                            "description": "Browser viewport height in px (default 800)"
                        },
                        "wait_ms": {
                            "type": "integer",
                            "description": "Extra milliseconds to wait for dynamic JS rendering after load (default 1000)"
                        }
                    },
                    "required": ["url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "browser_scroll",
                "description": "Scroll the currently open page in the sandboxed VPN browser and optionally take a new screenshot to inspect content further down or up the page.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "enum": ["down", "up", "top", "bottom"],
                            "description": "Direction to scroll"
                        },
                        "amount": {
                            "type": "integer",
                            "description": "Pixels to scroll for 'down' or 'up' (default 800)"
                        },
                        "take_screenshot": {
                            "type": "boolean",
                            "description": "Whether to capture a fresh screenshot after scrolling (default true)"
                        }
                    },
                    "required": ["direction"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "browser_screenshot",
                "description": "Capture a fresh screenshot of the current page in the sandboxed VPN browser so you can visually inspect it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "full_page": {
                            "type": "boolean",
                            "description": "Capture the full scrollable page height (default false)"
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "browser_click",
                "description": "Click a link or button on the current page in the sandboxed VPN browser by CSS selector or visible text, wait for navigation/rendering, and return a fresh screenshot and updated page text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "selector_or_text": {
                            "type": "string",
                            "description": "CSS selector (e.g. 'a.next-page') or visible link/button text"
                        }
                    },
                    "required": ["selector_or_text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_datetime",
                "description": "Get the exact current date, time, day of week, timezone, and Unix timestamp. Call this whenever the user asks about the current date/time or when you need today's date for a web search.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timezone": {
                            "type": "string",
                            "description": "Optional IANA timezone (e.g. 'UTC', 'America/New_York', 'Europe/London'). Defaults to server local time."
                        }
                    }
                }
            }
        }
    ])
}

struct ExecutedToolResult {
    ok: bool,
    summary: String,
    result_json: String,
    sources: Vec<Value>,
    screenshot_b64: Option<String>,
    screenshot_url: Option<String>,
    screenshot_caption: Option<String>,
}

impl ExecutedToolResult {
    const fn simple(
        ok: bool,
        summary: String,
        result_json: String,
        sources: Vec<Value>,
    ) -> Self {
        Self {
            ok,
            summary,
            result_json,
            sources,
            screenshot_b64: None,
            screenshot_url: None,
            screenshot_caption: None,
        }
    }
}

async fn ensure_local_browser_running(st: &WebchatState) -> Result<String, String> {
    if let Ok(resp) = st
        .client
        .get(format!("{LOCAL_BROWSER_URL}/health"))
        .timeout(Duration::from_secs(1))
        .send()
        .await
    {
        if resp.status().is_success() {
            return Ok(LOCAL_BROWSER_URL.to_string());
        }
    }

    {
        let mut guard = st.local_browser_child.lock();
        let needs_spawn = match guard.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
            None => true,
        };
        if needs_spawn {
            if let Some(mut old) = guard.take() {
                let _unused = old.kill();
                let _unused = old.wait();
            }
            let child = std::process::Command::new("/opt/cobalt-vpn/venv/bin/python")
                .arg("/usr/local/libexec/cobalt-vpn/vpn_browser.py")
                .env("VPN_BROWSER_HOST", "127.0.0.1")
                .env("VPN_BROWSER_PORT", "8120")
                .env("PLAYWRIGHT_BROWSERS_PATH", "/opt/cobalt-vpn/pw-browsers")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to launch local headless Chromium browser: {e}"))?;
            *guard = Some(child);
        }
    }

    for _ in 0..40 {
        if let Ok(resp) = st
            .client
            .get(format!("{LOCAL_BROWSER_URL}/health"))
            .timeout(Duration::from_secs(1))
            .send()
            .await
        {
            if resp.status().is_success() {
                return Ok(LOCAL_BROWSER_URL.to_string());
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    Err("Timed out waiting for local headless Chromium browser on 127.0.0.1:8120".to_string())
}

async fn call_vpn_browser(
    st: &WebchatState,
    endpoint: &str,
    payload: Value,
    chat_id: &str,
    label: &str,
) -> ExecutedToolResult {
    let (vpn_enabled, vpn_browser_url) = {
        let cfg = st.cfg.read();
        (
            cfg.vpn_enabled,
            cfg.vpn_browser_url.trim_end_matches('/').to_string(),
        )
    };
    let browser_url = if vpn_enabled {
        if vpn_browser_url.is_empty() {
            let err = "Sandboxed VPN browser URL is not configured.".to_string();
            return ExecutedToolResult::simple(
                false,
                err.clone(),
                json!({ "ok": false, "error": err }).to_string(),
                Vec::new(),
            );
        }
        vpn_browser_url
    } else {
        match ensure_local_browser_running(st).await {
            Ok(url) => url,
            Err(err) => {
                return ExecutedToolResult::simple(
                    false,
                    "Local browser unavailable".to_string(),
                    json!({ "ok": false, "error": err }).to_string(),
                    Vec::new(),
                );
            }
        }
    };

    let resp = match st
        .client
        .post(format!("{browser_url}{endpoint}"))
        .json(&payload)
        .timeout(Duration::from_secs(45))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let err = format!(
                "Sandboxed VPN browser is not running or cobalt-vpn is offline. Run the Proton or Mullvad VPN setup script first. ({e})"
            );
            return ExecutedToolResult::simple(
                false,
                "VPN browser offline".to_string(),
                json!({ "ok": false, "error": err }).to_string(),
                Vec::new(),
            );
        }
    };

    let status = resp.status();
    let v: Value = match resp.json().await {
        Ok(val) => val,
        Err(e) => {
            let err = format!("Invalid browser response (HTTP {}): {e}", status.as_u16());
            return ExecutedToolResult::simple(
                false,
                "Browser parse error".to_string(),
                json!({ "ok": false, "error": err }).to_string(),
                Vec::new(),
            );
        }
    };

    if !status.is_success() || !v.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let err = v
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("Browser action failed")
            .to_string();
        return ExecutedToolResult::simple(
            false,
            format!("{label} failed"),
            json!({ "ok": false, "error": err }).to_string(),
            Vec::new(),
        );
    }

    let page_url = v
        .get("url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let title = v
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let scroll_y = v.get("scroll_y").and_then(Value::as_i64).unwrap_or(0);
    let scroll_h = v.get("scroll_height").and_then(Value::as_i64).unwrap_or(0);

    let mut screenshot_b64: Option<String> = None;
    let mut screenshot_url: Option<String> = None;
    let mut screenshot_caption: Option<String> = None;

    if let Some(b64) = v.get("screenshot_b64").and_then(Value::as_str) {
        if !b64.is_empty() {
            if let Some(bytes) = base64_decode(b64) {
                let clean_chat =
                    sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string());
                let shot_id = save_temp_screenshot(st, &clean_chat, bytes);
                screenshot_url = Some(format!("/api/web/screenshot/{clean_chat}/{shot_id}"));
            }
            screenshot_b64 = Some(b64.to_string());
            screenshot_caption = Some(format!(
                "Screenshot from sandboxed VPN browser ({label}) — {title} ({page_url}) [scroll_y={scroll_y}/{scroll_h}]."
            ));
        }
    }

    let mut sanitized = v.clone();
    if let Some(obj) = sanitized.as_object_mut() {
        obj.remove("screenshot_b64");
        if let Some(ref su) = screenshot_url {
            obj.insert("screenshot_url".to_string(), json!(su));
        }
    }

    let sources = if page_url.is_empty() {
        Vec::new()
    } else {
        vec![json!({
            "title": if title.is_empty() { page_url.clone() } else { title },
            "url": page_url,
            "fetched": true,
        })]
    };

    let summary = if screenshot_url.is_some() {
        format!("ok · screenshot (y={scroll_y}/{scroll_h})")
    } else {
        format!("ok (y={scroll_y}/{scroll_h})")
    };

    ExecutedToolResult {
        ok: true,
        summary,
        result_json: sanitized.to_string(),
        sources,
        screenshot_b64,
        screenshot_url,
        screenshot_caption,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive tool dispatcher for web_search, web_fetch, browser_*, and get_datetime"
)]
async fn execute_webchat_tool(
    st: &WebchatState,
    chat_id: &str,
    name: &str,
    args_str: &str,
) -> ExecutedToolResult {
    let args: Value = serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
    match name {
        "web_search" => {
            let q = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let limit = args
                .get("max_results")
                .and_then(Value::as_u64)
                .map_or(5, |n| usize::try_from(n).unwrap_or(10).clamp(1, 10));
            if q.is_empty() {
                return ExecutedToolResult::simple(
                    false,
                    "Missing query".to_string(),
                    json!({ "ok": false, "error": "Missing non-empty 'query'" }).to_string(),
                    Vec::new(),
                );
            }
            let (client, using_vpn) = match web_http_client(st) {
                Ok(v) => v,
                Err(e) => {
                    return ExecutedToolResult::simple(
                        false,
                        "VPN error".to_string(),
                        json!({ "ok": false, "error": e }).to_string(),
                        Vec::new(),
                    );
                }
            };
            match perform_web_search(&client, q, limit).await {
                Ok((engine, results)) => {
                    let sources: Vec<Value> = results
                        .iter()
                        .map(|r| {
                            json!({
                                "title": r.title,
                                "url": r.url,
                                "snippet": r.snippet,
                            })
                        })
                        .collect();
                    let summary = if using_vpn {
                        format!("{} results ({engine} via VPN)", results.len())
                    } else {
                        format!("{} results ({engine})", results.len())
                    };
                    let result_json = json!({
                        "ok": true,
                        "query": q,
                        "engine": engine,
                        "vpn": using_vpn,
                        "count": results.len(),
                        "results": results,
                    })
                    .to_string();
                    ExecutedToolResult::simple(true, summary, result_json, sources)
                }
                Err(e) => {
                    let msg = if using_vpn {
                        format!("{e} (VPN is ON — request blocked to prevent IP/DNS leak)")
                    } else {
                        e
                    };
                    ExecutedToolResult::simple(
                        false,
                        format!("Search failed: {msg}"),
                        json!({ "ok": false, "error": msg }).to_string(),
                        Vec::new(),
                    )
                }
            }
        }
        "web_fetch" => {
            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let max_chars = args
                .get("max_chars")
                .and_then(Value::as_u64)
                .map_or(6_000, |n| {
                    usize::try_from(n).unwrap_or(16_000).clamp(500, 16_000)
                });
            if url.is_empty() {
                return ExecutedToolResult::simple(
                    false,
                    "Missing url".to_string(),
                    json!({ "ok": false, "error": "Missing non-empty 'url'" }).to_string(),
                    Vec::new(),
                );
            }
            let (client, using_vpn) = match web_http_client(st) {
                Ok(v) => v,
                Err(e) => {
                    return ExecutedToolResult::simple(
                        false,
                        "VPN error".to_string(),
                        json!({ "ok": false, "error": e }).to_string(),
                        Vec::new(),
                    );
                }
            };
            match perform_web_fetch(&client, url, max_chars).await {
                Ok((title, text)) => {
                    let display_title = if title.is_empty() {
                        url.to_string()
                    } else {
                        title.clone()
                    };
                    let summary = if using_vpn {
                        format!("{} chars (VPN)", text.len())
                    } else {
                        format!("{} chars", text.len())
                    };
                    let sources = vec![json!({
                        "title": display_title,
                        "url": url,
                        "fetched": true,
                    })];
                    let result_json = json!({
                        "ok": true,
                        "url": url,
                        "title": title,
                        "vpn": using_vpn,
                        "chars": text.len(),
                        "text": text,
                    })
                    .to_string();
                    ExecutedToolResult::simple(true, summary, result_json, sources)
                }
                Err(e) => {
                    let msg = if using_vpn {
                        format!("{e} (VPN is ON — request blocked to prevent IP/DNS leak)")
                    } else {
                        e
                    };
                    ExecutedToolResult::simple(
                        false,
                        format!("Fetch failed: {msg}"),
                        json!({ "ok": false, "error": msg }).to_string(),
                        Vec::new(),
                    )
                }
            }
        }
        "browser_visit" => {
            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if url.is_empty() || !is_safe_public_url(url) {
                return ExecutedToolResult::simple(
                    false,
                    "Invalid URL".to_string(),
                    json!({ "ok": false, "error": "Only public http:// and https:// URLs are allowed." }).to_string(),
                    Vec::new(),
                );
            }
            let payload = json!({
                "session_id": sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string()),
                "url": url,
                "viewport_width": args.get("viewport_width").and_then(Value::as_u64).unwrap_or(1280).clamp(320, 1920),
                "viewport_height": args.get("viewport_height").and_then(Value::as_u64).unwrap_or(800).clamp(320, 1440),
                "wait_ms": args.get("wait_ms").and_then(Value::as_u64).unwrap_or(1000).clamp(0, 10000),
            });
            call_vpn_browser(st, "/visit", payload, chat_id, "visit").await
        }
        "browser_scroll" => {
            let dir = args
                .get("direction")
                .and_then(|v| v.as_str())
                .unwrap_or("down");
            let payload = json!({
                "session_id": sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string()),
                "direction": dir,
                "amount": args.get("amount").and_then(Value::as_u64).unwrap_or(800).clamp(100, 5000),
                "take_screenshot": args.get("take_screenshot").and_then(Value::as_bool).unwrap_or(true),
            });
            call_vpn_browser(st, "/scroll", payload, chat_id, "scroll").await
        }
        "browser_screenshot" => {
            let payload = json!({
                "session_id": sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string()),
                "full_page": args.get("full_page").and_then(Value::as_bool).unwrap_or(false),
            });
            call_vpn_browser(st, "/screenshot", payload, chat_id, "screenshot").await
        }
        "browser_click" => {
            let target = args
                .get("selector_or_text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if target.is_empty() {
                return ExecutedToolResult::simple(
                    false,
                    "Missing target".to_string(),
                    json!({ "ok": false, "error": "Missing non-empty 'selector_or_text'" })
                        .to_string(),
                    Vec::new(),
                );
            }
            let payload = json!({
                "session_id": sanitize_chat_id(chat_id).unwrap_or_else(|| "default".to_string()),
                "selector_or_text": target,
            });
            call_vpn_browser(st, "/click", payload, chat_id, "click").await
        }
        "get_datetime" => {
            let tz = args.get("timezone").and_then(|v| v.as_str());
            let dt = perform_get_datetime(tz);
            let summary = format!(
                "{} {} {}",
                dt.get("date").and_then(|v| v.as_str()).unwrap_or(""),
                dt.get("time").and_then(|v| v.as_str()).unwrap_or(""),
                dt.get("timezone").and_then(|v| v.as_str()).unwrap_or("")
            )
            .trim()
            .to_string();
            ExecutedToolResult::simple(true, summary, dt.to_string(), Vec::new())
        }
        other => ExecutedToolResult::simple(
            false,
            format!("Unknown tool: {other}"),
            json!({ "ok": false, "error": format!("Unknown tool: {other}") }).to_string(),
            Vec::new(),
        ),
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn strip_vision_images(body: &mut Value) -> bool {
    let mut stripped = false;
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in msgs.iter_mut() {
            if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
                let mut had_img = false;
                parts.retain(|p| {
                    let is_img = p.get("type").and_then(Value::as_str) == Some("image_url");
                    if is_img {
                        had_img = true;
                        stripped = true;
                    }
                    !is_img
                });
                if had_img {
                    parts.push(json!({
                        "type": "text",
                        "text": "[Visual screenshot omitted because the active LLM does not accept image inputs; rely on the returned text/links/scroll metrics.]"
                    }));
                }
            }
        }
    }
    stripped
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive SSE tool-calling loop forwarding streaming deltas and tool results"
)]
fn run_tool_calling_stream(
    st: Arc<WebchatState>,
    mut body: Value,
    key: String,
    session_id: Option<String>,
) -> Response {
    use futures_util::StreamExt;

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let chat_id = session_id
        .as_deref()
        .and_then(|s| s.strip_prefix("webchat-"))
        .and_then(sanitize_chat_id)
        .unwrap_or_else(|| "default".to_string());

    tokio::spawn(async move {
        const MAX_TOOL_ROUNDS: usize = 8;

        // Ensure tools and tool guidance system message are present.
        if let Some(obj) = body.as_object_mut() {
            obj.insert("stream".to_string(), json!(true));
            obj.insert("tools".to_string(), webchat_tool_definitions());
            obj.insert("tool_choice".to_string(), json!("auto"));

            let tool_sys = "IMPORTANT: You HAVE live tool access in this chat. You MUST use these tools whenever the user asks to look something up, asks about current events/news/prices/weather/people/docs, asks for the current date or time, or asks about a URL. NEVER claim you lack internet access, real-time information, or tools.\n\nAvailable tools:\n- `web_search(query, max_results?)`: Search the live internet and return titles, URLs, and snippets.\n- `web_fetch(url, max_chars?)`: Fetch and read plain text of any public http/https URL.\n- `browser_visit(url, viewport_width?, viewport_height?, wait_ms?)`: Visit ANY public website in a sandboxed Mullvad-VPN headless Chromium browser, render JS, capture a screenshot you can visually inspect, and get visible text & links.\n- `browser_scroll(direction, amount?, take_screenshot?)`: Scroll the current page ('down'/'up'/'top'/'bottom') and capture a new screenshot to see more.\n- `browser_screenshot(full_page?)`: Capture a fresh screenshot of the current page.\n- `browser_click(selector_or_text)`: Click a link or button on the current page and capture a fresh screenshot.\n- `get_datetime(timezone?)`: Get the exact current local & UTC date, time, day of week, and Unix timestamp.\n\nUse `browser_visit` + `browser_scroll` / `browser_click` / `browser_screenshot` whenever you need to browse dynamic websites or visually inspect a page. Always cite URLs cleanly.";
            if let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) {
                if let Some(first) = msgs.first_mut() {
                    if first.get("role").and_then(|r| r.as_str()) == Some("system") {
                        let existing = first
                            .get("content")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !existing.contains("web_search") {
                            first["content"] = json!(format!("{existing}\n\n{tool_sys}"));
                        }
                    } else {
                        msgs.insert(0, json!({ "role": "system", "content": tool_sys }));
                    }
                } else {
                    msgs.push(json!({ "role": "system", "content": tool_sys }));
                }
            }
        }

        let url = format!("{LLM_8080_BASE}/v1/chat/completions");
        let mut hit_tool_limit = false;

        for round in 0..MAX_TOOL_ROUNDS {
            let mut resp_opt = None;
            for attempt in 0..2 {
                let mut req = st
                    .client
                    .post(&url)
                    .json(&body)
                    .timeout(Duration::from_secs(600));
                if !key.trim().is_empty() {
                    req = req.bearer_auth(key.trim());
                }
                if let Some(ref sid) = session_id {
                    req = req.header("X-Session-ID", sid);
                }

                let r = match req.send().await {
                    Ok(r) => r,
                    Err(e) => {
                        let err_ev = format!(
                            "data: {}\n\n",
                            json!({ "cobalt_tool_error": format!("Failed to reach LLM: {e}") })
                        );
                        let _unused = tx.send(Ok(Bytes::from(err_ev))).await;
                        return;
                    }
                };

                let code = r.status().as_u16();
                if attempt == 0 && (code == 400 || code == 422 || code == 500) && strip_vision_images(&mut body) {
                    continue;
                }
                resp_opt = Some(r);
                break;
            }
            let Some(resp) = resp_opt else {
                break;
            };

            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                let preview: String = txt.chars().take(220).collect();
                let err_ev = format!(
                    "data: {}\n\n",
                    json!({ "cobalt_tool_error": format!("LLM HTTP {status}: {preview}") })
                );
                let _unused = tx.send(Ok(Bytes::from(err_ev))).await;
                break;
            }

            let mut byte_stream = resp.bytes_stream();
            let mut sse_buf = String::new();
            let mut assistant_content = String::new();
            let mut tool_calls: std::collections::BTreeMap<usize, PartialToolCall> =
                std::collections::BTreeMap::new();

            while let Some(chunk_res) = byte_stream.next().await {
                let Ok(chunk) = chunk_res else { break };
                sse_buf.push_str(&String::from_utf8_lossy(&chunk));

                while let Some((raw_line, rest)) = sse_buf.split_once('\n') {
                    let line = raw_line.trim_end_matches('\r').to_string();
                    sse_buf = rest.to_string();

                    let trimmed = line.trim();
                    let Some(after_data) = trimmed.strip_prefix("data:") else {
                        continue;
                    };
                    let data_str = after_data.trim();
                    if data_str.is_empty() || data_str == "[DONE]" {
                        continue;
                    }

                    if let Ok(val) = serde_json::from_str::<Value>(data_str) {
                        let mut has_visible_delta = false;
                        if let Some(delta) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("delta"))
                        {
                            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                                if !c.is_empty() {
                                    assistant_content.push_str(c);
                                    has_visible_delta = true;
                                }
                            }
                            if let Some(r) = delta
                                .get("reasoning_content")
                                .or_else(|| delta.get("reasoning"))
                                .and_then(|v| v.as_str())
                            {
                                if !r.is_empty() {
                                    has_visible_delta = true;
                                }
                            }
                            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                                for tc in tcs {
                                    let idx = tc
                                        .get("index")
                                        .and_then(Value::as_u64)
                                        .and_then(|n| usize::try_from(n).ok())
                                        .unwrap_or(0);
                                    let entry = tool_calls.entry(idx).or_default();
                                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                        if !id.is_empty() {
                                            entry.id = id.to_string();
                                        }
                                    }
                                    if let Some(func) = tc.get("function") {
                                        if let Some(n) = func.get("name").and_then(|v| v.as_str()) {
                                            entry.name.push_str(n);
                                        }
                                        if let Some(a) =
                                            func.get("arguments").and_then(|v| v.as_str())
                                        {
                                            entry.arguments.push_str(a);
                                        }
                                    }
                                }
                            }
                        }

                        if has_visible_delta {
                            let fwd = format!("data: {data_str}\n\n");
                            if tx.send(Ok(Bytes::from(fwd))).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            }

            if tool_calls.is_empty() {
                break;
            }
            if round + 1 == MAX_TOOL_ROUNDS {
                hit_tool_limit = true;
            }

            // Build OpenAI assistant tool_calls message and execute each tool.
            let mut tc_json_list = Vec::with_capacity(tool_calls.len());
            let mut ordered_calls = Vec::with_capacity(tool_calls.len());
            for (idx, mut tc) in tool_calls {
                if tc.id.is_empty() {
                    tc.id = format!("call_{}_{}", idx, Uuid::new_v4().simple());
                }
                tc_json_list.push(json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                }));
                ordered_calls.push(tc);
            }

            if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
                msgs.push(json!({
                    "role": "assistant",
                    "content": if assistant_content.is_empty() { Value::Null } else { json!(assistant_content) },
                    "tool_calls": tc_json_list,
                }));
            }

            for tc in ordered_calls {
                let start_ev = format!(
                    "data: {}\n\n",
                    json!({
                        "cobalt_tool_event": {
                            "phase": "start",
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                );
                if tx.send(Ok(Bytes::from(start_ev))).await.is_err() {
                    return;
                }

                let res = execute_webchat_tool(&st, &chat_id, &tc.name, &tc.arguments).await;

                let done_ev = format!(
                    "data: {}\n\n",
                    json!({
                        "cobalt_tool_event": {
                            "phase": "result",
                            "id": tc.id,
                            "name": tc.name,
                            "ok": res.ok,
                            "summary": res.summary,
                            "sources": res.sources,
                            "screenshot_url": res.screenshot_url,
                            "screenshot_caption": res.screenshot_caption,
                        }
                    })
                );
                if tx.send(Ok(Bytes::from(done_ev))).await.is_err() {
                    return;
                }

                if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": res.result_json,
                    }));
                    if let Some(b64) = res.screenshot_b64 {
                        let caption = res
                            .screenshot_caption
                            .unwrap_or_else(|| "Screenshot from sandboxed Mullvad-VPN browser.".to_string());
                        msgs.push(json!({
                            "role": "user",
                            "content": [
                                { "type": "text", "text": caption },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": format!("data:image/jpeg;base64,{b64}")
                                    }
                                }
                            ]
                        }));
                    }
                }
            }
        }

        if hit_tool_limit {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("tools");
                obj.remove("tool_choice");
            }
            let mut req = st
                .client
                .post(&url)
                .json(&body)
                .timeout(Duration::from_secs(600));
            if !key.trim().is_empty() {
                req = req.bearer_auth(key.trim());
            }
            if let Some(ref sid) = session_id {
                req = req.header("X-Session-ID", sid);
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    let mut byte_stream = resp.bytes_stream();
                    let mut sse_buf = String::new();
                    while let Some(chunk_res) = byte_stream.next().await {
                        let Ok(chunk) = chunk_res else { break };
                        sse_buf.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some((raw_line, rest)) = sse_buf.split_once('\n') {
                            let line = raw_line.trim_end_matches('\r').to_string();
                            sse_buf = rest.to_string();
                            let trimmed = line.trim();
                            let Some(after_data) = trimmed.strip_prefix("data:") else {
                                continue;
                            };
                            let data_str = after_data.trim();
                            if data_str.is_empty() || data_str == "[DONE]" {
                                continue;
                            }
                            let fwd = format!("data: {data_str}\n\n");
                            if tx.send(Ok(Bytes::from(fwd))).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            }
        }

        let _unused = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_chat_id_blocks_traversal() {
        assert_eq!(
            sanitize_chat_id("chat-abc_123"),
            Some("chat-abc_123".into())
        );
        assert_eq!(sanitize_chat_id("../etc/passwd"), Some("etcpasswd".into()));
        assert_eq!(sanitize_chat_id("...///"), None);
    }

    #[test]
    fn secure_wipe_file_shreds_and_removes_file() {
        let tmp =
            std::env::temp_dir().join(format!("cobalt-wipe-test-{}.json", Uuid::new_v4().simple()));
        std::fs::write(&tmp, b"top secret conversation payload 1234567890").unwrap();
        assert!(tmp.exists());
        secure_wipe_file(&tmp).unwrap();
        assert!(!tmp.exists());
    }

    #[test]
    fn webchat_default_tts_model_is_qwen_06b() {
        let cfg = WebchatAddonConfig::default();
        assert_eq!(cfg.tts_model, "Qwen3-TTS-12Hz-0.6B-Base");
        assert_eq!(cfg.port, 8084);
    }

    #[test]
    fn web_research_ssrf_and_html_strip() {
        assert!(is_safe_public_url("https://en.wikipedia.org/wiki/Rust"));
        assert!(!is_safe_public_url("http://127.0.0.1:8080/health"));
        assert!(!is_safe_public_url("http://localhost:9090"));
        assert!(!is_safe_public_url("http://192.168.1.1/admin"));
        assert!(!is_safe_public_url("file:///etc/passwd"));
        let (title, txt) = html_to_plain_text(
            "<html><head><title>Test &amp; Demo</title><style>body { color: red; }</style></head><body><script>alert(1)</script><p>Hello <b>world</b></p></body></html>",
        );
        assert_eq!(title, "Test & Demo");
        assert_eq!(txt, "Hello world");
    }
}
