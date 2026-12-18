use anyhow::{bail, Context, Result};
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path as AxumPath, State},
    http::{header, HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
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

pub const EMBEDDED_WEBCHAT_HTML: &str =
    include_str!("../../cobalt-addons/webchat/webchat.html");
pub const EMBEDDED_WEBCHAT_MANIFEST: &str =
    include_str!("../../cobalt-addons/webchat/addon.json");

pub const QWEN3_CUSTOM_SPEAKERS: &[&str] = &[
    "ryan", "vivian", "serena", "aiden", "dylan", "eric", "ono_anna", "sohee", "uncle_fu",
];

pub const POCKET_BUILTIN_VOICES: &[&str] = &[
    "alba", "azelma", "cosette", "eponine", "fantine", "javert", "jean", "marius",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebchatAddonConfig {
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
        }
    }
}

pub fn webchat_config_path() -> PathBuf {
    addons_config_dir().join("webchat.toml")
}

pub fn webchat_chats_dir() -> PathBuf {
    addons_data_dir().join("webchat").join("chats")
}

impl WebchatAddonConfig {
    pub fn load() -> Self {
        let p = webchat_config_path();
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(cfg) = toml::from_str::<Self>(&s) {
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let dir = addons_config_dir();
        std::fs::create_dir_all(&dir)?;
        let text = toml::to_string_pretty(self)?;
        std::fs::write(webchat_config_path(), text)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledAudioCppModel {
    pub id: String,
    pub filename: String,
    pub path: String,
    pub family: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: String,
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub interjection: bool,
    #[serde(default, rename = "thoughtSecs")]
    pub thought_secs: String,
    #[serde(default)]
    pub ts: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatConversation {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    pub message_count: usize,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Sanitize a chat ID so path traversal is impossible.
pub fn sanitize_chat_id(raw: &str) -> Option<String> {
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
pub fn secure_wipe_file(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    if let Ok(meta) = std::fs::metadata(path) {
        let len = meta.len() as usize;
        if let Ok(mut f) = OpenOptions::new().write(true).open(path) {
            if len > 0 {
                // Pass 1: random bytes
                let mut rem = len;
                let mut buf = [0u8; 4096];
                while rem > 0 {
                    let chunk = rem.min(buf.len());
                    for slot in buf[..chunk].chunks_mut(16) {
                        let rb = *Uuid::new_v4().as_bytes();
                        slot.copy_from_slice(&rb[..slot.len()]);
                    }
                    let _ = f.write_all(&buf[..chunk]);
                    rem -= chunk;
                }
                let _ = f.sync_all();

                // Pass 2: zeroes
                let _ = f.seek(SeekFrom::Start(0));
                buf.fill(0);
                let mut rem2 = len;
                while rem2 > 0 {
                    let chunk = rem2.min(buf.len());
                    let _ = f.write_all(&buf[..chunk]);
                    rem2 -= chunk;
                }
                let _ = f.sync_all();
            }
            let _ = f.set_len(0);
            let _ = f.sync_all();
        }
    }

    let parent = path.parent().map(|p| p.to_path_buf());
    let final_path = if let Some(ref dir) = parent {
        let scrambled = dir.join(format!(".wipe-{}", Uuid::new_v4().simple()));
        if std::fs::rename(path, &scrambled).is_ok() {
            scrambled
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };

    if final_path.exists() {
        std::fs::remove_file(&final_path)
            .with_context(|| format!("Failed to unlink {}", final_path.display()))?;
    }

    if let Some(dir) = parent {
        if let Ok(d) = File::open(&dir) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

/// Scan `~/cobalt-server/models/audiocpp/` for installed GGUF TTS models.
pub fn list_installed_audiocpp_models() -> Vec<InstalledAudioCppModel> {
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
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let parent_name = p
                .parent()
                .and_then(|pr| pr.file_name())
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let id = if !parent_name.is_empty() && !parent_name.eq_ignore_ascii_case("audiocpp") {
                parent_name
            } else {
                p.file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| fname.clone())
            };
            let family = detect_audiocpp_meta(&p)
                .map(|m| m.family)
                .unwrap_or_else(|| {
                    let lo = id.to_ascii_lowercase();
                    if lo.contains("pocket") {
                        "pocket_tts".to_string()
                    } else {
                        "qwen3_tts".to_string()
                    }
                });
            let size_bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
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

pub fn list_custom_wav_voices() -> Vec<String> {
    let voices_dir = home_dir().join("cobalt-server/voices");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("wav"))
                .unwrap_or(false)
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

pub fn list_voices_for_model(model: &InstalledAudioCppModel) -> Vec<String> {
    let lo = model.id.to_ascii_lowercase();
    if lo.contains("customvoice") || lo.contains("custom_voice") || lo.contains("custom-voice") {
        return QWEN3_CUSTOM_SPEAKERS.iter().map(|s| s.to_string()).collect();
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
            voices = POCKET_BUILTIN_VOICES.iter().map(|s| s.to_string()).collect();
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
        wavs = QWEN3_CUSTOM_SPEAKERS.iter().map(|s| s.to_string()).collect();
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

struct WebchatState {
    client: reqwest::Client,
    server_cfg: CobaltServerConfig,
    cfg: RwLock<WebchatAddonConfig>,
}

async fn handle_index() -> Response {
    let custom_html = addons_data_dir().join("webchat").join("webchat.html");
    let html = std::fs::read_to_string(&custom_html)
        .unwrap_or_else(|_| EMBEDDED_WEBCHAT_HTML.to_string());
    Html(html).into_response()
}

async fn handle_health(State(st): State<Arc<WebchatState>>) -> Json<Value> {
    let wcfg = st.cfg.read().clone();
    let whisper_running = is_whisper_addon_running();
    let audiocpp_available =
        resolve_audiocpp_cli_bin().is_some() && !list_installed_audiocpp_models().is_empty();

    let llm_base = wcfg.llm_url.trim_end_matches('/');
    let llm_reachable = st
        .client
        .get(format!("{}/models", llm_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);

    Json(json!({
        "status": "ok",
        "server": "cobalt-server",
        "addon": "webchat",
        "port": wcfg.port,
        "https": wcfg.https,
        "llm_reachable": llm_reachable,
        "whisper_running": whisper_running,
        "audiocpp_available": audiocpp_available,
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
    let url = format!("{}/models", wcfg.llm_url.trim_end_matches('/'));
    let mut req = st.client.get(&url).timeout(Duration::from_secs(5));
    if !wcfg.api_key.trim().is_empty() {
        req = req.bearer_auth(wcfg.api_key.trim());
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [(header::CONTENT_TYPE, "application/json")], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("LLM unreachable: {}", e), "data": [] })),
        )
            .into_response(),
    }
}

async fn handle_chat_stream(
    State(st): State<Arc<WebchatState>>,
    Json(body): Json<Value>,
) -> Response {
    let wcfg = st.cfg.read().clone();
    let url = format!("{}/chat/completions", wcfg.llm_url.trim_end_matches('/'));
    let mut req = st
        .client
        .post(&url)
        .json(&body)
        .timeout(Duration::from_secs(600));
    if !wcfg.api_key.trim().is_empty() {
        req = req.bearer_auth(wcfg.api_key.trim());
    } else if !st.server_cfg.api_key.trim().is_empty() {
        req = req.bearer_auth(st.server_cfg.api_key.trim());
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

async fn handle_chats_list() -> Json<Value> {
    let dir = webchat_chats_dir();
    let _ = std::fs::create_dir_all(&dir);
    let mut summaries = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if let Ok(chat) = serde_json::from_str::<ChatConversation>(&raw) {
                    summaries.push(ChatSummary {
                        id: chat.id,
                        title: chat.title,
                        updated_at: chat.updated_at,
                        message_count: chat.messages.len(),
                    });
                }
            }
        }
    }
    summaries.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Json(json!({ "chats": summaries }))
}

#[derive(Deserialize)]
struct CreateChatReq {
    #[serde(default)]
    title: String,
}

async fn handle_chats_create(Json(req): Json<CreateChatReq>) -> Response {
    let dir = webchat_chats_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response();
    }
    let now = now_unix();
    let chat = ChatConversation {
        id: format!("chat-{}", Uuid::new_v4().simple()),
        title: if req.title.trim().is_empty() {
            "New Chat".to_string()
        } else {
            req.title.trim().to_string()
        },
        created_at: now,
        updated_at: now,
        messages: Vec::new(),
    };
    let path = dir.join(format!("{}.json", chat.id));
    match serde_json::to_vec_pretty(&chat) {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(&path, bytes) {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
            Json(chat).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_chat_get(AxumPath(id): AxumPath<String>) -> Response {
    let Some(clean) = sanitize_chat_id(&id) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "Invalid chat id" })))
            .into_response();
    };
    let path = webchat_chats_dir().join(format!("{}.json", clean));
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<ChatConversation>(&raw) {
            Ok(chat) => Json(chat).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        },
        Err(_) => (StatusCode::NOT_FOUND, Json(json!({ "error": "Chat not found" })))
            .into_response(),
    }
}

#[derive(Deserialize)]
struct SaveChatReq {
    title: String,
    messages: Vec<ChatMessage>,
}

async fn handle_chat_put(
    AxumPath(id): AxumPath<String>,
    Json(req): Json<SaveChatReq>,
) -> Response {
    let Some(clean) = sanitize_chat_id(&id) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "Invalid chat id" })))
            .into_response();
    };
    let dir = webchat_chats_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{}.json", clean));
    let created_at = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str::<ChatConversation>(&s).ok())
        .map(|c| c.created_at)
        .unwrap_or_else(now_unix);

    let chat = ChatConversation {
        id: clean,
        title: if req.title.trim().is_empty() {
            "New Chat".to_string()
        } else {
            req.title.trim().to_string()
        },
        created_at,
        updated_at: now_unix(),
        messages: req.messages,
    };
    match serde_json::to_vec_pretty(&chat) {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(&path, bytes) {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
            Json(json!({ "ok": true, "id": chat.id, "updated_at": chat.updated_at }))
                .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_chat_delete(AxumPath(id): AxumPath<String>) -> Response {
    let Some(clean) = sanitize_chat_id(&id) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "Invalid chat id" })))
            .into_response();
    };
    let path = webchat_chats_dir().join(format!("{}.json", clean));
    match secure_wipe_file(&path) {
        Ok(()) => Json(json!({ "ok": true, "wiped": true, "id": clean })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_chats_wipe_all() -> Response {
    let dir = webchat_chats_dir();
    let mut wiped = 0usize;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && secure_wipe_file(&p).is_ok() {
                wiped += 1;
            }
        }
    }
    Json(json!({ "ok": true, "wiped_count": wiped })).into_response()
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
        format!("http://127.0.0.1:{}/inference", WHISPER_ADDON_INTERNAL_PORT)
    } else {
        "http://127.0.0.1:8081/v1/audio/transcriptions".to_string()
    };

    let mut req = st
        .client
        .post(&url)
        .body(body)
        .timeout(Duration::from_secs(60));
    if let Some(ct) = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()) {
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
        .map(|m| m.id.clone())
        .unwrap_or_else(|| "Qwen3-TTS-12Hz-0.6B-Base".to_string());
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
    let want = req.model_id.trim();
    let chosen = if !want.is_empty() {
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
    } else {
        installed.first()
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
        cmd.arg("--device").arg("0");
    }
    for (k, v) in &tuning.session_options {
        cmd.arg("--session-option").arg(format!("{}={}", k, v));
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
        let wav_ref = voices_dir.join(format!("{}.wav", voice));
        if wav_ref.is_file() {
            cmd.arg("--voice-ref").arg(&wav_ref);
            let txt_ref = voices_dir.join(format!("{}.txt", voice));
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
            let _ = secure_wipe_file(&out_path);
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
            let _ = secure_wipe_file(&out_path);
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
            let _ = secure_wipe_file(&out_path);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to execute audiocpp_cli: {}", e),
            )
                .into_response()
        }
    }
}

pub fn build_webchat_router(server_cfg: CobaltServerConfig, wcfg: WebchatAddonConfig) -> Router {
    let state = Arc::new(WebchatState {
        client: reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new()),
        server_cfg,
        cfg: RwLock::new(wcfg),
    });

    Router::new()
        .route("/", get(handle_index))
        .route("/health", get(handle_health))
        .route("/api/config", get(handle_config_get).post(handle_config_post))
        .route("/api/models", get(handle_models))
        .route("/api/chat/stream", post(handle_chat_stream))
        .route("/api/chats", get(handle_chats_list).post(handle_chats_create))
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
        .layer(DefaultBodyLimit::max(100 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn serve_webchat(
    server_cfg: CobaltServerConfig,
    wcfg: WebchatAddonConfig,
) -> Result<()> {
    let _ = std::fs::create_dir_all(webchat_chats_dir());
    let app = build_webchat_router(server_cfg, wcfg.clone());
    let bind_addr: std::net::SocketAddr = format!("{}:{}", wcfg.host, wcfg.port)
        .parse()
        .with_context(|| format!("Invalid webchat bind address {}:{}", wcfg.host, wcfg.port))?;

    if wcfg.https {
        let _ = rustls::crypto::ring::default_provider().install_default();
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
        axum_server::bind_rustls(bind_addr, tls_cfg)
            .handle(handle)
            .serve(app.into_make_service())
            .await
            .context("Webchat HTTPS server error")?;
    } else {
        let listener = tokio::net::TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("Failed to bind webchat on {}", bind_addr))?;
        axum::serve(listener, app)
            .with_graceful_shutdown(wait_for_shutdown_signal())
            .await
            .context("Webchat HTTP server error")?;
    }
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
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
        _ = ctrl_c => {},
        _ = term => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_chat_id_blocks_traversal() {
        assert_eq!(sanitize_chat_id("chat-abc_123"), Some("chat-abc_123".into()));
        assert_eq!(sanitize_chat_id("../etc/passwd"), Some("etcpasswd".into()));
        assert_eq!(sanitize_chat_id("...///"), None);
    }

    #[test]
    fn secure_wipe_file_shreds_and_removes_file() {
        let tmp = std::env::temp_dir().join(format!("cobalt-wipe-test-{}.json", Uuid::new_v4().simple()));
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
}
