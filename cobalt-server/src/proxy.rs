use anyhow::Result;
use axum::{
    body::Body,
    extract::{Extension, Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use bytes::Bytes;
use futures_util::StreamExt;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;

use crate::catalog::DownloadManager;
use crate::config::{
    default_loop_count_for_model, normalize_effort_for_model, supported_efforts_for_model,
    supported_loops_for_model, supports_looping, CobaltServerConfig, EngineCategory, EngineKind,
    HomeCategory, KvCacheType, NgramStorageMode,
};
use crate::engines::{detect_engines, engine_supports_kv_slots, kv_cache_dir, EngineSupervisor};
use crate::hwdb::{load_or_scan_hardware, recommended_engines_for_model};
use crate::inkling2::{
    render_inkling2_prompt, Ink2Event, Ink2StreamParser, INK2_DEFAULT_STOPS, INK2_PRESERVED_TOKENS,
};
use crate::models::discover_models_for_home_category;
use crate::monitor::sample_metrics;

pub(crate) struct AppState {
    pub config: RwLock<CobaltServerConfig>,
    pub supervisor: Arc<EngineSupervisor>,
    pub downloads: Arc<DownloadManager>,
    pub http_client: reqwest::Client,
    pub last_session_id: RwLock<Option<String>>,
    pub context_lock: tokio::sync::Mutex<()>,
}

impl AppState {
    pub(crate) fn new(config: CobaltServerConfig, supervisor: Arc<EngineSupervisor>) -> Self {
        let http_client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config: RwLock::new(config),
            supervisor,
            downloads: Arc::new(DownloadManager::new()),
            http_client,
            last_session_id: RwLock::new(None),
            context_lock: tokio::sync::Mutex::new(()),
        }
    }

    fn check_auth(&self, headers: &HeaderMap) -> bool {
        let expected = self.config.read().api_key.clone();
        if expected.trim().is_empty() {
            return true;
        }
        let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let token = auth.strip_prefix("Bearer ").unwrap_or(auth).trim();
        token == expected
    }
}

fn public_port_for(cfg: &CobaltServerConfig, cat: EngineCategory) -> u16 {
    if cat == EngineCategory::Llm {
        cfg.port
    } else {
        cat.default_port()
    }
}

fn default_engine_for_category(cfg: &CobaltServerConfig, cat: EngineCategory) -> EngineKind {
    if cfg.engine.category() == cat {
        return cfg.engine;
    }
    if let Some(found) = detect_engines(cfg)
        .into_iter()
        .find(|e| e.installed && e.kind.category() == cat)
    {
        return found.kind;
    }
    match cat {
        EngineCategory::Llm => EngineKind::Pxa,
        EngineCategory::Stt => EngineKind::Whisper,
        EngineCategory::Tts => EngineKind::AudioCpp,
        EngineCategory::Image => EngineKind::ComfyUi,
    }
}

const fn home_category_for_slot(category: EngineCategory) -> HomeCategory {
    match category {
        EngineCategory::Llm => HomeCategory::Llm,
        EngineCategory::Stt => HomeCategory::Stt,
        EngineCategory::Tts => HomeCategory::Tts,
        EngineCategory::Image => HomeCategory::ComfyUi,
    }
}

pub(crate) fn build_router_for(state: Arc<AppState>, category: EngineCategory) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/props", get(handle_props))
        .route("/slots", get(handle_slots))
        .route("/v1/models", get(handle_v1_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/context/clear", post(handle_context_clear))
        .route("/v1/context/restore", post(handle_context_restore))
        .route("/v1/context/switch", post(handle_context_restore))
        .route("/v1/context/status", get(handle_context_status))
        // Audio STT (whisper.cpp / audio.cpp) & TTS (audio.cpp / Higgs Audio v2 / XTTS) proxy routes
        .route(
            "/v1/audio/transcriptions",
            post(handle_audio_transcriptions),
        )
        .route("/inference", post(handle_audio_transcriptions))
        .route("/v1/audio/speech", post(handle_audio_speech))
        .route("/tts", post(handle_audio_speech))
        .route(
            "/v1/audio/voices",
            get(handle_audio_voices_get).post(handle_audio_voices_post),
        )
        .route("/voices", get(handle_audio_voices_get))
        .route(
            "/v1/audio/voices/{name}",
            delete(handle_audio_voices_delete),
        )
        .route("/v1/audio/settings", get(handle_audio_settings))
        .route("/tts_to_audio", post(handle_xtts_passthrough))
        .route("/tts_to_audio/", post(handle_xtts_passthrough))
        .route("/v1/images/generations", post(handle_images_generations))
        // Cobalt <-> Cobalt Server remote management API
        .route("/api/v1/cobalt/status", get(handle_cobalt_status))
        .route("/api/v1/cobalt/models", get(handle_cobalt_models))
        .route(
            "/api/v1/cobalt/modelconfig",
            post(handle_cobalt_modelconfig),
        )
        .route("/api/v1/cobalt/switch", post(handle_cobalt_switch))
        .route("/api/v1/cobalt/errors", get(handle_cobalt_errors))
        .route("/api/v1/cobalt/stop", post(handle_cobalt_stop))
        .route("/api/v1/cobalt/logs", get(handle_cobalt_logs))
        .layer(Extension(category))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub(crate) async fn run_http_server_for(
    state: Arc<AppState>,
    category: EngineCategory,
    host: String,
    port: u16,
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    state.supervisor.push_log(format!(
        "[cobalt-server] {} HTTP/OpenAI API listening on http://{}",
        category.badge(),
        addr
    ));
    axum::serve(listener, build_router_for(state, category)).await?;
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive health probe handling LLM, STT/Whisper, TTS, and Image slots"
)]
async fn handle_health(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
) -> Response {
    state.supervisor.refresh_running_status();
    let st = state.supervisor.state_for(category);
    let base = state.supervisor.backend_base_url_for(category);
    if !st.running {
        // If this is the STT (:8081) slot and the always-on Whisper addon is running, report healthy.
        if category == EngineCategory::Stt && crate::addons::is_whisper_addon_running() {
            let wcfg = crate::addons::WhisperAddonConfig::load();
            return (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "server": "cobalt-server",
                    "addon": "whisper",
                    "category": "STT",
                    "engine": "whisper",
                    "model_id": wcfg.model_id,
                    "engine_running": true
                })),
            )
                .into_response();
        }
    }
    if st.running {
        let probes: Vec<String> = match st.engine {
            EngineKind::Whisper => vec![format!("{}/health", base), format!("{}/", base)],
            EngineKind::Xtts => vec![
                format!("{}/health", base),
                format!("{}/speakers_list", base),
            ],
            EngineKind::ComfyUi => vec![format!("{}/system_stats", base)],
            EngineKind::Forge => vec![format!("{}/sdapi/v1/sd-models", base)],
            EngineKind::SdCpp => vec![
                format!("{}/v1/models", base),
                format!("{}/health", base),
                format!("{}/", base),
            ],
            _ => vec![format!("{}/health", base)],
        };
        let mut probe_timed_out = false;
        for backend_url in probes {
            match state
                .http_client
                .get(&backend_url)
                .timeout(std::time::Duration::from_millis(700))
                .send()
                .await
            {
                Ok(resp) => {
                    if resp.status().is_success() {
                        let status =
                            StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
                        let ct = resp
                            .headers()
                            .get("content-type")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("application/json")
                            .to_string();
                        let body = resp
                            .text()
                            .await
                            .unwrap_or_else(|_| "{\"status\":\"ok\"}".into());
                        if ct.contains("json") {
                            return (status, [("content-type", "application/json")], body)
                                .into_response();
                        }
                        return (
                            status,
                            Json(json!({
                                "status": "ok",
                                "server": "cobalt-server",
                                "category": category.as_str(),
                                "engine": st.engine.as_str(),
                                "model_id": st.model_id,
                                "engine_running": true
                            })),
                        )
                            .into_response();
                    }
                }
                Err(e) => {
                    if e.is_timeout() {
                        probe_timed_out = true;
                    }
                }
            }
        }
        if probe_timed_out {
            // Engine is alive per the supervisor but busy; never misreport a slow probe as loading.
            return (
                StatusCode::OK,
                Json(json!({
                    "status": "busy",
                    "server": "cobalt-server",
                    "category": category.as_str(),
                    "engine": st.engine.as_str(),
                    "model_id": st.model_id,
                    "engine_running": true
                })),
            )
                .into_response();
        }
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "loading",
                "server": "cobalt-server",
                "category": category.as_str(),
                "engine": st.engine.as_str(),
                "model_id": st.model_id,
                "engine_running": true
            })),
        )
            .into_response();
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "idle",
            "server": "cobalt-server",
            "category": category.as_str(),
            "engine_running": false
        })),
    )
        .into_response()
}

async fn handle_props(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
) -> Response {
    if state.supervisor.state_for(category).running {
        let url = format!("{}/props", state.supervisor.backend_base_url_for(category));
        if let Ok(resp) = state
            .http_client
            .get(&url)
            .timeout(std::time::Duration::from_millis(1200))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    return (StatusCode::OK, [("content-type", "application/json")], text)
                        .into_response();
                }
            }
        }
    }
    let ctx = state.config.read().ctx_size;
    Json(json!({
        "default_generation_settings": {
            "n_ctx": ctx
        }
    }))
    .into_response()
}

async fn handle_slots(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
) -> Response {
    if state.supervisor.state_for(category).running {
        let url = format!("{}/slots", state.supervisor.backend_base_url_for(category));
        if let Ok(resp) = state.http_client.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    return (StatusCode::OK, [("content-type", "application/json")], text)
                        .into_response();
                }
            }
        }
    }
    let ctx = state.config.read().ctx_size;
    Json(json!([{ "id": 0, "n_ctx": ctx }])).into_response()
}

async fn handle_v1_models(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    state.supervisor.refresh_running_status();
    let st = state.supervisor.state_for(category);
    if !st.running {
        // If this is the STT (:8081) slot and the always-on Whisper addon is running, report healthy.
        if category == EngineCategory::Stt && crate::addons::is_whisper_addon_running() {
            let wcfg = crate::addons::WhisperAddonConfig::load();
            return (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "server": "cobalt-server",
                    "addon": "whisper",
                    "category": "STT",
                    "engine": "whisper",
                    "model_id": wcfg.model_id,
                    "engine_running": true
                })),
            )
                .into_response();
        }
    }
    if st.running {
        if let Some(model_id) = st.model_id {
            let saved_cfg = state.config.read().models.get(&model_id).cloned();
            let saved_effort = saved_cfg.as_ref().and_then(|m| m.reasoning_effort.clone());
            let saved_loops = saved_cfg
                .as_ref()
                .and_then(|m| m.loop_count)
                .or_else(|| default_loop_count_for_model(&model_id));
            let supported_efforts = supported_efforts_for_model(&model_id);
            let model_supports_looping = supports_looping(&model_id);
            let supported_loops = supported_loops_for_model(&model_id);
            return Json(json!({
                "object": "list",
                "data": [{
                    "id": model_id,
                    "object": "model",
                    "owned_by": "cobalt-server",
                    "category": category.as_str(),
                    "engine": st.engine.as_str(),
                    "reasoning_effort": saved_effort,
                    "supported_efforts": supported_efforts,
                    "supports_looping": model_supports_looping,
                    "loop_count": saved_loops,
                    "supported_loops": supported_loops,
                }]
            }))
            .into_response();
        }
    }
    let cfg = state.config.read().clone();
    let discovered = discover_models_for_home_category(&cfg, home_category_for_slot(category));
    let data: Vec<Value> = discovered
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "owned_by": "cobalt-server",
                "category": category.as_str(),
                "is_ngram_folder": m.is_ngram_folder,
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data })).into_response()
}

#[expect(dead_code, reason = "retained for optional disk KV snapshot pruning")]
const KV_CACHE_MAX_FILES: usize = 32;
#[expect(dead_code, reason = "retained for optional disk KV snapshot pruning")]
const KV_CACHE_MAX_TOTAL_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB

fn sanitize_session_id(raw: &str) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(80)
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn fnv1a_64_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in input.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn active_model_signature(state: &AppState) -> Option<String> {
    let st = state.supervisor.state_for(EngineCategory::Llm);
    if !st.running {
        return None;
    }
    let model_id = st.model_id.as_deref().unwrap_or("unknown");
    let (ctx, kv_type, loras) = {
        let cfg = state.config.read();
        let saved = cfg.models.get(model_id);
        let ctx = saved.map_or(cfg.ctx_size, |m| m.ctx_size);
        let kv_type = saved
            .and_then(|m| m.kv_cache_type)
            .unwrap_or_else(|| KvCacheType::default_for_model(model_id));
        let loras: String = saved.map_or_default(|m| {
            m.lora_adapters
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(",")
        });
        drop(cfg);
        (ctx, kv_type, loras)
    };
    let sig_src = format!(
        "{}|{}|{}|{}|{}",
        st.engine.as_str(),
        model_id,
        ctx,
        kv_type.cli_value(),
        loras
    );
    Some(fnv1a_64_hex(&sig_src))
}

fn kv_snapshot_filename(session_id: &str, sig: &str) -> Option<String> {
    let clean = sanitize_session_id(session_id)?;
    Some(format!("{clean}__{sig}.kvbin"))
}

#[expect(dead_code, reason = "retained for optional disk KV snapshot pruning")]
fn prune_kv_cache_dir() {
    let dir = kv_cache_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("kvbin") {
            continue;
        }
        if let Ok(meta) = e.metadata() {
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            entries.push((p, meta.len(), mtime));
        }
    }
    // Sort newest first
    entries.sort_by_key(|a| std::cmp::Reverse(a.2));
    let mut total_bytes: u64 = 0;
    for (idx, (path, len, _)) in entries.into_iter().enumerate() {
        total_bytes = total_bytes.saturating_add(len);
        if idx >= KV_CACHE_MAX_FILES || total_bytes > KV_CACHE_MAX_TOTAL_BYTES {
            let _unused = std::fs::remove_file(&path);
        }
    }
}

/// Securely shred all `.kvbin` KV-cache snapshots belonging to a specific session ID.
fn wipe_session_kv_snapshots(session_id: &str) -> usize {
    let Some(clean) = sanitize_session_id(session_id) else {
        return 0;
    };
    let prefix = format!("{clean}__");
    let dir = kv_cache_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return 0;
    };
    let mut wiped = 0usize;
    for e in rd.flatten() {
        let p = e.path();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.starts_with(&prefix) && crate::webchat::secure_wipe_file(&p).is_ok() {
            wiped += 1;
        }
    }
    wiped
}

/// Securely shred all `.kvbin` KV-cache snapshots whose sanitized session ID starts with `prefix`.
fn wipe_prefix_kv_snapshots(prefix_raw: &str) -> usize {
    let Some(clean_prefix) = sanitize_session_id(prefix_raw) else {
        return 0;
    };
    let dir = kv_cache_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return 0;
    };
    let mut wiped = 0usize;
    for e in rd.flatten() {
        let p = e.path();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.starts_with(&clean_prefix) && crate::webchat::secure_wipe_file(&p).is_ok() {
            wiped += 1;
        }
    }
    wiped
}

async fn discover_backend_slot_ids(state: &AppState) -> Vec<u32> {
    let base = state.supervisor.backend_base_url_for(EngineCategory::Llm);
    if let Ok(resp) = state
        .http_client
        .get(format!("{base}/slots"))
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(Value::Array(arr)) = resp.json::<Value>().await {
                let ids: Vec<u32> = arr
                    .iter()
                    .filter_map(|s| {
                        s.get("id")
                            .and_then(Value::as_u64)
                            .and_then(|v| u32::try_from(v).ok())
                    })
                    .collect();
                if !ids.is_empty() {
                    return ids;
                }
            }
        }
    }
    vec![0]
}

/// Erase KV-cache tokens across all backend LLM slots, retrying briefly if a slot is finishing an aborted turn.
async fn erase_all_backend_slots(state: &AppState) -> u64 {
    let st = state.supervisor.state_for(EngineCategory::Llm);
    if !st.running {
        return 0;
    }
    let base = state.supervisor.backend_base_url_for(EngineCategory::Llm);
    if st.engine == EngineKind::Scream {
        let url = format!("{base}/v1/context/clear");
        let mut total_erased = 0u64;
        for attempt in 0..6 {
            match state
                .http_client
                .post(&url)
                .json(&json!({}))
                .timeout(std::time::Duration::from_secs(5))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(v) = resp.json::<Value>().await {
                        total_erased = v.get("n_erased").and_then(Value::as_u64).unwrap_or(0);
                    }
                    break;
                }
                Ok(resp)
                    if (resp.status() == StatusCode::SERVICE_UNAVAILABLE
                        || resp.status() == StatusCode::CONFLICT)
                        && attempt < 5 =>
                {
                    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                }
                _ => break,
            }
        }
        state.supervisor.push_log(format!(
            "[cobalt-server] Cleared Scream-P100 KV context ({total_erased} tokens erased)"
        ));
        return total_erased;
    }
    let slot_ids = discover_backend_slot_ids(state).await;
    let mut total_erased = 0u64;

    for slot_id in &slot_ids {
        let url = format!("{base}/slots/{slot_id}?action=erase");
        for attempt in 0..6 {
            match state
                .http_client
                .post(&url)
                .timeout(std::time::Duration::from_secs(5))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(v) = resp.json::<Value>().await {
                        total_erased = total_erased
                            .saturating_add(v.get("n_erased").and_then(Value::as_u64).unwrap_or(0));
                    }
                    break;
                }
                Ok(resp)
                    if (resp.status() == StatusCode::SERVICE_UNAVAILABLE
                        || resp.status() == StatusCode::CONFLICT)
                        && attempt < 5 =>
                {
                    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                }
                _ => break,
            }
        }
    }

    if total_erased > 0 {
        state.supervisor.push_log(format!(
            "[cobalt-server] Cleared LLM KV context ({} tokens erased across {} slot(s))",
            total_erased,
            slot_ids.len()
        ));
    }
    total_erased
}

/// Save slot 0's active KV cache to a binary `.kvbin` file so resuming `session_id` later
/// loads straight into the model without re-running prompt processing.
#[expect(dead_code, reason = "retained for optional disk KV snapshot saving")]
async fn save_active_slot_snapshot(state: &AppState, session_id: &str) -> Option<u64> {
    let st = state.supervisor.state_for(EngineCategory::Llm);
    if !st.running || !engine_supports_kv_slots(st.engine) {
        return None;
    }
    let sig = active_model_signature(state)?;
    let fname = kv_snapshot_filename(session_id, &sig)?;
    let cache_dir = kv_cache_dir();
    let _unused = std::fs::create_dir_all(&cache_dir);

    let base = state.supervisor.backend_base_url_for(EngineCategory::Llm);
    let url = format!("{base}/slots/0?action=save");
    let payload = json!({ "filename": fname });

    for attempt in 0..5 {
        match state
            .http_client
            .post(&url)
            .json(&payload)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let v = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
                let n_saved = v.get("n_saved").and_then(Value::as_u64).unwrap_or(0);
                if n_saved == 0 {
                    let _unused = std::fs::remove_file(cache_dir.join(&fname));
                    return None;
                }
                let n_written = v.get("n_written").and_then(Value::as_u64).unwrap_or(0);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "display-only byte count to MiB formatting"
                )]
                let mib = (n_written as f64) / (1024.0 * 1024.0);
                state.supervisor.push_log(format!(
                    "[cobalt-server] Saved KV snapshot '{fname}' ({n_saved} tokens, {mib:.1} MiB) for session '{session_id}'"
                ));
                prune_kv_cache_dir();
                return Some(n_saved);
            }
            Ok(resp)
                if (resp.status() == StatusCode::SERVICE_UNAVAILABLE
                    || resp.status() == StatusCode::CONFLICT)
                    && attempt < 4 =>
            {
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            }
            _ => return None,
        }
    }
    None
}

/// Restore a previously saved binary `.kvbin` snapshot into slot 0 so the model skips prompt prefill.
async fn restore_slot_snapshot(state: &AppState, session_id: &str) -> Option<u64> {
    let st = state.supervisor.state_for(EngineCategory::Llm);
    if !st.running || !engine_supports_kv_slots(st.engine) {
        return None;
    }
    let sig = active_model_signature(state)?;
    let fname = kv_snapshot_filename(session_id, &sig)?;
    let full_path = kv_cache_dir().join(&fname);
    if !full_path.is_file() {
        return None;
    }

    let base = state.supervisor.backend_base_url_for(EngineCategory::Llm);
    let url = format!("{base}/slots/0?action=restore");
    let payload = json!({ "filename": fname });

    for attempt in 0..5 {
        match state
            .http_client
            .post(&url)
            .json(&payload)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let v = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
                let n_restored = v.get("n_restored").and_then(Value::as_u64).unwrap_or(0);
                if n_restored > 0 {
                    let n_read = v.get("n_read").and_then(Value::as_u64).unwrap_or(0);
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "display-only byte count to MiB formatting"
                    )]
                    let mib = (n_read as f64) / (1024.0 * 1024.0);
                    state.supervisor.push_log(format!(
                        "[cobalt-server] Restored KV snapshot '{fname}' ({n_restored} tokens, {mib:.1} MiB) for session '{session_id}' (no prompt reprocessing)"
                    ));
                    return Some(n_restored);
                }
                return None;
            }
            Ok(resp)
                if (resp.status() == StatusCode::SERVICE_UNAVAILABLE
                    || resp.status() == StatusCode::CONFLICT)
                    && attempt < 4 =>
            {
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            }
            Ok(_) => {
                // Snapshot incompatible with current model/settings or corrupted: drop it and start clean.
                let _unused = std::fs::remove_file(&full_path);
                let _ = erase_all_backend_slots(state).await;
                return None;
            }
            Err(_) => return None,
        }
    }
    None
}

#[derive(Debug, Deserialize, Default)]
struct ContextClearRequest {
    #[serde(default)]
    session_id: Option<String>,
    /// When true, save the active slot's binary KV snapshot to disk before erasing live tokens.
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "accepted for wire compatibility; raw KV snapshots are not saved to disk"
    )]
    save: bool,
    /// When true, permanently shred any saved `.kvbin` snapshots for `session_id`.
    #[serde(default)]
    delete_cache: bool,
    /// Optional session prefix (e.g. `"webchat-"`) to shred all matching `.kvbin` snapshots.
    #[serde(default)]
    wipe_prefix: Option<String>,
    /// When true and `session_id` is set, only clear the live slot if it currently belongs to
    /// `session_id` (or no session is tracked), preventing an unrelated idle tab close from
    /// interrupting another user's active conversation.
    #[serde(default)]
    only_if_active: bool,
}

async fn handle_context_clear(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let mut req: ContextClearRequest = if body.is_empty() {
        ContextClearRequest::default()
    } else {
        serde_json::from_slice(&body).unwrap_or_default()
    };
    if req.session_id.as_deref().map_or("", str::trim).is_empty() {
        req.session_id = headers
            .get("x-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }

    let _guard = state.context_lock.lock().await;
    let active_sid = state.last_session_id.read().clone();

    let mut wiped_files = 0usize;
    if req.delete_cache {
        if let Some(ref sid) = req.session_id {
            wiped_files += wipe_session_kv_snapshots(sid);
        }
    }
    if let Some(ref prefix) = req.wipe_prefix {
        wiped_files += wipe_prefix_kv_snapshots(prefix);
    }

    if req.only_if_active {
        if let (Some(req_sid), Some(act_sid)) = (&req.session_id, &active_sid) {
            if req_sid != act_sid {
                return Json(json!({
                    "cleared": false,
                    "skipped_inactive": true,
                    "tokens_erased": 0,
                    "tokens_saved": 0,
                    "wiped_files": wiped_files,
                }))
                .into_response();
            }
        }
    }

    let tokens_saved = 0u64;
    let tokens_erased = erase_all_backend_slots(&state).await;
    *state.last_session_id.write() = None;

    Json(json!({
        "cleared": true,
        "tokens_erased": tokens_erased,
        "tokens_saved": tokens_saved,
        "wiped_files": wiped_files,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ContextRestoreRequest {
    session_id: String,
    #[serde(default = "default_true")]
    #[expect(
        dead_code,
        reason = "accepted for wire compatibility; raw KV snapshots are not saved to disk"
    )]
    save_previous: bool,
}

const fn default_true() -> bool {
    true
}

async fn handle_context_restore(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ContextRestoreRequest>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let target = req.session_id.trim().to_string();
    if target.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Missing non-empty session_id" })),
        )
            .into_response();
    }

    let _guard = state.context_lock.lock().await;
    let prev = state.last_session_id.read().clone();
    if prev.as_deref() == Some(target.as_str()) {
        return Json(json!({
            "restored": true,
            "already_active": true,
            "session_id": target,
            "tokens_restored": 0,
            "tokens_erased": 0,
            "tokens_saved_previous": 0,
        }))
        .into_response();
    }

    let tokens_saved_prev = 0u64;
    let tokens_erased = erase_all_backend_slots(&state).await;
    let restored = restore_slot_snapshot(&state, &target).await;
    *state.last_session_id.write() = Some(target.clone());

    Json(json!({
        "restored": restored.is_some(),
        "already_active": false,
        "session_id": target,
        "tokens_restored": restored.unwrap_or(0),
        "tokens_erased": tokens_erased,
        "tokens_saved_previous": tokens_saved_prev,
    }))
    .into_response()
}

async fn handle_context_status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let active_session = state.last_session_id.read().clone();
    let cache_dir = kv_cache_dir();
    let mut snapshots = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&cache_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("kvbin") {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    let size_bytes = e.metadata().map_or(0, |m| m.len());
                    snapshots.push(json!({ "filename": name, "size_bytes": size_bytes }));
                }
            }
        }
    }
    Json(json!({
        "active_session_id": active_session,
        "kv_cache_dir": cache_dir.display().to_string(),
        "snapshot_count": snapshots.len(),
        "snapshots": snapshots,
    }))
    .into_response()
}

async fn handle_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    if !state.supervisor.state_for(EngineCategory::Llm).running {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "No LLM model is currently loaded on cobalt-server", "type": "server_error"}})),
        )
            .into_response();
    }
    let url = format!(
        "{}/v1/completions",
        state.supervisor.backend_base_url_for(EngineCategory::Llm)
    );
    proxy_post_passthrough(&state.http_client, &url, body).await
}

async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }

    // Session isolation & automatic KV snapshot save/erase/restore via X-Session-ID
    {
        let incoming_sid = headers
            .get("x-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let _guard = state.context_lock.lock().await;
        let prev_sid = state.last_session_id.read().clone();
        if incoming_sid != prev_sid {
            // Erase live backend slots on session switch without saving raw KV-cache tensors
            // (.kvbin) to disk to avoid heavy disk writes/wear.
            let _ = erase_all_backend_slots(&state).await;
            *state.last_session_id.write() = incoming_sid;
        }
    }

    state.supervisor.refresh_running_status();
    let backend_state = state.supervisor.state_for(EngineCategory::Llm);
    if !backend_state.running {
        let detail = backend_state
            .last_error
            .as_deref()
            .map_or_else(String::new, |e| format!(" Last engine error: {e}"));
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {
                    "message": format!("No model is currently loaded on cobalt-server. Select a model in cobalt-server or via /modelconfig.{detail}"),
                    "type": "server_error"
                }
            })),
        )
            .into_response();
    }

    let active_model_id = backend_state
        .model_id
        .clone()
        .unwrap_or_else(|| "unknown".into());
    let configured_effort = state
        .config
        .read()
        .models
        .get(&active_model_id)
        .and_then(|m| m.reasoning_effort.clone());

    if backend_state.is_inkling2 {
        if body.get("reasoning_effort").is_none() {
            if let (Some(effort), Some(obj)) = (configured_effort.as_ref(), body.as_object_mut()) {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(effort.clone()),
                );
            }
        }
        // Scream-P100's ink2_server.py natively handles /v1/chat/completions (templating,
        // tools, reasoning_effort, DFlash 2). Only use the raw /completion shim for llama/PXA.
        if backend_state.engine != EngineKind::Scream {
            return handle_inkling2_chat(state, body, active_model_id).await;
        }
    }

    // Apply and normalize reasoning_effort for models with Jinja thinking templates (e.g. Qwen4)
    let requested_effort = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            body.get("chat_template_kwargs")
                .and_then(|kw| kw.get("reasoning_effort"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or(configured_effort);

    if let Some(effort) = requested_effort {
        let normalized = normalize_effort_for_model(&active_model_id, &effort);
        if let Some(obj) = body.as_object_mut() {
            obj.insert(
                "reasoning_effort".to_string(),
                Value::String(normalized.clone()),
            );
            let kwargs = obj
                .entry("chat_template_kwargs".to_string())
                .or_insert_with(|| json!({}));
            if let Some(kw_obj) = kwargs.as_object_mut() {
                kw_obj.insert("reasoning_effort".to_string(), Value::String(normalized));
            }
        }
    }

    let url = format!(
        "{}/v1/chat/completions",
        state.supervisor.backend_base_url_for(EngineCategory::Llm)
    );
    proxy_post_passthrough_llm(&state, &url, body).await
}

async fn proxy_post_passthrough_llm(state: &Arc<AppState>, url: &str, body: Value) -> Response {
    let stream_req = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let resp = match state.http_client.post(url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            state.supervisor.refresh_running_status();
            let st = state.supervisor.state_for(EngineCategory::Llm);
            let model_name = st.model_id.as_deref().unwrap_or("LLM");
            let (code, msg) = if !st.running {
                let err_hint = st
                    .last_error
                    .as_deref()
                    .map_or_else(String::new, |l| format!(" ({l})"));
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "Model '{model_name}' backend is not running{err_hint}. Check Cobalt Server logs (e.g. VRAM or context size) and start a model."
                    ),
                )
            } else if e.is_connect() {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "Model '{model_name}' is still loading on Cobalt Server (backend not accepting requests yet). Please wait until it finishes loading."
                    ),
                )
            } else {
                (StatusCode::BAD_GATEWAY, format!("Backend error: {e}"))
            };
            return (
                code,
                Json(json!({"error": {"message": msg, "type": "server_error"}})),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if stream_req {
            "text/event-stream"
        } else {
            "application/json"
        })
        .to_string();

    if stream_req {
        let byte_stream = resp
            .bytes_stream()
            .map(|chunk| chunk.map_err(std::io::Error::other));
        return Response::builder()
            .status(status)
            .header("content-type", content_type)
            .header("cache-control", "no-cache")
            .body(Body::from_stream(byte_stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let text = resp.text().await.unwrap_or_default();
    (status, [("content-type", content_type)], text).into_response()
}

async fn proxy_post_passthrough(client: &reqwest::Client, url: &str, body: Value) -> Response {
    let stream_req = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let resp = match client.post(url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": format!("Backend error: {}", e), "type": "server_error"}})),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if stream_req {
            "text/event-stream"
        } else {
            "application/json"
        })
        .to_string();

    if stream_req {
        let byte_stream = resp
            .bytes_stream()
            .map(|chunk| chunk.map_err(std::io::Error::other));
        return Response::builder()
            .status(status)
            .header("content-type", content_type)
            .header("cache-control", "no-cache")
            .body(Body::from_stream(byte_stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let text = resp.text().await.unwrap_or_default();
    (status, [("content-type", content_type)], text).into_response()
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive Inkling-2 streaming and non-streaming chat translation handler"
)]
async fn handle_inkling2_chat(state: Arc<AppState>, body: Value, model_id: String) -> Response {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tools = body.get("tools").and_then(Value::as_array).cloned();
    let reasoning_effort = body.get("reasoning_effort");
    let stream_req = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.7);
    let top_p = body.get("top_p").and_then(Value::as_f64).unwrap_or(0.95);
    let n_predict = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(-1);

    let prompt = render_inkling2_prompt(&messages, tools.as_deref(), reasoning_effort);
    let mut stops: Vec<String> = INK2_DEFAULT_STOPS.iter().map(ToString::to_string).collect();
    if let Some(user_stop) = body.get("stop") {
        if let Some(s) = user_stop.as_str() {
            stops.push(s.to_string());
        } else if let Some(arr) = user_stop.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    stops.push(s.to_string());
                }
            }
        }
    }

    let completion_req = json!({
        "prompt": prompt,
        "stream": stream_req,
        "temperature": temperature,
        "top_p": top_p,
        "n_predict": n_predict,
        "stop": stops,
        "preserved_tokens": INK2_PRESERVED_TOKENS,
        "id_slot": 0,
        "cache_prompt": true,
    });

    let url = format!(
        "{}/completion",
        state.supervisor.backend_base_url_for(EngineCategory::Llm)
    );
    let chat_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    if !stream_req {
        let resp = match state
            .http_client
            .post(&url)
            .json(&completion_req)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": {"message": e.to_string()}})),
                )
                    .into_response();
            }
        };
        let raw_json: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        let raw_text = raw_json
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let mut parser = Ink2StreamParser::new();
        let mut events = parser.feed(raw_text);
        events.extend(parser.finish());

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        for ev in events {
            match ev {
                Ink2Event::Reasoning(s) => reasoning.push_str(&s),
                Ink2Event::Content(s) => content.push_str(&s),
                Ink2Event::ToolCall { name, arguments } => {
                    tool_calls.push(json!({
                        "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                        "type": "function",
                        "function": { "name": name, "arguments": arguments }
                    }));
                }
            }
        }
        let finish_reason = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        let mut msg = json!({
            "role": "assistant",
            "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = Value::Array(tool_calls);
        }
        return Json(json!({
            "id": chat_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason
            }]
        }))
        .into_response();
    }

    // Streaming SSE mode
    let resp = match state
        .http_client
        .post(&url)
        .json(&completion_req)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": e.to_string()}})),
            )
                .into_response();
        }
    };

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let mut stream = resp.bytes_stream();
        let mut parser = Ink2StreamParser::new();
        let mut line_buf = String::new();
        let mut tool_idx: usize = 0;
        let mut emitted_tool = false;

        let send_delta = |tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
                          delta: Value,
                          finish_reason: Value| {
            let chunk = json!({
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason
                }]
            });
            let line = format!("data: {chunk}\n\n");
            tx.try_send(Ok(Bytes::from(line))).ok()
        };

        while let Some(Ok(bytes)) = stream.next().await {
            let text = String::from_utf8_lossy(&bytes);
            line_buf.push_str(&text);
            while let Some(pos) = line_buf.find('\n') {
                let line = line_buf.get(..pos).unwrap_or_default().trim().to_string();
                line_buf.drain(..=pos);
                let Some(payload) = line.strip_prefix("data:") else {
                    continue;
                };
                let payload = payload.trim();
                if payload.is_empty() || payload == "[DONE]" {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(payload) {
                    if let Some(tok) = val.get("content").and_then(Value::as_str) {
                        for ev in parser.feed(tok) {
                            match ev {
                                Ink2Event::Reasoning(r) => {
                                    send_delta(&tx, json!({"reasoning_content": r}), Value::Null);
                                }
                                Ink2Event::Content(c) => {
                                    send_delta(&tx, json!({"content": c}), Value::Null);
                                }
                                Ink2Event::ToolCall { name, arguments } => {
                                    emitted_tool = true;
                                    let idx = tool_idx;
                                    tool_idx += 1;
                                    send_delta(
                                        &tx,
                                        json!({
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                                                "type": "function",
                                                "function": { "name": name, "arguments": arguments }
                                            }]
                                        }),
                                        Value::Null,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if parser.is_done() {
                break;
            }
        }

        for ev in parser.finish() {
            match ev {
                Ink2Event::Reasoning(r) => {
                    send_delta(&tx, json!({"reasoning_content": r}), Value::Null);
                }
                Ink2Event::Content(c) => {
                    send_delta(&tx, json!({"content": c}), Value::Null);
                }
                Ink2Event::ToolCall { name, arguments } => {
                    emitted_tool = true;
                    let idx = tool_idx;
                    tool_idx += 1;
                    send_delta(
                        &tx,
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                                "type": "function",
                                "function": { "name": name, "arguments": arguments }
                            }]
                        }),
                        Value::Null,
                    );
                }
            }
        }

        let finish = if emitted_tool { "tool_calls" } else { "stop" };
        send_delta(&tx, json!({}), Value::String(finish.to_string()));
        let _unused = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

// ── Cobalt <-> Cobalt Server Remote Management Endpoints ───────────────────

async fn handle_cobalt_status(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    state.supervisor.refresh_running_status();
    let cfg = state.config.read().clone();
    let backend = state.supervisor.state_for(category);
    let engines = detect_engines(&cfg);
    let metrics = sample_metrics();
    let active_model_id = if backend.running {
        backend.model_id.clone()
    } else {
        None
    };
    let active_supported_efforts = active_model_id
        .as_deref()
        .map_or_default(supported_efforts_for_model);
    let active_reasoning_effort = active_model_id
        .as_deref()
        .and_then(|id| cfg.models.get(id))
        .and_then(|m| m.reasoning_effort.clone());
    let active_supports_looping = active_model_id.as_deref().is_some_and(supports_looping);
    let active_supported_loops = active_model_id
        .as_deref()
        .map_or_default(supported_loops_for_model);
    let active_loop_count = active_model_id.as_deref().and_then(|id| {
        cfg.models
            .get(id)
            .and_then(|m| m.loop_count)
            .or_else(|| default_loop_count_for_model(id))
    });
    let slot_json = |cat: EngineCategory| {
        let s = state.supervisor.state_for(cat);
        json!({
            "category": cat.as_str(),
            "public_port": public_port_for(&cfg, cat),
            "backend_port": s.backend_port,
            "pid": state.supervisor.pid_for(cat),
            "running": s.running,
            "engine": s.engine,
            "model_id": s.model_id,
            "model_file": s.model_file,
            "ngram_storage": s.ngram_storage,
            "is_inkling2": s.is_inkling2,
            "last_error": s.last_error,
        })
    };
    let port_engine = if backend.running {
        backend.engine
    } else {
        default_engine_for_category(&cfg, category)
    };
    Json(json!({
        "server": "cobalt-server",
        "version": env!("CARGO_PKG_VERSION"),
        "host": cfg.host,
        "port": public_port_for(&cfg, category),
        "category": category.as_str(),
        "engine": port_engine,
        "models_dir": cfg.models_dir,
        "default_ngram_storage": cfg.default_ngram_storage,
        "backend": backend,
        "backends": {
            "llm": slot_json(EngineCategory::Llm),
            "stt": slot_json(EngineCategory::Stt),
            "tts": slot_json(EngineCategory::Tts),
            "image": slot_json(EngineCategory::Image),
        },
        "running_count": state.supervisor.running_count(),
        "engines": engines,
        "metrics": metrics,
        "reasoning_effort": active_reasoning_effort,
        "supported_efforts": active_supported_efforts,
        "supports_looping": active_supports_looping,
        "loop_count": active_loop_count,
        "supported_loops": active_supported_loops,
    }))
    .into_response()
}

async fn handle_cobalt_models(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let cfg = state.config.read().clone();
    let slot = state.supervisor.state_for(category);
    let active_model = if slot.running { slot.model_id } else { None };
    let models = discover_models_for_home_category(&cfg, home_category_for_slot(category));
    let running_id = |cat: EngineCategory| {
        let s = state.supervisor.state_for(cat);
        if s.running {
            s.model_id
        } else {
            None
        }
    };
    Json(json!({
        "category": category.as_str(),
        "active_model": active_model,
        "active_models": {
            "llm": running_id(EngineCategory::Llm),
            "stt": running_id(EngineCategory::Stt),
            "tts": running_id(EngineCategory::Tts),
            "image": running_id(EngineCategory::Image),
        },
        "models_dir": cfg.models_dir,
        "models": models,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "HTTP JSON API request payload with independent boolean action flags"
)]
pub(crate) struct UpdateModelConfigRequest {
    pub id: String,
    pub model_file: Option<PathBuf>,
    pub engram_table_file: Option<PathBuf>,
    #[serde(default)]
    pub clear_engram_table: bool,
    pub ngram_storage: Option<NgramStorageMode>,
    pub ctx_size: Option<u32>,
    pub kv_cache_type: Option<KvCacheType>,
    pub kv_offload_ram: Option<bool>,
    pub n_gpu_layers: Option<String>,
    pub engine: Option<EngineKind>,
    pub reasoning_effort: Option<String>,
    pub loop_count: Option<u32>,
    pub threads: Option<u32>,
    pub extra_args: Option<Vec<String>>,
    pub add_args: Option<Vec<String>>,
    pub remove_args: Option<Vec<String>>,
    #[serde(default)]
    pub clear_extra_args: bool,
    pub lora_adapters: Option<Vec<PathBuf>>,
    #[serde(default)]
    pub clear_lora_adapters: bool,
    #[serde(default)]
    pub reload: bool,
    #[serde(default)]
    pub wait_healthy: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler updating model config and optionally reloading"
)]
async fn handle_cobalt_modelconfig(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
    Json(req): Json<UpdateModelConfigRequest>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }

    let needs_engine_reload = req.model_file.is_some()
        || req.clear_engram_table
        || req.engram_table_file.is_some()
        || req.ngram_storage.is_some()
        || req.ctx_size.is_some()
        || req.kv_cache_type.is_some()
        || req.kv_offload_ram.is_some()
        || req.n_gpu_layers.is_some()
        || req.engine.is_some()
        || req.loop_count.is_some()
        || req.threads.is_some()
        || req.extra_args.is_some()
        || req.add_args.as_ref().is_some_and(|v| !v.is_empty())
        || req.remove_args.as_ref().is_some_and(|v| !v.is_empty())
        || req.clear_extra_args
        || req.lora_adapters.is_some()
        || req.clear_lora_adapters;

    let updated_model = {
        let mut cfg = state.config.write();
        if let Some(t) = req.threads {
            cfg.threads = t.max(1);
        }
        let mut entry = if let Some(existing) = cfg.models.get(&req.id) {
            existing.clone()
        } else {
            let discovered =
                discover_models_for_home_category(&cfg, home_category_for_slot(category));
            if let Some(m) = discovered
                .into_iter()
                .find(|m| m.id == req.id || m.id.eq_ignore_ascii_case(&req.id))
            {
                m.config
            } else {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": format!("Model '{}' not found", req.id)})),
                )
                    .into_response();
            }
        };

        if let Some(mf) = req.model_file {
            entry.model_file = mf;
        }
        if req.clear_engram_table {
            entry.engram_table_file = None;
        } else if let Some(et) = req.engram_table_file {
            entry.engram_table_file = Some(et);
        }
        if let Some(ns) = req.ngram_storage {
            entry.ngram_storage = ns;
        }
        if let Some(ctx) = req.ctx_size {
            entry.ctx_size = ctx.max(512);
        }
        if let Some(kv) = req.kv_cache_type {
            entry.kv_cache_type = Some(kv);
        }
        if let Some(offload) = req.kv_offload_ram {
            entry.kv_offload_ram = offload;
        }
        if let Some(ngl) = req.n_gpu_layers {
            entry.n_gpu_layers = ngl;
        }
        if let Some(eng) = req.engine {
            entry.engine = Some(eng);
        }
        if let Some(effort) = req.reasoning_effort {
            let trimmed = effort.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
                entry.reasoning_effort = None;
            } else {
                entry.reasoning_effort = Some(normalize_effort_for_model(&req.id, trimmed));
            }
        }
        if let Some(loops) = req.loop_count {
            if loops == 0 {
                entry.loop_count = None;
            } else {
                entry.loop_count = Some(loops.clamp(1, 8));
            }
        }
        if req.clear_extra_args {
            entry.extra_args.clear();
        }
        if let Some(args) = req.extra_args {
            entry.extra_args = args;
        }
        if let Some(rem) = req.remove_args {
            for r in rem {
                entry.extra_args.retain(|a| a != &r);
            }
        }
        if let Some(add) = req.add_args {
            entry.extra_args.extend(add);
        }
        if req.clear_lora_adapters {
            entry.lora_adapters.clear();
        }
        if let Some(loras) = req.lora_adapters {
            entry.lora_adapters = loras;
        }
        entry.confirmed = true;

        cfg.models.insert(entry.id.clone(), entry.clone());
        let _unused = cfg.save();
        entry
    };

    let target_cat = {
        let cfg_eng = state.config.read().engine;
        updated_model.engine.unwrap_or(cfg_eng).category()
    };
    let slot_state = state.supervisor.state_for(target_cat);
    let should_reload = req.reload
        || (needs_engine_reload
            && slot_state.model_id.as_deref() == Some(updated_model.id.as_str()));

    let mut reload_error: Option<String> = None;
    let mut reloaded = false;
    if should_reload && (slot_state.running || req.reload) {
        let cfg = state.config.read().clone();
        if let Err(e) = state.supervisor.start_model(&cfg, &updated_model).await {
            reload_error = Some(e.to_string());
        } else if req.wait_healthy {
            if let Err(e) = state
                .supervisor
                .wait_until_healthy_for(target_cat, 120)
                .await
            {
                reload_error = Some(e.to_string());
            } else {
                reloaded = true;
            }
        } else {
            reloaded = true;
        }
    }

    Json(json!({
        "saved": true,
        "threads": state.config.read().threads,
        "model": updated_model,
        "reloaded": reloaded,
        "reload_error": reload_error,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub(crate) struct SwitchModelRequest {
    pub id: String,
    pub engine: Option<EngineKind>,
    #[serde(default)]
    pub wait_healthy: bool,
}

#[derive(Debug, Default, Deserialize)]
struct ErrorsQuery {
    limit: Option<usize>,
}

async fn handle_cobalt_errors(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ErrorsQuery>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let limit = q.limit.unwrap_or(200).clamp(1, 1000);
    let errors = crate::logger::read_recent_errors(limit);
    Json(json!({
        "log_path": crate::logger::error_log_path().display().to_string(),
        "retention_days": crate::logger::ERROR_RETENTION_SECS / 86_400,
        "count": errors.len(),
        "errors": errors,
    }))
    .into_response()
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler for model discovery, calibration, and engine switch"
)]
async fn handle_cobalt_switch(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
    Json(req): Json<SwitchModelRequest>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }

    let (launch_cfg, model_cfg, target_cat) = {
        let mut cfg = state.config.write();
        let discovered = discover_models_for_home_category(&cfg, home_category_for_slot(category));
        let found_opt = discovered
            .into_iter()
            .find(|m| m.id == req.id || m.id.eq_ignore_ascii_case(&req.id));
        let (mut model_cfg, size_bytes, found_path) = if let Some(found) = found_opt {
            let p = found.path.clone();
            (found.config, Some(found.size_bytes), Some(p))
        } else if let Some(saved) = cfg
            .models
            .get(&req.id)
            .filter(|m| m.model_file.exists())
            .cloned()
        {
            let p = saved.model_file.clone();
            (saved, None, Some(p))
        } else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("Model '{}' not found in category '{}'", req.id, category.as_str())})),
            )
                .into_response();
        };
        let target_engine = req
            .engine
            .or_else(|| cfg.models.get(&model_cfg.id).and_then(|m| m.engine))
            .or(model_cfg.engine)
            .or_else(|| {
                if category == EngineCategory::Llm {
                    let hw = load_or_scan_hardware();
                    let det = detect_engines(&cfg);
                    let path_ref = found_path.as_deref().unwrap_or(model_cfg.model_file.as_path());
                    recommended_engines_for_model(
                        &hw,
                        &model_cfg.id,
                        path_ref,
                        size_bytes.unwrap_or(0),
                        &det,
                    )
                    .into_iter()
                    .next()
                    .map(|o| o.engine)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| default_engine_for_category(&cfg, category));
        let target_cat = target_engine.category();
        model_cfg.engine = Some(target_engine);

        // Recalibrate context size for LLM models using the saved VRAM + RAM budget.
        if target_engine.is_llm() {
            let metrics = sample_metrics();
            let target_vram = cfg.target_vram_mib.or_else(|| {
                let prev_id = cfg.active_model.as_deref()?;
                let prev_ctx = cfg.models.get(prev_id).map_or(cfg.ctx_size, |m| m.ctx_size);
                let prev_est =
                    crate::memdb::estimate_context_memory(prev_ctx, Some(prev_id), None, &metrics);
                Some(prev_est.vram_total_est_mib)
            });
            if let Some(vram_budget) = target_vram {
                let ram_budget = cfg.target_ram_offload_mib;
                let (new_ctx, new_ram_offload) = crate::memdb::recalibrate_ctx_for_budget(
                    &model_cfg.id,
                    size_bytes,
                    vram_budget,
                    ram_budget,
                    &metrics,
                );
                model_cfg.ctx_size = new_ctx;
                model_cfg.kv_offload_ram = new_ram_offload;
                state.supervisor.push_log(format!(
                    "[cobalt-server] Recalibrated '{}' ctx_size={} (ram_offload={}) for budget {} MiB VRAM + {} MiB RAM",
                    model_cfg.id, new_ctx, new_ram_offload, vram_budget, ram_budget
                ));
            }
        }

        if cfg.engine.category() == target_cat {
            cfg.engine = target_engine;
            cfg.active_model = Some(model_cfg.id.clone());
        }
        cfg.models.insert(model_cfg.id.clone(), model_cfg.clone());
        let _unused = cfg.save();
        let launch_cfg = cfg.clone();
        drop(cfg);
        (launch_cfg, model_cfg, target_cat)
    };

    if let Err(e) = state.supervisor.start_model(&launch_cfg, &model_cfg).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response();
    }

    if req.wait_healthy {
        if let Err(e) = state
            .supervisor
            .wait_until_healthy_for(target_cat, 120)
            .await
        {
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(json!({"error": e.to_string()})),
            )
                .into_response();
        }
    }

    let pub_port = public_port_for(&launch_cfg, target_cat);
    Json(json!({
        "switched": true,
        "category": target_cat.as_str(),
        "port": pub_port,
        "backend_port": target_cat.internal_backend_port(),
        "pid": state.supervisor.pid_for(target_cat),
        "model": model_cfg,
    }))
    .into_response()
}

#[derive(Debug, Default, Deserialize)]
struct StopRequest {
    category: Option<String>,
}

async fn handle_cobalt_stop(
    State(state): State<Arc<AppState>>,
    Extension(category): Extension<EngineCategory>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let req: StopRequest = if body.is_empty() {
        StopRequest::default()
    } else {
        serde_json::from_slice(&body).unwrap_or_default()
    };
    if let Some(ref cat_str) = req.category {
        if cat_str.trim().eq_ignore_ascii_case("all") {
            state.supervisor.stop_all().await;
            return Json(json!({ "stopped": true, "category": "ALL" })).into_response();
        }
        if let Some(cat) = EngineCategory::from_str_loose(cat_str) {
            state.supervisor.stop_category(cat).await;
            return Json(json!({ "stopped": true, "category": cat.as_str() })).into_response();
        }
    }
    state.supervisor.stop_category(category).await;
    Json(json!({ "stopped": true, "category": category.as_str() })).into_response()
}

#[derive(Debug, Serialize)]
struct LogsResponse {
    logs: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct LogsQuery {
    lines: Option<usize>,
}

async fn handle_cobalt_logs(
    State(state): State<Arc<AppState>>,
    Query(q): Query<LogsQuery>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let n = q.lines.unwrap_or(100).clamp(1, 500);
    Json(LogsResponse {
        logs: state.supervisor.recent_logs(n),
    })
    .into_response()
}

/// Proxy multipart/audio transcription requests to whisper.cpp (`/inference`) or audio.cpp (`/v1/audio/transcriptions`).
async fn handle_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let (running, active_engine) = {
        let st = state.supervisor.state_for(EngineCategory::Stt);
        (st.running, st.engine)
    };
    let (url, target_label) = if running {
        let endpoint = if active_engine == EngineKind::AudioCpp {
            "/v1/audio/transcriptions"
        } else {
            "/inference"
        };
        (
            format!(
                "{}{}",
                state.supervisor.backend_base_url_for(EngineCategory::Stt),
                endpoint
            ),
            active_engine.as_str(),
        )
    } else if crate::addons::is_whisper_addon_running() {
        (
            format!(
                "http://127.0.0.1:{}/inference",
                crate::addons::WHISPER_ADDON_INTERNAL_PORT
            ),
            "whisper-addon",
        )
    } else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "No STT engine is currently running on Cobalt Server (:8081). Start STT or run `cobalt-server -a whisper -start`."})),
        )
            .into_response();
    };
    let _ = target_label;
    let mut req = state.http_client.post(&url).body(body);
    if let Some(ct) = headers.get("content-type").and_then(|v| v.to_str().ok()) {
        req = req.header("content-type", ct);
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", ct)], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("STT proxy error: {}", e)})),
        )
            .into_response(),
    }
}

const AUDIO_CPP_QWEN3_SPEAKERS: &[&str] = &[
    "ryan", "vivian", "serena", "aiden", "dylan", "eric", "ono_anna", "sohee", "uncle_fu",
];

/// List `*.wav` stems (sorted) from Cobalt's voice-emulation folder.
pub(crate) fn list_voice_wav_stems(voices_dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(voices_dir) {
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

/// Resolve a client-supplied `voice_ref` (which may be a CHIM path from another host)
/// to a readable local WAV in Cobalt's voice library.
pub(crate) fn resolve_local_voice_wav(voices_dir: &Path, raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let fname = direct
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    let lower = fname.trim().to_ascii_lowercase();
    let stem = lower.strip_suffix(".wav").unwrap_or(&lower).trim();
    if stem.is_empty() {
        return None;
    }
    let Ok(rd) = std::fs::read_dir(voices_dir) else {
        return None;
    };
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
        {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                files.push((name.to_ascii_lowercase(), p));
            }
        }
    }
    let find_stem = |want: &str| -> Option<PathBuf> {
        let want_file = format!("{want}.wav");
        files.iter().find_map(|(fname_lc, p)| {
            if fname_lc == &want_file {
                Some(p.clone())
            } else {
                let s = fname_lc.strip_suffix(".wav").unwrap_or(fname_lc);
                (s == want).then(|| p.clone())
            }
        })
    };
    if let Some(p) = find_stem(stem) {
        return Some(p);
    }
    // CHIM's narrator voice is not part of the Skyrim voicetype pack; map it to Cobalt's
    // built-in male narrator clip when available.
    if matches!(stem, "thenarrator" | "the_narrator" | "narrator") {
        for cand in ["en_man", "malenord", "thenarrator"] {
            if let Some(p) = find_stem(cand) {
                return Some(p);
            }
        }
    }
    None
}

fn preferred_default_voice_stem(wavs: &[String]) -> Option<String> {
    for cand in ["en_man", "malenord", "belinda"] {
        if let Some(found) = wavs.iter().find(|w| w.eq_ignore_ascii_case(cand)) {
            return Some(found.clone());
        }
    }
    if wavs.is_empty() {
        None
    } else {
        Some(wavs[0].clone())
    }
}

/// Normalize an `OpenAI` `/v1/audio/speech` payload for an `audio.cpp` backend:
/// force the active model id (so CHIM's `pocket-tts` alias works), normalize `Qwen3`
/// language names, rewrite cross-host `voice_ref` paths into the local voice folder,
/// fall back cleanly when a referenced voice is absent, and resolve placeholders.
#[expect(
    clippy::too_many_lines,
    reason = "cohesive OpenAI-to-audio.cpp speech payload normalizer"
)]
pub(crate) fn normalize_audio_cpp_speech_body(
    body: &mut Value,
    active_model_id: &str,
    voices_dir: &Path,
) -> Option<String> {
    let obj = body.as_object_mut()?;
    let model_id_str = active_model_id.to_string();
    if !model_id_str.trim().is_empty() {
        // Cobalt is the single terminal for this backend: accept any client model alias.
        obj.insert("model".to_string(), json!(model_id_str));
    }
    // Strip Higgs-only parameters that audio.cpp does not use.
    obj.remove("ras_win_len");
    obj.remove("scene_description");

    let mid_lower = model_id_str.to_ascii_lowercase();
    let is_qwen3 = mid_lower.contains("qwen3");
    let is_qwen3_custom = is_qwen3
        && (mid_lower.contains("customvoice")
            || mid_lower.contains("custom_voice")
            || mid_lower.contains("custom-voice"));
    let is_pocket = mid_lower.contains("pocket");

    if is_qwen3 {
        if let Some(lang) = obj
            .get("language")
            .and_then(|v| v.as_str())
            .map(str::to_ascii_lowercase)
        {
            let mapped = match lang.as_str() {
                "auto" => "Auto",
                "en" | "en-us" | "en-gb" => "english",
                "zh" | "zh-cn" | "zh-tw" => "chinese",
                "de" => "german",
                "ko" => "korean",
                "es" => "spanish",
                "fr" => "french",
                "ja" => "japanese",
                "it" => "italian",
                "pt" => "portuguese",
                "ru" => "russian",
                other => other,
            };
            obj.insert("language".to_string(), json!(mapped));
        }
    }

    let mut warnings: Vec<String> = Vec::new();
    let mut keep_voice_ref = false;
    if let Some(vr) = obj.get("voice_ref").cloned() {
        match vr {
            Value::String(raw) => {
                if let Some(local) = resolve_local_voice_wav(voices_dir, &raw) {
                    let path_str = local.display().to_string();
                    obj.insert("voice_ref".to_string(), json!(path_str));
                    // audio.cpp treats explicit voice_ref as the sole voice source; PocketTTS
                    // rejects a combined preset/clone selection.
                    obj.remove("voice");
                    keep_voice_ref = true;
                } else {
                    obj.remove("voice_ref");
                    warnings.push(format!(
                        "voice_ref '{raw}' not found on Cobalt; using fallback voice"
                    ));
                }
            }
            Value::Object(mut map) => {
                if map.get("type").and_then(Value::as_str) == Some("path") {
                    if let Some(raw) = map.get("path").and_then(Value::as_str).map(str::to_string) {
                        if let Some(local) = resolve_local_voice_wav(voices_dir, &raw) {
                            map.insert("path".to_string(), json!(local.display().to_string()));
                            obj.insert("voice_ref".to_string(), Value::Object(map));
                            obj.remove("voice");
                            keep_voice_ref = true;
                        } else {
                            obj.remove("voice_ref");
                            warnings.push(format!(
                                "voice_ref '{raw}' not found on Cobalt; using fallback voice"
                            ));
                        }
                    }
                } else {
                    // base64 or malformed object: leave for audio.cpp to validate.
                    keep_voice_ref = true;
                    obj.remove("voice");
                }
            }
            other => {
                if !other.is_null() {
                    keep_voice_ref = true;
                    obj.remove("voice");
                }
            }
        }
    }

    if !keep_voice_ref {
        let raw_voice = obj
            .get("voice")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let raw_lower = raw_voice.to_ascii_lowercase();
        let is_placeholder = raw_lower.is_empty() || raw_lower == "none" || raw_lower == "random";
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() as usize);

        let resolved_voice: Option<String> = if is_qwen3_custom {
            if is_placeholder || !AUDIO_CPP_QWEN3_SPEAKERS.iter().any(|s| *s == raw_lower) {
                let pick = if raw_lower == "random" {
                    AUDIO_CPP_QWEN3_SPEAKERS[nanos % AUDIO_CPP_QWEN3_SPEAKERS.len()]
                } else {
                    "ryan"
                };
                Some(pick.to_string())
            } else {
                Some(raw_lower)
            }
        } else if is_placeholder {
            let wavs = list_voice_wav_stems(voices_dir);
            if !wavs.is_empty() {
                if raw_lower == "random" {
                    Some(wavs[nanos % wavs.len()].clone())
                } else {
                    preferred_default_voice_stem(&wavs)
                }
            } else if is_pocket {
                Some("alba".to_string())
            } else {
                None
            }
        } else {
            Some(raw_voice)
        };

        if let Some(v) = resolved_voice {
            obj.insert("voice".to_string(), json!(v));
            // Auto-attach matching `<voice>.txt` as `reference_text` when cloning from voices_dir
            // (required by Qwen3-TTS Base ICL voice cloning).
            let has_ref_text = obj
                .get("reference_text")
                .and_then(|x| x.as_str())
                .is_some_and(|s| !s.trim().is_empty());
            if !has_ref_text && !is_qwen3_custom {
                let txt_path = voices_dir.join(format!("{v}.txt"));
                if let Ok(txt) = std::fs::read_to_string(&txt_path) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() {
                        obj.insert("reference_text".to_string(), json!(trimmed));
                    }
                }
            }
        }
    }

    // Qwen3-TTS Base defaults to ICL voice-cloning mode, which fails without reference_text.
    // Most voice library clips lack a matching .txt transcript, so fall back to speaker-embedding
    // cloning (x_vector_only_mode=true) unless reference_text or x_vector_only_mode is set.
    if is_qwen3 && !is_qwen3_custom {
        let has_ref_text = obj
            .get("reference_text")
            .and_then(|x| x.as_str())
            .is_some_and(|s| !s.trim().is_empty())
            || obj
                .get("options")
                .and_then(|o| o.get("reference_text"))
                .and_then(|x| x.as_str())
                .is_some_and(|s| !s.trim().is_empty());
        if !has_ref_text {
            let needs_obj = !matches!(obj.get("options"), Some(Value::Object(_)));
            if needs_obj {
                obj.insert("options".to_string(), json!({}));
            }
            if let Some(Value::Object(opts)) = obj.get_mut("options") {
                if !opts.contains_key("x_vector_only_mode") {
                    opts.insert("x_vector_only_mode".to_string(), json!(true));
                }
            }
        }
    }

    if warnings.is_empty() {
        None
    } else {
        Some(warnings.join("; "))
    }
}

/// OpenAI-compatible `/v1/audio/speech` -> audio.cpp, Higgs Audio v2 (full flags), or XTTS (`/tts_to_audio/`).
#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler normalizing and proxying /v1/audio/speech across TTS backends"
)]
async fn handle_audio_speech(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let (running, active_engine, active_model_id) = {
        let st = state.supervisor.state_for(EngineCategory::Tts);
        (st.running, st.engine, st.model_id)
    };
    if !running {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "No TTS engine is currently running on Cobalt Server (:8082)"})),
        )
            .into_response();
    }

    if active_engine == EngineKind::Higgs || active_engine == EngineKind::AudioCpp {
        if active_engine == EngineKind::AudioCpp {
            let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
            let model_id_str = active_model_id.clone().unwrap_or_default();
            if let Some(warn) =
                normalize_audio_cpp_speech_body(&mut body, &model_id_str, &voices_dir)
            {
                crate::logger::record_error(
                    "proxy/audio_speech",
                    "WARN",
                    Some(active_engine.as_str()),
                    active_model_id.as_deref(),
                    None,
                    &warn,
                    None,
                );
            }
        }
        let engine_label = if active_engine == EngineKind::AudioCpp {
            "audio.cpp"
        } else {
            "Higgs Audio v2"
        };
        let resolved_voice_hdr = body
            .get("voice")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let url = format!(
            "{}/v1/audio/speech",
            state.supervisor.backend_base_url_for(EngineCategory::Tts)
        );
        let send_speech = |payload: &Value| state.http_client.post(&url).json(payload).send();
        let first_res = send_speech(&body).await;
        let resp = match first_res {
            Ok(r) => r,
            Err(e) => {
                crate::logger::record_error(
                    "proxy/audio_speech",
                    "ERROR",
                    Some(active_engine.as_str()),
                    active_model_id.as_deref(),
                    Some(502),
                    &format!("{engine_label} proxy error: {e}"),
                    None,
                );
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("{} proxy error: {}", engine_label, e)})),
                )
                    .into_response();
            }
        };

        let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
        let ct = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("audio/wav")
            .to_string();
        let voice_hdr = resp
            .headers()
            .get("x-higgs-voice")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let dur_hdr = resp
            .headers()
            .get("x-higgs-duration-sec")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();

        // Stream SSE responses through without buffering for external streaming clients.
        if status.is_success() && ct.to_ascii_lowercase().contains("text/event-stream") {
            let mut out_headers = HeaderMap::new();
            if let Ok(v) = ct.parse() {
                out_headers.insert("content-type", v);
            }
            if !resolved_voice_hdr.is_empty() {
                if let Ok(v) = resolved_voice_hdr.parse() {
                    out_headers.insert("x-cobalt-voice", v);
                }
            }
            let stream = resp
                .bytes_stream()
                .map(|res| res.map_err(std::io::Error::other));
            return (status, out_headers, Body::from_stream(stream)).into_response();
        }

        let mut bytes = resp.bytes().await.unwrap_or_default();
        let mut final_status = status;
        let mut final_ct = ct;

        // If an offline-only audio.cpp model rejected stream=true, retry once with stream=false.
        if active_engine == EngineKind::AudioCpp
            && !final_status.is_success()
            && body.get("stream").and_then(Value::as_bool) == Some(true)
        {
            let err_s = String::from_utf8_lossy(&bytes);
            if err_s.contains("mode=streaming") {
                crate::logger::record_error(
                    "proxy/audio_speech",
                    "WARN",
                    Some(active_engine.as_str()),
                    active_model_id.as_deref(),
                    Some(final_status.as_u16()),
                    "Model does not support mode=streaming; retrying with stream=false",
                    Some(&err_s),
                );
                let mut retry_body = body.clone();
                if let Some(obj) = retry_body.as_object_mut() {
                    obj.insert("stream".to_string(), json!(false));
                }
                if let Ok(r2) = send_speech(&retry_body).await {
                    final_status =
                        StatusCode::from_u16(r2.status().as_u16()).unwrap_or(StatusCode::OK);
                    final_ct = r2
                        .headers()
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("audio/wav")
                        .to_string();
                    bytes = r2.bytes().await.unwrap_or_default();
                }
            }
        }

        if !final_status.is_success() {
            let err_s = String::from_utf8_lossy(&bytes);
            crate::logger::record_error(
                "proxy/audio_speech",
                "ERROR",
                Some(active_engine.as_str()),
                active_model_id.as_deref(),
                Some(final_status.as_u16()),
                &format!("{} returned HTTP {}", engine_label, final_status.as_u16()),
                Some(&err_s),
            );
        }

        let mut out_headers = HeaderMap::new();
        if let Ok(v) = final_ct.parse() {
            out_headers.insert("content-type", v);
        }
        if !voice_hdr.is_empty() {
            if let Ok(v) = voice_hdr.parse() {
                out_headers.insert("x-higgs-voice", v);
            }
        }
        if !resolved_voice_hdr.is_empty() {
            if let Ok(v) = resolved_voice_hdr.parse() {
                out_headers.insert("x-cobalt-voice", v);
            }
        }
        if !dur_hdr.is_empty() {
            if let Ok(v) = dur_hdr.parse() {
                out_headers.insert("x-higgs-duration-sec", v);
            }
        }
        return (final_status, out_headers, bytes).into_response();
    }

    let text = body
        .get("input")
        .or_else(|| body.get("text"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let speaker = body
        .get("voice")
        .or_else(|| body.get("speaker_wav"))
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let language = body
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap_or("en");
    let xtts_payload = json!({
        "text": text,
        "speaker_wav": speaker,
        "language": language,
    });
    let url = format!(
        "{}/tts_to_audio/",
        state.supervisor.backend_base_url_for(EngineCategory::Tts)
    );
    match state
        .http_client
        .post(&url)
        .json(&xtts_payload)
        .send()
        .await
    {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("audio/wav")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", ct)], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("XTTS proxy error: {}", e)})),
        )
            .into_response(),
    }
}

async fn handle_audio_voices_get(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    if state.supervisor.state_for(EngineCategory::Tts).running {
        let url = format!(
            "{}/v1/audio/voices",
            state.supervisor.backend_base_url_for(EngineCategory::Tts)
        );
        if let Ok(resp) = state.http_client.get(&url).send().await {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let body = resp.bytes().await.unwrap_or_default();
            return (status, [("content-type", "application/json")], body).into_response();
        }
    }
    // Fallback: scan ~/cobalt-server/voices locally even when idle
    let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
    let mut list = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    list.push(json!({ "name": stem, "path": p.display().to_string() }));
                }
            }
        }
    }
    Json(json!({ "voices_dir": voices_dir.display().to_string(), "presets": ["random", "none"], "voices": list })).into_response()
}

async fn handle_audio_voices_post(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let url = format!(
        "{}/v1/audio/voices",
        state.supervisor.backend_base_url_for(EngineCategory::Tts)
    );
    let mut req = state.http_client.post(&url).body(body);
    if let Some(ct) = headers.get("content-type").and_then(|v| v.to_str().ok()) {
        req = req.header("content-type", ct);
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", "application/json")], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("Voice upload proxy error: {}", e)})),
        )
            .into_response(),
    }
}

async fn handle_audio_voices_delete(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let url = format!(
        "{}/v1/audio/voices/{}",
        state.supervisor.backend_base_url_for(EngineCategory::Tts),
        name
    );
    match state.http_client.delete(&url).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", "application/json")], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("Voice delete proxy error: {}", e)})),
        )
            .into_response(),
    }
}

async fn handle_audio_settings(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let url = format!(
        "{}/v1/audio/settings",
        state.supervisor.backend_base_url_for(EngineCategory::Tts)
    );
    match state.http_client.get(&url).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", "application/json")], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("Settings proxy error: {}", e)})),
        )
            .into_response(),
    }
}

/// Direct pass-through to XTTS `/tts_to_audio/`.
async fn handle_xtts_passthrough(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    if !state.supervisor.state_for(EngineCategory::Tts).running {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "No TTS engine is currently running on Cobalt Server (:8082)"})),
        )
            .into_response();
    }
    let url = format!(
        "{}/tts_to_audio/",
        state.supervisor.backend_base_url_for(EngineCategory::Tts)
    );
    let mut req = state.http_client.post(&url).body(body);
    if let Some(ct) = headers.get("content-type").and_then(|v| v.to_str().ok()) {
        req = req.header("content-type", ct);
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("audio/wav")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [("content-type", ct)], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": format!("XTTS proxy error: {}", e)})),
        )
            .into_response(),
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// OpenAI-compatible `POST /v1/images/generations` endpoint on `:8083` supporting
/// `ComfyUI`, Stable Diffusion `WebUI` Forge, and stable-diffusion.cpp (`sd-server`).
#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler proxying /v1/images/generations across image backends"
)]
async fn handle_images_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !state.check_auth(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "Unauthorized"})),
        )
            .into_response();
    }
    let st = state.supervisor.state_for(EngineCategory::Image);
    if !st.running {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "No Image Generation engine is currently running on Cobalt Server (:8083)"})),
        )
            .into_response();
    }

    let prompt = body
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if prompt.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Missing non-empty 'prompt' field"})),
        )
            .into_response();
    }
    let neg_prompt = body
        .get("negative_prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("blurry, low quality, distorted")
        .to_string();

    let (mut width, mut height) = (512u32, 512u32);
    if let Some(sz) = body.get("size").and_then(|v| v.as_str()) {
        if let Some((w_s, h_s)) = sz.split_once('x').or_else(|| sz.split_once('X')) {
            if let (Ok(w), Ok(h)) = (w_s.trim().parse::<u32>(), h_s.trim().parse::<u32>()) {
                width = w.clamp(64, 2048);
                height = h.clamp(64, 2048);
            }
        }
    }
    if let Some(w) = body.get("width").and_then(Value::as_u64) {
        width = u32::try_from(w.clamp(64, 2048)).unwrap_or(2048);
    }
    if let Some(h) = body.get("height").and_then(Value::as_u64) {
        height = u32::try_from(h.clamp(64, 2048)).unwrap_or(2048);
    }
    let steps = body
        .get("steps")
        .and_then(Value::as_u64)
        .unwrap_or(20)
        .clamp(1, 100) as u32;
    let cfg_scale = body
        .get("cfg_scale")
        .and_then(Value::as_f64)
        .unwrap_or(7.0)
        .clamp(1.0, 20.0);
    let seed: u64 = body
        .get("seed")
        .and_then(Value::as_i64)
        .and_then(|s| u64::try_from(s).ok())
        .unwrap_or_else(|| {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| u64::from(d.subsec_nanos()));
            nanos % 2_147_483_647
        });

    let base = state.supervisor.backend_base_url_for(EngineCategory::Image);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let img_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .unwrap_or_else(|_| state.http_client.clone());

    match st.engine {
        EngineKind::SdCpp => {
            let mut payload = body.clone();
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("size".to_string())
                    .or_insert_with(|| json!(format!("{}x{}", width, height)));
                obj.entry("response_format".to_string())
                    .or_insert_with(|| json!("b64_json"));
            }
            let url = format!("{base}/v1/images/generations");
            match img_client.post(&url).json(&payload).send().await {
                Ok(resp) => {
                    let status =
                        StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
                    let bytes = resp.bytes().await.unwrap_or_default();
                    (status, [("content-type", "application/json")], bytes).into_response()
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("stable-diffusion.cpp proxy error: {}", e)})),
                )
                    .into_response(),
            }
        }
        EngineKind::Forge => {
            let payload = json!({
                "prompt": prompt,
                "negative_prompt": neg_prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "seed": seed,
            });
            let url = format!("{base}/sdapi/v1/txt2img");
            match img_client.post(&url).json(&payload).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                    if let Some(b64) = v
                        .pointer("/images/0")
                        .and_then(|x| x.as_str())
                        .map(|s| s.split(',').next_back().unwrap_or(s).to_string())
                    {
                        Json(json!({
                            "created": created,
                            "engine": "forge",
                            "model": st.model_id,
                            "data": [{ "b64_json": b64 }]
                        }))
                        .into_response()
                    } else {
                        (
                            StatusCode::BAD_GATEWAY,
                            Json(json!({"error": "Forge returned no image data", "raw": v})),
                        )
                            .into_response()
                    }
                }
                Ok(resp) => {
                    let code = StatusCode::from_u16(resp.status().as_u16())
                        .unwrap_or(StatusCode::BAD_GATEWAY);
                    let txt = resp.text().await.unwrap_or_default();
                    (code, Json(json!({"error": format!("Forge error: {}", txt)}))).into_response()
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("Forge proxy error: {}", e)})),
                )
                    .into_response(),
            }
        }
        EngineKind::ComfyUi => {
            // Resolve checkpoint/UNet filename as known by ComfyUI.
            let ckpt_name = st
                .model_file
                .as_deref()
                .and_then(|p| Path::new(p).file_name())
                .map(|s| s.to_string_lossy().to_string())
                .or_else(|| st.model_id.clone())
                .unwrap_or_default();

            let is_gguf_model = ckpt_name.to_ascii_lowercase().ends_with(".gguf");

            let workflow = if is_gguf_model {
                // Scan ~/cobalt-server/models/image (+ clip/ & vae/ subfolders) for companion CLIP & VAE files.
                let img_root = crate::config::home_dir().join("cobalt-server/models/image");
                let scan_files = |sub: &str| -> Vec<String> {
                    let mut out = Vec::new();
                    for dir in [img_root.join(sub), img_root.clone()] {
                        if let Ok(rd) = std::fs::read_dir(&dir) {
                            for e in rd.flatten() {
                                let p = e.path();
                                if p.is_file() {
                                    if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                                        let lo = n.to_ascii_lowercase();
                                        if lo.ends_with(".safetensors") || Path::new(&lo)
                                            .extension()
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) || Path::new(&lo)
                                            .extension()
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("pt")) {
                                            out.push(n.to_string());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out
                };
                let clip_files = scan_files("clip");
                let vae_files = scan_files("vae");
                let find_like = |list: &[String], needles: &[&str]| -> Option<String> {
                    list.iter()
                        .find(|n| {
                            let lo = n.to_ascii_lowercase();
                            lo != ckpt_name.to_ascii_lowercase()
                                && needles.iter().any(|k| lo.contains(k))
                        })
                        .cloned()
                };
                let vae_name = find_like(&vae_files, &["ae.safetensors", "vae"]);
                let t5_name = find_like(&clip_files, &["t5xxl", "t5_"]);
                let clip_l_name = find_like(&clip_files, &["clip_l", "clip-l", "clip_g", "qwen", "umt5"]);

                let Some(vae_name) = vae_name else {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": format!(
                                "GGUF model '{}' requires a companion VAE (e.g. ae.safetensors) and CLIP/T5 encoder in ~/cobalt-server/models/image/ (or clip/ & vae/ subfolders).",
                                ckpt_name
                            )
                        })),
                    )
                        .into_response();
                };

                let is_flux = ckpt_name.to_ascii_lowercase().contains("flux");
                let clip_node = match (clip_l_name, t5_name) {
                    (Some(c1), Some(c2)) => json!({
                        "class_type": "DualCLIPLoaderGGUF",
                        "inputs": {
                            "clip_name1": c1,
                            "clip_name2": c2,
                            "type": if is_flux { "flux" } else { "sdxl" }
                        }
                    }),
                    (Some(c1), None) | (None, Some(c1)) => json!({
                        "class_type": "CLIPLoaderGGUF",
                        "inputs": {
                            "clip_name": c1,
                            "type": if is_flux { "flux" } else { "stable_diffusion" }
                        }
                    }),
                    (None, None) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({
                                "error": format!(
                                    "GGUF model '{}' requires a CLIP/T5 text encoder (e.g. clip_l.safetensors + t5xxl_fp8_e4m3fn.safetensors or t5xxl-Q4_K_M.gguf) in ~/cobalt-server/models/image/clip/.",
                                    ckpt_name
                                )
                            })),
                        )
                            .into_response();
                    }
                };

                json!({
                    "prompt": {
                        "3": {
                            "class_type": "KSampler",
                            "inputs": {
                                "seed": seed,
                                "steps": steps,
                                "cfg": if is_flux { 1.0 } else { cfg_scale },
                                "sampler_name": "euler",
                                "scheduler": if is_flux { "simple" } else { "normal" },
                                "denoise": 1.0,
                                "model": ["4", 0],
                                "positive": ["6", 0],
                                "negative": ["7", 0],
                                "latent_image": ["5", 0]
                            }
                        },
                        "4": {
                            "class_type": "UnetLoaderGGUF",
                            "inputs": { "unet_name": ckpt_name }
                        },
                        "10": clip_node,
                        "11": {
                            "class_type": "VAELoader",
                            "inputs": { "vae_name": vae_name }
                        },
                        "5": {
                            "class_type": "EmptyLatentImage",
                            "inputs": { "width": width, "height": height, "batch_size": 1 }
                        },
                        "6": {
                            "class_type": "CLIPTextEncode",
                            "inputs": { "text": prompt, "clip": ["10", 0] }
                        },
                        "7": {
                            "class_type": "CLIPTextEncode",
                            "inputs": { "text": if is_flux { String::new() } else { neg_prompt }, "clip": ["10", 0] }
                        },
                        "8": {
                            "class_type": "VAEDecode",
                            "inputs": { "samples": ["3", 0], "vae": ["11", 0] }
                        },
                        "9": {
                            "class_type": "SaveImage",
                            "inputs": { "filename_prefix": "cobalt", "images": ["8", 0] }
                        }
                    }
                })
            } else {
                json!({
                    "prompt": {
                        "3": {
                            "class_type": "KSampler",
                            "inputs": {
                                "seed": seed,
                                "steps": steps,
                                "cfg": cfg_scale,
                                "sampler_name": "euler",
                                "scheduler": "normal",
                                "denoise": 1.0,
                                "model": ["4", 0],
                                "positive": ["6", 0],
                                "negative": ["7", 0],
                                "latent_image": ["5", 0]
                            }
                        },
                        "4": {
                            "class_type": "CheckpointLoaderSimple",
                            "inputs": { "ckpt_name": ckpt_name }
                        },
                        "5": {
                            "class_type": "EmptyLatentImage",
                            "inputs": { "width": width, "height": height, "batch_size": 1 }
                        },
                        "6": {
                            "class_type": "CLIPTextEncode",
                            "inputs": { "text": prompt, "clip": ["4", 1] }
                        },
                        "7": {
                            "class_type": "CLIPTextEncode",
                            "inputs": { "text": neg_prompt, "clip": ["4", 1] }
                        },
                        "8": {
                            "class_type": "VAEDecode",
                            "inputs": { "samples": ["3", 0], "vae": ["4", 2] }
                        },
                        "9": {
                            "class_type": "SaveImage",
                            "inputs": { "filename_prefix": "cobalt", "images": ["8", 0] }
                        }
                    }
                })
            };

            let prompt_url = format!("{base}/prompt");
            let resp = match img_client.post(&prompt_url).json(&workflow).send().await {
                Ok(r) => r,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({"error": format!("ComfyUI /prompt error: {}", e)})),
                    )
                        .into_response();
                }
            };
            if !resp.status().is_success() {
                let txt = resp.text().await.unwrap_or_default();
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("ComfyUI rejected workflow: {}", txt)})),
                )
                    .into_response();
            }
            let queued: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            let Some(prompt_id) = queued.get("prompt_id").and_then(|v| v.as_str()) else {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": "ComfyUI returned no prompt_id", "raw": queued})),
                )
                    .into_response();
            };

            // Poll /history/<prompt_id> until image output appears (up to 240s).
            let hist_url = format!("{base}/history/{prompt_id}");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
            let mut img_ref: Option<(String, String, String)> = None;
            while std::time::Instant::now() < deadline {
                if let Ok(r) = img_client.get(&hist_url).send().await {
                    if let Ok(hv) = r.json::<Value>().await {
                        if let Some(entry) = hv.get(prompt_id) {
                            if let Some(status_str) =
                                entry.pointer("/status/status_str").and_then(|s| s.as_str())
                            {
                                if status_str == "error" {
                                    return (
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        Json(json!({"error": "ComfyUI execution error", "details": entry.get("status")})),
                                    )
                                        .into_response();
                                }
                            }
                            if let Some(imgs) =
                                entry.pointer("/outputs/9/images").and_then(|a| a.as_array())
                            {
                                if let Some(first) = imgs.first() {
                                    let fname = first
                                        .get("filename")
                                        .and_then(|s| s.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    let sub = first
                                        .get("subfolder")
                                        .and_then(|s| s.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    let kind = first
                                        .get("type")
                                        .and_then(|s| s.as_str())
                                        .unwrap_or("output")
                                        .to_string();
                                    if !fname.is_empty() {
                                        img_ref = Some((fname, sub, kind));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            }

            let Some((fname, sub, kind)) = img_ref else {
                return (
                    StatusCode::GATEWAY_TIMEOUT,
                    Json(json!({"error": "ComfyUI timed out waiting for generated image"})),
                )
                    .into_response();
            };

            let view_url = format!(
                "{base}/view?filename={fname}&subfolder={sub}&type={kind}"
            );
            match img_client.get(&view_url).send().await {
                Ok(r) if r.status().is_success() => {
                    let png_bytes = r.bytes().await.unwrap_or_default();
                    let _unused = tokio::fs::write("/tmp/cobalt-last-image.png", &png_bytes).await;
                    let b64 = encode_base64(&png_bytes);
                    Json(json!({
                        "created": created,
                        "engine": "comfyui",
                        "model": st.model_id,
                        "data": [{ "b64_json": b64 }]
                    }))
                    .into_response()
                }
                Ok(r) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("ComfyUI /view HTTP {}", r.status().as_u16())})),
                )
                    .into_response(),
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("ComfyUI /view error: {}", e)})),
                )
                    .into_response(),
            }
        }
        other => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("Engine '{}' does not support /v1/images/generations", other.as_str())})),
        )
            .into_response(),
    }
}
