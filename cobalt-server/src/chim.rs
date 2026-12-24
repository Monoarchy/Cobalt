//! CHIM (`HerikaServer`) addon — always-on `audio.cpp` TTS gateway on `:8086`.
//!
//! CHIM's `tts-pockettts.php` detects audio.cpp when the endpoint contains `:8086`
//! or `/v1/audio/speech`, and sends an OpenAI-style payload with `model: "pocket-tts"`,
//! `language: "en"`, and either `voice_ref` (a path from CHIM's own host) or a `PocketTTS`
//! preset `voice`. This addon runs a dedicated `audiocpp_server` child on loopback and
//! exposes a LAN-facing CHIM-compatible endpoint that rewrites cross-host `voice_ref`
//! paths into Cobalt's `~/cobalt-server/voices/` library.

use anyhow::{bail, Context, Result};
use axum::{
    extract::{Path as AxumPath, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;

use crate::config::{home_dir, CobaltServerConfig, EngineKind, SavedModelConfig};
use crate::engines::{build_audiocpp_command, resolve_audiocpp_bin};
use crate::session::{ensure_runtime_dir, is_pid_alive, kill_pid_graceful, runtime_dir};

pub(crate) const CHIM_ADDON_INTERNAL_PORT: u16 = 18086;

pub(crate) const EMBEDDED_CHIM_MANIFEST: &str = include_str!("../../cobalt-addons/chim/addon.json");
pub(crate) const EMBEDDED_CHIM_README: &str = include_str!("../../cobalt-addons/chim/README.md");
pub(crate) const EMBEDDED_CHIM_INSTALL_SCRIPT: &str =
    include_str!("../../cobalt-addons/chim/install-chim.sh");

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ChimAddonConfig {
    pub host: String,
    pub port: u16,
    pub tts_model: String,
    pub tts_voice: String,
    pub language: String,
    pub threads: u32,
    /// GPU index for the audio.cpp child (-1 = Auto: last GPU on multi-GPU hosts, like `WebChat`'s Voice pool).
    pub gpu_device: i32,
}

impl Default for ChimAddonConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8086,
            tts_model: "PocketTTS-English".to_string(),
            tts_voice: "en_man".to_string(),
            language: "en".to_string(),
            threads: 4,
            gpu_device: -1,
        }
    }
}

impl ChimAddonConfig {
    pub(crate) fn load() -> Self {
        let p = chim_config_path();
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(cfg) = toml::from_str::<Self>(&s) {
                return cfg;
            }
        }
        Self::default()
    }

    pub(crate) fn save(&self) -> Result<()> {
        let dir = crate::addons::addons_config_dir();
        std::fs::create_dir_all(&dir)?;
        let text = toml::to_string_pretty(self)?;
        std::fs::write(chim_config_path(), text)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "status DTO serialized directly to JSON UI"
)]
pub(crate) struct ChimAddonStatus {
    pub id: String,
    pub installed: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub child_pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub internal_port: u16,
    pub lan_ip: Option<String>,
    pub lan_hostname: Option<String>,
    pub base_url: String,
    pub endpoint_url: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub language: String,
    pub model_found: bool,
    pub model_path: Option<String>,
    pub audiocpp_bin_found: bool,
    pub voices_dir: String,
    pub voice_count: usize,
    pub last_error: Option<String>,
}

pub(crate) fn chim_config_path() -> PathBuf {
    crate::addons::addons_config_dir().join("chim.toml")
}
pub(crate) fn chim_pid_path() -> PathBuf {
    runtime_dir().join("addon-chim.pid")
}
pub(crate) fn chim_child_pid_path() -> PathBuf {
    runtime_dir().join("addon-chim-child.pid")
}
pub(crate) fn chim_error_path() -> PathBuf {
    runtime_dir().join("addon-chim.err")
}

pub(crate) fn voices_dir() -> PathBuf {
    home_dir().join("cobalt-server/voices")
}

fn read_live_pid(path: &Path) -> Option<u32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let pid: u32 = raw.trim().parse().ok()?;
    if is_pid_alive(pid) {
        Some(pid)
    } else {
        let _unused = std::fs::remove_file(path);
        None
    }
}

pub(crate) fn active_chim_addon_pid() -> Option<u32> {
    read_live_pid(&chim_pid_path())
}

pub(crate) fn is_chim_addon_running() -> bool {
    active_chim_addon_pid().is_some()
}

fn local_hostname() -> Option<String> {
    if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
        let t = h.trim();
        if !t.is_empty() {
            return Some(t.trim_end_matches(".local").to_string());
        }
    }
    std::env::var("HOSTNAME")
        .ok()
        .map(|s| s.trim().trim_end_matches(".local").to_string())
        .filter(|s| !s.is_empty())
}

fn local_lan_ip() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("192.168.0.1:80").ok()?;
    sock.local_addr().ok().map(|a| a.ip().to_string())
}

/// Resolve the configured CHIM TTS model to a launchable `SavedModelConfig`.
pub(crate) fn resolve_chim_model(
    server_cfg: &CobaltServerConfig,
    want: &str,
) -> Option<SavedModelConfig> {
    let installed = crate::webchat::list_installed_audiocpp_models();
    let want_trim = want.trim();
    let found = if want_trim.is_empty() {
        installed.iter().find(|m| {
            m.id.to_ascii_lowercase().contains("pocket")
                || m.family.eq_ignore_ascii_case("pocket_tts")
        })
    } else {
        installed
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(want_trim))
            .or_else(|| {
                installed.iter().find(|m| {
                    m.id.to_ascii_lowercase()
                        .contains(&want_trim.to_ascii_lowercase())
                })
            })
    }
    .or_else(|| installed.first())?;

    if let Some(saved) = server_cfg.models.get(&found.id) {
        if saved.model_file.exists() {
            return Some(saved.clone());
        }
    }
    Some(SavedModelConfig {
        id: found.id.clone(),
        model_file: PathBuf::from(&found.path),
        is_ngram_folder: false,
        engram_table_file: None,
        ngram_storage: crate::config::NgramStorageMode::default(),
        ctx_size: 524_288,
        kv_offload_ram: false,
        kv_cache_type: None,
        n_gpu_layers: "auto".to_string(),
        engine: Some(EngineKind::AudioCpp),
        extra_args: Vec::new(),
        reasoning_effort: None,
        loop_count: None,
        lora_adapters: Vec::new(),
        audio_cpu_only: false,
        audio_vram_limit_mib: None,
        audio_ram_limit_mib: None,
        confirmed: true,
    })
}

pub(crate) fn chim_addon_status(server_cfg: &CobaltServerConfig) -> ChimAddonStatus {
    let cfg = ChimAddonConfig::load();
    let pid = active_chim_addon_pid();
    let child_pid = read_live_pid(&chim_child_pid_path());
    let last_error = std::fs::read_to_string(chim_error_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let model = resolve_chim_model(server_cfg, &cfg.tts_model);
    let model_id = model
        .as_ref()
        .map_or_else(|| cfg.tts_model.clone(), |m| m.id.clone());
    let hostname = local_hostname();
    let lan_ip = local_lan_ip();
    let host_disp = if cfg.host == "0.0.0.0" {
        hostname.as_ref().map_or_else(
            || lan_ip.clone().unwrap_or_else(|| "127.0.0.1".to_string()),
            |h| format!("{h}.local"),
        )
    } else {
        cfg.host.clone()
    };
    let base_url = format!("http://{host_disp}:{}", cfg.port);
    let vdir = voices_dir();
    ChimAddonStatus {
        id: "chim".to_string(),
        installed: crate::addons::is_addon_installed("chim"),
        running: pid.is_some(),
        pid,
        child_pid,
        host: cfg.host.clone(),
        port: cfg.port,
        internal_port: CHIM_ADDON_INTERNAL_PORT,
        lan_ip,
        lan_hostname: hostname,
        endpoint_url: format!("{base_url}/v1/audio/speech"),
        base_url,
        tts_model: model_id,
        tts_voice: cfg.tts_voice,
        language: cfg.language,
        model_found: model.is_some(),
        model_path: model.map(|m| m.model_file.display().to_string()),
        audiocpp_bin_found: resolve_audiocpp_bin(server_cfg).is_some(),
        voices_dir: vdir.display().to_string(),
        voice_count: crate::proxy::list_voice_wav_stems(&vdir).len(),
        last_error,
    }
}

struct ChimProxyState {
    client: reqwest::Client,
    cfg: ChimAddonConfig,
    model_id: String,
    voices_dir: PathBuf,
}

fn pick_child_gpu(gpu_device: i32) -> Option<u32> {
    if gpu_device >= 0 {
        return u32::try_from(gpu_device).ok();
    }
    // Multi-GPU default: use the last GPU so GPU 0 stays wide open for the LLM
    // (matches WebChat's dedicated Voice VRAM pool placement).
    let metrics = crate::monitor::sample_metrics();
    if metrics.gpus.len() > 1 {
        return u32::try_from(metrics.gpus.len() - 1).ok();
    }
    None
}

async fn chim_health(State(st): State<Arc<ChimProxyState>>) -> Response {
    let alive = tokio::net::TcpStream::connect(("127.0.0.1", CHIM_ADDON_INTERNAL_PORT))
        .await
        .is_ok();
    let code = if alive {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "status": if alive { "ok" } else { "starting" },
            "server": "cobalt-server",
            "addon": "chim",
            "category": "TTS",
            "engine": "audiocpp",
            "model": st.model_id,
            "port": st.cfg.port,
            "endpoint": format!("http://0.0.0.0:{}/v1/audio/speech", st.cfg.port),
            "voices_dir": st.voices_dir.display().to_string(),
        })),
    )
        .into_response()
}

async fn chim_root(State(st): State<Arc<ChimProxyState>>) -> Json<Value> {
    Json(json!({
        "addon": "chim",
        "description": "CHIM / HerikaServer always-on audio.cpp TTS gateway",
        "endpoint_url": format!("http://0.0.0.0:{}/v1/audio/speech", st.cfg.port),
        "model": st.model_id,
        "model_aliases": ["pocket-tts"],
        "default_voice": st.cfg.tts_voice,
        "voices_dir": st.voices_dir.display().to_string(),
        "voices_list": "/chim/voices.txt",
        "install_script": "/chim/install-chim.sh",
    }))
}

async fn chim_models(State(st): State<Arc<ChimProxyState>>) -> Json<Value> {
    let mut data = vec![json!({
        "id": st.model_id,
        "object": "model",
        "owned_by": "cobalt-server",
        "category": "TTS",
        "addon": "chim"
    })];
    if !st.model_id.eq_ignore_ascii_case("pocket-tts") {
        data.push(json!({
            "id": "pocket-tts",
            "object": "model",
            "owned_by": "cobalt-server",
            "category": "TTS",
            "addon": "chim",
            "alias_for": st.model_id
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

async fn chim_voices(State(st): State<Arc<ChimProxyState>>) -> Json<Value> {
    let stems = crate::proxy::list_voice_wav_stems(&st.voices_dir);
    let voices: Vec<Value> = stems
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "path": st.voices_dir.join(format!("{name}.wav")).display().to_string()
            })
        })
        .collect();
    Json(json!({
        "voices_dir": st.voices_dir.display().to_string(),
        "presets": ["random", "none", "alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma"],
        "voices": voices,
    }))
}

async fn chim_voices_txt(State(st): State<Arc<ChimProxyState>>) -> Response {
    let mut names: Vec<String> = crate::proxy::list_voice_wav_stems(&st.voices_dir)
        .into_iter()
        .map(|s| format!("{s}.wav"))
        .collect();
    names.insert(0, "TheNarrator.wav".to_string());
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        names.join("\n") + "\n",
    )
        .into_response()
}

async fn chim_voice_file(
    State(st): State<Arc<ChimProxyState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let wanted = name.trim();
    if wanted.contains('/') || wanted.contains('\\') || wanted.contains("..") {
        return (StatusCode::BAD_REQUEST, "invalid voice name").into_response();
    }
    let stem = wanted.strip_suffix(".wav").unwrap_or(wanted);
    if stem.eq_ignore_ascii_case("TheNarrator") || stem.eq_ignore_ascii_case("narrator") {
        if let Some(p) = crate::proxy::resolve_local_voice_wav(&st.voices_dir, "TheNarrator.wav") {
            if let Ok(bytes) = tokio::fs::read(&p).await {
                return (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], bytes)
                    .into_response();
            }
        }
        return (StatusCode::NOT_FOUND, "voice not found").into_response();
    }
    if let Some(p) = crate::proxy::resolve_local_voice_wav(&st.voices_dir, &format!("{stem}.wav")) {
        if let Ok(bytes) = tokio::fs::read(&p).await {
            return (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], bytes).into_response();
        }
    }
    (StatusCode::NOT_FOUND, "voice not found").into_response()
}

async fn chim_install_script() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/x-shellscript; charset=utf-8")],
        EMBEDDED_CHIM_INSTALL_SCRIPT,
    )
        .into_response()
}

async fn chim_speech(
    State(st): State<Arc<ChimProxyState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    if let Some(obj) = body.as_object_mut() {
        let missing_ref = obj
            .get("voice_ref")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty());
        let missing_voice = obj
            .get("voice")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty());
        if missing_ref && missing_voice && !st.cfg.tts_voice.trim().is_empty() {
            obj.insert("voice".to_string(), json!(st.cfg.tts_voice.trim()));
        }
        if obj
            .get("language")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
        {
            obj.insert("language".to_string(), json!(st.cfg.language));
        }
    }
    let warn =
        crate::proxy::normalize_audio_cpp_speech_body(&mut body, &st.model_id, &st.voices_dir);
    if let Some(warn) = warn {
        crate::logger::record_error(
            "addon/chim",
            "WARN",
            Some("audiocpp"),
            Some(&st.model_id),
            None,
            &warn,
            None,
        );
    }
    let url = format!("http://127.0.0.1:{CHIM_ADDON_INTERNAL_PORT}/v1/audio/speech");
    let mut req = st.client.post(&url).json(&body);
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        req = req.header(header::AUTHORIZATION, auth);
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let ct = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("audio/wav")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [(header::CONTENT_TYPE, ct)], bytes).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("CHIM addon audio.cpp proxy error: {e}") })),
        )
            .into_response(),
    }
}

fn build_chim_router(state: Arc<ChimProxyState>) -> Router {
    Router::new()
        .route("/", get(chim_root))
        .route("/health", get(chim_health))
        .route("/v1/models", get(chim_models))
        .route("/v1/audio/voices", get(chim_voices))
        .route("/v1/audio/speech", post(chim_speech))
        .route("/tts", post(chim_speech))
        .route("/chim/voices.txt", get(chim_voices_txt))
        .route("/chim/voices/{name}", get(chim_voice_file))
        .route("/chim/install-chim.sh", get(chim_install_script))
        .layer(axum::extract::DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn wait_for_signal() {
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

/// Foreground daemon loop invoked by `cobalt-server --addon-daemon chim`.
pub(crate) async fn run_chim_addon_daemon(server_cfg: CobaltServerConfig) -> Result<()> {
    ensure_runtime_dir()?;
    std::fs::write(chim_pid_path(), format!("{}\n", std::process::id()))?;
    let res = run_chim_inner(server_cfg).await;
    if let Err(ref e) = res {
        let _unused = std::fs::write(chim_error_path(), format!("{e}"));
    }
    let _unused = std::fs::remove_file(chim_pid_path());
    let _unused = std::fs::remove_file(chim_child_pid_path());
    res
}

async fn run_chim_inner(server_cfg: CobaltServerConfig) -> Result<()> {
    let mut cfg = ChimAddonConfig::load();
    if cfg.threads == 0 {
        cfg.threads = server_cfg.threads.max(1);
    }
    let Some(model) = resolve_chim_model(&server_cfg, &cfg.tts_model) else {
        bail!(
            "No audio.cpp TTS model found in ~/cobalt-server/models/audiocpp/ (configured '{}')",
            cfg.tts_model
        );
    };
    let Some(bin) = resolve_audiocpp_bin(&server_cfg) else {
        bail!("audiocpp_server binary not found (install audio.cpp in Hardware & Install Engines)");
    };

    let mut launch_cfg = server_cfg.clone();
    launch_cfg.threads = cfg.threads.max(1);
    launch_cfg.models_dir = home_dir().join("cobalt-server/models/audiocpp");
    let mut logs = Vec::new();
    let mut cmd = build_audiocpp_command(
        &launch_cfg,
        &model,
        &bin,
        CHIM_ADDON_INTERNAL_PORT,
        &mut logs,
    );
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if let Some(gpu) = pick_child_gpu(cfg.gpu_device) {
        cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        cmd.env("CUDA_VISIBLE_DEVICES", gpu.to_string());
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn {} for CHIM addon", bin.display()))?;
    if let Some(cpid) = child.id() {
        let _unused = std::fs::write(chim_child_pid_path(), format!("{cpid}\n"));
    }

    let state = Arc::new(ChimProxyState {
        client: reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new()),
        cfg: cfg.clone(),
        model_id: model.id.clone(),
        voices_dir: voices_dir(),
    });
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Failed to bind CHIM addon on {bind_addr}"))?;
    let app = build_chim_router(state);
    let mut server_task = tokio::spawn(async move { axum::serve(listener, app).await });

    tokio::select! {
        () = wait_for_signal() => {},
        res = &mut server_task => {
            match res {
                Ok(Ok(())) => {},
                Ok(Err(e)) => {
                    let _unused = child.kill().await;
                    return Err(anyhow::anyhow!("CHIM addon HTTP server error: {e}"));
                }
                Err(e) => {
                    let _unused = child.kill().await;
                    return Err(anyhow::anyhow!("CHIM addon HTTP task error: {e}"));
                }
            }
        },
        status = child.wait() => {
            if let Ok(st) = status {
                if !st.success() {
                    let _unused = std::fs::write(
                        chim_error_path(),
                        format!("audiocpp_server exited with {st}"),
                    );
                }
            }
        }
    }

    server_task.abort();
    let _unused = child.kill().await;
    Ok(())
}

/// Start the detached always-on CHIM addon daemon.
pub(crate) async fn start_chim_addon(server_cfg: &CobaltServerConfig) -> Result<ChimAddonStatus> {
    if active_chim_addon_pid().is_some() {
        return Ok(chim_addon_status(server_cfg));
    }
    if !crate::addons::is_addon_installed("chim") {
        let _unused = crate::addons::install_addon_from_github("chim").await;
    }
    crate::addons::start_addon_dependencies("chim", server_cfg).await;
    let cfg = ChimAddonConfig::load();
    crate::addons::ensure_ufw_lan_ports(&[(cfg.port, "CHIM TTS")]);
    if resolve_audiocpp_bin(server_cfg).is_none() {
        bail!("audiocpp_server not found. Install audio.cpp in Hardware & Install Engines first.");
    }
    if resolve_chim_model(server_cfg, &cfg.tts_model).is_none() {
        bail!(
            "No audio.cpp TTS model found for '{}' in ~/cobalt-server/models/audiocpp/.",
            cfg.tts_model
        );
    }

    ensure_runtime_dir()?;
    let _unused = std::fs::remove_file(chim_error_path());

    let exe = crate::config::current_exe_path()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--addon-daemon")
        .arg("chim")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    let child = cmd.spawn().context("Failed to spawn CHIM addon daemon")?;
    let daemon_pid = child.id();

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let health_url = format!("http://127.0.0.1:{}/health", cfg.port);
    let mut ready = false;
    for _ in 0..150 {
        if let Ok(r) = client.get(&health_url).send().await {
            if r.status().is_success() {
                ready = true;
                break;
            }
        }
        if !is_pid_alive(daemon_pid) {
            let err = std::fs::read_to_string(chim_error_path())
                .unwrap_or_else(|_| "CHIM addon daemon exited before becoming ready.".to_string());
            bail!("{}", err.trim());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if !ready {
        bail!(
            "CHIM addon daemon (PID {daemon_pid}) did not become healthy on port {} within 30s",
            cfg.port
        );
    }
    Ok(chim_addon_status(server_cfg))
}

/// Stop the running CHIM addon daemon and its audio.cpp child cleanly.
pub(crate) async fn stop_chim_addon() -> bool {
    let daemon_stopped = if let Some(pid) = active_chim_addon_pid() {
        kill_pid_graceful(pid);
        for _ in 0..30 {
            if !is_pid_alive(pid) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        true
    } else {
        false
    };
    let child_stopped = read_live_pid(&chim_child_pid_path()).is_some_and(|cpid| {
        kill_pid_graceful(cpid);
        true
    });
    let stopped_any = daemon_stopped || child_stopped;
    let _unused = std::fs::remove_file(chim_pid_path());
    let _unused = std::fs::remove_file(chim_child_pid_path());
    stopped_any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chim_defaults_match_audio_cpp_contract() {
        let cfg = ChimAddonConfig::default();
        assert_eq!(cfg.port, 8086);
        assert_eq!(cfg.host, "0.0.0.0");
        assert_eq!(cfg.language, "en");
    }

    #[test]
    fn chim_resolves_voice_alias_and_paths() {
        let dir = std::env::temp_dir().join(format!("cobalt-chim-test-{}", std::process::id()));
        let _unused = std::fs::create_dir_all(&dir);
        let _unused = std::fs::write(dir.join("malenord.wav"), b"RIFF");
        let _unused = std::fs::write(dir.join("en_man.wav"), b"RIFF");
        let found = crate::proxy::resolve_local_voice_wav(
            &dir,
            "/var/www/html/HerikaServer/data/voices/malenord.wav",
        );
        assert!(found.is_some_and(|p| p.ends_with("malenord.wav")));
        let narrator = crate::proxy::resolve_local_voice_wav(
            &dir,
            "/var/www/html/HerikaServer/data/voices/TheNarrator.wav",
        );
        assert!(narrator.is_some_and(|p| p.ends_with("en_man.wav")));
        let mut body = json!({
            "model": "pocket-tts",
            "input": "hello",
            "voice_ref": "/var/www/html/HerikaServer/data/voices/malenord.wav"
        });
        let warn =
            crate::proxy::normalize_audio_cpp_speech_body(&mut body, "PocketTTS-English", &dir);
        assert!(warn.is_none());
        assert_eq!(body["model"], "PocketTTS-English");
        assert!(body["voice"].is_null());
        assert!(body["voice_ref"]
            .as_str()
            .is_some_and(|p| p.ends_with("malenord.wav")));
        let _unused = std::fs::remove_dir_all(&dir);
    }
}
