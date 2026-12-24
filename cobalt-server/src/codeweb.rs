//! Cobalt Code Web addon — always-on web IDE & Cobalt coding agent on `:9000`.
//!
//! Manages repositories inside `~/cobalt-server/Projects/`, provides an interactive
//! file explorer with code viewing and right-click file downloads, and streams
//! live `cobalt-bin serve` (`opencode-server`) coding-agent sessions over Server-Sent Events (SSE).

use anyhow::{bail, Context, Result};
use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures_util::stream::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;

use crate::config::{home_dir, CobaltServerConfig};
use crate::session::{ensure_runtime_dir, is_pid_alive, kill_pid_graceful, runtime_dir};

pub(crate) const EMBEDDED_CODEWEB_MANIFEST: &str =
    include_str!("../../cobalt-addons/codeweb/addon.json");
pub(crate) const EMBEDDED_CODEWEB_README: &str =
    include_str!("../../cobalt-addons/codeweb/README.md");
pub(crate) const EMBEDDED_CODEWEB_HTML: &str =
    include_str!("../../cobalt-addons/codeweb/codeweb.html");
pub(crate) const EMBEDDED_PROJECT_DOCKERFILE: &str =
    include_str!("../../docker/Dockerfile.codeweb-project");
const PROJECT_CONTAINER_IMAGE: &str = "cobalt-codeweb-runtime:latest";
const PROJECT_CONTAINER_PORT: u16 = 8000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct CodewebAddonConfig {
    pub host: String,
    pub port: u16,
    pub https: bool,
    pub projects_dir: String,
    pub cobalt_bin: String,
}

impl Default for CodewebAddonConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 9000,
            https: false,
            projects_dir: String::new(),
            cobalt_bin: String::new(),
        }
    }
}

impl CodewebAddonConfig {
    pub(crate) fn load() -> Self {
        let p = codeweb_config_path();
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
        std::fs::write(codeweb_config_path(), text)?;
        Ok(())
    }

    pub(crate) fn resolved_projects_dir(&self) -> PathBuf {
        let trimmed = self.projects_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
        home_dir().join("cobalt-server/Projects")
    }

    pub(crate) fn resolved_cobalt_bin(&self) -> Option<PathBuf> {
        let trimmed = self.cobalt_bin.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
        let local_bin = home_dir().join(".local/bin/cobalt-bin");
        if local_bin.is_file() {
            return Some(local_bin);
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let candidate = dir.join("cobalt-bin");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CodewebAddonStatus {
    pub id: String,
    pub installed: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub https: bool,
    pub base_url: String,
    pub projects_dir: String,
    pub cobalt_bin_found: bool,
    pub cobalt_bin: Option<String>,
    pub last_error: Option<String>,
}

pub(crate) fn codeweb_config_path() -> PathBuf {
    crate::addons::addons_config_dir().join("codeweb.toml")
}

pub(crate) fn codeweb_pid_path() -> PathBuf {
    runtime_dir().join("addon-codeweb.pid")
}

pub(crate) fn codeweb_error_path() -> PathBuf {
    runtime_dir().join("addon-codeweb.err")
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

pub(crate) fn active_codeweb_addon_pid() -> Option<u32> {
    read_live_pid(&codeweb_pid_path())
}

pub(crate) fn is_codeweb_addon_running() -> bool {
    active_codeweb_addon_pid().is_some()
}

fn detect_lan_ip() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_loopback() || ip.is_unspecified() {
        None
    } else {
        Some(ip.to_string())
    }
}

pub(crate) fn codeweb_addon_status(_cfg: &CobaltServerConfig) -> CodewebAddonStatus {
    let acfg = CodewebAddonConfig::load();
    let pid = active_codeweb_addon_pid();
    let display_host = if acfg.host == "0.0.0.0" || acfg.host == "::" {
        detect_lan_ip().unwrap_or_else(|| "0.0.0.0".to_string())
    } else {
        acfg.host.clone()
    };
    let scheme = if acfg.https { "https" } else { "http" };
    let base_url = format!("{scheme}://{display_host}:{}", acfg.port);
    let cobalt_bin = acfg.resolved_cobalt_bin();
    let last_error = std::fs::read_to_string(codeweb_error_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    CodewebAddonStatus {
        id: "codeweb".to_string(),
        installed: crate::addons::is_addon_installed("codeweb"),
        running: pid.is_some(),
        pid,
        host: acfg.host.clone(),
        port: acfg.port,
        https: acfg.https,
        base_url,
        projects_dir: acfg.resolved_projects_dir().display().to_string(),
        cobalt_bin_found: cobalt_bin.is_some(),
        cobalt_bin: cobalt_bin.map(|p| p.display().to_string()),
        last_error,
    }
}

#[expect(
    clippy::unused_async,
    reason = "kept async for API parity with start_codeweb_addon"
)]
pub(crate) async fn stop_codeweb_addon() -> bool {
    let stopped = active_codeweb_addon_pid().is_some_and(|pid| {
        kill_pid_graceful(pid);
        true
    });
    let _unused = std::fs::remove_file(codeweb_pid_path());
    stopped
}

pub(crate) async fn start_codeweb_addon(cfg: &CobaltServerConfig) -> Result<CodewebAddonStatus> {
    ensure_runtime_dir()?;
    if !crate::addons::is_addon_installed("codeweb") {
        let _unused = crate::addons::install_addon_from_github("codeweb").await?;
    }
    crate::addons::start_addon_dependencies("codeweb", cfg).await;
    if is_codeweb_addon_running() {
        return Ok(codeweb_addon_status(cfg));
    }

    let acfg = CodewebAddonConfig::load();
    crate::addons::ensure_ufw_lan_ports(&[(acfg.port, "CodeWeb IDE")]);
    let _unused = std::fs::create_dir_all(acfg.resolved_projects_dir());
    let _unused = std::fs::remove_file(codeweb_error_path());

    let exe = crate::config::current_exe_path().context("Failed to locate cobalt-server binary")?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["--addon-daemon", "codeweb"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cmd.process_group(0);

    let child = cmd
        .spawn()
        .context("Failed to spawn codeweb addon daemon")?;
    let pid = child.id();
    std::fs::write(codeweb_pid_path(), pid.to_string())?;

    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if !is_pid_alive(pid) {
            let err = std::fs::read_to_string(codeweb_error_path())
                .unwrap_or_else(|_| "codeweb daemon exited unexpectedly".to_string());
            bail!("codeweb addon failed to start: {}", err.trim());
        }
        let addr = format!("127.0.0.1:{}", acfg.port);
        if tokio::net::TcpStream::connect(&addr).await.is_ok() {
            break;
        }
    }

    Ok(codeweb_addon_status(cfg))
}

struct AgentServerProcess {
    pid: u32,
    base_url: String,
    child: tokio::process::Child,
}

#[derive(Clone, Debug)]
struct ProjectSession {
    session_id: String,
    directory: PathBuf,
    model_id: String,
    agent: String,
}

#[derive(Clone, Debug)]
struct ProjectContainer {
    container_name: String,
    port: u16,
}

#[derive(Clone)]
struct DockerManager {
    containers: Arc<Mutex<HashMap<String, ProjectContainer>>>,
    image_lock: Arc<Mutex<()>>,
}

impl DockerManager {
    fn new() -> Self {
        Self {
            containers: Arc::new(Mutex::new(HashMap::new())),
            image_lock: Arc::new(Mutex::new(())),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepoEntry {
    id: String,
    name: String,
    path: String,
}

fn agent_ui_repos_path() -> PathBuf {
    let home = home_dir();
    home.join(".config/cobalt-server/agent-ui-repos.json")
}

fn load_agent_ui_repos() -> Vec<RepoEntry> {
    let path = agent_ui_repos_path();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(list) = serde_json::from_str::<Vec<RepoEntry>>(&raw) {
            return list
                .into_iter()
                .filter(|r| Path::new(&r.path).is_dir())
                .collect();
        }
    }
    Vec::new()
}

fn save_agent_ui_repos(repos: &[RepoEntry]) {
    let path = agent_ui_repos_path();
    if let Some(parent) = path.parent() {
        let _unused = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(repos) {
        let _unused = std::fs::write(&path, text);
    }
}

fn slugify_repo_id(base: &str, existing: &[RepoEntry]) -> String {
    let mut slug: String = base
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches(['-', '.']).to_string();
    let base_id = if slug.is_empty() {
        "repo".to_string()
    } else {
        slug
    };
    if !existing.iter().any(|r| r.id == base_id) {
        return base_id;
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base_id}-{n}");
        if !existing.iter().any(|r| r.id == cand) {
            return cand;
        }
        n += 1;
    }
}

#[derive(Clone)]
struct CodewebState {
    projects_dir: PathBuf,
    cobalt_bin: Option<PathBuf>,
    port: u16,
    agent_ui_mode: bool,
    repos: Arc<std::sync::Mutex<Vec<RepoEntry>>>,
    agent_server: Arc<Mutex<Option<AgentServerProcess>>>,
    project_sessions: Arc<Mutex<HashMap<String, ProjectSession>>>,
    session_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    docker: DockerManager,
}

fn build_codeweb_router(state: CodewebState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/health", get(api_health))
        .route("/api/config", get(api_config))
        .route("/api/llm/status", get(api_llm_status))
        .route("/api/llm/effort", post(api_llm_effort))
        .route("/api/llm/loop", post(api_llm_loop))
        .route(
            "/api/llm/modelconfig",
            get(api_llm_modelconfig_get).post(api_llm_modelconfig_set),
        )
        .route("/api/repos", post(api_add_repo))
        .route("/api/repos/pick", post(api_pick_repo_dir))
        .route("/api/fs/browse", get(api_fs_browse))
        .route(
            "/api/projects",
            get(api_list_projects).post(api_create_project),
        )
        .route("/api/projects/{name}", delete(api_delete_project))
        .route("/api/projects/{name}/tree", get(api_project_tree))
        .route("/api/projects/{name}/previews", get(api_project_previews))
        .route("/api/projects/{name}/file", get(api_read_file))
        .route("/api/projects/{name}/download", get(api_download_file))
        .route(
            "/api/projects/{name}/agent/connect",
            post(api_agent_connect),
        )
        .route("/api/projects/{name}/agent/reset", post(api_agent_reset))
        .route("/api/projects/{name}/agent/answer", post(api_agent_answer))
        .route(
            "/api/projects/{name}/agent/compact",
            post(api_agent_compact),
        )
        .route("/api/projects/{name}/agent/undo", post(api_agent_undo))
        .route("/api/projects/{name}/agent/status", get(api_agent_status))
        .route("/api/projects/{name}/agent/stream", post(api_agent_stream))
        .route("/api/projects/{name}/agent/stop", post(api_agent_stop))
        .route(
            "/api/projects/{name}/agent/sessions",
            get(api_agent_sessions),
        )
        .route(
            "/api/projects/{name}/agent/sessions/{sid}/select",
            post(api_agent_session_select),
        )
        .route("/api/projects/{name}/agent/rename", post(api_agent_rename))
        .route("/api/projects/{name}/agent/fork", post(api_agent_fork))
        .route(
            "/api/projects/{name}/agent/share",
            post(api_agent_share).delete(api_agent_unshare),
        )
        .route("/api/projects/{name}/agent/agents", get(api_agent_agents))
        .route("/api/projects/{name}/agent/mcps", get(api_agent_mcps))
        .route("/api/projects/{name}/agent/skills", get(api_agent_skills))
        .route(
            "/api/projects/{name}/agent/commands",
            get(api_agent_commands),
        )
        .route(
            "/api/projects/{name}/language",
            post(api_set_project_language),
        )
        .route(
            "/api/projects/{name}/container/status",
            get(api_container_status),
        )
        .route(
            "/api/projects/{name}/container/start",
            post(api_container_start),
        )
        .route(
            "/api/projects/{name}/container/stop",
            post(api_container_stop),
        )
        .route(
            "/api/projects/{name}/container/build",
            post(api_container_build),
        )
        .route("/api/models", get(api_models))
        .route("/api/models/switch", post(api_models_switch))
        .route("/preview/{name}", get(api_preview_root))
        .route("/preview/{name}/", get(api_preview_root))
        .route("/preview/{name}/{*path}", get(api_preview_asset))
        .route("/preview-runner/{name}", get(api_preview_runner))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub(crate) async fn run_agent_ui_server(host: Option<String>, port: Option<u16>) -> Result<()> {
    let acfg = CodewebAddonConfig::load();
    let bind_host = host
        .filter(|h| !h.trim().is_empty())
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let bind_port = port.unwrap_or(9001);
    let repos = load_agent_ui_repos();
    let state = CodewebState {
        projects_dir: home_dir(),
        cobalt_bin: acfg.resolved_cobalt_bin(),
        port: bind_port,
        agent_ui_mode: true,
        repos: Arc::new(std::sync::Mutex::new(repos)),
        agent_server: Arc::new(Mutex::new(None)),
        project_sessions: Arc::new(Mutex::new(HashMap::new())),
        session_locks: Arc::new(Mutex::new(HashMap::new())),
        docker: DockerManager::new(),
    };
    let app = build_codeweb_router(state);
    let bind_addr = format!("{bind_host}:{bind_port}");
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Failed to bind Cobalt Agent UI on {bind_addr}"))?;
    println!("Cobalt Agent UI listening on http://{bind_host}:{bind_port}");
    axum::serve(listener, app)
        .await
        .context("cobalt-agent-ui HTTP server error")
}

pub(crate) async fn run_codeweb_addon_daemon(_cfg: CobaltServerConfig) -> Result<()> {
    ensure_runtime_dir()?;
    let _unused = std::fs::write(codeweb_pid_path(), format!("{}\n", std::process::id()));
    let acfg = CodewebAddonConfig::load();
    let projects_dir = acfg.resolved_projects_dir();
    if let Err(e) = std::fs::create_dir_all(&projects_dir) {
        let _unused = std::fs::write(codeweb_error_path(), format!("{e:#}"));
        return Err(e.into());
    }

    let state = CodewebState {
        projects_dir,
        cobalt_bin: acfg.resolved_cobalt_bin(),
        port: acfg.port,
        agent_ui_mode: false,
        repos: Arc::new(std::sync::Mutex::new(Vec::new())),
        agent_server: Arc::new(Mutex::new(None)),
        project_sessions: Arc::new(Mutex::new(HashMap::new())),
        session_locks: Arc::new(Mutex::new(HashMap::new())),
        docker: DockerManager::new(),
    };

    // Clean up any orphaned project containers from a previous codeweb run and
    // warm/prepare the shared project runtime image in the background.
    tokio::spawn(async {
        let _unused = cleanup_orphan_project_containers().await;
    });
    {
        let docker = state.docker.clone();
        tokio::spawn(async move {
            let _unused = ensure_project_image(&docker).await;
        });
    }

    let app = build_codeweb_router(state);

    let bind_host = if acfg.host.trim().is_empty() {
        "0.0.0.0"
    } else {
        acfg.host.trim()
    };
    let bind_addr: std::net::SocketAddr = match format!("{bind_host}:{}", acfg.port).parse() {
        Ok(addr) => addr,
        Err(e) => {
            let msg = format!("Invalid codeweb bind address {bind_host}:{}: {e}", acfg.port);
            let _unused = std::fs::write(codeweb_error_path(), &msg);
            return Err(anyhow::anyhow!(msg));
        }
    };

    if acfg.https {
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
        let (cert_path, key_path) = match crate::webapp::ensure_self_signed_tls(&hostname) {
            Ok(pair) => pair,
            Err(e) => {
                let _unused = std::fs::write(codeweb_error_path(), format!("{e:#}"));
                return Err(e);
            }
        };
        let tls_cfg =
            match axum_server::tls_rustls::RustlsConfig::from_pem_file(&cert_path, &key_path).await
            {
                Ok(c) => c,
                Err(e) => {
                    let msg = format!("Failed to load TLS cert for codeweb: {e}");
                    let _unused = std::fs::write(codeweb_error_path(), &msg);
                    return Err(anyhow::anyhow!(msg));
                }
            };
        let std_listener = match crate::webapp::bind_dual_stack_tcp(bind_addr) {
            Ok(l) => l,
            Err(e) => {
                let _unused = std::fs::write(codeweb_error_path(), format!("bind {bind_addr}: {e}"));
                return Err(e);
            }
        };
        if let Err(e) = axum_server::from_tcp_rustls(std_listener, tls_cfg)
            .serve(app.into_make_service())
            .await
        {
            let _unused = std::fs::write(codeweb_error_path(), format!("bind {bind_addr}: {e}"));
            return Err(e.into());
        }
        Ok(())
    } else {
        let std_listener = match crate::webapp::bind_dual_stack_tcp(bind_addr) {
            Ok(l) => l,
            Err(e) => {
                let _unused =
                    std::fs::write(codeweb_error_path(), format!("bind {bind_addr}: {e}"));
                return Err(e);
            }
        };
        if let Err(e) = std_listener.set_nonblocking(true) {
            let _unused = std::fs::write(codeweb_error_path(), format!("bind {bind_addr}: {e}"));
            return Err(e.into());
        }
        let listener = match tokio::net::TcpListener::from_std(std_listener) {
            Ok(l) => l,
            Err(e) => {
                let _unused =
                    std::fs::write(codeweb_error_path(), format!("bind {bind_addr}: {e}"));
                return Err(e.into());
            }
        };

        axum::serve(listener, app)
            .await
            .context("codeweb HTTP server error")
    }
}

async fn serve_index() -> Html<String> {
    let installed = crate::addons::addons_data_dir()
        .join("codeweb")
        .join("codeweb.html");
    if let Ok(html) = std::fs::read_to_string(&installed) {
        return Html(html);
    }
    Html(EMBEDDED_CODEWEB_HTML.to_string())
}

#[derive(Debug, Clone, Serialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "status DTO serialized directly to JSON UI"
)]
struct LoadedLlmInfo {
    running: bool,
    ready: bool,
    loading: bool,
    model_id: Option<String>,
    engine: Option<String>,
    endpoint: String,
    supported_efforts: Vec<String>,
    reasoning_effort: Option<String>,
    supports_looping: bool,
    loop_count: Option<u32>,
    supported_loops: Vec<u32>,
}

async fn fetch_active_model_from_v1(client: &reqwest::Client) -> (Option<String>, Option<String>) {
    if let Ok(resp) = client.get("http://127.0.0.1:8080/v1/models").send().await {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(arr) = v.get("data").and_then(Value::as_array) {
                    if let Some(active) = arr
                        .iter()
                        .find(|m| m.get("engine").and_then(Value::as_str).is_some())
                    {
                        let model_id = active
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let engine = active
                            .get("engine")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        return (model_id, engine);
                    }
                }
            }
        }
    }
    (None, None)
}

static LLM_HTTP_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(300))
        .timeout(Duration::from_millis(1200))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
});
static LLM_STATUS_CACHE: LazyLock<Mutex<Option<(Instant, LoadedLlmInfo)>>> =
    LazyLock::new(|| Mutex::new(None));

const fn empty_llm_info(endpoint: String) -> LoadedLlmInfo {
    LoadedLlmInfo {
        running: false,
        ready: false,
        loading: false,
        model_id: None,
        engine: None,
        endpoint,
        supported_efforts: Vec::new(),
        reasoning_effort: None,
        supports_looping: false,
        loop_count: None,
        supported_loops: Vec::new(),
    }
}

async fn detect_loaded_llm() -> LoadedLlmInfo {
    if let Some((ts, info)) = LLM_STATUS_CACHE.lock().await.as_ref() {
        if ts.elapsed() < Duration::from_millis(750) {
            return info.clone();
        }
    }
    let info = detect_loaded_llm_uncached().await;
    *LLM_STATUS_CACHE.lock().await = Some((Instant::now(), info.clone()));
    info
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive uncached LLM readiness probe with fallbacks"
)]
async fn detect_loaded_llm_uncached() -> LoadedLlmInfo {
    let endpoint = "http://127.0.0.1:8080/v1".to_string();
    let client = LLM_HTTP_CLIENT.clone();

    // Ask cobalt-server's fast control API first: it is authoritative about whether the
    // supervisor believes an engine is running, even when /health is slow or the backend
    // is busy loading/generating.
    let mut status_running: Option<bool> = None;
    let mut model_id: Option<String> = None;
    let mut engine: Option<String> = None;
    let mut supported_efforts: Vec<String> = Vec::new();
    let mut reasoning_effort: Option<String> = None;
    let mut supports_looping: bool = false;
    let mut loop_count: Option<u32> = None;
    let mut supported_loops: Vec<u32> = Vec::new();
    if let Ok(resp) = client
        .get("http://127.0.0.1:8080/api/v1/cobalt/status")
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(backend) = v.get("backend") {
                    status_running = backend.get("running").and_then(Value::as_bool);
                    model_id = backend
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    engine = backend
                        .get("engine")
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                }
                supported_efforts = v
                    .get("supported_efforts")
                    .and_then(Value::as_array)
                    .map_or_else(Vec::new, |arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(ToString::to_string))
                            .collect()
                    });
                reasoning_effort = v
                    .get("reasoning_effort")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                supports_looping = v
                    .get("supports_looping")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                loop_count = v
                    .get("loop_count")
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok());
                supported_loops = v
                    .get("supported_loops")
                    .and_then(Value::as_array)
                    .map_or_else(Vec::new, |arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                            .collect()
                    });
            }
        }
    }

    if status_running == Some(false) {
        return LoadedLlmInfo {
            running: false,
            ready: false,
            loading: false,
            model_id: None,
            engine: None,
            endpoint,
            supported_efforts,
            reasoning_effort,
            supports_looping,
            loop_count,
            supported_loops,
        };
    }

    // /health distinguishes ready (200 OK) from loading (503) vs idle/crashed.
    let health_resp = client.get("http://127.0.0.1:8080/health").send().await;
    let mut health_said_idle = false;
    if let Ok(resp) = health_resp {
        let http_status = resp.status();
        let v = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
        let status_str = v.get("status").and_then(Value::as_str).unwrap_or("");
        let engine_running = v.get("engine_running").and_then(Value::as_bool);
        if model_id.is_none() {
            model_id = v
                .get("model_id")
                .and_then(Value::as_str)
                .map(ToString::to_string);
        }
        if engine.is_none() {
            engine = v
                .get("engine")
                .and_then(Value::as_str)
                .map(ToString::to_string);
        }

        if http_status.is_success() && status_str != "idle" && engine_running != Some(false) {
            if model_id.is_none() || engine.is_none() {
                let (v1_model, v1_engine) = fetch_active_model_from_v1(&client).await;
                if model_id.is_none() {
                    model_id = v1_model;
                }
                if engine.is_none() {
                    engine = v1_engine;
                }
            }
            if model_id.is_some() {
                return LoadedLlmInfo {
                    running: true,
                    ready: true,
                    loading: false,
                    model_id,
                    engine,
                    endpoint,
                    supported_efforts,
                    reasoning_effort,
                    supports_looping,
                    loop_count,
                    supported_loops,
                };
            }
        } else if status_str == "idle" || engine_running == Some(false) {
            health_said_idle = true;
        } else if status_str == "loading"
            || (http_status == StatusCode::SERVICE_UNAVAILABLE && engine_running == Some(true))
        {
            if model_id.is_none() || engine.is_none() {
                let (v1_model, v1_engine) = fetch_active_model_from_v1(&client).await;
                if model_id.is_none() {
                    model_id = v1_model;
                }
                if engine.is_none() {
                    engine = v1_engine;
                }
            }
            return LoadedLlmInfo {
                running: true,
                ready: false,
                loading: true,
                model_id,
                engine,
                endpoint,
                supported_efforts,
                reasoning_effort,
                supports_looping,
                loop_count,
                supported_loops,
            };
        }
    }

    if health_said_idle {
        return LoadedLlmInfo {
            running: false,
            ready: false,
            loading: false,
            model_id: None,
            engine: None,
            endpoint,
            supported_efforts,
            reasoning_effort,
            supports_looping,
            loop_count,
            supported_loops,
        };
    }

    if model_id.is_none() || engine.is_none() {
        let (v1_model, v1_engine) = fetch_active_model_from_v1(&client).await;
        if model_id.is_none() {
            model_id = v1_model;
        }
        if engine.is_none() {
            engine = v1_engine;
        }
    }

    // /health timed out or errored while the supervisor reports a running engine:
    // treat it as ready/busy instead of falsely claiming it is still loading.
    if status_running == Some(true) && model_id.is_some() {
        return LoadedLlmInfo {
            running: true,
            ready: true,
            loading: false,
            model_id,
            engine,
            endpoint,
            supported_efforts,
            reasoning_effort,
            supports_looping,
            loop_count,
            supported_loops,
        };
    }

    // Last fallback: an active model exposed on /v1/models means an LLM is loaded.
    if model_id.is_some() {
        return LoadedLlmInfo {
            running: true,
            ready: true,
            loading: false,
            model_id,
            engine,
            endpoint,
            supported_efforts,
            reasoning_effort,
            supports_looping,
            loop_count,
            supported_loops,
        };
    }

    empty_llm_info(endpoint)
}

#[derive(Debug, Deserialize)]
struct EffortUpdateReq {
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    id: Option<String>,
}

async fn api_llm_effort(
    Json(req): Json<EffortUpdateReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let model_id = if let Some(id) = req.id.filter(|s| !s.trim().is_empty()) {
        id
    } else {
        let info = detect_loaded_llm().await;
        info.model_id.ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "No active LLM loaded on cobalt-server (:8080)" })),
            )
        })?
    };
    let effort_val = req.reasoning_effort.unwrap_or_default();
    let resp = client
        .post("http://127.0.0.1:8080/api/v1/cobalt/modelconfig")
        .json(&json!({
            "id": model_id,
            "reasoning_effort": effort_val,
            "reload": false,
        }))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to update reasoning effort: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ));
    }
    Ok(Json(body))
}

#[derive(Debug, Deserialize)]
struct LoopUpdateReq {
    loop_count: u32,
    #[serde(default)]
    id: Option<String>,
}

async fn api_llm_loop(
    Json(req): Json<LoopUpdateReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let model_id = if let Some(id) = req.id.filter(|s| !s.trim().is_empty()) {
        id
    } else {
        let info = detect_loaded_llm().await;
        info.model_id.ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "No active LLM loaded on cobalt-server (:8080)" })),
            )
        })?
    };
    let resp = client
        .post("http://127.0.0.1:8080/api/v1/cobalt/modelconfig")
        .json(&json!({
            "id": model_id,
            "loop_count": req.loop_count,
            "reload": true,
        }))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to update loop count: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ));
    }
    Ok(Json(json!({
        "ok": true,
        "id": model_id,
        "loop_count": req.loop_count,
        "result": body,
    })))
}

async fn api_llm_status() -> Json<Value> {
    let info = detect_loaded_llm().await;
    Json(json!(info))
}

async fn api_llm_modelconfig_get() -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let status = detect_loaded_llm().await;
    let resp = AGENT_HTTP_CLIENT
        .get("http://127.0.0.1:8080/api/v1/cobalt/models")
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to reach Cobalt Server: {e}") })),
            )
        })?;
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    let active_id = status.model_id.clone().unwrap_or_default();
    let active_model = body
        .get("models")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(active_id.as_str()))
                .cloned()
        });
    Ok(Json(json!({
        "ok": true,
        "status": status,
        "active_model": active_model,
        "models": body.get("models").cloned().unwrap_or_else(|| json!([])),
    })))
}

async fn api_llm_modelconfig_set(
    Json(req): Json<Value>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let resp = client
        .post("http://127.0.0.1:8080/api/v1/cobalt/modelconfig")
        .json(&req)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to update model config: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ));
    }
    Ok(Json(body))
}

async fn api_health(State(st): State<CodewebState>) -> Json<Value> {
    let llm = detect_loaded_llm().await;
    Json(json!({
        "ok": true,
        "addon": "codeweb",
        "port": st.port,
        "projects_dir": st.projects_dir.display().to_string(),
        "cobalt_bin_found": st.cobalt_bin.is_some(),
        "llm_running": llm.running,
        "llm_ready": llm.ready,
        "llm_loading": llm.loading,
        "loaded_model": llm.model_id,
        "llm_engine": llm.engine,
    }))
}

async fn clear_cobalt_context(session_id: Option<&str>) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .map_err(|e| e.to_string())?;
    let mut body = json!({ "save": false, "delete_cache": true });
    if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
        body["session_id"] = json!(sid);
    }
    let resp = client
        .post("http://127.0.0.1:8080/v1/context/clear")
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("context clear returned {}", resp.status()));
    }
    Ok(())
}

fn normalize_language(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "rust" | "cargo" => "rust".to_string(),
        "wasm" | "wasm game" | "wasm-game" | "webassembly" | "wasm_game" => "wasm".to_string(),
        _ => "web".to_string(),
    }
}

fn project_meta_path(root: &Path) -> PathBuf {
    root.join(".cobalt").join("project.json")
}

fn read_project_language(root: &Path) -> String {
    if let Ok(text) = std::fs::read_to_string(project_meta_path(root)) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(lang) = v.get("language").and_then(Value::as_str) {
                return normalize_language(lang);
            }
        }
    }
    if root.join("Cargo.toml").is_file() {
        let cargo_text = std::fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
        if root.join("index.html").is_file()
            || cargo_text.contains("cdylib")
            || cargo_text.contains("wasm-bindgen")
            || cargo_text.contains("wasm32")
        {
            return "wasm".to_string();
        }
        return "rust".to_string();
    }
    "web".to_string()
}

fn write_project_language(root: &Path, language: &str) -> Result<()> {
    let meta_path = project_meta_path(root);
    if let Some(parent) = meta_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let payload = json!({
        "language": normalize_language(language),
        "runtime": "docker",
        "image": PROJECT_CONTAINER_IMAGE,
    });
    std::fs::write(meta_path, serde_json::to_string_pretty(&payload)?)?;
    Ok(())
}

fn container_name_for_project(name: &str) -> String {
    let suffix: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    format!("cobalt-codeweb-{suffix}")
}

async fn docker_available() -> bool {
    tokio::process::Command::new("docker")
        .args(["version", "--format", "{{.Server.Version}}"])
        .output()
        .await
        .is_ok_and(|o| o.status.success())
}

async fn cleanup_orphan_project_containers() -> Result<()> {
    let out = tokio::process::Command::new("docker")
        .args(["ps", "-aq", "--filter", "label=cobalt.codeweb=1"])
        .output()
        .await
        .context("docker ps failed")?;
    if !out.status.success() {
        return Ok(());
    }
    for id in String::from_utf8_lossy(&out.stdout).split_whitespace() {
        let _unused = tokio::process::Command::new("docker")
            .args(["rm", "-f", id])
            .output()
            .await;
    }
    Ok(())
}

async fn ensure_project_image(docker: &DockerManager) -> Result<()> {
    let _guard = docker.image_lock.lock().await;
    let inspect = tokio::process::Command::new("docker")
        .args(["image", "inspect", PROJECT_CONTAINER_IMAGE])
        .output()
        .await
        .context("docker not available")?;
    if inspect.status.success() {
        return Ok(());
    }
    // Convenience: if the local agent-sandbox image exists, reuse its toolchain image.
    let sandbox_check = tokio::process::Command::new("docker")
        .args(["image", "inspect", "agent-sandbox-agent-sandbox:latest"])
        .output()
        .await;
    if sandbox_check.is_ok_and(|o| o.status.success()) {
        let tag = tokio::process::Command::new("docker")
            .args([
                "tag",
                "agent-sandbox-agent-sandbox:latest",
                PROJECT_CONTAINER_IMAGE,
            ])
            .output()
            .await;
        if tag.is_ok_and(|o| o.status.success()) {
            return Ok(());
        }
    }
    // Build the Cobalt project runtime image from the embedded Dockerfile.
    let mut child = tokio::process::Command::new("docker")
        .args(["build", "-t", PROJECT_CONTAINER_IMAGE, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn docker build")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(EMBEDDED_PROJECT_DOCKERFILE.as_bytes())
            .await
            .context("failed to write Dockerfile to docker build")?;
    }
    let output = child
        .wait_with_output()
        .await
        .context("failed waiting for docker build")?;
    if !output.status.success() {
        bail!(
            "docker build failed: {}",
            String::from_utf8_lossy(&output.stderr)
                .lines()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }
    Ok(())
}

async fn docker_container_running(container_name: &str) -> bool {
    tokio::process::Command::new("docker")
        .args(["inspect", "-f", "{{.State.Running}}", container_name])
        .output()
        .await
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true")
}

async fn docker_rm_force(container_name: &str) {
    let _unused = tokio::process::Command::new("docker")
        .args(["rm", "-f", container_name])
        .output()
        .await;
}

async fn docker_host_port(container_id: &str, container_port: u16) -> Result<u16> {
    let spec = format!("{container_port}/tcp");
    let out = tokio::process::Command::new("docker")
        .args(["port", container_id, &spec])
        .output()
        .await
        .context("docker port failed")?;
    if !out.status.success() {
        bail!(
            "docker port lookup failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((_, port_str)) = line.trim().rsplit_once(':') {
            if let Ok(port) = port_str.parse::<u16>() {
                return Ok(port);
            }
        }
    }
    bail!("Could not parse mapped port from docker port output");
}

async fn wait_for_tcp_port(port: u16) {
    for _ in 0..150 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[expect(
    clippy::significant_drop_tightening,
    reason = "map guard serializes container check-and-launch per project"
)]
async fn ensure_container_running(
    st: &CodewebState,
    project_name: &str,
    root: &Path,
) -> Result<u16, String> {
    if !docker_available().await {
        return Err(
            "Docker is required for Cobalt Code Web projects, but the Docker daemon is not available"
                .to_string(),
        );
    }
    ensure_project_image(&st.docker)
        .await
        .map_err(|e| format!("Project runtime image unavailable: {e:#}"))?;

    let mut map = st.docker.containers.lock().await;
    if let Some(info) = map.get(project_name).cloned() {
        if docker_container_running(&info.container_name).await {
            return Ok(info.port);
        }
        docker_rm_force(&info.container_name).await;
        map.remove(project_name);
    }

    let container_name = container_name_for_project(project_name);
    docker_rm_force(&container_name).await;
    let host_root =
        std::fs::canonicalize(root).map_err(|e| format!("Failed to resolve project root: {e}"))?;
    let mount = format!("{}:/workspace:rw", host_root.display());
    let project_label = format!("cobalt.project={project_name}");
    let port_spec = format!("127.0.0.1::{PROJECT_CONTAINER_PORT}");
    let args = vec![
        "run".to_string(),
        "-d".to_string(),
        "--rm".to_string(),
        "--name".to_string(),
        container_name.clone(),
        "--label".to_string(),
        "cobalt.codeweb=1".to_string(),
        "--label".to_string(),
        project_label,
        "--user".to_string(),
        "1000:1000".to_string(),
        "--cpus".to_string(),
        "4".to_string(),
        "--memory".to_string(),
        "2g".to_string(),
        "--pids-limit".to_string(),
        "256".to_string(),
        "--cap-drop".to_string(),
        "ALL".to_string(),
        "--security-opt".to_string(),
        "no-new-privileges:true".to_string(),
        "-v".to_string(),
        mount,
        "-w".to_string(),
        "/workspace".to_string(),
        "-e".to_string(),
        "HOME=/tmp".to_string(),
        "--tmpfs".to_string(),
        "/tmp:mode=1777".to_string(),
        "-p".to_string(),
        port_spec,
        "--entrypoint".to_string(),
        "python3".to_string(),
        PROJECT_CONTAINER_IMAGE.to_string(),
        "-m".to_string(),
        "http.server".to_string(),
        PROJECT_CONTAINER_PORT.to_string(),
        "--bind".to_string(),
        "0.0.0.0".to_string(),
        "--directory".to_string(),
        "/workspace".to_string(),
    ];
    let out = tokio::process::Command::new("docker")
        .args(&args)
        .output()
        .await
        .map_err(|e| format!("Failed to start project container: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "docker run failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let container_id = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if container_id.is_empty() {
        return Err("docker run returned an empty container id".to_string());
    }
    let port = match docker_host_port(&container_id, PROJECT_CONTAINER_PORT).await {
        Ok(p) => p,
        Err(e) => {
            docker_rm_force(&container_name).await;
            return Err(e.to_string());
        }
    };
    wait_for_tcp_port(port).await;
    map.insert(
        project_name.to_string(),
        ProjectContainer {
            container_name,
            port,
        },
    );
    Ok(port)
}

async fn stop_project_container(st: &CodewebState, project_name: &str) -> bool {
    let info = { st.docker.containers.lock().await.remove(project_name) };
    let name = info.as_ref().map_or_else(
        || container_name_for_project(project_name),
        |i| i.container_name.clone(),
    );
    docker_rm_force(&name).await;
    info.is_some()
}

fn percent_encode_path_segment(seg: &str) -> String {
    let mut out = String::new();
    for b in seg.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("%{b:02X}"));
        }
    }
    out
}

fn url_path_for_relative(rel: &str) -> String {
    let parts: Vec<String> = rel
        .split('/')
        .filter(|s| !s.is_empty())
        .map(percent_encode_path_segment)
        .collect();
    if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    }
}

async fn proxy_preview_to_container(
    st: &CodewebState,
    project_name: &str,
    root: &Path,
    rel_path: &str,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let port = ensure_container_running(st, project_name, root)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let url = format!("http://127.0.0.1:{port}{}", url_path_for_relative(rel_path));
    let mut attempt = 0u32;
    let resp = loop {
        match client.get(&url).send().await {
            Ok(r) => break r,
            Err(e) => {
                attempt += 1;
                if attempt >= 15 {
                    return Err((
                        StatusCode::BAD_GATEWAY,
                        Json(json!({
                            "error": format!("Project container {} did not respond: {e}", container_name_for_project(project_name))
                        })),
                    ));
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map_or_else(
            || "application/octet-stream".to_string(),
            ToString::to_string,
        );
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase);
    if ext == "wasm"
        && (content_type.starts_with("application/octet-stream")
            || content_type.starts_with("text/plain"))
    {
        content_type = "application/wasm".to_string();
    } else if content_type.starts_with("application/octet-stream") {
        content_type = mime_for_path(Path::new(rel_path)).to_string();
    }
    let body = resp.bytes().await.unwrap_or_default();
    let mut headers = HeaderMap::new();
    if let Ok(val) = HeaderValue::from_str(&content_type) {
        headers.insert(header::CONTENT_TYPE, val);
    }
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-store, must-revalidate"),
    );
    Ok((status, headers, body).into_response())
}

#[derive(Debug, Deserialize)]
struct LanguageReq {
    language: String,
}

async fn api_set_project_language(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<LanguageReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let language = normalize_language(&req.language);
    write_project_language(&root, &language).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Failed to save project language: {e}") })),
        )
    })?;
    Ok(Json(json!({ "ok": true, "language": language })))
}

async fn api_container_status(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let language = read_project_language(&root);
    let available = docker_available().await;
    let info = { st.docker.containers.lock().await.get(&name).cloned() };
    let mut running = false;
    let mut port = None;
    let mut container = None;
    if let Some(info) = info {
        if available && docker_container_running(&info.container_name).await {
            running = true;
            port = Some(info.port);
            container = Some(info.container_name.clone());
        } else {
            st.docker.containers.lock().await.remove(&name);
        }
    }
    Ok(Json(json!({
        "ok": true,
        "project": name,
        "language": language,
        "docker_available": available,
        "running": running,
        "port": port,
        "container": container,
        "image": PROJECT_CONTAINER_IMAGE,
    })))
}

async fn api_container_start(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let port = ensure_container_running(&st, &name, &root)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))))?;
    Ok(Json(json!({
        "ok": true,
        "running": true,
        "port": port,
        "message": format!("Container started (127.0.0.1:{port})"),
    })))
}

async fn api_container_stop(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _root = resolve_project_root(&st, &name)?;
    let had = stop_project_container(&st, &name).await;
    Ok(Json(json!({
        "ok": true,
        "running": false,
        "stopped": had,
        "message": "Project container stopped",
    })))
}

#[derive(Debug, Deserialize)]
struct BuildReq {
    #[serde(default)]
    language: Option<String>,
}

async fn api_container_build(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<BuildReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let language = req
        .language
        .as_deref()
        .map_or_else(|| read_project_language(&root), normalize_language);
    let _port = ensure_container_running(&st, &name, &root)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))))?;
    let info = { st.docker.containers.lock().await.get(&name).cloned() }.ok_or_else(|| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "Project container is not running" })),
        )
    })?;

    let build_cmd = if language == "rust" {
        if root.join("Cargo.toml").is_file() {
            "cargo build --release".to_string()
        } else if root.join("package.json").is_file() {
            "npm install && npm run build".to_string()
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(
                    json!({ "error": "No Cargo.toml or package.json found to build Rust project" }),
                ),
            ));
        }
    } else if language == "wasm" {
        if root.join("Cargo.toml").is_file() {
            "cargo build --target wasm32-unknown-unknown --release".to_string()
        } else if root.join("package.json").is_file() {
            "npm install && npm run build".to_string()
        } else if root.join("Makefile").is_file() {
            "make".to_string()
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(
                    json!({ "error": "No Cargo.toml, package.json, or Makefile found to build WASM project" }),
                ),
            ));
        }
    } else if root.join("package.json").is_file() {
        "npm install && npm run build".to_string()
    } else {
        return Ok(Json(json!({
            "ok": true,
            "exit_code": 0,
            "language": language,
            "logs": "Web project does not require a build step (static files are served directly by the Docker container).",
        })));
    };

    let wrapped_cmd = format!(
        "if [ -d /home/agent/.rustup ]; then export RUSTUP_HOME=/home/agent/.rustup; fi; \
         if [ -d /home/agent/.cargo/bin ]; then export PATH=/home/agent/.cargo/bin:$PATH; fi; \
         export CARGO_HOME=/tmp/cargo; \
         export CARGO_INCREMENTAL=0; {build_cmd}"
    );
    let out = tokio::process::Command::new("docker")
        .arg("exec")
        .args(["--user", "1000:1000", "-w", "/workspace"])
        .args(["-e", "HOME=/tmp"])
        .arg(&info.container_name)
        .args(["sh", "-lc"])
        .arg(&wrapped_cmd)
        .output()
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("docker exec failed: {e}") })),
            )
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let mut logs = String::new();
    if !stdout.trim().is_empty() {
        logs.push_str(stdout.trim_end());
    }
    if !stderr.trim().is_empty() {
        if !logs.is_empty() {
            logs.push('\n');
        }
        logs.push_str(stderr.trim_end());
    }
    let exit_code = out.status.code().unwrap_or(-1);
    Ok(Json(json!({
        "ok": out.status.success(),
        "exit_code": exit_code,
        "language": language,
        "logs": logs,
    })))
}

fn validate_project_name(name: &str) -> Result<String, (StatusCode, Json<Value>)> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Project name must be 1..80 characters" })),
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.starts_with('.') {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Project name cannot start with '.'" })),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": "Project name may only contain letters, numbers, '-', '_', '.'" }),
            ),
        ));
    }
    Ok(trimmed.to_string())
}

async fn api_config(State(st): State<CodewebState>) -> Json<Value> {
    Json(json!({
        "mode": if st.agent_ui_mode { "agent-ui" } else { "codeweb" },
        "port": st.port,
        "home_dir": home_dir().display().to_string(),
        "projects_dir": st.projects_dir.display().to_string(),
    }))
}

#[derive(Debug, Deserialize)]
struct AddRepoReq {
    path: String,
    #[serde(default)]
    name: Option<String>,
}

async fn api_add_repo(
    State(st): State<CodewebState>,
    Json(req): Json<AddRepoReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let raw = req.path.trim();
    if raw.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Repository path cannot be empty" })),
        ));
    }
    let expanded = raw.strip_prefix("~/").map_or_else(
        || {
            if raw == "~" {
                home_dir()
            } else {
                PathBuf::from(raw)
            }
        },
        |rest| home_dir().join(rest),
    );
    let canon = std::fs::canonicalize(&expanded).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": format!("Invalid directory path '{}': {e}", expanded.display()) }),
            ),
        )
    })?;
    if !canon.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("'{}' is not a directory", canon.display()) })),
        ));
    }
    let canon_str = canon.display().to_string();
    let display_name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            canon
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "repo".to_string());

    let mut repos = st
        .repos
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = repos.iter().find(|r| r.path == canon_str) {
        return Ok(Json(json!({
            "ok": true,
            "name": existing.id,
            "display_name": existing.name,
            "path": existing.path,
            "is_git": canon.join(".git").exists(),
            "file_count": count_files(&canon, 0),
            "language": read_project_language(&canon),
            "already_added": true,
        })));
    }
    let id = slugify_repo_id(&display_name, &repos);
    let entry = RepoEntry {
        id: id.clone(),
        name: display_name.clone(),
        path: canon_str.clone(),
    };
    repos.push(entry);
    save_agent_ui_repos(&repos);
    drop(repos);
    Ok(Json(json!({
        "ok": true,
        "name": id,
        "display_name": display_name,
        "path": canon_str,
        "is_git": canon.join(".git").exists(),
        "file_count": count_files(&canon, 0),
        "language": read_project_language(&canon),
    })))
}

async fn api_pick_repo_dir() -> Json<Value> {
    // Try native OS folder picker when running on a desktop session.
    let res = tokio::task::spawn_blocking(|| -> Result<Option<String>, String> {
        #[cfg(target_os = "macos")]
        {
            let out = std::process::Command::new("osascript")
                .args([
                    "-e",
                    "POSIX path of (choose folder with prompt \"Select Repository Folder\")",
                ])
                .output()
                .map_err(|e| format!("osascript failed: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                if err.contains("User canceled") {
                    return Ok(None);
                }
                return Err(err.trim().to_string());
            }
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return Ok(if p.is_empty() { None } else { Some(p) });
        }
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("DISPLAY").is_none()
                && std::env::var_os("WAYLAND_DISPLAY").is_none()
            {
                return Err("No desktop display detected (headless session)".to_string());
            }
            if let Ok(out) = std::process::Command::new("zenity")
                .args([
                    "--file-selection",
                    "--directory",
                    "--title=Select Repository Folder",
                ])
                .output()
            {
                if out.status.success() {
                    let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Ok(if p.is_empty() { None } else { Some(p) });
                }
                if out.status.code() == Some(1) {
                    return Ok(None); // cancelled
                }
            }
            if let Ok(out) = std::process::Command::new("kdialog")
                .args(["--getexistingdirectory", &home_dir().display().to_string()])
                .output()
            {
                if out.status.success() {
                    let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Ok(if p.is_empty() { None } else { Some(p) });
                }
                if out.status.code() == Some(1) {
                    return Ok(None);
                }
            }
            Err("No native folder picker (zenity/kdialog) available".to_string())
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            Err("Native folder picker not supported on this OS".to_string())
        }
    })
    .await;

    match res {
        Ok(Ok(Some(path))) => Json(json!({ "ok": true, "path": path })),
        Ok(Ok(None)) => Json(json!({ "ok": false, "cancelled": true })),
        Ok(Err(e)) => Json(json!({ "ok": false, "fallback": true, "error": e })),
        Err(e) => Json(json!({ "ok": false, "fallback": true, "error": e.to_string() })),
    }
}

#[derive(Debug, Deserialize)]
struct FsBrowseQuery {
    #[serde(default)]
    path: Option<String>,
}

async fn api_fs_browse(
    Query(q): Query<FsBrowseQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let target = q
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(home_dir, |raw| {
            raw.strip_prefix("~/").map_or_else(
                || {
                    if raw == "~" {
                        home_dir()
                    } else {
                        PathBuf::from(raw)
                    }
                },
                |rest| home_dir().join(rest),
            )
        });
    let canon = std::fs::canonicalize(&target).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Cannot open '{}': {e}", target.display()) })),
        )
    })?;
    let mut dirs = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&canon) {
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let is_git = p.join(".git").exists();
            dirs.push(json!({
                "name": name,
                "path": p.display().to_string(),
                "is_git": is_git,
            }));
        }
    }
    dirs.sort_by(|a, b| {
        let ag = a.get("is_git").and_then(Value::as_bool).unwrap_or(false);
        let bg = b.get("is_git").and_then(Value::as_bool).unwrap_or(false);
        bg.cmp(&ag).then_with(|| {
            let an = a
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let bn = b
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            an.cmp(&bn)
        })
    });
    let parent = canon.parent().map(|p| p.display().to_string());
    Ok(Json(json!({
        "path": canon.display().to_string(),
        "parent": parent,
        "dirs": dirs,
    })))
}

fn resolve_project_root(
    st: &CodewebState,
    name: &str,
) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    if st.agent_ui_mode {
        let found_path = st
            .repos
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|r| r.id == name)
            .map(|r| PathBuf::from(&r.path));
        if let Some(p) = found_path {
            if p.is_dir() {
                return Ok(p);
            }
        }
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Repository '{name}' not found") })),
        ));
    }
    let clean = validate_project_name(name)?;
    let root = st.projects_dir.join(&clean);
    if !root.is_dir() {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Project '{clean}' not found") })),
        ));
    }
    Ok(root)
}

fn resolve_safe_subpath(
    project_root: &Path,
    rel: &str,
) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Absolute paths are not allowed" })),
        ));
    }
    for comp in rel_path.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "Invalid relative path" })),
            ));
        }
    }
    let joined = project_root.join(rel_path);
    let canon_root = std::fs::canonicalize(project_root).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Failed to resolve project root: {e}") })),
        )
    })?;
    let canon_target = std::fs::canonicalize(&joined).map_err(|_| {
        (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "File not found" })),
        )
    })?;
    if !canon_target.starts_with(&canon_root) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "Path escapes project directory" })),
        ));
    }
    Ok(canon_target)
}

fn count_files(dir: &Path, depth: usize) -> usize {
    if depth > 8 {
        return 0;
    }
    let mut total = 0;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git" | ".cobalt" | "target" | "node_modules"
        ) {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            total += count_files(&path, depth + 1);
        } else {
            total += 1;
        }
    }
    total
}

async fn api_list_projects(State(st): State<CodewebState>) -> Json<Value> {
    if st.agent_ui_mode {
        let snapshot = st
            .repos
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let mut projects = Vec::new();
        for r in &snapshot {
            let path = PathBuf::from(&r.path);
            if !path.is_dir() {
                continue;
            }
            projects.push(json!({
                "name": r.id,
                "display_name": r.name,
                "path": r.path,
                "is_git": path.join(".git").exists(),
                "file_count": count_files(&path, 0),
                "language": read_project_language(&path),
            }));
        }
        return Json(json!({
            "mode": "agent-ui",
            "projects_dir": home_dir().display().to_string(),
            "projects": projects,
        }));
    }
    let _unused = std::fs::create_dir_all(&st.projects_dir);
    let mut projects = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&st.projects_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let is_git = path.join(".git").exists();
            let file_count = count_files(&path, 0);
            let language = read_project_language(&path);
            projects.push(json!({
                "name": name,
                "path": path.display().to_string(),
                "is_git": is_git,
                "file_count": file_count,
                "language": language,
            }));
        }
    }
    projects.sort_by(|a, b| {
        a.get("name")
            .and_then(Value::as_str)
            .cmp(&b.get("name").and_then(Value::as_str))
    });
    Json(json!({
        "projects_dir": st.projects_dir.display().to_string(),
        "projects": projects,
    }))
}

#[derive(Debug, Deserialize)]
struct CreateProjectReq {
    name: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default = "default_true")]
    git_init: bool,
    #[serde(default = "default_true")]
    create_readme: bool,
}

const fn default_true() -> bool {
    true
}

async fn api_create_project(
    State(st): State<CodewebState>,
    Json(req): Json<CreateProjectReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let clean = validate_project_name(&req.name)?;
    let _unused = std::fs::create_dir_all(&st.projects_dir);
    let dir = st.projects_dir.join(&clean);
    if dir.exists() {
        return Err((
            StatusCode::CONFLICT,
            Json(json!({ "error": format!("Project '{clean}' already exists") })),
        ));
    }
    std::fs::create_dir_all(&dir).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Failed to create directory: {e}") })),
        )
    })?;

    let language = normalize_language(req.language.as_deref().unwrap_or("web"));
    let _unused = write_project_language(&dir, &language);

    if req.create_readme {
        let readme = format!(
            "# {clean}\n\nLanguage: {}\n\nCreated with Cobalt Code Web.\nRuns inside its own Docker project container bound to this directory.\n",
            match language.as_str() {
                "rust" => "Rust",
                "wasm" => "WASM Game (WebAssembly + Canvas)",
                _ => "Web (HTML/CSS/JS/TS)",
            }
        );
        let _unused = std::fs::write(dir.join("README.md"), readme);
    }

    match language.as_str() {
        "rust" => {
            let crate_name: String = clean
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let crate_name = if crate_name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit())
            {
                format!("app_{crate_name}")
            } else if crate_name.is_empty() {
                "app".to_string()
            } else {
                crate_name
            };
            let _unused = std::fs::create_dir_all(dir.join("src"));
            let _unused = std::fs::write(
                dir.join("Cargo.toml"),
                format!(
                    "[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"
                ),
            );
            let _unused = std::fs::write(
                dir.join("src/main.rs"),
                "fn main() {\n    println!(\"Hello from Cobalt Code Web (Rust in Docker)!\");\n}\n",
            );
            let _unused = std::fs::write(dir.join(".gitignore"), "target/\n");
        }
        "wasm" => {
            let starter_html = format!(
                "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{clean}</title>\n<style>\nhtml,body{{margin:0;height:100%;background:#0a0b0e;color:#eceff6;font-family:system-ui,sans-serif;display:grid;place-items:center;}}\nmain{{text-align:center;padding:24px;}}\nh1{{color:#60a5fa;}}\n</style>\n</head>\n<body>\n<main>\n<h1>{clean}</h1>\n<p>WASM Game project — ask Cobalt to build your WebAssembly game here.</p>\n</main>\n</body>\n</html>\n"
            );
            let _unused = std::fs::write(dir.join("index.html"), starter_html);
        }
        _ => {
            let starter_html = format!(
                "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{clean}</title>\n<style>\nhtml,body{{margin:0;height:100%;background:#0a0b0e;color:#eceff6;font-family:system-ui,sans-serif;display:grid;place-items:center;}}\nmain{{text-align:center;padding:24px;}}\nh1{{color:#60a5fa;}}\n</style>\n</head>\n<body>\n<main>\n<h1>{clean}</h1>\n<p>Web project ready — ask Cobalt to build your app here.</p>\n</main>\n</body>\n</html>\n"
            );
            let _unused = std::fs::write(dir.join("index.html"), starter_html);
        }
    }

    let mut git_ok = false;
    if req.git_init {
        if let Ok(out) = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&dir)
            .output()
        {
            git_ok = out.status.success();
        }
    }

    Ok(Json(json!({
        "ok": true,
        "name": clean,
        "path": dir.display().to_string(),
        "is_git": git_ok,
        "language": language,
    })))
}

async fn api_delete_project(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if st.agent_ui_mode {
        let _stopped_pid = stop_worker_for_project(&st, &name).await;
        let removed = {
            let mut repos = st
                .repos
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let before = repos.len();
            repos.retain(|r| r.id != name);
            if repos.len() == before {
                false
            } else {
                save_agent_ui_repos(&repos);
                true
            }
        };
        if !removed {
            return Err((
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("Repository '{name}' not found") })),
            ));
        }
        return Ok(Json(json!({ "ok": true, "removed": name })));
    }
    let dir = resolve_project_root(&st, &name)?;
    let _stopped = stop_project_container(&st, &name).await;
    let _stopped_pid = stop_worker_for_project(&st, &name).await;
    std::fs::remove_dir_all(&dir).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Failed to delete project: {e}") })),
        )
    })?;
    Ok(Json(json!({ "ok": true, "deleted": name })))
}

#[derive(Debug, Serialize)]
struct TreeEntry {
    name: String,
    path: String,
    kind: &'static str,
    size: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    children: Vec<Self>,
}

fn build_tree(root: &Path, cur: &Path, depth: usize) -> Vec<TreeEntry> {
    if depth > 8 {
        return Vec::new();
    }
    let Ok(rd) = std::fs::read_dir(cur) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | ".cobalt" | "target" | "node_modules"
        ) {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if path.is_dir() {
            let children = build_tree(root, &path, depth + 1);
            dirs.push(TreeEntry {
                name,
                path: rel,
                kind: "dir",
                size: None,
                children,
            });
        } else {
            let size = entry.metadata().ok().map(|m| m.len());
            files.push(TreeEntry {
                name,
                path: rel,
                kind: "file",
                size,
                children: Vec::new(),
            });
        }
    }
    dirs.sort_by_key(|a| a.name.to_lowercase());
    files.sort_by_key(|a| a.name.to_lowercase());
    dirs.extend(files);
    dirs
}

async fn api_project_tree(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let entries = build_tree(&root, &root, 0);
    Ok(Json(json!({
        "project": name,
        "entries": entries,
    })))
}

#[derive(Debug, Deserialize)]
struct FileQuery {
    path: String,
}

async fn api_read_file(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<FileQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let target = resolve_safe_subpath(&root, &q.path)?;
    if !target.is_file() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Target is not a regular file" })),
        ));
    }
    let meta = std::fs::metadata(&target).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{e}") })),
        )
    })?;
    let size = meta.len();
    if size > 2 * 1024 * 1024 {
        return Ok(Json(json!({
            "path": q.path,
            "size": size,
            "binary": true,
            "content": null,
        })));
    }
    let bytes = std::fs::read(&target).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{e}") })),
        )
    })?;
    let is_binary = bytes.iter().take(8192).any(|&b| b == 0);
    if is_binary {
        return Ok(Json(json!({
            "path": q.path,
            "size": size,
            "binary": true,
            "content": null,
        })));
    }
    let content = String::from_utf8_lossy(&bytes).to_string();
    Ok(Json(json!({
        "path": q.path,
        "size": size,
        "binary": false,
        "content": content,
    })))
}

async fn api_download_file(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<FileQuery>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let target = resolve_safe_subpath(&root, &q.path)?;
    if !target.is_file() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Target is not a regular file" })),
        ));
    }
    let bytes = tokio::fs::read(&target).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{e}") })),
        )
    })?;
    let filename = target
        .file_name()
        .map_or_else(
            || "download".to_string(),
            |s| s.to_string_lossy().to_string(),
        )
        .replace('"', "_");

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(mime_for_path(&target)),
    );
    if let Ok(val) = HeaderValue::from_str(&format!("attachment; filename=\"{filename}\"")) {
        headers.insert(header::CONTENT_DISPOSITION, val);
    }
    Ok((StatusCode::OK, headers, bytes).into_response())
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs" | "cjs") => "application/javascript; charset=utf-8",
        Some("ts" | "tsx" | "jsx" | "txt" | "md" | "glsl" | "wgsl" | "vert" | "frag") => {
            "text/plain; charset=utf-8"
        }
        Some("css") => "text/css; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("json" | "map") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("ogg") => "audio/ogg",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("woff") => "font/woff",
        Some("woff2") => "font/woff2",
        Some("ttf") => "font/ttf",
        _ => "application/octet-stream",
    }
}

#[derive(Debug, Clone, Serialize)]
struct PreviewTarget {
    path: String,
    kind: String,
    preview_url: String,
    is_wasm: bool,
    mtime_ms: u64,
    priority: u8,
}

fn collect_preview_targets(
    project_name: &str,
    root: &Path,
    cur: &Path,
    depth: usize,
    out: &mut Vec<PreviewTarget>,
) {
    if depth > 6 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(cur) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(name.as_str(), ".git" | ".cobalt" | "node_modules") {
            continue;
        }
        // Inside Rust target/, only descend into wasm32* build outputs so we discover compiled .wasm games
        if name == "target" && depth == 0 {
            let target_dir = entry.path();
            if let Ok(trd) = std::fs::read_dir(&target_dir) {
                for te in trd.flatten() {
                    let tn = te.file_name().to_string_lossy().to_string();
                    if tn.starts_with("wasm32") && te.path().is_dir() {
                        collect_preview_targets(project_name, root, &te.path(), depth + 2, out);
                    }
                }
            }
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_preview_targets(project_name, root, &path, depth + 1, out);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map_or_else(String::new, str::to_ascii_lowercase);
        // Images (including animated GIF/SVG) render inline as preview boxes, not GUI overlays.
        if !matches!(
            ext.as_str(),
            "html" | "htm" | "js" | "mjs" | "ts" | "tsx" | "jsx" | "wasm"
        ) {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let mtime_ms = entry
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let lower_name = name.to_ascii_lowercase();
        let is_wasm = ext == "wasm";
        let priority = match ext.as_str() {
            "html" | "htm" if lower_name == "index.html" && depth == 0 => 0,
            "html" | "htm" if lower_name == "index.html" => 1,
            "html" | "htm" => 2,
            "wasm" => 3,
            "js" | "mjs" | "ts" | "tsx" | "jsx" => 4,
            _ => 6,
        };
        let preview_url = if matches!(ext.as_str(), "html" | "htm") {
            format!("/preview/{project_name}/{rel}")
        } else {
            format!("/preview-runner/{project_name}?path={rel}")
        };
        out.push(PreviewTarget {
            path: rel,
            kind: ext,
            preview_url,
            is_wasm,
            mtime_ms,
            priority,
        });
    }
}

fn list_project_previews(project_name: &str, root: &Path) -> Vec<PreviewTarget> {
    let mut targets = Vec::new();
    collect_preview_targets(project_name, root, root, 0, &mut targets);
    let has_wasm = targets.iter().any(|t| t.is_wasm);
    if has_wasm {
        for t in &mut targets {
            if matches!(t.kind.as_str(), "html" | "htm") {
                t.is_wasm = true;
            }
        }
    }
    targets.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| b.mtime_ms.cmp(&a.mtime_ms))
    });
    targets
}

async fn api_project_previews(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let targets = list_project_previews(&name, &root);
    Ok(Json(json!({
        "project": name,
        "previews": targets,
    })))
}

async fn api_preview_root(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    proxy_preview_to_container(&st, &name, &root, "").await
}

async fn api_preview_asset(
    State(st): State<CodewebState>,
    AxumPath((name, rel)): AxumPath<(String, String)>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    // Validate containment (also rejects traversal) before proxying to the project container.
    let _target = resolve_safe_subpath(&root, &rel)?;
    proxy_preview_to_container(&st, &name, &root, &rel).await
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTML/JS/WASM preview runner endpoint"
)]
async fn api_preview_runner(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<FileQuery>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let target = resolve_safe_subpath(&root, &q.path)?;
    if !target.is_file() {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Preview target not found" })),
        ));
    }
    let ext = target
        .extension()
        .and_then(|e| e.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase);

    if matches!(ext.as_str(), "html" | "htm") {
        return proxy_preview_to_container(&st, &name, &root, &q.path).await;
    }

    let asset_url = format!("/preview/{name}/{}", q.path.replace(' ', "%20"));
    let safe_path = q
        .path
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let asset_url_json = serde_json::to_string(&asset_url).unwrap_or_else(|_| "\"\"".to_string());

    let html = match ext.as_str() {
        "svg" => format!(
            r#"<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;height:100%;background:#0a0b0e;display:flex;align-items:center;justify-content:center;overflow:auto;}}
img{{max-width:96%;max-height:96%;object-fit:contain;}}
</style></head><body><img src={asset_url_json} alt="{safe_path}" /></body></html>"#
        ),
        "wasm" => format!(
            r#"<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;padding:16px;background:#0a0b0e;color:#eceff6;font-family:ui-monospace,Menlo,monospace;font-size:13px;}}
h3{{margin:0 0 10px;font-size:14px;color:#3B82F6;}}
.grid{{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;}}
button{{background:#151821;color:#eceff6;border:1px solid #2b3245;border-radius:6px;padding:6px 10px;cursor:pointer;font-family:inherit;}}
button:hover{{border-color:#3B82F6;}}
canvas{{display:block;margin:10px 0;background:#11131a;border:1px solid #222736;border-radius:6px;max-width:100%;}}
pre{{background:#101218;border:1px solid #222736;border-radius:6px;padding:10px;overflow:auto;max-height:240px;white-space:pre-wrap;}}
</style></head><body>
<h3>WASM Module: {safe_path}</h3>
<canvas id="canvas" width="640" height="360"></canvas>
<div class="grid" id="exports"></div>
<pre id="log">Loading WebAssembly module...</pre>
<script>
const logEl = document.getElementById('log');
const expEl = document.getElementById('exports');
const log = (...a) => {{ logEl.textContent += '\n' + a.map(x => typeof x === 'object' ? JSON.stringify(x) : String(x)).join(' '); }};
(async () => {{
  try {{
    const url = {asset_url_json};
    let inst;
    const imports = {{ env: {{ log: (v) => log('[wasm]', v), abort: () => log('[wasm] abort()') }} }};
    if (WebAssembly.instantiateStreaming) {{
      try {{
        inst = (await WebAssembly.instantiateStreaming(fetch(url), imports)).instance;
      }} catch (_) {{
        const bytes = await (await fetch(url)).arrayBuffer();
        inst = (await WebAssembly.instantiate(bytes, imports)).instance;
      }}
    }} else {{
      const bytes = await (await fetch(url)).arrayBuffer();
      inst = (await WebAssembly.instantiate(bytes, imports)).instance;
    }}
    const keys = Object.keys(inst.exports);
    logEl.textContent = 'Loaded ' + url + '\nExports: ' + (keys.join(', ') || '(none)');
    for (const k of keys) {{
      const fn = inst.exports[k];
      if (typeof fn === 'function') {{
        const b = document.createElement('button');
        b.textContent = k + '()';
        b.onclick = () => {{ try {{ log(k + '() =>', fn()); }} catch (e) {{ log(k + ' error:', e.message); }} }};
        expEl.appendChild(b);
      }}
    }}
    if (typeof inst.exports._start === 'function') {{ log('Auto-running _start()...'); inst.exports._start(); }}
    else if (typeof inst.exports.main === 'function') {{ log('Auto-running main() =>', inst.exports.main()); }}
  }} catch (e) {{
    logEl.textContent = 'WASM load error: ' + e.message + '\n(If this is a wasm-bindgen/Emscripten game, preview its index.html directly.)';
  }}
}})();
</script></body></html>"#
        ),
        _ => format!(
            r#"<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;}}
body{{margin:0;padding:14px;background:#0a0b0e;color:#eceff6;font-family:system-ui,sans-serif;}}
#stage{{min-height:140px;margin-bottom:10px;}}
canvas{{max-width:100%;border:1px solid #222736;border-radius:6px;background:#11131a;}}
#console{{background:#101218;border:1px solid #222736;border-radius:7px;padding:10px;font-family:ui-monospace,Menlo,monospace;font-size:12px;white-space:pre-wrap;color:#b4bdd0;max-height:220px;overflow:auto;}}
.err{{color:#ff8e97;}}
</style></head><body>
<div id="app"></div>
<div id="stage"></div>
<div id="console">▶ Running {safe_path}…</div>
<script type="module">
const out = document.getElementById('console');
const append = (cls, args) => {{
  const line = document.createElement('div');
  if (cls) line.className = cls;
  line.textContent = args.map(a => typeof a === 'object' ? JSON.stringify(a, null, 2) : String(a)).join(' ');
  out.appendChild(line);
  out.scrollTop = out.scrollHeight;
}};
const origLog = console.log, origErr = console.error, origWarn = console.warn;
console.log = (...a) => {{ origLog(...a); append('', a); }};
console.warn = (...a) => {{ origWarn(...a); append('', ['[warn]', ...a]); }};
console.error = (...a) => {{ origErr(...a); append('err', ['[error]', ...a]); }};
window.addEventListener('error', (e) => append('err', ['Error:', e.message]));
window.addEventListener('unhandledrejection', (e) => append('err', ['Unhandled:', e.reason]));

function stripTs(src) {{
  return src
    .replace(/^\s*export\s+type\s+[^;]+;/gm, '')
    .replace(/^\s*type\s+\w+\s*=\s*[^;]+;/gm, '')
    .replace(/^\s*(?:export\s+)?interface\s+\w+[^{{]*\{{[\s\S]*?\}}/gm, '')
    .replace(/(function\s+\w+\s*\([^)]*\))\s*:\s*[^\{{\n]+(?=\s*\{{)/g, '$1')
    .replace(/(\b(?:const|let|var)\s+\w+)\s*:\s*[^=;\n]+(?=\s*=)/g, '$1')
    .replace(/(\w+)\s*:\s*(?:string|number|boolean|any|void|unknown|never|null|undefined|Record<[^>]+>|Array<[^>]+>|[A-Z]\w*(?:\[\])?)(?=[,)=])/g, '$1')
    .replace(/\s+as\s+[A-Za-z0-9_<>\[\]| ]+/g, '');
}}

const url = {asset_url_json};
const isTs = /\.(ts|tsx|jsx)$/i.test(url);
try {{
  if (isTs) {{
    const src = await (await fetch(url)).text();
    const js = stripTs(src);
    const blob = new Blob([js], {{ type: 'application/javascript' }});
    await import(URL.createObjectURL(blob));
  }} else {{
    await import(url + '?t=' + Date.now());
  }}
}} catch (e) {{
  append('err', ['Runtime error:', e.message || String(e)]);
}}
</script></body></html>"#
        ),
    };

    Ok(Html(html).into_response())
}

#[derive(Debug, Deserialize)]
struct AgentStreamReq {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    command: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
    #[serde(default)]
    agent: Option<String>,
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "accepted for wire compatibility with frontend session tracking"
    )]
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AgentConnectReq {
    #[serde(default)]
    agent: Option<String>,
}

static AGENT_HTTP_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
});
static AGENT_SSE_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
});

fn pick_free_local_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("Failed to bind ephemeral localhost port for cobalt-bin serve")?;
    Ok(listener.local_addr()?.port())
}

fn codeweb_project_system_note(root: &Path, language: &str) -> String {
    let workspace = format!(
        "## Project Workspace & Runtime\nYour working directory `{}` IS the project directory on the host. Create and edit ALL project files directly inside this directory using `write` and `edit` tools — NEVER just print code blocks in chat instead of editing files on disk. Do NOT search `/workspace`, `/home/albert/agent-sandbox`, or call `docker exec` — Cobalt automatically runs this project in its own Docker container to serve previews and the Build button runs container builds.",
        root.display()
    );
    let lang_note = match language {
        "rust" => format!(
            "## Project Language & Runtime\nThis project's language is Rust. Create a Cargo project under `{}` (`Cargo.toml`, `src/main.rs` or `src/lib.rs`). Build with `cargo build --release`.",
            root.display()
        ),
        "wasm" => format!(
            "## Project Language & Runtime\nThis project is a WASM Game. Deliver a complete browser-playable game under `{}`: create `index.html` at the project root plus JS/CSS and WebAssembly assets.",
            root.display()
        ),
        _ => format!(
            "## Project Language & Runtime\nThis project's language is Web (HTML/CSS/JS/TS). Build browser-runnable files directly under `{}` and prefer `index.html` at the project root for the live interactive preview.",
            root.display()
        ),
    };
    format!("{workspace}\n\n{lang_note}")
}

#[expect(
    clippy::significant_drop_tightening,
    reason = "guard serializes check-and-spawn of the shared cobalt-bin serve sidecar"
)]
async fn ensure_agent_server(st: &CodewebState, cobalt_bin: &Path) -> Result<(String, u32)> {
    let mut guard = st.agent_server.lock().await;
    if let Some(proc_info) = guard.as_mut() {
        if matches!(proc_info.child.try_wait(), Ok(None)) {
            return Ok((proc_info.base_url.clone(), proc_info.pid));
        }
        let _unused = proc_info.child.start_kill();
        *guard = None;
    }

    let port = pick_free_local_port()?;
    let base_url = format!("http://127.0.0.1:{port}");
    let mut cmd = tokio::process::Command::new(cobalt_bin);
    cmd.env("LOCAL_AI_URL", "http://127.0.0.1:8080/v1")
        .env("NO_COLOR", "1")
        .env("CARGO_INCREMENTAL", "0")
        .env("OPENCODE_AUTO_APPROVE", "1")
        .arg("serve")
        .arg("--hostname")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let mut child = cmd.spawn().context("Failed to spawn cobalt-bin serve")?;
    let pid = child.id().unwrap_or(0);
    let health_url = format!("{base_url}/health");

    let mut ready = false;
    for _ in 0..300 {
        if !matches!(child.try_wait(), Ok(None)) {
            bail!("cobalt-bin serve exited before becoming healthy");
        }
        if let Ok(resp) = AGENT_HTTP_CLIENT.get(&health_url).send().await {
            if resp.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    if !ready {
        let _unused = child.start_kill();
        bail!("Timed out waiting for cobalt-bin serve to become healthy at {health_url}");
    }

    *guard = Some(AgentServerProcess {
        pid,
        base_url: base_url.clone(),
        child,
    });
    Ok((base_url, pid))
}

async fn create_remote_session(base_url: &str, root: &Path, agent: &str) -> Result<String> {
    let dir_str = root.to_string_lossy();
    let encoded_dir = percent_encode_query_value(&dir_str);
    let url = format!("{base_url}/session?directory={encoded_dir}");
    let resp = AGENT_HTTP_CLIENT
        .post(&url)
        .json(&json!({ "agent": agent }))
        .send()
        .await
        .context("Failed to create opencode-server session")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("POST {url} failed ({status}): {body}");
    }
    let v: Value = resp
        .json()
        .await
        .context("Invalid JSON from POST /session")?;
    let sid = v
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("POST /session response missing id"))?;
    Ok(sid.to_string())
}

fn percent_encode_query_value(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("%{b:02X}"));
        }
    }
    out
}

async fn ensure_project_session(
    st: &CodewebState,
    project_key: &str,
    root: &Path,
    cobalt_bin: &Path,
    model_id: &str,
    agent: &str,
) -> Result<(String, u32, ProjectSession, bool)> {
    let spawn_lock = {
        let mut locks = st.session_locks.lock().await;
        locks
            .entry(project_key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };
    let _spawn_guard = spawn_lock.lock().await;

    let (base_url, pid) = ensure_agent_server(st, cobalt_bin).await?;

    let existing = { st.project_sessions.lock().await.get(project_key).cloned() };
    if let Some(mut sess) = existing {
        if sess.directory == root && sess.model_id == model_id {
            if sess.agent != agent {
                sess.agent = agent.to_string();
                st.project_sessions
                    .lock()
                    .await
                    .insert(project_key.to_string(), sess.clone());
            }
            return Ok((base_url, pid, sess, true));
        }
        let _unused = AGENT_HTTP_CLIENT
            .delete(format!("{base_url}/session/{}", sess.session_id))
            .send()
            .await;
        let _unused = clear_cobalt_context(Some(&sess.session_id)).await;
    }

    let session_id = create_remote_session(&base_url, root, agent).await?;
    let sess = ProjectSession {
        session_id,
        directory: root.to_path_buf(),
        model_id: model_id.to_string(),
        agent: agent.to_string(),
    };
    st.project_sessions
        .lock()
        .await
        .insert(project_key.to_string(), sess.clone());
    Ok((base_url, pid, sess, false))
}

async fn active_agent_server_url(st: &CodewebState) -> Option<(String, u32)> {
    let mut guard = st.agent_server.lock().await;
    if let Some(proc_info) = guard.as_mut() {
        if matches!(proc_info.child.try_wait(), Ok(None)) {
            return Some((proc_info.base_url.clone(), proc_info.pid));
        }
        let _unused = proc_info.child.start_kill();
        *guard = None;
    }
    None
}

async fn api_agent_connect(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    body: Option<Json<AgentConnectReq>>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let Some(cobalt_bin) = st.cobalt_bin.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "cobalt-bin not found in ~/.local/bin or PATH" })),
        ));
    };
    let llm = detect_loaded_llm().await;
    let Some(model_id) = llm.model_id.clone().filter(|_| llm.ready) else {
        return Ok(Json(json!({
            "connected": false,
            "loading": llm.loading,
            "model": llm.model_id,
        })));
    };
    let agent = body
        .and_then(|Json(b)| b.agent)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "build".to_string());

    match ensure_project_session(&st, &name, &root, &cobalt_bin, &model_id, &agent).await {
        Ok((_base_url, pid, sess, reused)) => Ok(Json(json!({
            "connected": true,
            "reused": reused,
            "model": sess.model_id,
            "agent": sess.agent,
            "session_id": sess.session_id,
            "pid": pid,
            "backend": "opencode-server",
        }))),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{e:#}") })),
        )),
    }
}

async fn api_agent_reset(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Json<Value> {
    let old = { st.project_sessions.lock().await.remove(&name) };
    let server = active_agent_server_url(&st).await;
    if let Some(old_sess) = old {
        if let Some((ref base_url, _)) = server {
            let _unused = AGENT_HTTP_CLIENT
                .delete(format!("{base_url}/session/{}", old_sess.session_id))
                .send()
                .await;
        }
        let _unused = clear_cobalt_context(Some(&old_sess.session_id)).await;

        if let Some((ref base_url, _)) = server {
            if let Ok(new_sid) =
                create_remote_session(base_url, &old_sess.directory, &old_sess.agent).await
            {
                let sess = ProjectSession {
                    session_id: new_sid.clone(),
                    directory: old_sess.directory,
                    model_id: old_sess.model_id,
                    agent: old_sess.agent,
                };
                st.project_sessions.lock().await.insert(name, sess);
                return Json(json!({ "ok": true, "session_id": new_sid }));
            }
        }
    }
    Json(json!({ "ok": true, "session_id": null }))
}

/// Aborts an active project turn in `opencode-server` and clears its live Cobalt Server context
/// without killing the shared `cobalt-bin serve` process.
async fn stop_worker_for_project(st: &CodewebState, name: &str) -> Option<u32> {
    let sess = { st.project_sessions.lock().await.get(name).cloned() };
    let server = active_agent_server_url(st).await;
    let mut pid: Option<u32> = None;
    if let (Some((base_url, server_pid)), Some(s)) = (server, sess) {
        pid = Some(server_pid);
        let _unused = AGENT_HTTP_CLIENT
            .post(format!("{base_url}/session/{}/abort", s.session_id))
            .send()
            .await;
        let _unused = clear_cobalt_context(Some(&s.session_id)).await;
    }
    pid
}

async fn api_agent_stop(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Json<Value> {
    let stopped_pid = stop_worker_for_project(&st, &name).await;
    Json(json!({ "ok": true, "stopped_pid": stopped_pid }))
}

#[derive(Debug, Deserialize)]
struct AgentAnswerReq {
    id: String,
    #[serde(default)]
    answers: Vec<Vec<String>>,
    #[serde(default)]
    reject: bool,
}

async fn api_agent_answer(
    State(st): State<CodewebState>,
    AxumPath(_name): AxumPath<String>,
    Json(req): Json<AgentAnswerReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let Some((base_url, _pid)) = active_agent_server_url(&st).await else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "cobalt-bin serve is not running" })),
        ));
    };
    let resp = if req.reject {
        AGENT_HTTP_CLIENT
            .post(format!("{base_url}/question/{}/reject", req.id))
            .send()
            .await
    } else {
        AGENT_HTTP_CLIENT
            .post(format!("{base_url}/question/{}/reply", req.id))
            .json(&json!({ "answers": req.answers }))
            .send()
            .await
    };
    match resp {
        Ok(r) if r.status().is_success() => Ok(Json(json!({ "ok": true }))),
        Ok(r) => {
            let status = r.status();
            let text = r.text().await.unwrap_or_default();
            Err((
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(json!({ "error": text })),
            ))
        }
        Err(e) => Err((
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to forward question answer: {e}") })),
        )),
    }
}

async fn api_agent_compact(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let Some((base_url, _pid)) = active_agent_server_url(&st).await else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "No active agent server for this project" })),
        ));
    };
    let Some(sess) = st.project_sessions.lock().await.get(&name).cloned() else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "No active session for this project" })),
        ));
    };
    let resp = AGENT_HTTP_CLIENT
        .post(format!("{base_url}/session/{}/compaction", sess.session_id))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Compaction request failed: {e}") })),
            )
        })?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(json!({ "error": text })),
        ));
    }
    let _unused = clear_cobalt_context(Some(&sess.session_id)).await;
    Ok(Json(json!({
        "type": "compacted",
        "sessionID": sess.session_id,
        "summary": "Session compacted",
    })))
}

async fn api_agent_undo(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let Some((base_url, _pid)) = active_agent_server_url(&st).await else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "No active agent server for this project" })),
        ));
    };
    let Some(sess) = st.project_sessions.lock().await.get(&name).cloned() else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "No active session for this project" })),
        ));
    };
    let resp = AGENT_HTTP_CLIENT
        .post(format!("{base_url}/session/{}/undo", sess.session_id))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Undo request failed: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if status.is_success() {
        Ok(Json(body))
    } else {
        Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ))
    }
}

async fn api_agent_status(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Json<Value> {
    let llm = detect_loaded_llm().await;
    let server = active_agent_server_url(&st).await;
    let sess = { st.project_sessions.lock().await.get(&name).cloned() };
    let (pid, worker) = match (server, sess) {
        (Some((base_url, server_pid)), Some(s)) => {
            let mut message_count: usize = 0;
            if let Ok(resp) = AGENT_HTTP_CLIENT
                .get(format!("{base_url}/session/{}/message", s.session_id))
                .send()
                .await
            {
                if let Ok(v) = resp.json::<Value>().await {
                    if let Some(arr) = v.as_array() {
                        message_count = arr.len();
                    }
                }
            }
            (
                Some(server_pid),
                json!({
                    "sessionID": s.session_id,
                    "model": s.model_id,
                    "agent": s.agent,
                    "message_count": message_count,
                    "backend": "opencode-server",
                }),
            )
        }
        (Some((_, server_pid)), None) => (
            Some(server_pid),
            json!({ "error": "No active session for this project", "backend": "opencode-server" }),
        ),
        (None, _) => (
            None,
            json!({ "error": "No active agent worker for this project" }),
        ),
    };
    Json(json!({
        "ok": true,
        "project": name,
        "pid": pid,
        "worker": worker,
        "llm": llm,
    }))
}

async fn ensure_server_for_proxy(
    st: &CodewebState,
) -> Result<String, (StatusCode, Json<Value>)> {
    let Some(cobalt_bin) = st.cobalt_bin.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "cobalt-bin not found in ~/.local/bin or PATH" })),
        ));
    };
    let (base_url, _pid) = ensure_agent_server(st, &cobalt_bin)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": format!("{e:#}") }))))?;
    Ok(base_url)
}

async fn ensure_session_id_for_project(
    st: &CodewebState,
    name: &str,
) -> Result<(String, String), (StatusCode, Json<Value>)> {
    let root = resolve_project_root(st, name)?;
    let Some(cobalt_bin) = st.cobalt_bin.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "cobalt-bin not found in ~/.local/bin or PATH" })),
        ));
    };
    let llm = detect_loaded_llm().await;
    let model_id = llm.model_id.unwrap_or_default();
    let (base_url, _pid, sess, _reused) =
        ensure_project_session(st, name, &root, &cobalt_bin, &model_id, "build")
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": format!("{e:#}") }))))?;
    Ok((base_url, sess.session_id))
}

async fn api_agent_sessions(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let base_url = ensure_server_for_proxy(&st).await?;
    let active_sid = st
        .project_sessions
        .lock()
        .await
        .get(&name)
        .map(|s| s.session_id.clone());
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/session"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let v: Value = resp.json().await.unwrap_or_else(|_| json!([]));
    let root_str = root.to_string_lossy().to_string();
    let sessions: Vec<Value> = v
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|s| {
            s.get("directory")
                .and_then(Value::as_str)
                .is_none_or(|d| d == root_str)
        })
        .map(|mut s| {
            let sid = s.get("id").and_then(Value::as_str).unwrap_or("");
            let is_active = active_sid.as_deref() == Some(sid);
            if let Some(obj) = s.as_object_mut() {
                obj.insert("active".to_string(), json!(is_active));
            }
            s
        })
        .collect();
    Ok(Json(json!({
        "ok": true,
        "sessions": sessions,
        "active_session_id": active_sid,
    })))
}

async fn api_agent_session_select(
    State(st): State<CodewebState>,
    AxumPath((name, sid)): AxumPath<(String, String)>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let base_url = ensure_server_for_proxy(&st).await?;
    let llm = detect_loaded_llm().await;
    let model_id = llm.model_id.unwrap_or_default();
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/session/{sid}/message"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(json!({ "error": text })),
        ));
    }
    let messages: Value = resp.json().await.unwrap_or_else(|_| json!([]));
    st.project_sessions.lock().await.insert(
        name,
        ProjectSession {
            session_id: sid.clone(),
            directory: root,
            model_id,
            agent: "build".to_string(),
        },
    );
    Ok(Json(json!({
        "ok": true,
        "session_id": sid,
        "messages": messages,
    })))
}

#[derive(Debug, Deserialize)]
struct RenameSessionReq {
    title: String,
}

async fn api_agent_rename(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<RenameSessionReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (base_url, sid) = ensure_session_id_for_project(&st, &name).await?;
    let resp = AGENT_HTTP_CLIENT
        .patch(format!("{base_url}/session/{sid}/title"))
        .json(&json!({ "title": req.title }))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if status.is_success() {
        Ok(Json(json!({ "ok": true, "session": body })))
    } else {
        Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ))
    }
}

#[derive(Debug, Deserialize, Default)]
struct ForkSessionReq {
    #[serde(default)]
    message_id: Option<String>,
}

async fn api_agent_fork(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    body: Option<Json<ForkSessionReq>>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (base_url, sid) = ensure_session_id_for_project(&st, &name).await?;
    let req_body = json!({
        "message_id": body.and_then(|Json(b)| b.message_id),
    });
    let resp = AGENT_HTTP_CLIENT
        .post(format!("{base_url}/session/{sid}/fork"))
        .json(&req_body)
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(val),
        ));
    }
    let forked_id = val
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !forked_id.is_empty() {
        if let Some(sess) = st.project_sessions.lock().await.get_mut(&name) {
            sess.session_id = forked_id.clone();
        }
    }
    Ok(Json(json!({
        "ok": true,
        "session_id": forked_id,
        "session": val,
    })))
}

async fn api_agent_share(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (base_url, sid) = ensure_session_id_for_project(&st, &name).await?;
    let resp = AGENT_HTTP_CLIENT
        .post(format!("{base_url}/session/{sid}/share"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if status.is_success() {
        Ok(Json(json!({ "ok": true, "share": val })))
    } else {
        Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(val),
        ))
    }
}

async fn api_agent_unshare(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (base_url, sid) = ensure_session_id_for_project(&st, &name).await?;
    let resp = AGENT_HTTP_CLIENT
        .delete(format!("{base_url}/session/{sid}/share"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if status.is_success() {
        Ok(Json(json!({ "ok": true, "result": val })))
    } else {
        Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(val),
        ))
    }
}

async fn api_agent_agents(
    State(st): State<CodewebState>,
    AxumPath(_name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let base_url = ensure_server_for_proxy(&st).await?;
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/agent"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let val: Value = resp.json().await.unwrap_or_else(|_| json!([]));
    Ok(Json(json!({ "ok": true, "agents": val })))
}

async fn api_agent_mcps(
    State(st): State<CodewebState>,
    AxumPath(_name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let base_url = ensure_server_for_proxy(&st).await?;
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/mcp"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    Ok(Json(json!({ "ok": true, "mcps": val })))
}

async fn api_agent_skills(
    State(st): State<CodewebState>,
    AxumPath(_name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let base_url = ensure_server_for_proxy(&st).await?;
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/skill"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let val: Value = resp.json().await.unwrap_or_else(|_| json!([]));
    Ok(Json(json!({ "ok": true, "skills": val })))
}

async fn api_agent_commands(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let base_url = ensure_server_for_proxy(&st).await?;
    let encoded_dir = percent_encode_query_value(&root.to_string_lossy());
    let resp = AGENT_HTTP_CLIENT
        .get(format!("{base_url}/command?directory={encoded_dir}"))
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.to_string() }))))?;
    let val: Value = resp.json().await.unwrap_or_else(|_| json!([]));
    Ok(Json(json!({ "ok": true, "commands": val })))
}

async fn api_models() -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let resp = client
        .get("http://127.0.0.1:8080/api/v1/cobalt/models")
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to reach Cobalt Server: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if status.is_success() {
        Ok(Json(body))
    } else {
        Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ))
    }
}

#[derive(Debug, Deserialize)]
struct ModelSwitchReq {
    id: String,
}

async fn api_models_switch(
    State(st): State<CodewebState>,
    Json(req): Json<ModelSwitchReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;
    let resp = client
        .post("http://127.0.0.1:8080/api/v1/cobalt/switch")
        .json(&json!({ "id": req.id }))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Failed to switch model: {e}") })),
            )
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err((
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        ));
    }
    // Sessions are tied to the previously loaded model; delete them and clear their server
    // contexts so the next prompt starts a fresh session against the new model.
    let sessions: Vec<ProjectSession> = st.project_sessions.lock().await.drain().map(|(_, s)| s).collect();
    let server = active_agent_server_url(&st).await;
    for s in sessions {
        if let Some((ref base_url, _)) = server {
            let _unused = AGENT_HTTP_CLIENT
                .delete(format!("{base_url}/session/{}", s.session_id))
                .send()
                .await;
        }
        let _unused = clear_cobalt_context(Some(&s.session_id)).await;
    }
    Ok(Json(body))
}

fn strip_ansi_codes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && matches!(chars.peek(), Some('[')) {
            chars.next();
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() || ch == '~' {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive SSE stream bridge between codeweb and opencode-server"
)]
async fn api_agent_stream(
    State(st): State<CodewebState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<AgentStreamReq>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, Json<Value>)> {
    let root = resolve_project_root(&st, &name)?;
    let Some(cobalt_bin) = st.cobalt_bin.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "cobalt-bin not found in ~/.local/bin or PATH" })),
        ));
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(256);
    let st_clone = st;
    let project_key = name;
    let agent = req
        .agent
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("build")
        .to_string();

    tokio::spawn(async move {
        let _unused = tx
            .send(Ok(Event::default().data(
                json!({ "status": "Checking model on Cobalt Server…" }).to_string(),
            )))
            .await;
        let llm = detect_loaded_llm().await;

        if llm.loading && !llm.ready {
            let loading_name = llm.model_id.as_deref().unwrap_or("LLM");
            let payload = json!({
                "error": format!("Model '{loading_name}' is loading on Cobalt Server (:8080). Wait a few seconds and send again."),
                "loading": true,
                "model": llm.model_id,
            });
            let _unused = tx
                .send(Ok(Event::default().data(payload.to_string())))
                .await;
            let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        }

        let Some(loaded_model) = llm.model_id.clone().filter(|_| llm.ready) else {
            let payload = json!({
                "error": "No LLM is currently ready on Cobalt Server (:8080). Load an LLM in Cobalt Server first (check VRAM / context size if it failed to load), then retry."
            });
            let _unused = tx
                .send(Ok(Event::default().data(payload.to_string())))
                .await;
            let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        };

        let _unused = tx
            .send(Ok(Event::default().data(
                json!({ "status": format!("Connecting to cobalt-agent server on {loaded_model}…") })
                    .to_string(),
            )))
            .await;
        let (base_url, _pid, sess, reused) = match ensure_project_session(
            &st_clone,
            &project_key,
            &root,
            &cobalt_bin,
            &loaded_model,
            &agent,
        )
        .await
        {
            Ok(tuple) => tuple,
            Err(e) => {
                let payload =
                    json!({ "error": format!("Failed to connect to cobalt-agent server: {e:#}") });
                let _unused = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };

        let session_id = sess.session_id.clone();

        // Subscribe to opencode-server's SSE event stream BEFORE posting the prompt
        // so zero early events are missed.
        let event_resp = match AGENT_SSE_CLIENT
            .get(format!("{base_url}/event"))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let payload = json!({
                    "error": format!("cobalt-agent event stream returned HTTP {}", r.status())
                });
                let _unused = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
            Err(e) => {
                let payload = json!({
                    "error": format!("Failed to subscribe to cobalt-agent event stream: {e}")
                });
                let _unused = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };

        let mut byte_stream = event_resp.bytes_stream();
        let mut sse_buf = String::new();

        // Wait briefly for `server.connected` before firing POST /session/{id}/prompt
        let _ = tokio::time::timeout(Duration::from_secs(3), async {
            while let Some(chunk_res) = byte_stream.next().await {
                let Ok(chunk) = chunk_res else { break };
                sse_buf.push_str(&String::from_utf8_lossy(&chunk));
                if sse_buf.contains("server.connected") {
                    break;
                }
            }
        })
        .await;
        // Drain any initial connected frames cleanly
        while let Some(idx) = sse_buf.find("\n\n") {
            let block = sse_buf[..idx].to_string();
            sse_buf.drain(..idx + 2);
            if !block.contains("server.connected") {
                drop(block);
            }
        }

        let _unused = tx
            .send(Ok(Event::default().data(
                json!({
                    "meta": {
                        "model": loaded_model,
                        "provider": "local-ai",
                        "reused": reused,
                        "backend": "opencode-server",
                    },
                    "session_id": session_id,
                    "status": if reused {
                        format!("Sending to warm {loaded_model} session…")
                    } else {
                        format!("Prefilling context on {loaded_model}…")
                    }
                })
                .to_string(),
            )))
            .await;

        let system_note = if st_clone.agent_ui_mode {
            None
        } else {
            let language = read_project_language(&root);
            Some(codeweb_project_system_note(&root, &language))
        };

        let mut prompt_body = json!({
            "model": format!("local-ai/{loaded_model}"),
            "agent": agent,
        });
        if let Some(cmd) = req.command.as_deref().filter(|s| !s.trim().is_empty()) {
            prompt_body["command"] = json!(cmd.trim());
            if let Some(args) = req.arguments.as_deref().filter(|s| !s.trim().is_empty()) {
                prompt_body["arguments"] = json!(args.trim());
            }
        } else {
            prompt_body["message"] = json!(req.prompt);
        }
        if let Some(ref effort) = req.effort {
            if !effort.trim().is_empty() {
                prompt_body["variant"] = json!(effort);
            }
        }
        if let Some(note) = system_note {
            prompt_body["system"] = json!(note);
        }

        let prompt_resp = AGENT_HTTP_CLIENT
            .post(format!("{base_url}/session/{session_id}/prompt"))
            .json(&prompt_body)
            .send()
            .await;
        match prompt_resp {
            Ok(r) if r.status().is_success() => {}
            Ok(r) => {
                let status = r.status();
                let text = r.text().await.unwrap_or_default();
                let payload = json!({
                    "error": format!("cobalt-agent prompt failed (HTTP {status}): {text}")
                });
                let _unused = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
            Err(e) => {
                let payload = json!({
                    "error": format!("Failed to send prompt to cobalt-agent: {e}")
                });
                let _unused = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        }

        let mut part_types: HashMap<String, String> = HashMap::new();
        let mut emitted_lens: HashMap<String, usize> = HashMap::new();
        let mut tool_names: HashMap<String, String> = HashMap::new();
        let mut emitted_tool_calls: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut emitted_tool_results: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut client_disconnected = false;

        'outer: while let Some(chunk_res) = byte_stream.next().await {
            let Ok(chunk) = chunk_res else { break };
            sse_buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(sep) = sse_buf.find("\n\n") {
                let raw_block = sse_buf[..sep].to_string();
                sse_buf.drain(..sep + 2);

                let data_line = raw_block
                    .lines()
                    .find_map(|l| l.strip_prefix("data:").map(str::trim));
                let Some(data_str) = data_line else { continue };
                let Ok(env) = serde_json::from_str::<Value>(data_str) else {
                    continue;
                };
                let ev_type = env.get("type").and_then(Value::as_str).unwrap_or("");
                let props = env.get("properties").unwrap_or(&Value::Null);

                let ev_sid = env
                    .get("sessionID")
                    .and_then(Value::as_str)
                    .or_else(|| props.get("sessionID").and_then(Value::as_str))
                    .unwrap_or("");
                if ev_sid != session_id {
                    continue;
                }

                match ev_type {
                    "session.updated" => {
                        let source = env.get("source").and_then(Value::as_str).unwrap_or("");
                        if source == "prompt.final" {
                            if let Some(err) = env.get("error").and_then(Value::as_str) {
                                let cleaned = strip_ansi_codes(err);
                                if !cleaned.trim().is_empty() {
                                    let _unused = tx
                                        .send(Ok(Event::default()
                                            .data(json!({ "error": cleaned }).to_string())))
                                        .await;
                                }
                            }
                            let _unused = tx
                                .send(Ok(Event::default().data(
                                    json!({
                                        "session_id": session_id,
                                        "outcome": "completed",
                                    })
                                    .to_string(),
                                )))
                                .await;
                            break 'outer;
                        }
                    }
                    "question.asked" => {
                        let q_ev = json!({
                            "type": "question",
                            "id": props.get("id").and_then(Value::as_str).unwrap_or(""),
                            "questions": props.get("questions").cloned().unwrap_or_else(|| json!([])),
                        });
                        if tx
                            .send(Ok(
                                Event::default().data(json!({ "event": q_ev }).to_string())
                            ))
                            .await
                            .is_err()
                        {
                            client_disconnected = true;
                            break 'outer;
                        }
                    }
                    "message.part.delta" => {
                        let part_id = props
                            .get("partID")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let msg_id = props
                            .get("messageID")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let delta = props.get("delta").and_then(Value::as_str).unwrap_or("");
                        if delta.is_empty() {
                            continue;
                        }
                        let pt = props
                            .get("partType")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .or_else(|| part_types.get(&part_id).cloned())
                            .unwrap_or_else(|| "text".to_string());
                        part_types.entry(part_id.clone()).or_insert_with(|| pt.clone());
                        *emitted_lens.entry(part_id.clone()).or_insert(0) += delta.len();
                        let out_ty = if pt == "reasoning" {
                            "reasoning_delta"
                        } else {
                            "text_delta"
                        };
                        let mapped = json!({
                            "type": out_ty,
                            "message_id": msg_id,
                            "part_id": part_id,
                            "delta": delta,
                        });
                        if tx
                            .send(Ok(
                                Event::default().data(json!({ "event": mapped }).to_string())
                            ))
                            .await
                            .is_err()
                        {
                            client_disconnected = true;
                            break 'outer;
                        }
                    }
                    "message.part.updated" => {
                        let role = props.get("role").and_then(Value::as_str).unwrap_or("");
                        if role == "user" {
                            continue;
                        }
                        let Some(part) = props.get("part") else {
                            continue;
                        };
                        let part_id = part
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let msg_id = part
                            .get("messageID")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let part_ty = part.get("type").and_then(Value::as_str).unwrap_or("");

                        let mapped_opt: Option<Value> = match part_ty {
                            "reasoning" | "text" => {
                                part_types.insert(part_id.clone(), part_ty.to_string());
                                let full_text =
                                    part.get("text").and_then(Value::as_str).unwrap_or("");
                                let prev = emitted_lens.get(&part_id).copied().unwrap_or(0);
                                if full_text.len() > prev && full_text.is_char_boundary(prev) {
                                    let delta = &full_text[prev..];
                                    emitted_lens.insert(part_id.clone(), full_text.len());
                                    let out_ty = if part_ty == "reasoning" {
                                        "reasoning_delta"
                                    } else {
                                        "text_delta"
                                    };
                                    Some(json!({
                                        "type": out_ty,
                                        "message_id": msg_id,
                                        "part_id": part_id,
                                        "delta": delta,
                                    }))
                                } else {
                                    None
                                }
                            }
                            "tool" => {
                                let call_id = part
                                    .get("callID")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let status = part
                                    .pointer("/state/status")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if status == "pending" || status == "running" {
                                    let name = part
                                        .get("tool")
                                        .and_then(Value::as_str)
                                        .unwrap_or("tool")
                                        .to_string();
                                    tool_names.insert(call_id.clone(), name.clone());
                                    if emitted_tool_calls.insert(call_id.clone()) {
                                        let input = part
                                            .pointer("/state/input")
                                            .cloned()
                                            .unwrap_or_else(|| json!({}));
                                        Some(json!({
                                            "type": "tool_call",
                                            "message_id": msg_id,
                                            "part_id": part_id,
                                            "id": call_id,
                                            "name": name,
                                            "input": input,
                                        }))
                                    } else {
                                        None
                                    }
                                } else if status == "completed" || status == "error" {
                                    if emitted_tool_results.insert(call_id.clone()) {
                                        let name = tool_names
                                            .get(&call_id)
                                            .cloned()
                                            .or_else(|| {
                                                part.get("tool")
                                                    .and_then(Value::as_str)
                                                    .map(ToString::to_string)
                                            })
                                            .unwrap_or_default();
                                        let content = part
                                            .pointer("/state/output")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        Some(json!({
                                            "type": "tool_result",
                                            "message_id": msg_id,
                                            "part_id": part_id,
                                            "tool_call_id": call_id,
                                            "name": name,
                                            "content": content,
                                            "is_error": status == "error",
                                        }))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            }
                            "patch" => Some(json!({
                                "type": "patch",
                                "message_id": msg_id,
                                "part_id": part_id,
                                "filepath": part.get("path").and_then(Value::as_str).unwrap_or(""),
                                "old_string": part.get("oldString").and_then(Value::as_str).unwrap_or(""),
                                "new_string": part.get("newString").and_then(Value::as_str).unwrap_or(""),
                            })),
                            "subtask" | "agent" | "retry" | "compaction" => Some(part.clone()),
                            _ => None,
                        };

                        if let Some(mapped) = mapped_opt {
                            if tx
                                .send(Ok(Event::default()
                                    .data(json!({ "event": mapped }).to_string())))
                                .await
                                .is_err()
                            {
                                client_disconnected = true;
                                break 'outer;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if client_disconnected {
            let _unused = AGENT_HTTP_CLIENT
                .post(format!("{base_url}/session/{session_id}/abort"))
                .send()
                .await;
        }

        let previews = list_project_previews(&project_key, &root);
        let _unused = tx
            .send(Ok(
                Event::default().data(json!({ "previews": previews }).to_string())
            ))
            .await;
        let _unused = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Ok(Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()))
}
