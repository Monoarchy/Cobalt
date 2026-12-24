//! Cobalt Server — Local AI inference orchestrator, `OpenAI` proxy, TUI, `WebApp`, and GUI.

mod addons;
mod catalog;
mod chim;
mod codeweb;
mod config;
mod ctl;
mod engines;
mod gui;
mod hwdb;
mod inkling2;
mod logger;
mod memdb;
mod models;
mod monitor;
mod proxy;
mod session;
mod tui;
mod webapp;
mod webchat;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use crate::config::{
    default_models_dir_for_engine, CobaltServerConfig, EngineCategory, EngineKind,
};
use crate::engines::{detect_engines, EngineSupervisor};
use crate::models::{discover_models, format_bytes};
use crate::proxy::{run_http_server_for, AppState};
use crate::session::{
    active_webapp_pid, clear_session_snapshot, ensure_runtime_dir, is_pid_alive, kill_pid_graceful,
    load_session_snapshot, remove_webapp_pid, write_webapp_pid, WEBAPP_PORT,
};

#[derive(Parser)]
#[command(
    name = "cobalt-server",
    version,
    about = "Cobalt Server — Local AI inference server, OpenAI proxy, TUI, WebApp, and GUI"
)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "clap CLI flag struct with independent boolean flags"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Launch the native desktop GUI window (also accepts -gui)
    #[arg(long)]
    gui: bool,

    /// Launch the Cobalt Server HTTPS `WebApp` in the background on <https://0.0.0.0:9090>
    #[arg(long)]
    webapp: bool,

    /// Launch Cobalt Agent Web UI (same harness as codeweb, Add Repo folder picker) on <http://0.0.0.0:9001>
    #[arg(long = "agent-ui")]
    agent_ui: bool,

    /// Launch Cobalt Server headlessly (HTTP APIs on :8080/:8081/:8082/:8083, no WebApp/TUI/GUI)
    #[arg(long)]
    headless: bool,

    /// Run --headless directly in the foreground (for systemd / Docker) instead of detaching
    #[arg(long)]
    foreground: bool,

    /// Emit machine-readable JSON output for --headless startup and `status`
    #[arg(long)]
    json: bool,

    /// Run or manage an optional Cobalt addon (e.g. `cobalt-server -a whisper -start` / `-stop`)
    #[arg(short = 'a', long = "addon")]
    addon: Option<String>,

    /// Start the selected addon service (`cobalt-server -a whisper -start`)
    #[arg(long)]
    start: bool,

    /// Show status for the selected addon (`cobalt-server -a whisper -status`)
    #[arg(long)]
    status: bool,

    /// Download/install the selected addon from Monoarchy/cobalt-addons (`cobalt-server -a whisper -install`)
    #[arg(long)]
    install: bool,

    /// Internal: run an addon background daemon in the foreground
    #[arg(long, hide = true)]
    addon_daemon: Option<String>,

    /// Stop the running Cobalt Server daemon (or the addon specified with `-a`)
    #[arg(long)]
    stop: bool,

    /// Internal: run the `WebApp` daemon process in the foreground
    #[arg(long, hide = true)]
    webapp_daemon: bool,

    /// Internal: run the headless daemon process in the foreground
    #[arg(long, hide = true)]
    headless_daemon: bool,

    /// Bind host (default from config: 0.0.0.0)
    #[arg(long)]
    host: Option<String>,

    /// Bind port (default from config: 8080)
    #[arg(long)]
    port: Option<u16>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch interactive TUI (default)
    Tui,
    /// Run the interactive setup wizard (engine + models directory)
    Setup,
    /// Run headless HTTP/OpenAI server (optionally loading a model immediately)
    Serve {
        /// Optional model ID to load immediately
        #[arg(long)]
        model: Option<String>,
        /// Optional engine override (pxa | scream | llama | llama-vulkan | llama-rocm | `ik_llama` | mlx | whisper | higgs | xtts | audiocpp)
        #[arg(long)]
        engine: Option<String>,
        /// Context window override
        #[arg(long)]
        ctx: Option<u32>,
        /// KV cache precision: fp16 | q8 | q4
        #[arg(long)]
        kv_cache: Option<String>,
        /// Offload KV cache to system RAM
        #[arg(long, conflicts_with = "no_kv_offload_ram")]
        kv_offload_ram: bool,
        /// Keep KV cache on GPU (disable RAM offload)
        #[arg(long, conflicts_with = "kv_offload_ram")]
        no_kv_offload_ram: bool,
        /// GPU layers override (auto | all | 999 | 0 | <N>)
        #[arg(long)]
        ngl: Option<String>,
        /// CPU thread count override
        #[arg(long)]
        threads: Option<u32>,
        /// N-gram / PLE storage mode: nvme | ram
        #[arg(long)]
        ngram: Option<String>,
        /// Recurrent loop pass count (0 = default)
        #[arg(long)]
        loops: Option<u32>,
        /// `LoRA` adapter GGUF path (repeatable)
        #[arg(long = "lora")]
        loras: Vec<PathBuf>,
        /// Extra engine CLI argument (repeatable, e.g. --extra-arg=-fa --extra-arg=on)
        #[arg(long = "extra-arg", allow_hyphen_values = true)]
        extra_args: Vec<String>,
        /// Require Bearer API key for HTTP/control endpoints
        #[arg(long)]
        api_key: Option<String>,
        /// Override models directory
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Start HTTP listeners without auto-loading the last active model
        #[arg(long)]
        no_auto_load: bool,
    },
    /// Control a running Cobalt Server via its HTTP/IPC bridge (for scripts and AI agents)
    Ctl(ctl::CtlArgs),
    /// List discovered models and their ngram/engram configs
    Models,
    /// List detected inference engines
    Engines,
    /// Scan & display SQLite hardware profile and tier classification
    Hw,
    /// Show server & hardware status
    Status,
}

fn local_tls_client() -> reqwest::Client {
    reqwest::Client::builder()
        .danger_accept_invalid_certs(true)
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _unused = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

async fn stop_running_webapp_and_engines(llm_port: u16, api_key: &str) {
    if let Some(pid) = active_webapp_pid() {
        let client = local_tls_client();
        let _unused = client
            .post(format!("https://127.0.0.1:{WEBAPP_PORT}/api/web/shutdown"))
            .send()
            .await;

        // Also notify the plain HTTP control endpoint in case this is a `--headless` daemon (no :9090).
        let mut stop_req = client
            .post(format!("http://127.0.0.1:{llm_port}/api/v1/cobalt/stop"))
            .json(&serde_json::json!({ "category": "all" }));
        if !api_key.trim().is_empty() {
            stop_req = stop_req.bearer_auth(api_key.trim());
        }
        let _unused = stop_req.send().await;

        for _ in 0..30 {
            if !is_pid_alive(pid) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if is_pid_alive(pid) {
            kill_pid_graceful(pid);
        }
    }

    if let Some(snap) = load_session_snapshot() {
        for slot in &snap.backends {
            if let Some(bpid) = slot.pid {
                if is_pid_alive(bpid) {
                    kill_pid_graceful(bpid);
                }
            }
        }
        if let Some(bpid) = snap.backend_pid {
            if is_pid_alive(bpid) {
                kill_pid_graceful(bpid);
            }
        }
    }
    remove_webapp_pid();
    clear_session_snapshot();
}

fn adopt_snapshot_into_supervisor(supervisor: &EngineSupervisor, snap: &session::SessionSnapshot) {
    let entries: Vec<_> = if snap.backends.is_empty() {
        vec![(snap.backend.clone(), snap.backend_pid)]
    } else {
        snap.backends
            .iter()
            .map(|b| (b.state.clone(), b.pid))
            .collect()
    };
    supervisor.adopt_all_sessions(entries, snap.recent_logs.clone());
}

async fn handoff_from_running_webapp() -> Option<session::SessionSnapshot> {
    let pid = active_webapp_pid()?;
    let client = local_tls_client();
    let _unused = client
        .post(format!("https://127.0.0.1:{WEBAPP_PORT}/api/web/handoff"))
        .send()
        .await;

    for _ in 0..40 {
        if !is_pid_alive(pid) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if is_pid_alive(pid) {
        kill_pid_graceful(pid);
    }
    remove_webapp_pid();
    let snap = load_session_snapshot();
    clear_session_snapshot();
    snap
}

fn normalize_cli_args() -> Vec<std::ffi::OsString> {
    std::env::args_os()
        .enumerate()
        .filter_map(|(idx, arg)| {
            if idx == 0 {
                return Some(arg);
            }
            if let Some(s) = arg.to_str() {
                match s {
                    "-gui" => return Some(std::ffi::OsString::from("--gui")),
                    "-start" => return Some(std::ffi::OsString::from("--start")),
                    "-stop" => return Some(std::ffi::OsString::from("--stop")),
                    "-status" => return Some(std::ffi::OsString::from("--status")),
                    "-install" => return Some(std::ffi::OsString::from("--install")),
                    _ if s.starts_with("-psn_") => return None,
                    _ => {}
                }
            }
            Some(arg)
        })
        .collect()
}

#[cfg(feature = "gui")]
fn run_gui_mode(
    rt: tokio::runtime::Runtime,
    cfg: CobaltServerConfig,
    cli_host: Option<String>,
    cli_port: Option<u16>,
) -> Result<()> {
    let handed_off = rt.block_on(handoff_from_running_webapp());
    let mut fresh_cfg = CobaltServerConfig::load().unwrap_or(cfg);
    if let Some(ref h) = cli_host {
        fresh_cfg.host = h.clone();
    }
    if let Some(p) = cli_port {
        fresh_cfg.port = p;
    }

    let host = fresh_cfg.host.clone();
    let llm_port = fresh_cfg.port;
    let supervisor = Arc::new(EngineSupervisor::new(fresh_cfg.engine));
    if let Some(ref snap) = handed_off {
        adopt_snapshot_into_supervisor(&supervisor, snap);
    }
    let state = Arc::new(AppState::new(fresh_cfg, supervisor.clone()));

    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let gui_port = listener.local_addr()?.port();
    let url = format!("http://127.0.0.1:{}", gui_port);

    let server_handle = axum_server::Handle::new();
    let rt_handle_ready = rt.handle().clone();
    let rt_handle_close = rt.handle().clone();
    let state_ready = state.clone();
    let handle_ready = server_handle.clone();
    let handle_close = server_handle.clone();
    let supervisor_close = supervisor.clone();

    let res = gui::run_gui(
        &url,
        move |close_handle| {
            let _guard = rt_handle_ready.enter();
            spawn_category_http_servers(&state_ready, &host, llm_port);
            rt_handle_ready.spawn(async move {
                let _ =
                    webapp::run_webapp_http_server(state_ready, handed_off, listener, handle_ready)
                        .await;
                close_handle.close();
            });
        },
        move || {
            handle_close.shutdown();
            rt_handle_close.block_on(async {
                supervisor_close.stop().await;
                clear_session_snapshot();
            });
        },
    );

    drop(rt);
    res
}

#[cfg(feature = "gui")]
fn run_agent_gui_mode(
    rt: tokio::runtime::Runtime,
    cli_host: Option<String>,
    cli_port: Option<u16>,
) -> Result<()> {
    let port = cli_port.unwrap_or(9001);
    let url = format!("http://127.0.0.1:{port}");
    let server_task = rt.spawn(async move {
        let _ = codeweb::run_agent_ui_server(cli_host, Some(port)).await;
    });

    rt.block_on(async {
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });

    let res = gui::run_gui_with_title(
        "Cobalt 0.1 — Cobalt Code",
        "cobalt-code",
        &url,
        |_close_handle| {},
        move || {
            server_task.abort();
        },
    );

    drop(rt);
    res
}

fn main() -> Result<()> {
    logger::init_error_logger();
    memdb::init_db();
    // Voice-emulation clip folder (read by every TTS engine): ~/cobalt-server/voices/
    let _unused = std::fs::create_dir_all(webapp::voices_dir());
    let _unused = hwdb::load_or_scan_hardware();
    let cli = Cli::parse_from(normalize_cli_args());
    let mut cfg = CobaltServerConfig::load()?;
    if let Some(ref h) = cli.host {
        cfg.host.clone_from(h);
    }
    let cli_port = cli.port;
    if let Some(p) = cli_port {
        cfg.port = p;
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    if cli.gui && cli.agent_ui {
        #[cfg(feature = "gui")]
        {
            return run_agent_gui_mode(rt, cli.host, cli_port);
        }
        #[cfg(not(feature = "gui"))]
        {
            bail!(
                "This build of cobalt-server does not include native GUI support.\n\
                 Install the desktop release (.deb / .tar.gz / macOS .dmg) from GitHub Releases, or rebuild with:\n\
                   cargo build --release --features gui"
            );
        }
    }

    if cli.gui {
        #[cfg(feature = "gui")]
        {
            return run_gui_mode(rt, cfg, cli.host, cli_port);
        }
        #[cfg(not(feature = "gui"))]
        {
            bail!(
                "This build of cobalt-server does not include native GUI support.\n\
                 Install the desktop release (AppImage / .deb / macOS .dmg) from GitHub Releases, or rebuild with:\n\
                   cargo build --release --features gui\n\
                 (On Debian/Ubuntu, install: pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev)"
            );
        }
    }

    rt.block_on(async_main(cli, cfg, cli_port))
}

async fn run_headless_daemon(cfg: CobaltServerConfig) -> Result<()> {
    write_webapp_pid(std::process::id())?;
    let host = cfg.host.clone();
    let llm_port = cfg.port;
    let supervisor = Arc::new(EngineSupervisor::new(cfg.engine));
    let state = Arc::new(AppState::new(cfg, supervisor.clone()));
    spawn_category_http_servers(&state, &host, llm_port);
    wait_for_shutdown_signal().await;
    supervisor.stop_all().await;
    remove_webapp_pid();
    clear_session_snapshot();
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "top-level CLI mode and subcommand dispatcher"
)]
async fn async_main(cli: Cli, mut cfg: CobaltServerConfig, cli_port: Option<u16>) -> Result<()> {
    // Launch Cobalt Agent Web UI (same backend harness as codeweb, local repo picker mode)
    if cli.agent_ui {
        let host = cli.host.clone();
        return codeweb::run_agent_ui_server(host, cli_port).await;
    }

    // Internal foreground runner for `--addon-daemon <name>`
    if let Some(ref addon_name) = cli.addon_daemon {
        return match addon_name.to_ascii_lowercase().as_str() {
            "whisper" => addons::run_whisper_addon_daemon(cfg).await,
            "webchat" => addons::run_webchat_addon_daemon(cfg).await,
            "chim" => chim::run_chim_addon_daemon(cfg).await,
            "codeweb" => codeweb::run_codeweb_addon_daemon(cfg).await,
            other => bail!("Unknown addon daemon '{other}'"),
        };
    }

    // `cobalt-server -a <addon|*|all> [-start | -stop | -status | -install]`
    if let Some(ref addon_name) = cli.addon {
        let id = addon_name.trim().to_ascii_lowercase();
        if id == "*" || id == "all" {
            if cli.stop {
                let stopped = addons::stop_all_addons().await;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "addon": "*", "stopped": stopped })
                    );
                } else if stopped.is_empty() {
                    println!("No addons were running.");
                } else {
                    println!("Stopped addons: {}", stopped.join(", "));
                }
                return Ok(());
            }
            if cli.install {
                let w = addons::install_addon_from_github("whisper").await?;
                let c = addons::install_addon_from_github("webchat").await?;
                let ch = addons::install_addon_from_github("chim").await?;
                let cw = addons::install_addon_from_github("codeweb").await?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "ok": true, "installed": ["whisper", "webchat", "chim", "codeweb"], "paths": [w, c, ch, cw] })
                    );
                } else {
                    println!("Installed all addons: whisper, webchat, chim, codeweb");
                }
                return Ok(());
            }
            if cli.start {
                let ws = addons::start_whisper_addon(&cfg).await;
                let wc = addons::start_webchat_addon(&cfg).await;
                let ch = chim::start_chim_addon(&cfg).await;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "whisper": ws.as_ref().ok(),
                            "webchat": wc.as_ref().ok(),
                            "chim": ch.as_ref().ok(),
                            "errors": [
                                ws.as_ref().err().map(ToString::to_string),
                                wc.as_ref().err().map(ToString::to_string),
                                ch.as_ref().err().map(ToString::to_string)
                            ]
                        })
                    );
                } else {
                    match ws {
                        Ok(st) => println!(
                            "Whisper addon is Live (PID {}, endpoint={})",
                            st.pid.unwrap_or(0),
                            st.endpoint_url
                        ),
                        Err(e) => println!("Whisper addon failed to start: {e}"),
                    }
                    match wc {
                        Ok(st) => println!(
                            "Webchat addon is Live (PID {}, endpoint={})",
                            st.pid.unwrap_or(0),
                            st.endpoint_url
                        ),
                        Err(e) => println!("Webchat addon failed to start: {e}"),
                    }
                    match ch {
                        Ok(st) => println!(
                            "CHIM addon is Live (PID {}, endpoint={})",
                            st.pid.unwrap_or(0),
                            st.endpoint_url
                        ),
                        Err(e) => println!("CHIM addon failed to start: {e}"),
                    }
                }
                return Ok(());
            }
            let ws = addons::whisper_addon_status(&cfg);
            let wc = addons::webchat_addon_status(&cfg);
            let ch = chim::chim_addon_status(&cfg);
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({ "whisper": ws, "webchat": wc, "chim": ch })
                    )?
                );
            } else {
                println!("Cobalt 0.1 Addons:");
                println!(
                    "  whisper: {} (endpoint={})",
                    if ws.running { "RUNNING" } else { "STOPPED" },
                    ws.endpoint_url
                );
                println!(
                    "  webchat: {} (endpoint={})",
                    if wc.running { "RUNNING" } else { "STOPPED" },
                    wc.endpoint_url
                );
                println!(
                    "  chim:    {} (endpoint={})",
                    if ch.running { "RUNNING" } else { "STOPPED" },
                    ch.endpoint_url
                );
            }
            return Ok(());
        }
        if cli.install {
            let dest = addons::install_addon_from_github(&id).await?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": true, "addon": id, "installed_to": dest })
                );
            } else {
                println!(
                    "Installed addon '{}' from {} → {}",
                    id,
                    addons::ADDONS_REPO,
                    dest.display()
                );
            }
            return Ok(());
        }
        match id.as_str() {
            "whisper" => {
                if cli.stop {
                    let stopped = addons::stop_whisper_addon().await;
                    if cli.json {
                        println!(
                            "{}",
                            serde_json::json!({ "addon": "whisper", "stopped": stopped })
                        );
                    } else if stopped {
                        println!("Whisper addon stopped.");
                    } else {
                        println!("Whisper addon is not running.");
                    }
                    return Ok(());
                }
                if cli.start {
                    let st = addons::start_whisper_addon(&cfg).await?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&st)?);
                    } else {
                        println!(
                            "Whisper addon is Live (PID {}, model={}, endpoint={})",
                            st.pid.unwrap_or(0),
                            st.model_id,
                            st.endpoint_url
                        );
                    }
                    return Ok(());
                }
                // Default / `-status`
                let st = addons::whisper_addon_status(&cfg);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st)?);
                } else {
                    println!("Cobalt 0.1 Addon: whisper");
                    println!(
                        "  Status:   {}",
                        if st.running { "RUNNING" } else { "STOPPED" }
                    );
                    if let Some(pid) = st.pid {
                        println!("  PID:      {pid}");
                    }
                    println!(
                        "  Model:    {} ({})",
                        st.model_id,
                        if st.model_found { "found" } else { "missing" }
                    );
                    println!("  Endpoint: {}", st.endpoint_url);
                    if let Some(err) = st.last_error {
                        println!("  Error:    {err}");
                    }
                }
                return Ok(());
            }
            "webchat" => {
                if cli.stop {
                    let stopped = addons::stop_webchat_addon().await;
                    if cli.json {
                        println!(
                            "{}",
                            serde_json::json!({ "addon": "webchat", "stopped": stopped })
                        );
                    } else if stopped {
                        println!("Webchat addon stopped.");
                    } else {
                        println!("Webchat addon is not running.");
                    }
                    return Ok(());
                }
                if cli.start {
                    let st = addons::start_webchat_addon(&cfg).await?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&st)?);
                    } else {
                        println!(
                            "Webchat addon is Live (PID {}, url={}, whisper={})",
                            st.pid.unwrap_or(0),
                            st.endpoint_url,
                            if st.whisper_running { "RUNNING" } else { "OFF" }
                        );
                    }
                    return Ok(());
                }
                let st = addons::webchat_addon_status(&cfg);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st)?);
                } else {
                    println!("Cobalt 0.1 Addon: webchat");
                    println!(
                        "  Status:       {}",
                        if st.running { "RUNNING" } else { "STOPPED" }
                    );
                    if let Some(pid) = st.pid {
                        println!("  PID:          {pid}");
                    }
                    println!("  URL:          {}", st.endpoint_url);
                    println!("  LLM Endpoint: {}", st.llm_url);
                    println!("  TTS Model:    {} (voice={})", st.tts_model, st.tts_voice);
                    println!(
                        "  Dependencies: whisper ({})",
                        if st.whisper_running {
                            "RUNNING"
                        } else if st.whisper_installed {
                            "installed, stopped"
                        } else {
                            "not installed"
                        }
                    );
                    if let Some(err) = st.last_error {
                        println!("  Error:        {err}");
                    }
                }
                return Ok(());
            }
            "chim" => {
                if cli.stop {
                    let stopped = chim::stop_chim_addon().await;
                    if cli.json {
                        println!(
                            "{}",
                            serde_json::json!({ "addon": "chim", "stopped": stopped })
                        );
                    } else if stopped {
                        println!("CHIM addon stopped.");
                    } else {
                        println!("CHIM addon is not running.");
                    }
                    return Ok(());
                }
                if cli.start {
                    let st = chim::start_chim_addon(&cfg).await?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&st)?);
                    } else {
                        println!(
                            "CHIM addon is Live (PID {}, model={}, endpoint={})",
                            st.pid.unwrap_or(0),
                            st.tts_model,
                            st.endpoint_url
                        );
                    }
                    return Ok(());
                }
                let st = chim::chim_addon_status(&cfg);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st)?);
                } else {
                    println!("Cobalt 0.1 Addon: chim");
                    println!(
                        "  Status:    {}",
                        if st.running { "RUNNING" } else { "STOPPED" }
                    );
                    if let Some(pid) = st.pid {
                        println!("  PID:       {pid}");
                    }
                    println!(
                        "  Model:     {} ({})",
                        st.tts_model,
                        if st.model_found { "found" } else { "missing" }
                    );
                    println!(
                        "  Voice:     {} ({} voices in {})",
                        st.tts_voice, st.voice_count, st.voices_dir
                    );
                    println!("  Endpoint:  {}", st.endpoint_url);
                    if let Some(err) = st.last_error {
                        println!("  Error:     {err}");
                    }
                }
                return Ok(());
            }
            "codeweb" => {
                if cli.stop {
                    let stopped = codeweb::stop_codeweb_addon().await;
                    if cli.json {
                        println!(
                            "{}",
                            serde_json::json!({ "addon": "codeweb", "stopped": stopped })
                        );
                    } else if stopped {
                        println!("CodeWeb addon stopped.");
                    } else {
                        println!("CodeWeb addon is not running.");
                    }
                    return Ok(());
                }
                if cli.start {
                    let st = codeweb::start_codeweb_addon(&cfg).await?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&st)?);
                    } else {
                        println!(
                            "CodeWeb addon is Live (PID {}, url={}, projects={})",
                            st.pid.unwrap_or(0),
                            st.base_url,
                            st.projects_dir
                        );
                    }
                    return Ok(());
                }
                let st = codeweb::codeweb_addon_status(&cfg);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st)?);
                } else {
                    println!("Cobalt 0.1 Addon: codeweb");
                    println!(
                        "  Status:    {}",
                        if st.running { "RUNNING" } else { "STOPPED" }
                    );
                    if let Some(pid) = st.pid {
                        println!("  PID:       {pid}");
                    }
                    println!("  URL:       {}", st.base_url);
                    println!("  Projects:  {}", st.projects_dir);
                    println!(
                        "  Agent Bin: {}",
                        st.cobalt_bin.as_deref().unwrap_or("missing")
                    );
                    if let Some(err) = st.last_error {
                        println!("  Error:     {err}");
                    }
                }
                return Ok(());
            }
            other => {
                bail!(
                    "Unknown addon '{other}'. Available addons: whisper, webchat, chim, codeweb (or '*' / 'all' to manage all)."
                );
            }
        }
    }

    // `cobalt-server --stop`
    if cli.stop {
        stop_running_webapp_and_engines(cfg.port, &cfg.api_key).await;
        println!("Cobalt Server stopped.");
        return Ok(());
    }

    // `cobalt-server --headless` (detached by default; `--foreground` for systemd/Docker)
    if cli.headless {
        let llm_port = cfg.port;
        if cli.foreground {
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "live",
                        "mode": "headless-foreground",
                        "pid": std::process::id(),
                        "host": cfg.host,
                        "ports": { "llm": llm_port, "stt": 8081, "tts": 8082 }
                    })
                );
            } else {
                eprintln!(
                    "[cobalt-server] Headless server listening on {}:{} (LLM), :8081 (STT), :8082 (TTS)",
                    cfg.host, llm_port
                );
            }
            return run_headless_daemon(cfg).await;
        }

        if let Some(pid) = active_webapp_pid() {
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "already_running",
                        "pid": pid,
                        "ports": { "llm": llm_port, "stt": 8081, "tts": 8082 }
                    })
                );
            } else {
                println!(
                    "Cobalt Server is already running (PID {pid}, ports {llm_port}/8081/8082)"
                );
            }
            return Ok(());
        }

        ensure_runtime_dir()?;
        let exe = crate::config::current_exe_path()?;
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--headless-daemon");
        if let Some(ref h) = cli.host {
            cmd.arg("--host").arg(h);
        }
        if let Some(p) = cli_port {
            cmd.arg("--port").arg(p.to_string());
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);

        let child = cmd.spawn()?;
        let child_pid = child.id();

        let mut ready = false;
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(("127.0.0.1", llm_port))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            if !is_pid_alive(child_pid) {
                bail!(
                    "Headless server failed to start (process exited before listening on port {llm_port})"
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if !ready {
            bail!(
                "Headless server started (PID {child_pid}) but port {llm_port} did not open within 5s"
            );
        }

        if cli.json {
            println!(
                "{}",
                serde_json::json!({
                    "status": "live",
                    "mode": "headless",
                    "pid": child_pid,
                    "host": cfg.host,
                    "ports": { "llm": llm_port, "stt": 8081, "tts": 8082 }
                })
            );
        } else {
            println!("Cobalt Server headless daemon is Live (ports {llm_port}/8081/8082)");
        }
        return Ok(());
    }

    // Internal daemon runner for `--headless`
    if cli.headless_daemon {
        return run_headless_daemon(cfg).await;
    }

    // `cobalt-server --webapp` (spawns detached daemon and prints "WebApp is Live")
    if cli.webapp {
        addons::ensure_cobalt_core_ufw_lan_ports(WEBAPP_PORT, cfg.port);
        if active_webapp_pid().is_some() {
            println!("WebApp is Live");
            return Ok(());
        }
        ensure_runtime_dir()?;
        let exe = crate::config::current_exe_path()?;

        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--webapp-daemon");
        if let Some(ref h) = cli.host {
            cmd.arg("--host").arg(h);
        }
        if let Some(p) = cli_port {
            cmd.arg("--port").arg(p.to_string());
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);

        let child = cmd.spawn()?;
        let child_pid = child.id();

        // Wait until the HTTPS port 9090 is accepting connections (up to 5s)
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(("127.0.0.1", WEBAPP_PORT))
                .await
                .is_ok()
            {
                break;
            }
            if !is_pid_alive(child_pid) {
                bail!(
                    "WebApp failed to start (process exited before listening on port {WEBAPP_PORT})"
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        println!("WebApp is Live");
        return Ok(());
    }

    // Internal daemon runner for `--webapp`
    if cli.webapp_daemon {
        write_webapp_pid(std::process::id())?;
        let host = cfg.host.clone();
        let llm_port = cfg.port;
        let initial_session = load_session_snapshot();
        let supervisor = Arc::new(EngineSupervisor::new(cfg.engine));
        let state = Arc::new(AppState::new(cfg, supervisor));
        spawn_category_http_servers(&state, &host, llm_port);
        let res = webapp::run_webapp_server(state, initial_session, WEBAPP_PORT).await;
        remove_webapp_pid();
        return res;
    }

    match cli.command {
        Some(Commands::Engines) => {
            println!("Installed Inference Engines:");
            let installed: Vec<_> = detect_engines(&cfg)
                .into_iter()
                .filter(|e| e.installed)
                .collect();
            for e in installed {
                let active = if e.kind == cfg.engine {
                    " (default)"
                } else {
                    ""
                };
                println!(
                    "  [INSTALLED] {:<44} {} :{} {} — {}",
                    e.kind.display_name(),
                    e.kind.category().badge(),
                    e.kind.default_port(),
                    active,
                    e.detail
                );
            }
            Ok(())
        }
        Some(Commands::Models) => {
            let models = discover_models(&cfg);
            println!("Models directory: {}", cfg.models_dir.display());
            if models.is_empty() {
                println!("  (no models found)");
            } else {
                for m in models {
                    let kind = if m.is_ngram_folder {
                        format!("NGRAM/{}", m.config.ngram_storage.as_str().to_uppercase())
                    } else {
                        "GGUF".to_string()
                    };
                    let engram = m
                        .config
                        .engram_table_file
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("none");
                    println!(
                        "  {:<42} [{:<10}] {:>9}  engram={}",
                        m.id,
                        kind,
                        format_bytes(m.size_bytes),
                        engram
                    );
                }
            }
            Ok(())
        }
        Some(Commands::Hw) => {
            let hw = hwdb::scan_and_save_hardware();
            println!(
                "Cobalt Hardware Profile (saved to {})",
                hwdb::hw_db_path().display()
            );
            println!("  OS / Arch:   {} / {}", hw.os, hw.arch);
            println!(
                "  CPU:         {} ({} physical / {} logical cores, AVX2={}, AVX512={}, NEON={})",
                hw.cpu_model,
                hw.physical_cores,
                hw.logical_cores,
                hw.has_avx2,
                hw.has_avx512,
                hw.has_neon
            );
            #[expect(
                clippy::cast_precision_loss,
                reason = "display-only MiB to GiB formatting"
            )]
            let ram_gib = hw.ram_total_mib as f64 / 1024.0;
            println!("  System RAM:  {} MiB ({ram_gib:.1} GiB)", hw.ram_total_mib);
            println!("  GPUs:        {}", hw.gpu_summary_line());
            if !hw.gpu_vendor.is_empty() {
                println!(
                    "  GPU Vendor:  {} (detector: {})",
                    hw.gpu_vendor,
                    if hw.gpu_detect_source.is_empty() {
                        "unknown"
                    } else {
                        &hw.gpu_detect_source
                    }
                );
            }
            println!("  Tier:        {}", hw.tier.display_name());
            println!("  Guidance:    {}", hw.tier.summary_blurb());
            println!(
                "  Tuning DB:   {} saved model×tier×engine rules",
                hwdb::count_model_hw_rules()
            );
            Ok(())
        }
        Some(Commands::Status) => {
            let metrics = monitor::sample_metrics();
            let pid = active_webapp_pid();
            let webapp_up = pid.is_some()
                && tokio::net::TcpStream::connect(("127.0.0.1", WEBAPP_PORT))
                    .await
                    .is_ok();
            let daemon_mode = match (pid, webapp_up) {
                (Some(_), true) => "webapp",
                (Some(_), false) => "headless",
                (None, _) => "off",
            };
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "version": env!("CARGO_PKG_VERSION"),
                        "engine": cfg.engine.display_name(),
                        "models_dir": cfg.models_dir,
                        "host": cfg.host,
                        "ports": { "llm": cfg.port, "stt": 8081, "tts": 8082 },
                        "daemon": { "mode": daemon_mode, "pid": pid, "webapp_port": if webapp_up { Some(WEBAPP_PORT) } else { None } },
                        "metrics": metrics,
                    }))?
                );
                return Ok(());
            }
            println!("Cobalt 0.1 — Cobalt Server v{}", env!("CARGO_PKG_VERSION"));
            println!("  Engine:     {}", cfg.engine.display_name());
            println!("  Models Dir: {}", cfg.models_dir.display());
            println!("  Bind:       {}:{}", cfg.host, cfg.port);
            match (pid, webapp_up) {
                (Some(p), true) => println!(
                    "  Daemon:     RUNNING (WebApp, PID {p}, https://0.0.0.0:{WEBAPP_PORT})"
                ),
                (Some(p), false) => println!(
                    "  Daemon:     RUNNING (Headless, PID {}, ports {}/8081/8082)",
                    p, cfg.port
                ),
                (None, _) => println!("  Daemon:     OFF"),
            }
            println!(
                "  RAM:        {} / {} MiB",
                metrics.ram_used_mib, metrics.ram_total_mib
            );
            for g in metrics.gpus {
                println!(
                    "  GPU{}:       {} ({}/{} MiB, {}%, {}°C, {:.0}W)",
                    g.index,
                    g.name,
                    g.vram_used_mib,
                    g.vram_total_mib,
                    g.util_percent,
                    g.temp_c,
                    g.power_w
                );
            }
            Ok(())
        }
        Some(Commands::Ctl(ctl_args)) => ctl::run_ctl(ctl_args, cfg.port).await,
        Some(Commands::Serve {
            model,
            engine,
            ctx,
            kv_cache,
            kv_offload_ram,
            no_kv_offload_ram,
            ngl,
            threads,
            ngram,
            loops,
            loras,
            extra_args,
            api_key,
            models_dir,
            no_auto_load,
        }) => {
            if let Some(eng_s) = engine {
                if let Some(eng) = EngineKind::from_str_loose(&eng_s) {
                    cfg.engine = eng;
                    if models_dir.is_none() {
                        cfg.models_dir = default_models_dir_for_engine(eng);
                    }
                } else {
                    bail!(
                        "Unknown engine '{eng_s}'. Expected: pxa, scream, llama, llama-vulkan, llama-rocm, ik_llama, mlx, whisper, higgs, xtts, or audiocpp"
                    );
                }
            }
            if let Some(dir) = models_dir {
                cfg.models_dir = dir;
            }
            if let Some(key) = api_key {
                cfg.api_key = key;
            }
            if let Some(c) = ctx {
                cfg.ctx_size = c;
            }
            if let Some(ref g) = ngl {
                cfg.n_gpu_layers = g.clone();
            }
            if let Some(t) = threads {
                cfg.threads = t;
            }
            if kv_offload_ram {
                cfg.kv_offload_ram = true;
            } else if no_kv_offload_ram {
                cfg.kv_offload_ram = false;
            }
            let parsed_kv = match kv_cache {
                Some(ref s) => Some(ctl::parse_kv(s)?),
                None => None,
            };
            let parsed_ngram = match ngram {
                Some(ref s) => Some(ctl::parse_ngram(s)?),
                None => None,
            };
            if let Some(ng) = parsed_ngram {
                cfg.default_ngram_storage = ng;
            }
            let _unused = cfg.ensure_models_dir();
            let host = cfg.host.clone();
            let port = cli_port.unwrap_or_else(|| {
                if cfg.engine.is_llm() {
                    cfg.port
                } else {
                    cfg.engine.default_port()
                }
            });
            let supervisor = Arc::new(EngineSupervisor::new(cfg.engine));
            let state = Arc::new(AppState::new(cfg.clone(), supervisor.clone()));

            let target_model = if no_auto_load {
                model
            } else {
                model.or_else(|| cfg.active_model.clone())
            };
            if let Some(want_model) = target_model {
                let mut found_cfg = discover_models(&cfg)
                    .into_iter()
                    .find(|m| {
                        m.id.eq_ignore_ascii_case(&want_model)
                            || m.id
                                .to_ascii_lowercase()
                                .contains(&want_model.to_ascii_lowercase())
                    })
                    .map(|m| m.config);
                if found_cfg.is_none() {
                    found_cfg = cfg
                        .models
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(&want_model))
                        .map(|(_, v)| v.clone());
                }
                if let Some(mut mcfg) = found_cfg {
                    if let Some(c) = ctx {
                        mcfg.ctx_size = c;
                    }
                    if let Some(kv) = parsed_kv {
                        mcfg.kv_cache_type = Some(kv);
                    }
                    if kv_offload_ram {
                        mcfg.kv_offload_ram = true;
                    } else if no_kv_offload_ram {
                        mcfg.kv_offload_ram = false;
                    }
                    if let Some(ref g) = ngl {
                        mcfg.n_gpu_layers = g.clone();
                    }
                    if let Some(ng) = parsed_ngram {
                        mcfg.ngram_storage = ng;
                    }
                    if let Some(l) = loops {
                        mcfg.loop_count = if l == 0 { None } else { Some(l) };
                    }
                    if !loras.is_empty() {
                        mcfg.lora_adapters = loras;
                    }
                    if !extra_args.is_empty() {
                        mcfg.extra_args.extend(extra_args);
                    }
                    if mcfg.engine.is_none() {
                        mcfg.engine = Some(cfg.engine);
                    }
                    eprintln!(
                        "[cobalt-server] Loading model '{}' (engine={}, ngram_storage={})...",
                        mcfg.id,
                        mcfg.engine.unwrap_or(cfg.engine).display_name(),
                        mcfg.ngram_storage.as_str()
                    );
                    let target_cat = mcfg.engine.unwrap_or(cfg.engine).category();
                    supervisor.start_model(&cfg, &mcfg).await?;
                    supervisor.wait_until_healthy_for(target_cat, 120).await?;
                    eprintln!("[cobalt-server] Model '{}' is healthy!", mcfg.id);
                } else {
                    eprintln!("[cobalt-server] Warning: requested model '{want_model}' not found");
                }
            }

            let primary_cat = cfg.engine.category();
            // Also expose the other category ports so LLM (:8080), STT (:8081), TTS (:8082), and Image (:8083) can run concurrently.
            for (p, cat) in [
                (cfg.port, EngineCategory::Llm),
                (8081u16, EngineCategory::Stt),
                (8082u16, EngineCategory::Tts),
                (8083u16, EngineCategory::Image),
            ] {
                if p != port {
                    let s = state.clone();
                    let h = host.clone();
                    tokio::spawn(async move {
                        let _unused = run_http_server_for(s, cat, h, p).await;
                    });
                }
            }

            eprintln!(
                "[cobalt-server] Serving OpenAI + Cobalt API on http://{}:{} ({})",
                host,
                port,
                primary_cat.as_str()
            );
            tokio::select! {
                res = run_http_server_for(state, primary_cat, host, port) => {
                    supervisor.stop_all().await;
                    res
                }
                () = wait_for_shutdown_signal() => {
                    eprintln!("[cobalt-server] Shutting down...");
                    supervisor.stop_all().await;
                    Ok(())
                }
            }
        }
        Some(Commands::Setup) => {
            let handed_off = handoff_from_running_webapp().await;
            let host = cfg.host.clone();
            let llm_port = cfg.port;
            let supervisor = Arc::new(EngineSupervisor::new(cfg.engine));
            if let Some(ref snap) = handed_off {
                adopt_snapshot_into_supervisor(&supervisor, snap);
            }
            let state = Arc::new(AppState::new(cfg, supervisor));
            spawn_category_http_servers(&state, &host, llm_port);
            tui::run_tui(state, true).await
        }
        None | Some(Commands::Tui) => {
            let handed_off = handoff_from_running_webapp().await;
            // Reload config in case the WebApp modified it
            let mut fresh_cfg = CobaltServerConfig::load().unwrap_or(cfg);
            if let Some(ref h) = cli.host {
                fresh_cfg.host.clone_from(h);
            }
            if let Some(p) = cli_port {
                fresh_cfg.port = p;
            }
            let host = fresh_cfg.host.clone();
            let llm_port = fresh_cfg.port;
            let supervisor = Arc::new(EngineSupervisor::new(fresh_cfg.engine));
            if let Some(ref snap) = handed_off {
                adopt_snapshot_into_supervisor(&supervisor, snap);
            }
            let state = Arc::new(AppState::new(fresh_cfg, supervisor));
            spawn_category_http_servers(&state, &host, llm_port);
            tui::run_tui_with_session(state, false, handed_off).await
        }
    }
}

/// Bind LLM (8080), STT (8081), TTS (8082), and Image Generation (8083) listeners concurrently, each pinned to its category slot.
fn spawn_category_http_servers(state: &Arc<AppState>, host: &str, llm_port: u16) {
    let bindings = [
        (llm_port, EngineCategory::Llm),
        (8081, EngineCategory::Stt),
        (8082, EngineCategory::Tts),
        (8083, EngineCategory::Image),
    ];
    let mut seen_ports = Vec::new();
    for (port, cat) in bindings {
        if seen_ports.contains(&port) {
            continue;
        }
        seen_ports.push(port);
        let s = Arc::clone(state);
        let h = host.to_owned();
        tokio::spawn(async move {
            let _unused = run_http_server_for(s, cat, h, port).await;
        });
    }
}
