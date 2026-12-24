use anyhow::{bail, Context, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;

use crate::config::{home_dir, CobaltServerConfig};
use crate::engines::resolve_whisper_bin;
use crate::session::{ensure_runtime_dir, is_pid_alive, kill_pid_graceful, runtime_dir};

pub(crate) const ADDONS_REPO: &str = "Monoarchy/Cobalt";
pub(crate) const ADDONS_RAW_BASE: &str =
    "https://raw.githubusercontent.com/Monoarchy/Cobalt/main/cobalt-addons";
pub(crate) const WHISPER_ADDON_INTERNAL_PORT: u16 = 18181;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AddonCatalogEntry {
    pub id: String,
    pub name: String,
    pub version: String,
    pub category: String,
    pub default_port: u16,
    #[serde(default)]
    pub dependencies: Vec<String>,
    pub manifest_path: String,
    pub description: String,
    #[serde(default)]
    pub installed: bool,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "serialized config mirrors independent whisper-server boolean flags"
)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct WhisperAddonConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub language: String,
    pub threads: u32,
    pub processors: u32,
    pub beam_size: i32,
    pub best_of: u32,
    pub no_speech_thold: f32,
    pub translate: bool,
    pub no_timestamps: bool,
    pub use_gpu: bool,
    pub gpu_device: u32,
    pub flash_attn: bool,
    pub suppress_nst: bool,
    pub initial_prompt: String,
}

impl Default for WhisperAddonConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8081,
            model_id: "ggml-base.en".to_string(),
            language: "en".to_string(),
            threads: 4,
            processors: 1,
            beam_size: 5,
            best_of: 2,
            no_speech_thold: 0.6,
            translate: false,
            no_timestamps: true,
            use_gpu: true,
            gpu_device: 0,
            flash_attn: true,
            suppress_nst: false,
            initial_prompt: String::new(),
        }
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "JSON API status payload exposes independent boolean status indicators"
)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WhisperAddonStatus {
    pub id: String,
    pub installed: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub child_pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub internal_port: u16,
    pub model_id: String,
    pub model_found: bool,
    pub model_path: Option<String>,
    pub whisper_bin_found: bool,
    pub endpoint_url: String,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct InstalledWhisperModel {
    pub id: String,
    pub filename: String,
    pub path: String,
    pub size_bytes: u64,
}

pub(crate) fn addons_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local/share"))
        .join("cobalt-server")
        .join("addons")
}

pub(crate) fn addons_config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| home_dir().join(".config"))
        .join("cobalt-server")
        .join("addons")
}

pub(crate) fn whisper_config_path() -> PathBuf {
    addons_config_dir().join("whisper.toml")
}

pub(crate) fn whisper_pid_path() -> PathBuf {
    runtime_dir().join("addon-whisper.pid")
}

pub(crate) fn whisper_child_pid_path() -> PathBuf {
    runtime_dir().join("addon-whisper-child.pid")
}

pub(crate) fn whisper_error_path() -> PathBuf {
    runtime_dir().join("addon-whisper.err")
}

pub(crate) fn webchat_pid_path() -> PathBuf {
    runtime_dir().join("addon-webchat.pid")
}

pub(crate) fn webchat_error_path() -> PathBuf {
    runtime_dir().join("addon-webchat.err")
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "JSON API status payload exposes independent boolean status indicators"
)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WebchatAddonStatus {
    pub id: String,
    pub installed: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub https: bool,
    pub llm_url: String,
    pub llm_engine: String,
    pub llm_model: String,
    pub voice_gpu: usize,
    pub voice_vram_reserve_mb: u64,
    pub llm_vram_budget_mb: u64,
    pub tensor_split: Option<String>,
    pub tts_model: String,
    pub tts_voice: String,
    pub endpoint_url: String,
    pub lan_hostname: String,
    pub lan_ready: bool,
    pub lan_setup_cmd: String,
    pub dependencies: Vec<String>,
    pub whisper_installed: bool,
    pub whisper_running: bool,
    pub last_error: Option<String>,
}

pub(crate) fn is_addon_installed(id: &str) -> bool {
    addons_data_dir().join(id).join("addon.json").is_file()
}

pub(crate) fn builtin_addon_catalog() -> Vec<AddonCatalogEntry> {
    vec![
        AddonCatalogEntry {
            id: "whisper".to_string(),
            name: "Whisper Always-On STT".to_string(),
            version: "0.1.0".to_string(),
            category: "stt".to_string(),
            default_port: 8081,
            dependencies: vec![],
            manifest_path: "whisper/addon.json".to_string(),
            description: "Always-on whisper.cpp background service on port 8081 for local and LAN devices (/v1/audio/transcriptions & /inference).".to_string(),
            installed: is_addon_installed("whisper"),
        },
        AddonCatalogEntry {
            id: "webchat".to_string(),
            name: "Webchat UI".to_string(),
            version: "0.1.0".to_string(),
            category: "chat".to_string(),
            default_port: 8084,
            dependencies: vec!["whisper".to_string()],
            manifest_path: "webchat/addon.json".to_string(),
            description: "Always-on dark web chat UI on port 8084 with streaming thinking blocks, mid-thought interjections, live Whisper STT mic, audio.cpp Qwen3-TTS 0.6B voices, and securely wiped server-side chats.".to_string(),
            installed: is_addon_installed("webchat"),
        },
        AddonCatalogEntry {
            id: "chim".to_string(),
            name: "CHIM (HerikaServer) TTS Gateway".to_string(),
            version: "0.1.0".to_string(),
            category: "tts".to_string(),
            default_port: 8086,
            dependencies: vec![],
            manifest_path: "chim/addon.json".to_string(),
            description: "Always-on CHIM/HerikaServer-compatible audio.cpp TTS gateway on port 8086 for LAN clients, with cross-host voice_ref rewriting and Skyrim voice-pack sync.".to_string(),
            installed: is_addon_installed("chim"),
        },
        AddonCatalogEntry {
            id: "codeweb".to_string(),
            name: "Cobalt Code Web UI".to_string(),
            version: "0.1.0".to_string(),
            category: "agent".to_string(),
            default_port: 9000,
            dependencies: vec![],
            manifest_path: "codeweb/addon.json".to_string(),
            description: "Always-on dark web IDE & Cobalt coding agent UI on port 9000 with repo creation inside ~/cobalt-server/Projects/, interactive file explorer, code viewer, right-click file download, and live streaming agent output.".to_string(),
            installed: is_addon_installed("codeweb"),
        },
    ]
}

/// Detect the host's primary private RFC1918 LAN IPv4 `/24` subnet (e.g. `192.168.12.0/24`).
/// Returns `None` if the host does not have a private LAN IPv4 address (never opens public IPs).
pub(crate) fn detect_lan_subnet() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let std::net::IpAddr::V4(v4) = sock.local_addr().ok()?.ip() else {
        return None;
    };
    if !v4.is_private() {
        return None;
    }
    let o = v4.octets();
    Some(format!("{}.{}.{}.0/24", o[0], o[1], o[2]))
}

fn ufw_lan_stamp_path() -> PathBuf {
    runtime_dir().join("ufw-lan-ports.txt")
}

/// Allow the given `(port, label)` TCP ports in UFW **strictly from the local LAN `/24` subnet**.
/// Never opens ports to `0.0.0.0/0` / the public internet.
/// Runs silently when root or passwordless sudo is available, or prompts via `sudo` once when
/// invoked from an interactive terminal. Already-allowed `(subnet, port)` pairs are stamped so
/// subsequent starts never prompt again.
#[expect(
    clippy::too_many_lines,
    reason = "cohesive UFW LAN rule check and one-time prompt"
)]
pub(crate) fn ensure_ufw_lan_ports(ports: &[(u16, &str)]) {
    #[cfg(target_os = "linux")]
    {
        use std::io::IsTerminal;
        if ports.is_empty() {
            return;
        }
        let ufw_bin = if std::path::Path::new("/usr/sbin/ufw").is_file() {
            "/usr/sbin/ufw"
        } else if std::path::Path::new("/sbin/ufw").is_file() {
            "/sbin/ufw"
        } else {
            return;
        };
        let Some(subnet) = detect_lan_subnet() else {
            return;
        };

        let stamp_path = ufw_lan_stamp_path();
        let existing = std::fs::read_to_string(&stamp_path).unwrap_or_default();
        let mut allowed: std::collections::HashSet<String> = existing
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToString::to_string)
            .collect();

        let pending: Vec<(u16, &str)> = ports
            .iter()
            .copied()
            .filter(|(p, _)| !allowed.contains(&format!("{subnet}:{p}")))
            .collect();
        if pending.is_empty() {
            return;
        }

        let is_root = std::process::Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .is_some_and(|s| s.trim() == "0");
        let has_nopasswd_sudo = !is_root
            && std::process::Command::new("sudo")
                .args(["-n", "true"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
        let interactive = !is_root
            && !has_nopasswd_sudo
            && std::io::stdin().is_terminal()
            && std::io::stdout().is_terminal();

        if !is_root && !has_nopasswd_sudo && !interactive {
            return;
        }

        if interactive {
            let port_list: Vec<String> = pending.iter().map(|(p, _)| p.to_string()).collect();
            println!(
                "Allowing Cobalt TCP port(s) [{}] over LAN ({subnet}) in UFW...",
                port_list.join(", ")
            );
        }

        let mut changed = false;
        for (port, label) in pending {
            let port_num = port.to_string();
            let comment = format!("Cobalt {label} (LAN)");
            let args = [
                "allow", "from", &subnet, "to", "any", "port", &port_num, "proto", "tcp",
                "comment", &comment,
            ];
            let status = if is_root {
                std::process::Command::new(ufw_bin)
                    .args(args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
            } else if has_nopasswd_sudo {
                std::process::Command::new("sudo")
                    .arg("-n")
                    .arg(ufw_bin)
                    .args(args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
            } else {
                std::process::Command::new("sudo")
                    .arg(ufw_bin)
                    .args(args)
                    .stdout(Stdio::null())
                    .status()
            };
            if status.is_ok_and(|s| s.success()) {
                allowed.insert(format!("{subnet}:{port}"));
                changed = true;
            }
        }

        if changed {
            let _unused = ensure_runtime_dir();
            let mut lines: Vec<String> = allowed.into_iter().collect();
            lines.sort();
            let _unused = std::fs::write(&stamp_path, format!("{}\n", lines.join("\n")));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ports;
    }
}

/// Allow core Cobalt Server ports (`webapp`, LLM, STT, TTS, Image) over LAN only in UFW.
pub(crate) fn ensure_cobalt_core_ufw_lan_ports(webapp_port: u16, llm_port: u16) {
    ensure_ufw_lan_ports(&[
        (webapp_port, "WebApp"),
        (llm_port, "LLM Proxy"),
        (8081, "STT Proxy"),
        (8082, "TTS Proxy"),
        (8083, "Image Proxy"),
    ]);
}

/// Install and start any addons declared in `dependencies` for `id`.
pub(crate) async fn start_addon_dependencies(id: &str, server_cfg: &CobaltServerConfig) {
    let self_clean = id.trim().to_ascii_lowercase();
    for dep in addon_dependencies(&self_clean) {
        let dep_clean = dep.trim().to_ascii_lowercase();
        if dep_clean.is_empty() || dep_clean == self_clean {
            continue;
        }
        if !is_addon_installed(&dep_clean) {
            let _unused = install_addon_from_github(&dep_clean).await;
        }
        match dep_clean.as_str() {
            "whisper" => {
                if !is_whisper_addon_running() {
                    let _unused = Box::pin(start_whisper_addon(server_cfg)).await;
                }
            }
            "webchat" => {
                if !is_webchat_addon_running() {
                    let _unused = Box::pin(start_webchat_addon(server_cfg)).await;
                }
            }
            "chim" => {
                if !crate::chim::is_chim_addon_running() {
                    let _unused = Box::pin(crate::chim::start_chim_addon(server_cfg)).await;
                }
            }
            "codeweb" if !crate::codeweb::is_codeweb_addon_running() => {
                let _unused = Box::pin(crate::codeweb::start_codeweb_addon(server_cfg)).await;
            }
            _ => {}
        }
    }
}

/// Return declared addon dependencies (from installed `addon.json` or built-in catalog).
pub(crate) fn addon_dependencies(id: &str) -> Vec<String> {
    let clean = id.trim().to_ascii_lowercase();
    let manifest_path = addons_data_dir().join(&clean).join("addon.json");
    if let Ok(raw) = std::fs::read_to_string(&manifest_path) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(arr) = v.get("dependencies").and_then(|d| d.as_array()) {
                return arr
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        }
    }
    builtin_addon_catalog()
        .into_iter()
        .find(|a| a.id == clean)
        .map_or_default(|a| a.dependencies)
}

/// Fetch the addon catalog from `Monoarchy/Cobalt` on GitHub (falls back to built-in list if offline,
/// and merges any built-in addons not yet present in remote index.json).
pub(crate) async fn fetch_addon_catalog() -> (Vec<AddonCatalogEntry>, bool) {
    let url = format!("{ADDONS_RAW_BASE}/index.json");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("cobalt-server/0.1")
        .build()
        .ok();
    if let Some(c) = client {
        if let Ok(resp) = c.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<Value>().await {
                    if let Some(arr) = v.get("addons").and_then(|a| a.as_array()) {
                        let mut out = Vec::new();
                        for item in arr {
                            if let Ok(mut entry) =
                                serde_json::from_value::<AddonCatalogEntry>(item.clone())
                            {
                                entry.installed = is_addon_installed(&entry.id);
                                out.push(entry);
                            }
                        }
                        if !out.is_empty() {
                            for b in builtin_addon_catalog() {
                                if !out.iter().any(|e| e.id == b.id) {
                                    out.push(b);
                                }
                            }
                            return (out, true);
                        }
                    }
                }
            }
        }
    }
    (builtin_addon_catalog(), false)
}

/// Download & install an addon folder from `Monoarchy/Cobalt` on GitHub (plus its declared dependencies).
/// Falls back to built-in embedded assets for bundled addons when offline or not yet pushed to GitHub.
pub(crate) async fn install_addon_from_github(id: &str) -> Result<PathBuf> {
    let mut visited = std::collections::HashSet::new();
    install_addon_recursive(id, &mut visited).await
}

async fn fetch_or_fallback_addon_manifest(
    client: &reqwest::Client,
    clean: &str,
    dest: &std::path::Path,
) -> Result<Value> {
    let manifest_url = format!("{ADDONS_RAW_BASE}/{clean}/addon.json");
    if let Ok(resp) = client.get(&manifest_url).send().await {
        if resp.status().is_success() {
            if let Ok(manifest_bytes) = resp.bytes().await {
                if let Ok(v) = serde_json::from_slice::<Value>(&manifest_bytes) {
                    std::fs::write(dest.join("addon.json"), &manifest_bytes)?;
                    return Ok(v);
                }
            }
        }
    }

    // Fallback to embedded manifest/assets for bundled addons (e.g. local build before GitHub push or offline)
    if clean == "webchat" {
        let raw = crate::webchat::EMBEDDED_WEBCHAT_MANIFEST;
        let v: Value =
            serde_json::from_str(raw).context("Embedded webchat addon.json is invalid JSON")?;
        std::fs::write(dest.join("addon.json"), raw)?;
        std::fs::write(
            dest.join("webchat.html"),
            crate::webchat::EMBEDDED_WEBCHAT_HTML,
        )?;
        Ok(v)
    } else if clean == "whisper" {
        let raw = include_str!("../../cobalt-addons/whisper/addon.json");
        let v: Value =
            serde_json::from_str(raw).context("Embedded whisper addon.json is invalid JSON")?;
        std::fs::write(dest.join("addon.json"), raw)?;
        Ok(v)
    } else if clean == "chim" {
        let raw = crate::chim::EMBEDDED_CHIM_MANIFEST;
        let v: Value =
            serde_json::from_str(raw).context("Embedded chim addon.json is invalid JSON")?;
        std::fs::write(dest.join("addon.json"), raw)?;
        std::fs::write(dest.join("README.md"), crate::chim::EMBEDDED_CHIM_README)?;
        let script = dest.join("install-chim.sh");
        std::fs::write(&script, crate::chim::EMBEDDED_CHIM_INSTALL_SCRIPT)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _unused = std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755));
        }
        Ok(v)
    } else if clean == "codeweb" {
        let raw = crate::codeweb::EMBEDDED_CODEWEB_MANIFEST;
        let v: Value =
            serde_json::from_str(raw).context("Embedded codeweb addon.json is invalid JSON")?;
        std::fs::write(dest.join("addon.json"), raw)?;
        std::fs::write(
            dest.join("README.md"),
            crate::codeweb::EMBEDDED_CODEWEB_README,
        )?;
        std::fs::write(
            dest.join("codeweb.html"),
            crate::codeweb::EMBEDDED_CODEWEB_HTML,
        )?;
        Ok(v)
    } else {
        bail!("Addon '{clean}' not found in {ADDONS_REPO}");
    }
}

fn init_default_addon_config(clean: &str) {
    if clean == "whisper" && !whisper_config_path().is_file() {
        let mut cfg = WhisperAddonConfig::default();
        if let Some(first) = list_installed_whisper_models().first() {
            cfg.model_id.clone_from(&first.id);
        }
        let _unused = cfg.save();
    } else if clean == "webchat" && !crate::webchat::webchat_config_path().is_file() {
        let mut cfg = crate::webchat::WebchatAddonConfig::default();
        let models = crate::webchat::list_installed_audiocpp_models();
        if let Some(first) = models.first() {
            cfg.tts_model.clone_from(&first.id);
            let voices = crate::webchat::list_voices_for_model(first);
            if let Some(v) = voices.first() {
                cfg.tts_voice.clone_from(v);
            }
        }
        let _unused = cfg.save();
    } else if clean == "chim" && !crate::chim::chim_config_path().is_file() {
        let mut cfg = crate::chim::ChimAddonConfig::default();
        let models = crate::webchat::list_installed_audiocpp_models();
        if let Some(m) = models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case("PocketTTS-English"))
            .or_else(|| {
                models.iter().find(|m| {
                    m.id.to_ascii_lowercase().contains("pocket")
                        || m.family.eq_ignore_ascii_case("pocket_tts")
                })
            })
            .or_else(|| models.first())
        {
            cfg.tts_model.clone_from(&m.id);
        }
        let voices = crate::proxy::list_voice_wav_stems(&crate::chim::voices_dir());
        if let Some(v) = voices
            .iter()
            .find(|v| v.eq_ignore_ascii_case("en_man"))
            .or_else(|| voices.iter().find(|v| v.eq_ignore_ascii_case("malenord")))
            .or_else(|| voices.first())
        {
            cfg.tts_voice.clone_from(v);
        }
        let _unused = cfg.save();
    }
}

fn install_addon_recursive<'a>(
    id: &'a str,
    visited: &'a mut std::collections::HashSet<String>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<PathBuf>> + Send + 'a>> {
    Box::pin(async move {
        let clean: String = id
            .trim()
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if clean.is_empty() {
            bail!("Invalid addon id '{id}'");
        }
        if !visited.insert(clean.clone()) {
            return Ok(addons_data_dir().join(&clean));
        }

        let dest = addons_data_dir().join(&clean);
        std::fs::create_dir_all(&dest)?;

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(12))
            .user_agent("cobalt-server/0.1")
            .build()?;

        let v = fetch_or_fallback_addon_manifest(&client, &clean, &dest).await?;

        // Download any declared extra asset files (e.g. webchat.html)
        if let Some(assets) = v.get("assets").and_then(|a| a.as_array()) {
            for asset in assets.iter().filter_map(|x| x.as_str()) {
                let safe_name = std::path::Path::new(asset)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                if safe_name.is_empty() {
                    continue;
                }
                let asset_url = format!("{ADDONS_RAW_BASE}/{clean}/{safe_name}");
                if let Ok(r) = client.get(&asset_url).send().await {
                    if r.status().is_success() {
                        if let Ok(b) = r.bytes().await {
                            let _unused = std::fs::write(dest.join(safe_name), &b);
                        }
                    }
                } else if clean == "webchat"
                    && safe_name == "webchat.html"
                    && !dest.join(safe_name).is_file()
                {
                    let _unused =
                        std::fs::write(dest.join(safe_name), crate::webchat::EMBEDDED_WEBCHAT_HTML);
                } else if clean == "chim" && safe_name == "install-chim.sh" {
                    let _unused = std::fs::write(
                        dest.join("install-chim.sh"),
                        crate::chim::EMBEDDED_CHIM_INSTALL_SCRIPT,
                    );
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _unused = std::fs::set_permissions(
                            dest.join("install-chim.sh"),
                            std::fs::Permissions::from_mode(0o755),
                        );
                    }
                } else if clean == "codeweb"
                    && safe_name == "codeweb.html"
                    && !dest.join(safe_name).is_file()
                {
                    let _unused =
                        std::fs::write(dest.join(safe_name), crate::codeweb::EMBEDDED_CODEWEB_HTML);
                }
            }
        }

        // Also grab README.md if present (best-effort)
        let readme_url = format!("{ADDONS_RAW_BASE}/{clean}/README.md");
        if let Ok(r) = client.get(&readme_url).send().await {
            if r.status().is_success() {
                if let Ok(b) = r.bytes().await {
                    let _unused = std::fs::write(dest.join("README.md"), &b);
                }
            }
        }

        // Automatically install declared addon dependencies
        if let Some(deps) = v.get("dependencies").and_then(|d| d.as_array()) {
            for dep in deps.iter().filter_map(|x| x.as_str()) {
                let dep_clean = dep.trim().to_ascii_lowercase();
                if !dep_clean.is_empty() && !is_addon_installed(&dep_clean) {
                    let _unused = install_addon_recursive(&dep_clean, visited).await;
                }
            }
        }

        init_default_addon_config(&clean);

        Ok(dest)
    })
}

impl WhisperAddonConfig {
    pub(crate) fn load() -> Self {
        let p = whisper_config_path();
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(cfg) = toml::from_str::<Self>(&s) {
                return cfg;
            }
        }
        let mut def = Self::default();
        if let Some(first) = list_installed_whisper_models().first() {
            def.model_id.clone_from(&first.id);
        }
        def
    }

    pub(crate) fn save(&self) -> Result<()> {
        let dir = addons_config_dir();
        std::fs::create_dir_all(&dir)?;
        let text = toml::to_string_pretty(self)?;
        std::fs::write(whisper_config_path(), text)?;
        Ok(())
    }

    /// Resolve the configured `model_id` to an actual `.bin` model file on disk.
    pub(crate) fn resolve_model_path(&self) -> Option<PathBuf> {
        let want = self.model_id.trim();
        let installed = list_installed_whisper_models();
        if !want.is_empty() {
            let direct = PathBuf::from(want);
            if direct.is_file() {
                return Some(direct);
            }
            if let Some(m) = installed
                .iter()
                .find(|m| m.id.eq_ignore_ascii_case(want) || m.filename.eq_ignore_ascii_case(want))
            {
                return Some(PathBuf::from(&m.path));
            }
            let want_lo = want.to_ascii_lowercase();
            if let Some(m) = installed
                .iter()
                .find(|m| m.id.to_ascii_lowercase().contains(&want_lo))
            {
                return Some(PathBuf::from(&m.path));
            }
        }
        installed.first().map(|m| PathBuf::from(&m.path))
    }

    /// Build CLI arguments for `whisper-server` bound to `127.0.0.1:<internal_port>`.
    pub(crate) fn build_whisper_server_args(
        &self,
        model_path: &std::path::Path,
        internal_port: u16,
    ) -> Vec<String> {
        let mut args = vec![
            "-m".to_string(),
            model_path.display().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            internal_port.to_string(),
            "-t".to_string(),
            self.threads.max(1).to_string(),
            "-p".to_string(),
            self.processors.max(1).to_string(),
            "-bo".to_string(),
            self.best_of.max(1).to_string(),
            "-nth".to_string(),
            format!("{:.2}", self.no_speech_thold.clamp(0.0, 1.0)),
        ];
        if self.beam_size > 0 {
            args.push("-bs".to_string());
            args.push(self.beam_size.to_string());
        }
        let lang = self.language.trim();
        if !lang.is_empty() {
            args.push("-l".to_string());
            args.push(lang.to_string());
        }
        if self.translate {
            args.push("-tr".to_string());
        }
        if self.no_timestamps {
            args.push("-nt".to_string());
        }
        if self.use_gpu {
            args.push("-dev".to_string());
            args.push(self.gpu_device.to_string());
            if self.flash_attn {
                args.push("-fa".to_string());
            } else {
                args.push("-nfa".to_string());
            }
        } else {
            args.push("-ng".to_string());
        }
        if self.suppress_nst {
            args.push("-sns".to_string());
        }
        if !self.initial_prompt.trim().is_empty() {
            args.push("--prompt".to_string());
            args.push(self.initial_prompt.trim().to_string());
        }
        args
    }
}

pub(crate) fn list_installed_whisper_models() -> Vec<InstalledWhisperModel> {
    let home = home_dir();
    let dirs = [
        home.join("cobalt-server/models/whisper"),
        home.join("whisper.cpp/models"),
    ];
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in dirs {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext != "bin" && ext != "gguf" {
                    continue;
                }
                let fname = p
                    .file_name()
                    .map_or_default(|s| s.to_string_lossy().to_string());
                if fname.starts_with("for-tests-") {
                    continue;
                }
                let stem = p
                    .file_stem()
                    .map_or_else(|| fname.clone(), |s| s.to_string_lossy().to_string());
                if seen.insert(stem.to_ascii_lowercase()) {
                    let size_bytes = std::fs::metadata(&p).map_or(0, |m| m.len());
                    out.push(InstalledWhisperModel {
                        id: stem,
                        filename: fname,
                        path: p.display().to_string(),
                        size_bytes,
                    });
                }
            }
        }
    }
    out.sort_by_key(|m| m.id.to_ascii_lowercase());
    out
}

fn read_live_pid(path: &PathBuf) -> Option<u32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let pid: u32 = raw.trim().parse().ok()?;
    if is_pid_alive(pid) {
        Some(pid)
    } else {
        let _unused = std::fs::remove_file(path);
        None
    }
}

pub(crate) fn active_whisper_addon_pid() -> Option<u32> {
    read_live_pid(&whisper_pid_path())
}

pub(crate) fn is_whisper_addon_running() -> bool {
    active_whisper_addon_pid().is_some()
}

fn local_hostname() -> Option<String> {
    if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
        let t = h.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub(crate) fn whisper_addon_status(cfg: &CobaltServerConfig) -> WhisperAddonStatus {
    let wcfg = WhisperAddonConfig::load();
    let pid = active_whisper_addon_pid();
    let child_pid = read_live_pid(&whisper_child_pid_path());
    let model_path = wcfg.resolve_model_path();
    let whisper_bin_found = resolve_whisper_bin(cfg).is_some();
    let last_error = std::fs::read_to_string(whisper_error_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let host_disp = if wcfg.host == "0.0.0.0" {
        local_hostname().map_or_else(|| "127.0.0.1".to_string(), |h| format!("{h}.local"))
    } else {
        wcfg.host.clone()
    };
    WhisperAddonStatus {
        id: "whisper".to_string(),
        installed: is_addon_installed("whisper"),
        running: pid.is_some(),
        pid,
        child_pid,
        host: wcfg.host.clone(),
        port: wcfg.port,
        internal_port: WHISPER_ADDON_INTERNAL_PORT,
        model_id: wcfg.model_id.clone(),
        model_found: model_path.is_some(),
        model_path: model_path.map(|p| p.display().to_string()),
        whisper_bin_found,
        endpoint_url: format!("http://{}:{}/v1/audio/transcriptions", host_disp, wcfg.port),
        last_error,
    }
}

/// Start the detached always-on Whisper addon daemon (same path used by CLI `-a whisper -start` and `WebApp`).
pub(crate) async fn start_whisper_addon(
    server_cfg: &CobaltServerConfig,
) -> Result<WhisperAddonStatus> {
    if active_whisper_addon_pid().is_some() {
        return Ok(whisper_addon_status(server_cfg));
    }
    let wcfg = WhisperAddonConfig::load();
    if resolve_whisper_bin(server_cfg).is_none() {
        bail!("whisper-server not found. Install whisper.cpp in Hardware & Install Engines first.");
    }
    if wcfg.resolve_model_path().is_none() {
        bail!(
            "Whisper model '{}' not found in ~/cobalt-server/models/whisper/. Download a Whisper model first.",
            wcfg.model_id
        );
    }

    ensure_runtime_dir()?;
    ensure_ufw_lan_ports(&[(wcfg.port, "Whisper STT")]);
    let _unused = std::fs::remove_file(whisper_error_path());

    let exe = crate::config::current_exe_path()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--addon-daemon")
        .arg("whisper")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);

    let child = cmd
        .spawn()
        .context("Failed to spawn whisper addon daemon")?;
    let daemon_pid = child.id();

    // Wait up to 20s for internal whisper-server port 18181 to accept connections.
    let mut ready = false;
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", WHISPER_ADDON_INTERNAL_PORT))
            .await
            .is_ok()
        {
            ready = true;
            break;
        }
        if !is_pid_alive(daemon_pid) {
            let err = std::fs::read_to_string(whisper_error_path()).unwrap_or_else(|_| {
                "Whisper addon daemon exited before becoming ready.".to_string()
            });
            bail!("{}", err.trim());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if !ready {
        bail!(
            "Whisper addon daemon (PID {daemon_pid}) did not open port {WHISPER_ADDON_INTERNAL_PORT} within 20s"
        );
    }

    Ok(whisper_addon_status(server_cfg))
}

/// Stop the running Whisper addon daemon and its `whisper-server` child process cleanly.
pub(crate) async fn stop_whisper_addon() -> bool {
    let daemon_stopped = if let Some(pid) = active_whisper_addon_pid() {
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
    let child_stopped = read_live_pid(&whisper_child_pid_path()).is_some_and(|cpid| {
        kill_pid_graceful(cpid);
        true
    });
    let stopped_any = daemon_stopped || child_stopped;
    let _unused = std::fs::remove_file(whisper_pid_path());
    let _unused = std::fs::remove_file(whisper_child_pid_path());
    stopped_any
}

#[derive(Clone)]
struct AddonProxyState {
    client: reqwest::Client,
    internal_port: u16,
    port: u16,
    model_id: String,
}

async fn addon_health(State(st): State<Arc<AddonProxyState>>) -> Response {
    let alive = tokio::net::TcpStream::connect(("127.0.0.1", st.internal_port))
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
            "addon": "whisper",
            "category": "STT",
            "engine": "whisper",
            "model": st.model_id,
            "port": st.port,
        })),
    )
        .into_response()
}

async fn addon_transcribe(
    State(st): State<Arc<AddonProxyState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let url = format!("http://127.0.0.1:{}/inference", st.internal_port);
    let mut req = st.client.post(&url).body(body);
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
            Json(json!({ "error": format!("Whisper addon proxy error: {}", e) })),
        )
            .into_response(),
    }
}

fn spawn_whisper_addon_proxy(
    bind_addr: String,
    proxy_state: Arc<AddonProxyState>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            match tokio::net::TcpListener::bind(&bind_addr).await {
                Ok(listener) => {
                    let app = Router::new()
                        .route("/health", get(addon_health))
                        .route("/v1/audio/transcriptions", post(addon_transcribe))
                        .route("/inference", post(addon_transcribe))
                        .layer(DefaultBodyLimit::max(150 * 1024 * 1024))
                        .layer(CorsLayer::permissive())
                        .with_state(proxy_state.clone());
                    let _unused = axum::serve(listener, app).await;
                    break;
                }
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                }
            }
        }
    })
}

/// Foreground daemon loop invoked by `cobalt-server --addon-daemon whisper`.
pub(crate) async fn run_whisper_addon_daemon(server_cfg: CobaltServerConfig) -> Result<()> {
    ensure_runtime_dir()?;
    std::fs::write(whisper_pid_path(), format!("{}\n", std::process::id()))?;

    let wcfg = WhisperAddonConfig::load();
    let Some(bin) = resolve_whisper_bin(&server_cfg) else {
        let msg = "whisper-server binary not found";
        let _unused = std::fs::write(whisper_error_path(), msg);
        let _unused = std::fs::remove_file(whisper_pid_path());
        bail!("{msg}");
    };
    let Some(model_path) = wcfg.resolve_model_path() else {
        let msg = format!("Whisper model '{}' not found", wcfg.model_id);
        let _unused = std::fs::write(whisper_error_path(), &msg);
        let _unused = std::fs::remove_file(whisper_pid_path());
        bail!("{msg}");
    };

    let args = wcfg.build_whisper_server_args(&model_path, WHISPER_ADDON_INTERNAL_PORT);
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("Failed to launch whisper-server: {e}");
            let _unused = std::fs::write(whisper_error_path(), &msg);
            let _unused = std::fs::remove_file(whisper_pid_path());
            bail!("{msg}");
        }
    };
    if let Some(cpid) = child.id() {
        let _unused = std::fs::write(whisper_child_pid_path(), format!("{cpid}\n"));
    }

    // Spawn the public HTTP listener on <host>:<port> (default 0.0.0.0:8081).
    // If cobalt-server --webapp is currently holding :8081, WebApp's proxy forwards to 127.0.0.1:18181,
    // and this task claims :8081 automatically as soon as --webapp stops.
    let bind_addr = format!("{}:{}", wcfg.host, wcfg.port);
    let proxy_state = Arc::new(AddonProxyState {
        client: reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new()),
        internal_port: WHISPER_ADDON_INTERNAL_PORT,
        port: wcfg.port,
        model_id: wcfg.model_id.clone(),
    });
    let proxy_task = spawn_whisper_addon_proxy(bind_addr, proxy_state);

    // Wait for shutdown signal or unexpected whisper-server exit.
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
        status = child.wait() => {
            if let Ok(st) = status {
                if !st.success() {
                    let _unused = std::fs::write(whisper_error_path(), format!("whisper-server exited with {st}"));
                }
            }
        }
    }

    proxy_task.abort();
    let _unused = child.kill().await;
    let _unused = std::fs::remove_file(whisper_pid_path());
    let _unused = std::fs::remove_file(whisper_child_pid_path());
    Ok(())
}

// ── Webchat Addon Lifecycle (Always-On Background Daemon) ─────────────────────

pub(crate) fn active_webchat_addon_pid() -> Option<u32> {
    read_live_pid(&webchat_pid_path())
}

pub(crate) fn is_webchat_addon_running() -> bool {
    active_webchat_addon_pid().is_some()
}

/// Default LAN mDNS hostname for `WebChat` (e.g. `chat.debian.local`).
pub(crate) fn default_webchat_lan_hostname() -> String {
    let base = local_hostname()
        .map(|h| h.trim().trim_end_matches(".local").to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "cobalt".to_string());
    format!("chat.{base}.local")
}

pub(crate) fn resolved_webchat_lan_hostname(wcfg: &crate::webchat::WebchatAddonConfig) -> String {
    let custom = wcfg.lan_hostname.trim();
    if custom.is_empty() {
        default_webchat_lan_hostname()
    } else if std::path::Path::new(custom)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("local"))
    {
        custom.to_string()
    } else {
        format!("{custom}.local")
    }
}

pub(crate) fn write_webchat_lan_script() -> Result<PathBuf> {
    let dir = addons_data_dir().join("webchat");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("setup-lan-hostname.sh");
    std::fs::write(&path, crate::webchat::EMBEDDED_WEBCHAT_LAN_SCRIPT)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _unused = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    }
    Ok(path)
}

pub(crate) fn is_webchat_lan_ready(lan_host: &str) -> bool {
    let avahi_ok = std::fs::read_to_string("/etc/avahi/hosts").is_ok_and(|s| {
        s.lines().any(|l| {
            let trimmed = l.trim();
            !trimmed.starts_with('#')
                && trimmed
                    .split_whitespace()
                    .any(|tok| tok.eq_ignore_ascii_case(lan_host))
        })
    });
    let socket_ok = std::path::Path::new("/etc/systemd/system/cobalt-webchat-http.socket")
        .is_file()
        && std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], 80)),
            Duration::from_millis(120),
        )
        .is_ok();
    avahi_ok && socket_ok
}

/// Automatically configures `chat.<hostname>.local`, port 80 -> `WebChat` forwarding, and UFW LAN rules
/// when running as root, with passwordless sudo, or from an interactive terminal.
pub(crate) fn ensure_webchat_lan_setup(lan_host: &str, port: u16) -> bool {
    let Ok(script) = write_webchat_lan_script() else {
        return false;
    };
    if is_webchat_lan_ready(lan_host) {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        use std::io::IsTerminal;
        let port_s = port.to_string();
        // 1) Already root
        let is_root = std::process::Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .is_some_and(|s| s.trim() == "0");
        if is_root {
            let _unused = std::process::Command::new(&script)
                .args([lan_host, &port_s])
                .status();
            return is_webchat_lan_ready(lan_host);
        }
        // 2) Passwordless sudo
        let has_nopasswd_sudo = std::process::Command::new("sudo")
            .args(["-n", "true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if has_nopasswd_sudo {
            let _unused = std::process::Command::new("sudo")
                .arg("-n")
                .arg(&script)
                .args([lan_host, &port_s])
                .status();
            return is_webchat_lan_ready(lan_host);
        }
        // 3) Interactive terminal (e.g. `cobalt-server -a webchat -start`)
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            println!(
                "Setting up LAN access for http://{lan_host} (Avahi + port 80 -> :{port} + UFW)..."
            );
            let _unused = std::process::Command::new("sudo")
                .arg(&script)
                .args([lan_host, &port_s])
                .status();
            return is_webchat_lan_ready(lan_host);
        }
    }
    false
}

pub(crate) fn webchat_addon_status(_cfg: &CobaltServerConfig) -> WebchatAddonStatus {
    let wcfg = crate::webchat::WebchatAddonConfig::load();
    let pid = active_webchat_addon_pid();
    let last_error = std::fs::read_to_string(webchat_error_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let lan_hostname = resolved_webchat_lan_hostname(&wcfg);
    let lan_ready = is_webchat_lan_ready(&lan_hostname);
    let script_path = addons_data_dir()
        .join("webchat")
        .join("setup-lan-hostname.sh");
    let lan_setup_cmd = format!(
        "sudo {} {} {}",
        script_path.display(),
        lan_hostname,
        wcfg.port
    );
    let host_disp = if wcfg.host == "0.0.0.0" {
        local_hostname().map_or_else(|| "127.0.0.1".to_string(), |h| format!("{h}.local"))
    } else {
        wcfg.host.clone()
    };
    let scheme = if wcfg.https { "https" } else { "http" };
    let endpoint_url = if lan_ready && !wcfg.https {
        format!("http://{lan_hostname}")
    } else {
        format!("{}://{}:{}", scheme, host_disp, wcfg.port)
    };
    let plan = crate::webchat::compute_voice_and_llm_vram_plan(&wcfg);
    WebchatAddonStatus {
        id: "webchat".to_string(),
        installed: is_addon_installed("webchat"),
        running: pid.is_some(),
        pid,
        host: wcfg.host.clone(),
        port: wcfg.port,
        https: wcfg.https,
        llm_url: wcfg.llm_url.clone(),
        llm_engine: wcfg.llm_engine.clone(),
        llm_model: wcfg.llm_model.clone(),
        voice_gpu: plan.voice_gpu,
        voice_vram_reserve_mb: plan.voice_reserve_mib,
        llm_vram_budget_mb: plan.llm_vram_budget_mib,
        tensor_split: plan.tensor_split,
        tts_model: wcfg.tts_model.clone(),
        tts_voice: wcfg.tts_voice,
        endpoint_url,
        lan_hostname,
        lan_ready,
        lan_setup_cmd,
        dependencies: addon_dependencies("webchat"),
        whisper_installed: is_addon_installed("whisper"),
        whisper_running: is_whisper_addon_running(),
        last_error,
    }
}

/// Start the detached always-on Webchat addon daemon (auto-installs/starts `whisper` dependency).
pub(crate) async fn start_webchat_addon(
    server_cfg: &CobaltServerConfig,
) -> Result<WebchatAddonStatus> {
    let wcfg_pre = crate::webchat::WebchatAddonConfig::load();
    let lan_host = resolved_webchat_lan_hostname(&wcfg_pre);
    let _ = ensure_webchat_lan_setup(&lan_host, wcfg_pre.port);

    if active_webchat_addon_pid().is_some() {
        return Ok(webchat_addon_status(server_cfg));
    }

    // Resolve declared dependencies (webchat -> whisper)
    if !is_addon_installed("webchat") {
        let _unused = install_addon_from_github("webchat").await;
    }
    for dep in addon_dependencies("webchat") {
        if !is_addon_installed(&dep) {
            let _unused = install_addon_from_github(&dep).await;
        }
        if dep == "whisper" {
            // Pin Whisper to the dedicated Voice VRAM pool GPU so it shares the same
            // dedicated pool as audio.cpp TTS and never steals VRAM from GPU 0 / LLM.
            let plan = crate::webchat::compute_voice_and_llm_vram_plan(&wcfg_pre);
            let mut wh_cfg = WhisperAddonConfig::load();
            let desired_gpu = u32::try_from(plan.voice_gpu).unwrap_or(0);
            let gpu_changed = wh_cfg.use_gpu && wh_cfg.gpu_device != desired_gpu;
            if gpu_changed {
                wh_cfg.gpu_device = desired_gpu;
                let _unused = wh_cfg.save();
                if is_whisper_addon_running() {
                    let _ = stop_whisper_addon().await;
                }
            }
            if !is_whisper_addon_running() {
                let _unused = start_whisper_addon(server_cfg).await;
            }
        }
    }

    let wcfg = crate::webchat::WebchatAddonConfig::load();
    ensure_runtime_dir()?;
    ensure_ufw_lan_ports(&[(wcfg.port, "WebChat UI")]);
    let _unused = std::fs::remove_file(webchat_error_path());

    let exe = crate::config::current_exe_path()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--addon-daemon")
        .arg("webchat")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);

    let child = cmd
        .spawn()
        .context("Failed to spawn webchat addon daemon")?;
    let daemon_pid = child.id();

    let mut ready = false;
    for _ in 0..50 {
        if tokio::net::TcpStream::connect(("127.0.0.1", wcfg.port))
            .await
            .is_ok()
        {
            ready = true;
            break;
        }
        if !is_pid_alive(daemon_pid) {
            let err = std::fs::read_to_string(webchat_error_path()).unwrap_or_else(|_| {
                "Webchat addon daemon exited before becoming ready.".to_string()
            });
            bail!("{}", err.trim());
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    if !ready {
        bail!(
            "Webchat addon daemon (PID {}) did not open port {} within 7.5s",
            daemon_pid,
            wcfg.port
        );
    }

    Ok(webchat_addon_status(server_cfg))
}

/// Stop the running Webchat addon daemon cleanly.
pub(crate) async fn stop_webchat_addon() -> bool {
    let stopped_any = if let Some(pid) = active_webchat_addon_pid() {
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
    let _unused = std::fs::remove_file(webchat_pid_path());
    stopped_any
}

/// Stop ALL running background addons (`cobalt-server -a '*' -stop` / `-a all -stop`).
pub(crate) async fn stop_all_addons() -> Vec<String> {
    let mut stopped = Vec::new();
    if stop_webchat_addon().await {
        stopped.push("webchat".to_string());
    }
    if stop_whisper_addon().await {
        stopped.push("whisper".to_string());
    }
    if crate::chim::stop_chim_addon().await {
        stopped.push("chim".to_string());
    }
    if crate::codeweb::stop_codeweb_addon().await {
        stopped.push("codeweb".to_string());
    }
    stopped
}

/// Foreground daemon loop invoked by `cobalt-server --addon-daemon webchat`.
pub(crate) async fn run_webchat_addon_daemon(server_cfg: CobaltServerConfig) -> Result<()> {
    ensure_runtime_dir()?;
    std::fs::write(webchat_pid_path(), format!("{}\n", std::process::id()))?;

    let wcfg = crate::webchat::WebchatAddonConfig::load();
    let res = crate::webchat::serve_webchat(server_cfg, wcfg).await;
    if let Err(ref e) = res {
        let _unused = std::fs::write(webchat_error_path(), format!("{e}"));
    }
    let _unused = std::fs::remove_file(webchat_pid_path());
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webchat_declares_whisper_dependency() {
        let deps = addon_dependencies("webchat");
        assert!(deps.iter().any(|d| d == "whisper"));
    }

    #[test]
    fn whisper_addon_args_reflect_settings() {
        let cfg = WhisperAddonConfig {
            host: "0.0.0.0".into(),
            port: 8081,
            model_id: "ggml-base.en".into(),
            language: "en".into(),
            threads: 8,
            processors: 2,
            beam_size: 4,
            best_of: 3,
            no_speech_thold: 0.55,
            translate: true,
            no_timestamps: true,
            use_gpu: true,
            gpu_device: 1,
            flash_attn: false,
            suppress_nst: true,
            initial_prompt: "Cobalt".into(),
        };
        let args = cfg.build_whisper_server_args(std::path::Path::new("/tmp/m.bin"), 18181);
        assert!(args.windows(2).any(|w| w == ["-m", "/tmp/m.bin"]));
        assert!(args.windows(2).any(|w| w == ["--port", "18181"]));
        assert!(args.windows(2).any(|w| w == ["-t", "8"]));
        assert!(args.windows(2).any(|w| w == ["-bs", "4"]));
        assert!(args.windows(2).any(|w| w == ["-dev", "1"]));
        assert!(args.contains(&"-tr".to_string()));
        assert!(args.contains(&"-nt".to_string()));
        assert!(args.contains(&"-nfa".to_string()));
        assert!(args.contains(&"-sns".to_string()));
        assert!(args.windows(2).any(|w| w == ["--prompt", "Cobalt"]));
    }

    #[test]
    fn whisper_addon_cpu_mode_passes_no_gpu() {
        let cfg = WhisperAddonConfig {
            use_gpu: false,
            ..Default::default()
        };
        let args = cfg.build_whisper_server_args(std::path::Path::new("/tmp/m.bin"), 18181);
        assert!(args.contains(&"-ng".to_string()));
        assert!(!args.contains(&"-fa".to_string()));
    }
}
