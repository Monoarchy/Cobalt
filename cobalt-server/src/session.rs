use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::config::{home_dir, EngineKind, HomeCategory, KvCacheType};
use crate::engines::BackendState;

pub(crate) const WEBAPP_PORT: u16 = 9090;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum SessionScreen {
    FirstTimeHardwareScan,
    SetupEngineCategory,
    SetupEngineInstall {
        engine: EngineKind,
        size_gb: f32,
    },
    SetupEngine,
    SetupModelsDir,
    Dashboard,
    LaunchPopup {
        model_id: String,
    },
    LoraPicker {
        model_id: String,
    },
    SelectContext {
        model_id: String,
    },
    SelectAudioMemory {
        model_id: String,
    },
    EngramQuestion {
        model_id: String,
        start_after_save: bool,
    },
    ModelConfig {
        model_id: String,
    },
    DownloadCatalog,
    DownloadQuants {
        family_id: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BackendSlotSnapshot {
    pub state: BackendState,
    pub pid: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SessionSnapshot {
    pub screen: SessionScreen,
    pub selected_engine: EngineKind,
    #[serde(default)]
    pub active_home_category: Option<HomeCategory>,
    pub selected_model_id: Option<String>,
    pub models_dir_input: String,
    pub setup_ctx_idx: usize,
    pub setup_kv_cache: KvCacheType,
    pub setup_cat_idx: usize,
    pub setup_rec_idx: usize,
    pub install_status: String,
    pub lora_selected: Vec<PathBuf>,
    pub tts_voice_idx: usize,
    #[serde(skip)]
    pub tts_input: String,
    pub tts_temp_tenths: u32,
    pub tts_top_p_pct: u32,
    pub tts_top_k_idx: usize,
    pub tts_ras_idx: usize,
    pub tts_scene_idx: usize,
    pub tts_stream: bool,
    #[serde(default)]
    pub tts_language_idx: usize,
    #[serde(skip)]
    pub tts_status: String,
    pub status_banner: String,
    pub backend: BackendState,
    pub backend_pid: Option<u32>,
    #[serde(default)]
    pub backends: Vec<BackendSlotSnapshot>,
    #[serde(skip)]
    pub recent_logs: Vec<String>,
}

pub(crate) fn runtime_dir() -> PathBuf {
    let base = dirs::data_local_dir().unwrap_or_else(|| home_dir().join(".local/share"));
    base.join("cobalt-server").join("runtime")
}

pub(crate) fn tls_dir() -> PathBuf {
    let base = dirs::data_local_dir().unwrap_or_else(|| home_dir().join(".local/share"));
    base.join("cobalt-server").join("tls")
}

pub(crate) fn webapp_pid_path() -> PathBuf {
    runtime_dir().join("webapp.pid")
}

pub(crate) fn session_snapshot_path() -> PathBuf {
    runtime_dir().join("session.json")
}

pub(crate) fn ensure_runtime_dir() -> Result<PathBuf> {
    let dir = runtime_dir();
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(crate) fn write_webapp_pid(pid: u32) -> Result<()> {
    ensure_runtime_dir()?;
    std::fs::write(webapp_pid_path(), pid.to_string())?;
    Ok(())
}

pub(crate) fn read_webapp_pid() -> Option<u32> {
    std::fs::read_to_string(webapp_pid_path())
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()
}

pub(crate) fn remove_webapp_pid() {
    let _unused = std::fs::remove_file(webapp_pid_path());
}

pub(crate) fn save_session_snapshot(snapshot: &SessionSnapshot) -> Result<()> {
    ensure_runtime_dir()?;
    let json = serde_json::to_string_pretty(snapshot)?;
    let path = session_snapshot_path();
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

pub(crate) fn load_session_snapshot() -> Option<SessionSnapshot> {
    let raw = std::fs::read_to_string(session_snapshot_path()).ok()?;
    serde_json::from_str(&raw).ok()
}

pub(crate) fn clear_session_snapshot() {
    let _unused = std::fs::remove_file(session_snapshot_path());
}

pub(crate) fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        if std::path::Path::new(&format!("/proc/{pid}")).exists() {
            // Check not zombie
            if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                if stat
                    .rsplit_once(')')
                    .is_some_and(|(_, after)| after.trim_start().starts_with('Z'))
                {
                    return false;
                }
            }
            return true;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

pub(crate) fn kill_pid_graceful(pid: u32) {
    if !is_pid_alive(pid) {
        return;
    }
    let _unused = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    for _ in 0..30 {
        if !is_pid_alive(pid) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if is_pid_alive(pid) {
        let _unused = std::process::Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

pub(crate) fn active_webapp_pid() -> Option<u32> {
    let pid = read_webapp_pid()?;
    if is_pid_alive(pid) {
        Some(pid)
    } else {
        remove_webapp_pid();
        None
    }
}
