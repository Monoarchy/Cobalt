use anyhow::Result;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::home_dir;

/// Retain error log entries for 7 days (1 week), then automatically prune them.
pub(crate) const ERROR_RETENTION_SECS: u64 = 7 * 24 * 60 * 60;
const PRUNE_INTERVAL_SECS: u64 = 60 * 60;

static LOG_WRITE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static LAST_PRUNE_TS: AtomicU64 = AtomicU64::new(0);

fn lock() -> &'static Mutex<()> {
    LOG_WRITE_LOCK.get_or_init(|| Mutex::new(()))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Prefer `/home/albert/Work/aidata/logs` if the workspace `aidata` folder exists,
/// otherwise fall back to `~/.local/share/cobalt-server/logs`.
pub(crate) fn log_dir() -> PathBuf {
    let aidata = home_dir().join("Work").join("aidata");
    if aidata.is_dir() {
        return aidata.join("logs");
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local/share"))
        .join("cobalt-server")
        .join("logs")
}

/// Persistent rolling JSONL error log path (auto-pruned after 7 days).
pub(crate) fn error_log_path() -> PathBuf {
    log_dir().join("cobalt-errors.jsonl")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ErrorLogEntry {
    pub ts: u64,
    pub source: String,
    pub level: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Initialize the rolling error logger: prune entries older than 7 days and install a panic hook.
pub(crate) fn init_error_logger() {
    let _unused = prune_old_errors();
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let loc = info.location().map_or_else(
            || "unknown".into(),
            |l| format!("{}:{}:{}", l.file(), l.line(), l.column()),
        );
        record_error(
            "server/panic",
            "ERROR",
            None,
            None,
            None,
            &format!("panic at {loc}"),
            Some(&info.to_string()),
        );
        prev(info);
    }));
}

/// Append a structured error entry to `cobalt-errors.jsonl` and prune entries older than 7 days.
/// Never pass user speech transcripts or spoken TTS input text into `message` or `detail`.
pub(crate) fn record_error(
    source: &str,
    level: &str,
    engine: Option<&str>,
    model: Option<&str>,
    status: Option<u16>,
    message: &str,
    detail: Option<&str>,
) {
    let ts = now_unix();
    let entry = ErrorLogEntry {
        ts,
        source: source.to_string(),
        level: level.to_ascii_uppercase(),
        engine: engine.filter(|s| !s.is_empty()).map(String::from),
        model: model.filter(|s| !s.is_empty()).map(String::from),
        status,
        message: message.replace('\r', "").chars().take(1000).collect(),
        detail: detail
            .map(|d| d.replace('\r', "").chars().take(4000).collect::<String>())
            .filter(|d| !d.is_empty()),
    };
    let Ok(line) = serde_json::to_string(&entry) else {
        return;
    };

    let _g = lock().lock();
    let path = error_log_path();
    if let Some(parent) = path.parent() {
        let _unused = std::fs::create_dir_all(parent);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _unused = writeln!(f, "{line}");
    }

    let last = LAST_PRUNE_TS.load(Ordering::Relaxed);
    if ts.saturating_sub(last) >= PRUNE_INTERVAL_SECS {
        let _unused = prune_file_locked(&path, ts, ERROR_RETENTION_SECS);
        LAST_PRUNE_TS.store(ts, Ordering::Relaxed);
    }
}

/// Delete all entries older than 7 days from `cobalt-errors.jsonl`.
pub(crate) fn prune_old_errors() -> Result<usize> {
    let _g = lock().lock();
    let now = now_unix();
    LAST_PRUNE_TS.store(now, Ordering::Relaxed);
    prune_file_locked(&error_log_path(), now, ERROR_RETENTION_SECS)
}

fn prune_file_locked(path: &Path, now: u64, retention_secs: u64) -> Result<usize> {
    if !path.is_file() {
        return Ok(0);
    }
    let cutoff = now.saturating_sub(retention_secs);
    let content = std::fs::read_to_string(path)?;
    let mut kept = String::with_capacity(content.len());
    let mut removed = 0usize;
    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<ErrorLogEntry>(trimmed) {
            Ok(e) if e.ts >= cutoff => {
                kept.push_str(trimmed);
                kept.push('\n');
            }
            _ => removed += 1,
        }
    }
    if removed > 0 {
        let tmp = path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, kept)?;
        std::fs::rename(&tmp, path)?;
    }
    Ok(removed)
}

/// Prune expired errors and return up to `limit` most recent entries (newest first).
pub(crate) fn read_recent_errors(limit: usize) -> Vec<ErrorLogEntry> {
    let _g = lock().lock();
    let path = error_log_path();
    let now = now_unix();
    let _unused = prune_file_locked(&path, now, ERROR_RETENTION_SECS);
    LAST_PRUNE_TS.store(now, Ordering::Relaxed);
    let Ok(content) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut entries: Vec<ErrorLogEntry> = content
        .lines()
        .filter_map(|l| serde_json::from_str::<ErrorLogEntry>(l.trim()).ok())
        .collect();
    entries.reverse();
    entries.truncate(limit);
    entries
}

/// Returns true if a backend stderr line looks like an actual error/crash worth recording.
pub(crate) fn looks_like_error_line(line: &str) -> bool {
    const NEEDLES: &[&str] = &[
        "error:",
        "error]",
        "[error",
        "failed:",
        "failed to ",
        "fatal",
        "panic",
        "segfault",
        "segmentation fault",
        "traceback",
        "exception",
        "out of memory",
        "cuda error",
        "ggml_assert",
        "aborted",
        "unknown model id",
        "speech streaming requires",
    ];
    let lower = line.to_ascii_lowercase();
    if lower.is_empty() || is_sensitive_audio_log_line(line) {
        return false;
    }
    NEEDLES.iter().any(|n| lower.contains(n))
}

/// Returns true if a log line appears to contain STT transcription output or
/// per-request TTS synthesis details, so it is excluded from console logs and
/// never written to disk.
pub(crate) fn is_sensitive_audio_log_line(line: &str) -> bool {
    // Per-request STT/TTS synthesis & transcription log patterns
    const BLOCKED_PATTERNS: &[&str] = &[
        "synthesized ",
        "tts generation",
        "tts_to_audio",
        "/v1/audio/transcriptions",
        "/v1/audio/speech",
        "whisper_print_timings",
        "transcription:",
        "transcript:",
        "\"transcript\"",
        "\"text\":",
        "speaking:",
        "speaker_wav",
    ];

    let trimmed = line.trim();
    let lower = trimmed.to_ascii_lowercase();

    // Whisper timestamped transcript segments, e.g. "[00:00:00.000 --> 00:00:03.200] ..."
    if trimmed.starts_with('[') && trimmed.contains("-->") {
        return true;
    }

    BLOCKED_PATTERNS.iter().any(|p| lower.contains(p))
}

/// Explicitly saves only the current in-memory console log lines when the user
/// clicks Save.
pub(crate) fn save_console_logs(lines: &[String]) -> Result<PathBuf> {
    let _g = lock().lock();
    let dir = log_dir();
    std::fs::create_dir_all(&dir)?;
    let ts = now_unix();
    let path = dir.join(format!("cobalt-console-{ts}.log"));

    let mut out = String::new();
    for line in lines {
        if !is_sensitive_audio_log_line(line) {
            out.push_str(&line.replace('\r', ""));
            out.push('\n');
        }
    }
    if out.is_empty() {
        out.push_str("(no console logs)\n");
    }

    std::fs::write(&path, out)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_whisper_transcriptions_and_tts_logs() {
        assert!(is_sensitive_audio_log_line(
            "[00:00:00.000 --> 00:00:04.200]   Hello secret transcription"
        ));
        assert!(is_sensitive_audio_log_line(
            "2026-12-16 19:40:57 | INFO | Synthesized 2.34s audio in 1.12s (voice=default)"
        ));
        assert!(is_sensitive_audio_log_line(
            "POST /v1/audio/transcriptions 200 OK"
        ));
        assert!(is_sensitive_audio_log_line("POST /v1/audio/speech 200 OK"));
        assert!(!is_sensitive_audio_log_line(
            "[cobalt-server] HTTP/OpenAI API listening on http://0.0.0.0:8080"
        ));
        assert!(!is_sensitive_audio_log_line(
            "torch.OutOfMemoryError: CUDA out of memory."
        ));
    }

    #[test]
    fn prunes_errors_older_than_one_week() {
        let tmp =
            std::env::temp_dir().join(format!("cobalt-err-test-{}.jsonl", std::process::id()));
        let now = 2_000_000_000u64;
        let old = ErrorLogEntry {
            ts: now - ERROR_RETENTION_SECS - 10,
            source: "test".into(),
            level: "ERROR".into(),
            engine: None,
            model: None,
            status: Some(500),
            message: "old".into(),
            detail: None,
        };
        let fresh = ErrorLogEntry {
            ts: now - 60,
            source: "test".into(),
            level: "ERROR".into(),
            engine: None,
            model: None,
            status: Some(500),
            message: "fresh".into(),
            detail: None,
        };
        let data = format!(
            "{}\n{}\n",
            serde_json::to_string(&old).unwrap(),
            serde_json::to_string(&fresh).unwrap()
        );
        std::fs::write(&tmp, data).unwrap();
        let removed = prune_file_locked(&tmp, now, ERROR_RETENTION_SECS).unwrap();
        assert_eq!(removed, 1);
        let remaining = std::fs::read_to_string(&tmp).unwrap();
        assert!(!remaining.contains("\"old\""));
        assert!(remaining.contains("\"fresh\""));
        let _unused = std::fs::remove_file(&tmp);
    }
}
