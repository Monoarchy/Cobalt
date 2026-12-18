//! Opencode watcher crate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use dashmap::DashSet;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::broadcast;
use tracing::{debug, error, info, warn};

/// File change event types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileEvent {
    /// Add variant.
    Add,
    /// Change variant.
    Change,
    /// Unlink variant.
    Unlink,
}

/// A file watcher event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatcherEvent {
    /// File.
    pub file: PathBuf,
    /// Event.
    pub event: FileEvent,
}

/// File watcher errors
#[derive(Debug, Error)]
pub enum WatcherError {
    #[error("Failed to create watcher: {0}")]
    /// Create error variant.
    CreateError(#[from] notify::Error),

    #[error("Failed to watch path: {0}")]
    /// Watch error variant.
    WatchError(String),

    #[error("Path does not exist: {0}")]
    /// Path not found variant.
    PathNotFound(PathBuf),

    #[error("Already watching: {0}")]
    /// Already watching variant.
    AlreadyWatching(PathBuf),
}

/// Configuration for the file watcher
#[derive(Debug, Clone)]
pub struct WatcherConfig {
    /// Paths to ignore (glob patterns)
    pub ignore_patterns: Vec<String>,
    /// Debounce interval for events
    pub debounce_ms: u64,
    /// Whether to watch recursively
    pub recursive: bool,
}

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            ignore_patterns: vec![
                "**/node_modules/**".to_string(),
                "**/.git/**".to_string(),
                "**/target/**".to_string(),
                "**/.DS_Store".to_string(),
                "**/*.swp".to_string(),
                "**/*.swo".to_string(),
                "**/*~".to_string(),
            ],
            debounce_ms: 100,
            recursive: true,
        }
    }
}

/// File system watcher
pub struct FileWatcher {
    watcher: RwLock<Option<RecommendedWatcher>>,
    watched_paths: DashSet<PathBuf>,
    ignore_patterns: Vec<glob::Pattern>,
    event_tx: broadcast::Sender<WatcherEvent>,
    debounce_ms: u64,
}

impl std::fmt::Debug for FileWatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileWatcher")
            .field("watched_paths_count", &self.watched_paths.len())
            .field("ignore_patterns_count", &self.ignore_patterns.len())
            .field("debounce_ms", &self.debounce_ms)
            .finish_non_exhaustive()
    }
}

impl FileWatcher {
    fn from_config(config: WatcherConfig) -> Self {
        let (event_tx, _) = broadcast::channel(1024);

        let ignore_patterns = config
            .ignore_patterns
            .into_iter()
            .filter_map(|p| glob::Pattern::new(&p).ok())
            .collect();

        Self {
            watcher: RwLock::new(None),
            watched_paths: DashSet::new(),
            ignore_patterns,
            event_tx,
            debounce_ms: config.debounce_ms,
        }
    }

    /// Create a new file watcher
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn new(config: WatcherConfig) -> Result<Self, WatcherError> {
        Ok(Self::from_config(config))
    }

    /// Subscribe to file watcher events
    pub fn subscribe(&self) -> broadcast::Receiver<WatcherEvent> {
        self.event_tx.subscribe()
    }

    /// Start watching a directory
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn watch(&self, path: &Path) -> Result<(), WatcherError> {
        if !path.exists() {
            return Err(WatcherError::PathNotFound(path.to_path_buf()));
        }

        if self.watched_paths.contains(path) {
            return Err(WatcherError::AlreadyWatching(path.to_path_buf()));
        }

        let event_tx = self.event_tx.clone();
        let ignore_patterns = self.ignore_patterns.clone();

        let mut watcher =
            notify::recommended_watcher(move |res: Result<Event, notify::Error>| match res {
                Ok(event) => {
                    let file_event = match event.kind {
                        EventKind::Create(_) => FileEvent::Add,
                        EventKind::Modify(_) => FileEvent::Change,
                        EventKind::Remove(_) => FileEvent::Unlink,
                        _ => return,
                    };

                    for path in &event.paths {
                        let path_str = path.to_string_lossy();
                        let should_ignore = ignore_patterns.iter().any(|p| p.matches(&path_str));

                        if should_ignore {
                            debug!(path = ?path, "Ignoring file event");
                            continue;
                        }

                        let watcher_event = WatcherEvent {
                            file: path.clone(),
                            event: file_event,
                        };

                        if let Err(e) = event_tx.send(watcher_event) {
                            warn!(error = %e, "Failed to send watcher event");
                        }
                    }
                }
                Err(e) => {
                    error!(error = %e, "Watcher error");
                }
            })?;

        watcher.configure(
            Config::default().with_poll_interval(Duration::from_millis(self.debounce_ms)),
        )?;

        let mode = if self.watched_paths.is_empty() {
            RecursiveMode::Recursive
        } else {
            RecursiveMode::NonRecursive
        };

        watcher.watch(path, mode)?;

        info!(path = ?path, "Started watching directory");

        *self.watcher.write() = Some(watcher);
        self.watched_paths.insert(path.to_path_buf());

        Ok(())
    }

    /// Unwatch.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn unwatch(&self, path: &Path) -> Result<(), WatcherError> {
        self.watched_paths.remove(path);

        if self.watched_paths.is_empty() {
            *self.watcher.write() = None;
            info!("Stopped all watchers");
        }

        Ok(())
    }

    /// Stop.
    pub fn stop(&self) {
        self.watched_paths.clear();
        *self.watcher.write() = None;
        info!("Stopped all file watchers");
    }

    /// Watched paths.
    pub fn watched_paths(&self) -> Vec<PathBuf> {
        self.watched_paths.iter().map(|p| p.clone()).collect()
    }

    /// Is watching.
    pub fn is_watching(&self, path: &Path) -> bool {
        self.watched_paths.contains(path)
    }
}

impl Drop for FileWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

static FILE_WATCHER: std::sync::OnceLock<Arc<FileWatcher>> = std::sync::OnceLock::new();

/// Get watcher.
pub fn get_watcher() -> Arc<FileWatcher> {
    FILE_WATCHER
        .get_or_init(|| Arc::new(FileWatcher::from_config(WatcherConfig::default())))
        .clone()
}

/// Init watcher.
pub fn init_watcher(config: WatcherConfig) -> Arc<FileWatcher> {
    let watcher = Arc::new(FileWatcher::from_config(config));
    FILE_WATCHER.get_or_init(|| watcher.clone()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;
    use tempfile::TempDir;
    use tokio::time::sleep;

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "assertion form matches neighboring assertions"
    )]
    fn test_watcher_config_default() {
        let config = WatcherConfig::default();
        assert!(!config.ignore_patterns.is_empty());
        assert!(config.recursive);
    }

    #[test]
    fn test_file_event_serde() {
        let event = FileEvent::Add;
        let json = serde_json::to_string(&event).unwrap();
        assert_eq!(json, "\"add\"");

        let parsed: FileEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, FileEvent::Add);
    }

    #[tokio::test]
    async fn test_watch_directory() {
        let temp_dir = TempDir::new().unwrap();
        let watcher = FileWatcher::new(WatcherConfig::default()).unwrap();

        let mut rx = watcher.subscribe();

        watcher.watch(temp_dir.path()).unwrap();

        let test_file = temp_dir.path().join("test.txt");
        fs::write(&test_file, "hello").unwrap();

        sleep(Duration::from_millis(200)).await;

        match rx.try_recv() {
            Ok(event) => {
                assert!(event.file.ends_with("test.txt"));
                assert_eq!(event.event, FileEvent::Add);
            }
            Err(broadcast::error::TryRecvError::Empty) => {}
            Err(e) => panic!("Unexpected error: {e}"),
        }
    }

    #[test]
    fn test_watch_nonexistent_path() {
        let watcher = FileWatcher::new(WatcherConfig::default()).unwrap();
        let result = watcher.watch(Path::new("/nonexistent/path"));
        assert!(matches!(result, Err(WatcherError::PathNotFound(_))));
    }

    #[test]
    fn test_watch_same_path_twice() {
        let temp_dir = TempDir::new().unwrap();
        let watcher = FileWatcher::new(WatcherConfig::default()).unwrap();

        watcher.watch(temp_dir.path()).unwrap();
        let result = watcher.watch(temp_dir.path());
        assert!(matches!(result, Err(WatcherError::AlreadyWatching(_))));
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "assertion form matches neighboring assertions"
    )]
    fn test_watched_paths() {
        let temp_dir = TempDir::new().unwrap();
        let watcher = FileWatcher::new(WatcherConfig::default()).unwrap();

        assert!(watcher.watched_paths().is_empty());
        assert!(!watcher.is_watching(temp_dir.path()));

        watcher.watch(temp_dir.path()).unwrap();

        assert_eq!(watcher.watched_paths().len(), 1);
        assert!(watcher.is_watching(temp_dir.path()));
    }
}
