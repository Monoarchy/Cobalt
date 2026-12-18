/// Wildcard module.
pub mod wildcard {
    use glob::Pattern;

    #[must_use]
    /// Matches.
    pub fn matches(pattern: &str, text: &str) -> bool {
        Pattern::new(pattern).is_ok_and(|p| p.matches(text))
    }

    #[must_use]
    /// Matches any.
    pub fn matches_any(patterns: &[&str], text: &str) -> bool {
        patterns.iter().any(|p| matches(p, text))
    }

    #[must_use]
    /// Filter.
    pub fn filter<'a>(pattern: &str, items: &'a [&str]) -> Vec<&'a str> {
        items
            .iter()
            .filter(|s| matches(pattern, s))
            .copied()
            .collect()
    }
}

/// Color module.
pub mod color {
    #[must_use]
    /// Strip ansi.
    ///
    /// # Panics
    ///
    /// Panics if internal invariants are violated.
    #[expect(
        clippy::unwrap_used,
        reason = "internal invariant validated by surrounding construction"
    )]
    pub fn strip_ansi(s: &str) -> String {
        let re = regex::Regex::new(r"\x1b\[[0-9;]*m").unwrap();
        re.replace_all(s, "").to_string()
    }

    #[must_use]
    /// Ansi length.
    pub fn ansi_length(s: &str) -> usize {
        strip_ansi(s).len()
    }
}

/// Timeout module.
pub mod timeout {
    use std::time::Duration;
    use tokio::time::timeout;

    /// With timeout.
    pub async fn with_timeout<T, F>(duration: Duration, future: F) -> Option<T>
    where
        F: std::future::Future<Output = T>,
    {
        timeout(duration, future).await.ok()
    }
}

/// Defer module.
pub mod defer {
    /// Defer.
    #[derive(Debug)]
    pub struct Defer<F: FnOnce()> {
        f: Option<F>,
    }

    impl<F: FnOnce()> Defer<F> {
        /// New.
        pub const fn new(f: F) -> Self {
            Self { f: Some(f) }
        }
    }

    impl<F: FnOnce()> Drop for Defer<F> {
        fn drop(&mut self) {
            if let Some(f) = self.f.take() {
                f();
            }
        }
    }

    #[macro_export]
    /// Macro rules.
    macro_rules! defer {
        ($($body:expr),*) => {
            let _guard = $crate::defer::Defer::new(move || { $($body);* });
        };
    }
}

/// Lock module.
pub mod lock {
    use std::sync::Arc;
    use tokio::sync::Mutex;

    /// Async lock type alias.
    pub type AsyncLock<T> = Arc<Mutex<T>>;

    /// New.
    pub fn new<T: Send + 'static>(value: T) -> AsyncLock<T> {
        Arc::new(Mutex::new(value))
    }
}

/// Token module.
pub mod token {
    const CHARS_PER_TOKEN: usize = 4;

    #[must_use]
    /// Estimate.
    pub const fn estimate(input: &str) -> usize {
        if input.is_empty() {
            return 0;
        }
        input.len() / CHARS_PER_TOKEN
    }

    #[must_use]
    /// Estimate messages.
    pub fn estimate_messages(messages: &[&str]) -> usize {
        messages.iter().map(|m| estimate(m)).sum()
    }
}

/// Format module.
pub mod format {
    #[must_use]
    /// Format duration.
    pub fn format_duration(secs: u64) -> String {
        if secs == 0 {
            return String::new();
        }
        if secs < 60 {
            return format!("{secs}s");
        }
        if secs < 3600 {
            let mins = secs / 60;
            let remaining = secs % 60;
            if remaining > 0 {
                format!("{mins}m {remaining}s")
            } else {
                format!("{mins}m")
            }
        } else if secs < 86400 {
            let hours = secs / 3600;
            let remaining = (secs % 3600) / 60;
            if remaining > 0 {
                format!("{hours}h {remaining}m")
            } else {
                format!("{hours}h")
            }
        } else if secs < 604_800 {
            let days = secs / 86400;
            if days == 1 {
                "~1 day".to_string()
            } else {
                format!("~{days} days")
            }
        } else {
            let weeks = secs / 604_800;
            if weeks == 1 {
                "~1 week".to_string()
            } else {
                format!("~{weeks} weeks")
            }
        }
    }

    #[must_use]
    /// Format bytes.
    #[expect(
        clippy::cast_precision_loss,
        reason = "display-only conversion where f64 precision is sufficient"
    )]
    pub fn format_bytes(bytes: u64) -> String {
        const KB: u64 = 1024;
        const MB: u64 = KB * 1024;
        const GB: u64 = MB * 1024;

        if bytes >= GB {
            format!("{:.1} GB", bytes as f64 / GB as f64)
        } else if bytes >= MB {
            format!("{:.1} MB", bytes as f64 / MB as f64)
        } else if bytes >= KB {
            format!("{:.1} KB", bytes as f64 / KB as f64)
        } else {
            format!("{bytes} B")
        }
    }

    #[must_use]
    /// Format number.
    #[expect(
        clippy::cast_precision_loss,
        reason = "display-only conversion where f64 precision is sufficient"
    )]
    pub fn format_number(n: u64) -> String {
        if n >= 1_000_000 {
            format!("{:.1}M", n as f64 / 1_000_000.0)
        } else if n >= 1_000 {
            format!("{:.1}K", n as f64 / 1_000.0)
        } else {
            n.to_string()
        }
    }
}

/// Git module.
pub mod git {
    use std::path::Path;
    use std::process::Command;

    /// Git result.
    #[derive(Debug)]
    pub struct GitResult {
        /// Exit code.
        pub exit_code: i32,
        /// Stdout.
        pub stdout: String,
        /// Stderr.
        pub stderr: String,
    }

    impl GitResult {
        #[must_use]
        /// Text.
        pub fn text(&self) -> &str {
            &self.stdout
        }

        #[must_use]
        /// Success.
        pub const fn success(&self) -> bool {
            self.exit_code == 0
        }
    }

    #[must_use]
    /// Un.
    pub fn run(args: &[&str], cwd: &Path) -> GitResult {
        let output = Command::new("git").args(args).current_dir(cwd).output();

        match output {
            Ok(output) => GitResult {
                exit_code: output.status.code().unwrap_or(1),
                stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).to_string(),
            },
            Err(e) => GitResult {
                exit_code: 1,
                stdout: String::new(),
                stderr: e.to_string(),
            },
        }
    }

    #[must_use]
    /// Is repo.
    pub fn is_repo(path: &Path) -> bool {
        path.join(".git").exists()
    }

    #[must_use]
    /// Get root.
    pub fn get_root(path: &Path) -> Option<std::path::PathBuf> {
        let result = run(&["rev-parse", "--show-toplevel"], path);
        if result.success() {
            Some(std::path::PathBuf::from(result.stdout.trim()))
        } else {
            None
        }
    }

    #[must_use]
    /// Get current branch.
    pub fn get_current_branch(path: &Path) -> Option<String> {
        let result = run(&["branch", "--show-current"], path);
        if result.success() {
            Some(result.stdout.trim().to_string())
        } else {
            None
        }
    }

    #[must_use]
    /// Get remote url.
    pub fn get_remote_url(path: &Path) -> Option<String> {
        let result = run(&["remote", "get-url", "origin"], path);
        if result.success() {
            Some(result.stdout.trim().to_string())
        } else {
            None
        }
    }

    #[must_use]
    /// Get head commit.
    pub fn get_head_commit(path: &Path) -> Option<String> {
        let result = run(&["rev-parse", "HEAD"], path);
        if result.success() {
            Some(result.stdout.trim().to_string())
        } else {
            None
        }
    }

    #[must_use]
    /// Get status.
    pub fn get_status(path: &Path) -> Vec<String> {
        let result = run(&["status", "--porcelain"], path);
        if result.success() {
            result.stdout.lines().map(ToString::to_string).collect()
        } else {
            Vec::new()
        }
    }

    #[must_use]
    /// Has uncommitted changes.
    pub fn has_uncommitted_changes(path: &Path) -> bool {
        !get_status(path).is_empty()
    }
}

/// Abort module.
pub mod abort {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[derive(Clone)]
    /// Abort controller.
    #[derive(Debug)]
    pub struct AbortController {
        cancelled: Arc<AtomicBool>,
    }

    impl AbortController {
        #[must_use]
        /// New.
        pub fn new() -> Self {
            Self {
                cancelled: Arc::new(AtomicBool::new(false)),
            }
        }

        /// Abort.
        pub fn abort(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
        }

        #[must_use]
        /// Is cancelled.
        pub fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::SeqCst)
        }
    }

    impl Default for AbortController {
        fn default() -> Self {
            Self::new()
        }
    }

    #[must_use]
    /// Aborted.
    pub fn aborted(controller: &AbortController) -> bool {
        controller.is_cancelled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_estimate() {
        assert_eq!(token::estimate(""), 0);
        assert_eq!(token::estimate("hello"), 1);
        assert_eq!(token::estimate("hello world"), 2);
        assert_eq!(token::estimate("a".repeat(100).as_str()), 25);
    }

    #[test]
    fn test_format_duration() {
        assert_eq!(format::format_duration(0), "");
        assert_eq!(format::format_duration(30), "30s");
        assert_eq!(format::format_duration(90), "1m 30s");
        assert_eq!(format::format_duration(3600), "1h");
        assert_eq!(format::format_duration(3661), "1h 1m");
        assert_eq!(format::format_duration(86400), "~1 day");
        assert_eq!(format::format_duration(172_800), "~2 days");
    }

    #[test]
    fn test_format_bytes() {
        assert_eq!(format::format_bytes(500), "500 B");
        assert_eq!(format::format_bytes(1024), "1.0 KB");
        assert_eq!(format::format_bytes(1_048_576), "1.0 MB");
        assert_eq!(format::format_bytes(1_073_741_824), "1.0 GB");
    }

    #[test]
    fn test_wildcard() {
        assert!(wildcard::matches("*.rs", "main.rs"));
        assert!(!wildcard::matches("*.rs", "main.ts"));
        assert!(wildcard::matches_any(&["*.rs", "*.ts"], "main.ts"));
    }

    #[test]
    fn test_color() {
        let input = "\x1b[32mhello\x1b[0m";
        assert_eq!(color::strip_ansi(input), "hello");
        assert_eq!(color::ansi_length(input), 5);
    }
}
