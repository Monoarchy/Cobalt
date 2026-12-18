use std::path::{Path, PathBuf};
use tokio::fs;
use walkdir::WalkDir;

/// Filesystem.
#[derive(Debug)]
pub struct Filesystem;

impl Filesystem {
    /// Exists.
    pub async fn exists<P: AsRef<Path>>(p: P) -> bool {
        fs::metadata(p).await.is_ok()
    }

    /// Is dir.
    #[expect(
        clippy::unnecessary_map_or,
        reason = "explicit branch reads clearer in this context"
    )]
    pub async fn is_dir<P: AsRef<Path>>(p: P) -> bool {
        fs::metadata(p).await.map_or(false, |m| m.is_dir())
    }

    /// Is file.
    #[expect(
        clippy::unnecessary_map_or,
        reason = "explicit branch reads clearer in this context"
    )]
    pub async fn is_file<P: AsRef<Path>>(p: P) -> bool {
        fs::metadata(p).await.map_or(false, |m| m.is_file())
    }

    #[cfg(windows)]
    pub fn normalize_path(p: &str) -> std::io::Result<String> {
        use std::fs;
        fs::canonicalize(p).map(|p| p.to_string_lossy().to_string())
    }

    #[cfg(not(windows))]
    #[must_use]
    /// Normalize path.
    pub fn normalize_path(p: &str) -> String {
        p.to_string()
    }

    #[must_use]
    /// Overlaps.
    #[expect(clippy::similar_names, reason = "names mirror domain terminology")]
    pub fn overlaps(a: &str, b: &str) -> bool {
        let path_a = Path::new(a);
        let path_b = Path::new(b);

        let rel_a = path_a.strip_prefix(path_b).unwrap_or(path_a);
        let rel_b = path_b.strip_prefix(path_a).unwrap_or(path_b);

        let rel_a_str = rel_a.to_string_lossy();
        let rel_b_str = rel_b.to_string_lossy();

        !rel_a_str.starts_with("..")
            || !rel_b_str.starts_with("..")
            || rel_a_str.is_empty()
            || rel_b_str.is_empty()
    }

    #[must_use]
    /// Contains.
    pub fn contains(parent: &str, child: &str) -> bool {
        let parent_path = Path::new(parent);
        let child_path = Path::new(child);

        child_path.strip_prefix(parent_path).is_ok()
    }

    /// Find up.
    pub async fn find_up<P: AsRef<Path>>(target: &str, start: P, stop: Option<P>) -> Vec<PathBuf> {
        let mut current = start.as_ref().to_path_buf();
        let stop = stop.map(|s| s.as_ref().to_path_buf());
        let mut result = Vec::new();

        loop {
            let search = current.join(target);
            if Self::exists(&search).await {
                result.push(search);
            }
            if stop.as_ref() == Some(&current) {
                break;
            }
            let parent = current.parent().map(Path::to_path_buf);
            if let Some(parent) = parent {
                if parent == current {
                    break;
                }
                current = parent;
            } else {
                break;
            }
        }
        result
    }

    /// Glob up.
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "async trait signature dictated by trait definition"
    )]
    #[expect(
        clippy::manual_let_else,
        reason = "explicit branch provides clearer control flow here"
    )]
    #[expect(
        clippy::unused_async,
        reason = "async signature required by trait or caller compatibility"
    )]
    pub async fn glob_up<P: AsRef<Path>>(pattern: &str, start: P, stop: Option<P>) -> Vec<PathBuf> {
        let mut current = start.as_ref().to_path_buf();
        let stop = stop.map(|s| s.as_ref().to_path_buf());
        let mut result = Vec::new();

        loop {
            let glob = if let Ok(g) = glob::Pattern::new(pattern) {
                g
            } else {
                if let Some(ref s) = stop {
                    if &current == s {
                        break;
                    }
                }
                if let Some(parent) = current.parent() {
                    if parent == current {
                        break;
                    }
                    current = parent.to_path_buf();
                }
                continue;
            };

            for entry in WalkDir::new(&current)
                .max_depth(1)
                .follow_links(true)
                .into_iter()
                .filter_map(Result::ok)
            {
                let path = entry.path();
                if path.is_file() {
                    if let Ok(rel) = path.strip_prefix(&current) {
                        if glob.matches(&rel.to_string_lossy()) {
                            result.push(path.to_path_buf());
                        }
                    }
                }
            }

            if stop.as_ref() == Some(&current) {
                break;
            }
            if let Some(parent) = current.parent() {
                if parent == current {
                    break;
                }
                current = parent.to_path_buf();
            } else {
                break;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_exists() {
        assert!(Filesystem::exists(".").await);
        assert!(!Filesystem::exists("/nonexistent_path_12345").await);
    }

    #[tokio::test]
    async fn test_is_dir() {
        assert!(Filesystem::is_dir(".").await);
        assert!(!Filesystem::is_dir("Cargo.toml").await);
    }

    #[tokio::test]
    #[expect(
        trivial_casts,
        reason = "cast documents numeric/type intent explicitly"
    )]
    async fn test_find_up() {
        let results = Filesystem::find_up("Cargo.toml", ".", None).await;
        assert_ne!(results, [] as [PathBuf; 0]);
    }
}
