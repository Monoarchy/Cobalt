//! Ripgrep-compatible file and content search utilities.

/// Search module.
pub mod search;

pub use search::{FileSearchOptions, MatchResult, Ripgrep, Stats, SubMatch};
