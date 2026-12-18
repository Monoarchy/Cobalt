//! Tool implementations for the opencode agent runtime.
//!
//! Each module in this crate exposes a tool that implements the [`Tool`] trait:
//! file access (`read`, `write`, `edit`, `multiedit`, `apply_patch`), search
//! (`grep`, `glob`, `ls`), command execution (`bash`), network access
//! (`webfetch`, `websearch`), and orchestration (`task`, `skill`, `todo`,
//! `batch`, `plan`).
//!
//! Tools are looked up and executed through [`registry::ToolRegistry`], which
//! also fans out to plugin-provided tools and enforces permissions through the
//! [`ToolContext`] callbacks.

/// Apply patch module.
pub mod apply_patch;
/// Bash module.
pub mod bash;
/// Batch module.
pub mod batch;
/// Codesearch module.
pub mod codesearch;
/// Edit module.
pub mod edit;
/// External directory module.
pub mod external_directory;
/// Glob tool module.
pub mod glob_tool;
/// Grep tool module.
pub mod grep_tool;
/// Invalid module.
pub mod invalid;
/// Ls module.
pub mod ls;
/// Lsp tool module.
pub mod lsp_tool;
/// Multiedit module.
pub mod multiedit;
/// Plan module.
pub mod plan;
/// Plugin tool module.
pub mod plugin_tool;
/// Question module.
pub mod question;
/// Ead module.
pub mod read;
/// Egistry module.
pub mod registry;
/// Skill module.
pub mod skill;
/// Task module.
pub mod task;
/// Todo module.
pub mod todo;
/// Tool module.
pub mod tool;
/// Truncation module.
pub mod truncation;
/// Webfetch module.
pub mod webfetch;
/// Websearch module.
pub mod websearch;
/// Write module.
pub mod write;

pub use external_directory::{
    assert_external_directory, ExternalDirectoryKind, ExternalDirectoryOptions,
};
pub use registry::*;
pub use tool::*;
