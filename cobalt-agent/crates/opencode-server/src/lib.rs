//! Opencode server crate.

#![allow(
    ambiguous_glob_reexports,
    reason = "crate re-exports public API surface across modules"
)]

/// Error module.
pub mod error;
pub mod events;
/// Mcp loader module.
pub mod mcp_loader;
/// Mcp oauth module.
pub mod mcp_oauth;
pub mod mcp_proxy;
/// Oauth module.
pub mod oauth;
/// Pty module.
pub mod pty;
/// Outes module.
pub mod routes;
/// Server module.
pub mod server;
/// Worktree module.
pub mod worktree;

pub use error::*;
pub use mcp_oauth::*;
pub use oauth::*;
pub use pty::*;
pub use routes::*;
pub use server::*;
pub use worktree::*;
