//! Opencode session crate.

#![expect(
    ambiguous_glob_reexports,
    reason = "crate re-exports both message v1 and v2 modules plus their session helpers"
)]

/// Compaction module.
pub mod compaction;
pub mod identifier;
/// Instruction module.
pub mod instruction;
/// Llm module.
pub mod llm;
/// Message module.
pub mod message;
/// Message v2 module.
pub mod message_v2;
/// Prompt module.
pub mod prompt;
/// Etry module.
pub mod retry;
/// Evert module.
pub mod revert;
/// Session module.
pub mod session;
/// Snapshot module.
pub mod snapshot;
/// Status module.
pub mod status;
/// Summary module.
pub mod summary;
/// System module.
pub mod system;
/// Todo module.
pub mod todo;

pub use compaction::*;
pub use instruction::*;
pub use llm::*;
pub use message::*;
pub use message_v2::*;
pub use prompt::*;
pub use retry::*;
pub use revert::*;
pub use session::*;
pub use status::*;
pub use summary::*;
pub use system::*;
pub use todo::*;

pub use session::{
    BusyError, FileDiff, PermissionRuleset, RunStatus, Session, SessionError, SessionEvent,
    SessionFilter, SessionManager, SessionRevert, SessionRow, SessionShare, SessionStateEvent,
    SessionStateManager, SessionStatus, SessionSummary, SessionTime, SessionUsage,
};
