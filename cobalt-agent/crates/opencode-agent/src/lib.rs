//! Opencode agent crate.

#![allow(
    ambiguous_glob_reexports,
    reason = "crate re-exports public API surface across modules"
)]

/// Agent module.
pub mod agent;
/// Executor module.
pub mod executor;
/// Message module.
pub mod message;

pub use agent::*;
pub use executor::*;
pub use message::*;
