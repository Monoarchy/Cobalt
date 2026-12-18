//! Configuration loading, schema, and well-known remote config support.

/// Loader module.
pub mod loader;
/// Schema module.
pub mod schema;
/// Wellknown module.
pub mod wellknown;

pub use loader::*;
pub use schema::*;
