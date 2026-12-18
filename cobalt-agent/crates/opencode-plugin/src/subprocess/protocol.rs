//! Lightweight JSON-RPC 2.0 types for the plugin subprocess protocol.
//!
//! These are intentionally independent of `opencode-mcp` so the plugin crate
//! does not pull in the full MCP dependency graph.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------
// JSON-RPC envelope
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
/// Rpc request.
pub struct RpcRequest {
    /// Jsonrpc.
    pub jsonrpc: &'static str,
    /// Id.
    pub id: u64,
    /// Method.
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Params.
    pub params: Option<Value>,
}

impl RpcRequest {
    /// New.
    pub fn new(id: u64, method: impl Into<String>, params: Option<Value>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            method: method.into(),
            params,
        }
    }
}

#[derive(Debug, Deserialize)]
/// Rpc response.
pub struct RpcResponse {
    #[allow(dead_code, reason = "kept for API/serde compatibility")]
    /// Jsonrpc.
    pub jsonrpc: String,
    /// Id.
    pub id: u64,
    /// Esult.
    pub result: Option<Value>,
    /// Error.
    pub error: Option<RpcError>,
}

#[derive(Debug, Deserialize)]
/// Rpc error.
pub struct RpcError {
    /// Code.
    pub code: i64,
    /// Message.
    pub message: String,
}

#[derive(Debug, Deserialize)]
/// Rpc notification.
pub struct RpcNotification {
    #[allow(dead_code, reason = "kept for API/serde compatibility")]
    /// Jsonrpc.
    pub jsonrpc: String,
    /// Method.
    pub method: String,
    #[serde(default)]
    /// Params.
    pub params: Option<Value>,
}
