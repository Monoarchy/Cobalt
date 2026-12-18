//! Opencode mcp crate.

pub mod auth;
/// Client module.
pub mod client;
pub mod oauth;
/// Protocol module.
pub mod protocol;
/// Tool module.
pub mod tool;
/// Transport module.
pub mod transport;

pub use client::{
    McpClient, McpClientError, McpClientRegistry, McpServerConfig, McpStatus,
    MCP_TOOLS_CHANGED_EVENT,
};
pub use oauth::{AuthStatus, McpOAuthConfig, McpOAuthManager, OAuthError, OAuthRegistry};
pub use protocol::{
    CallToolResult, ContentBlock, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse,
};
pub use tool::{McpTool, McpToolRegistry};
pub use transport::{HttpTransport, McpTransport, SseTransport, StdioTransport};
