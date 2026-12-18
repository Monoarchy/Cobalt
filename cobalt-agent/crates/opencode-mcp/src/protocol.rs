use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Json rpc request.
pub struct JsonRpcRequest {
    /// Jsonrpc.
    pub jsonrpc: String,
    /// Id.
    pub id: u64,
    /// Method.
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Params.
    pub params: Option<serde_json::Value>,
}

impl JsonRpcRequest {
    /// New.
    pub fn new(id: u64, method: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.into(),
            params: None,
        }
    }

    #[must_use]
    /// With params.
    pub fn with_params(mut self, params: serde_json::Value) -> Self {
        self.params = Some(params);
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Json rpc response.
pub struct JsonRpcResponse {
    /// Jsonrpc.
    pub jsonrpc: String,
    /// Id.
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Esult.
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Error.
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Json rpc error.
pub struct JsonRpcError {
    /// Code.
    pub code: i32,
    /// Message.
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Data.
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Json rpc notification.
pub struct JsonRpcNotification {
    /// Jsonrpc.
    pub jsonrpc: String,
    /// Method.
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Params.
    pub params: Option<serde_json::Value>,
}

/// A JSON-RPC message that can be either a response or a server notification.
#[derive(Debug, Clone)]
pub enum JsonRpcMessage {
    /// Response variant.
    Response(JsonRpcResponse),
    /// Notification variant.
    Notification(JsonRpcNotification),
}

impl JsonRpcMessage {
    /// Try to parse a raw JSON string as either a Response or a Notification.
    /// Responses have an `id` field; notifications have a `method` field but no `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    #[expect(
        clippy::should_implement_trait,
        reason = "inherent method matches existing call sites"
    )]
    pub fn from_str(s: &str) -> Result<Self, serde_json::Error> {
        // Try response first (has `id`)
        if let Ok(resp) = serde_json::from_str::<JsonRpcResponse>(s) {
            return Ok(Self::Response(resp));
        }
        // Fall back to notification (has `method`, no `id`)
        let notif = serde_json::from_str::<JsonRpcNotification>(s)?;
        Ok(Self::Notification(notif))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Initialize params.
pub struct InitializeParams {
    #[serde(rename = "protocolVersion")]
    /// Protocol version.
    pub protocol_version: String,
    /// Capabilities.
    pub capabilities: ClientCapabilities,
    #[serde(rename = "clientInfo")]
    /// Client info.
    pub client_info: ClientInfo,
}

impl Default for InitializeParams {
    fn default() -> Self {
        Self {
            protocol_version: "2024-11-05".to_string(),
            capabilities: ClientCapabilities {
                tools: Some(ToolsCapability {
                    list_changed: Some(true),
                }),
            },
            client_info: ClientInfo {
                name: "opencode".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Client capabilities.
pub struct ClientCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tools.
    pub tools: Option<ToolsCapability>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tools capability.
pub struct ToolsCapability {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// List changed.
    pub list_changed: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Client info.
pub struct ClientInfo {
    /// Name.
    pub name: String,
    /// Version.
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Initialize result.
pub struct InitializeResult {
    #[serde(rename = "protocolVersion")]
    /// Protocol version.
    pub protocol_version: String,
    /// Capabilities.
    pub capabilities: ServerCapabilities,
    #[serde(rename = "serverInfo")]
    /// Server info.
    pub server_info: ServerInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Server capabilities.
pub struct ServerCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tools.
    pub tools: Option<ToolsCapability>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Server info.
pub struct ServerInfo {
    /// Name.
    pub name: String,
    /// Version.
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// List tools result.
pub struct ListToolsResult {
    /// Tools.
    pub tools: Vec<ToolDefinition>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool definition.
pub struct ToolDefinition {
    /// Name.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Description.
    pub description: Option<String>,
    #[serde(rename = "inputSchema")]
    /// Input schema.
    pub input_schema: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Call tool params.
pub struct CallToolParams {
    /// Name.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Arguments.
    pub arguments: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Call tool result.
pub struct CallToolResult {
    /// Content.
    pub content: Vec<ContentBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Is error.
    pub is_error: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Read resource params.
pub struct ReadResourceParams {
    /// Uri.
    pub uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Read resource result.
pub struct ReadResourceResult {
    #[serde(default)]
    /// Contents.
    pub contents: Vec<ResourceContent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Resource content.
pub struct ResourceContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Uri.
    pub uri: Option<String>,
    #[serde(rename = "mimeType", skip_serializing_if = "Option::is_none")]
    /// Mime type.
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Text.
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Blob.
    pub blob: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Content block.
pub struct ContentBlock {
    #[serde(rename = "type")]
    /// Content type.
    pub content_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Text.
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Data.
    pub data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Mime type.
    pub mime_type: Option<String>,
}
