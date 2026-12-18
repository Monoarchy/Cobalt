use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session info.
pub struct SessionInfo {
    /// Id.
    pub id: String,
    /// Slug.
    pub slug: String,
    /// Project id.
    pub project_id: String,
    /// Directory.
    pub directory: String,
    /// Parent id.
    pub parent_id: Option<String>,
    /// Title.
    pub title: String,
    /// Version.
    pub version: String,
    /// Time.
    pub time: SessionTimeInfo,
    #[serde(default)]
    /// Evert.
    pub revert: Option<SessionRevertInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session time info.
pub struct SessionTimeInfo {
    /// Created.
    pub created: i64,
    /// Updated.
    pub updated: i64,
    /// Compacting.
    pub compacting: Option<i64>,
    /// Archived.
    pub archived: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session revert info.
pub struct SessionRevertInfo {
    /// Message id.
    pub message_id: String,
    #[serde(default)]
    /// Part id.
    pub part_id: Option<String>,
    #[serde(default)]
    /// Snapshot.
    pub snapshot: Option<String>,
    #[serde(default)]
    /// Diff.
    pub diff: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session status info.
pub struct SessionStatusInfo {
    /// Status.
    pub status: String,
    /// Idle.
    pub idle: bool,
    /// Busy.
    pub busy: bool,
    #[serde(default)]
    /// Attempt.
    pub attempt: Option<u32>,
    #[serde(default)]
    /// Message.
    pub message: Option<String>,
    #[serde(default)]
    /// Next.
    pub next: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Message part.
pub struct MessagePart {
    /// Id.
    pub id: String,
    #[serde(rename = "type")]
    /// Part type.
    pub part_type: String,
    /// Text.
    pub text: Option<String>,
    #[serde(default)]
    /// Url.
    pub url: Option<String>,
    #[serde(default)]
    /// Filename.
    pub filename: Option<String>,
    #[serde(default)]
    /// Mime.
    pub mime: Option<String>,
    #[serde(alias = "toolCall")]
    /// Tool call.
    pub tool_call: Option<ToolCall>,
    #[serde(alias = "toolResult")]
    /// Tool result.
    pub tool_result: Option<ToolResult>,
    #[serde(default)]
    /// Synthetic.
    pub synthetic: Option<bool>,
    #[serde(default)]
    /// Ignored.
    pub ignored: Option<bool>,
    #[serde(default, rename = "callID", alias = "call_id")]
    /// Call id.
    pub call_id: Option<String>,
    #[serde(default)]
    /// Tool.
    pub tool: Option<String>,
    #[serde(default)]
    /// State.
    pub state: Option<ToolState>,
}

impl MessagePart {
    /// The server spells a file part with its fields flat on the part
    /// (`{"type":"file","url":...,"filename":...,"mime":...}`), not nested under a `file` key.
    #[must_use]
    pub fn file_info(&self) -> Option<FileInfo> {
        self.filename.as_ref().map(|filename| FileInfo {
            url: self.url.clone().unwrap_or_default(),
            filename: filename.clone(),
            mime: self.mime.clone().unwrap_or_default(),
        })
    }
}

/// The `state` object every `tool` part carries on the wire.
///
/// `status` is a plain `String` on purpose: a status this build has never heard of must not
/// fail deserialization of the whole transcript. Precedence lives in [`ToolState::status_rank`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolState {
    /// Status.
    pub status: String,
    #[serde(default)]
    /// Input.
    pub input: Option<serde_json::Value>,
    #[serde(default)]
    /// Aw.
    pub raw: Option<String>,
    #[serde(default)]
    /// Output.
    pub output: Option<String>,
}

/// Lifecycle rank of a tool invocation: `pending < running < completed | error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToolRank {
    /// Pending variant.
    Pending,
    /// Running variant.
    Running,
    /// Terminal variant.
    Terminal,
}

impl ToolState {
    /// `None` for a status this build does not know, so it always loses a fold against a
    /// recognized sibling rather than being mistaken for the most advanced state.
    #[must_use]
    pub fn status_rank(&self) -> Option<ToolRank> {
        match self.status.as_str() {
            "pending" => Some(ToolRank::Pending),
            "running" => Some(ToolRank::Running),
            "completed" | "error" => Some(ToolRank::Terminal),
            _ => None,
        }
    }

    #[must_use]
    /// Is error.
    pub fn is_error(&self) -> bool {
        self.status == "error"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// File info.
pub struct FileInfo {
    /// Url.
    pub url: String,
    /// Filename.
    pub filename: String,
    /// Mime.
    pub mime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool call.
pub struct ToolCall {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Input.
    pub input: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool result.
pub struct ToolResult {
    #[serde(alias = "toolCallId")]
    /// Tool call id.
    pub tool_call_id: String,
    /// Content.
    pub content: String,
    #[serde(alias = "isError")]
    /// Is error.
    pub is_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Message info inner.
pub struct MessageInfoInner {
    /// Id.
    pub id: String,
    #[serde(rename = "sessionID", alias = "sessionId")]
    /// Session id.
    pub session_id: String,
    /// Ole.
    pub role: String,
    #[serde(rename = "createdAt", alias = "created_at")]
    /// Created at.
    pub created_at: i64,
    #[serde(default, alias = "completedAt")]
    /// Completed at.
    pub completed_at: Option<i64>,
    #[serde(default)]
    /// Agent.
    pub agent: Option<String>,
    #[serde(default)]
    /// Model.
    pub model: Option<String>,
    #[serde(default)]
    /// Mode.
    pub mode: Option<String>,
    #[serde(default)]
    /// Finish.
    pub finish: Option<String>,
    #[serde(default)]
    /// Error.
    pub error: Option<String>,
    /// The turn's outcome, which the server nests here instead of hoisting onto `info`:
    /// `metadata.error` and `metadata.finish_reason` on a failed turn, plus `metadata.model_provider`.
    /// Note that `agent` and `model_id` are NOT only here - `events.rs` also flattens them to
    /// top-level `info.agent` / `info.model`, so those two survive via the flat fields. The flat
    /// `finish`/`error` fields above, by contrast, are never populated by this server.
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    #[serde(default)]
    /// Cost.
    pub cost: f64,
    #[serde(default)]
    /// Tokens.
    pub tokens: MessageTokensInfo,
}

/// One message as the server sends it: identity in `info`, ordered content in `parts`.
///
/// `info` carries no `#[serde(default)]` on its identity fields on purpose. A flat or
/// malformed message must fail to deserialize rather than yield `id: ""` / `role: "user"` /
/// `createdAt: 0`, which a naive `is_ok()` check would wave through into a corrupt transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiMessage {
    /// Info.
    pub info: MessageInfoInner,
    #[serde(default)]
    /// Parts.
    pub parts: Vec<MessagePart>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
/// Message tokens info.
pub struct MessageTokensInfo {
    #[serde(default)]
    /// Input.
    pub input: u64,
    #[serde(default)]
    /// Output.
    pub output: u64,
    #[serde(default)]
    /// Easoning.
    pub reasoning: u64,
    #[serde(default, alias = "cacheRead")]
    /// Cache read.
    pub cache_read: u64,
    #[serde(default, alias = "cacheWrite")]
    /// Cache write.
    pub cache_write: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Prompt request.
pub struct PromptRequest {
    /// Message.
    pub message: String,
    /// Agent.
    pub agent: Option<String>,
    /// Model.
    pub model: Option<String>,
    /// Variant.
    pub variant: Option<String>,
    /// Command.
    pub command: Option<String>,
    /// Arguments.
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Execute shell request.
pub struct ExecuteShellRequest {
    /// Command.
    pub command: String,
    /// Workdir.
    pub workdir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Create session request.
pub struct CreateSessionRequest {
    /// Parent id.
    pub parent_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Update session request.
pub struct UpdateSessionRequest {
    /// Title.
    pub title: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider list response.
pub struct ProviderListResponse {
    /// Providers.
    pub providers: Vec<ProviderInfo>,
    #[serde(rename = "default")]
    /// Default model.
    pub default_model: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider info.
pub struct ProviderInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Models.
    pub models: Vec<ProviderModelInfo>,
    #[serde(default)]
    /// Endpoint.
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider catalog response.
pub struct ProviderCatalogResponse {
    /// All.
    pub all: Vec<ProviderInfo>,
    #[serde(default, rename = "default")]
    /// Default model.
    pub default_model: HashMap<String, String>,
    #[serde(default)]
    /// Connected.
    pub connected: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider model info.
pub struct ProviderModelInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Provider.
    pub provider: String,
    #[serde(default)]
    /// Variants.
    pub variants: Vec<String>,
    #[serde(
        default,
        alias = "context_window",
        alias = "contextWindow",
        alias = "contextLength"
    )]
    /// Context window.
    pub context_window: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Agent info.
pub struct AgentInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    #[serde(default)]
    /// Model.
    pub model: Option<String>,
    #[serde(default)]
    /// Model preference.
    pub model_preference: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Mcp status info.
pub struct McpStatusInfo {
    /// Name.
    pub name: String,
    /// Status.
    pub status: String,
    /// Tools.
    pub tools: usize,
    /// Esources.
    pub resources: usize,
    #[serde(default)]
    /// Error.
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Mcp auth start info.
pub struct McpAuthStartInfo {
    /// Authorization url.
    pub authorization_url: String,
    /// Client id.
    pub client_id: Option<String>,
    /// Status.
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LspStatusResponse {
    servers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FormatterStatusResponse {
    formatters: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Share response.
pub struct ShareResponse {
    /// Url.
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Compact response.
pub struct CompactResponse {
    /// Success.
    pub success: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Revert request.
pub struct RevertRequest {
    /// Message id.
    pub message_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Revert response.
pub struct RevertResponse {
    /// Success.
    pub success: bool,
}

/// Api client.
#[derive(Debug)]
pub struct ApiClient {
    client: Client,
    base_url: String,
    /// Current session.
    pub current_session: Arc<RwLock<Option<SessionInfo>>>,
}

/// Shared bearer token for a token-protected server.
///
/// The subworker server sets `ELIA_AUTH_TOKEN` (`require_admin_token` in
/// `opencode-server/src/routes.rs`) and answers **401** to every non-`/health`
/// request that does not carry it. A client that omits it sees a server that
/// looks healthy on `/health` and is completely unreachable everywhere else.
#[must_use]
pub fn auth_token() -> Option<String> {
    let raw = std::env::var("ELIA_AUTH_TOKEN").ok()?;
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// `Authorization: Bearer <token>` header for the shared token, if one is set.
#[must_use]
pub fn auth_header() -> Option<(reqwest::header::HeaderName, reqwest::header::HeaderValue)> {
    let token = auth_token()?;
    let value = format!("Bearer {token}");
    Some((
        reqwest::header::AUTHORIZATION,
        reqwest::header::HeaderValue::from_str(&value).ok()?,
    ))
}

impl ApiClient {
    #[must_use]
    /// New.
    ///
    /// # Panics
    ///
    /// Panics if internal invariants are violated.
    pub fn new(base_url: String) -> Self {
        let mut builder = Client::builder().timeout(std::time::Duration::from_secs(30));
        if let Some((name, value)) = auth_header() {
            builder = builder.default_headers({
                let mut headers = reqwest::header::HeaderMap::new();
                headers.insert(name, value);
                headers
            });
        }
        let client = builder.build().unwrap_or_else(|_| Client::new());

        Self {
            client,
            base_url,
            current_session: Arc::new(RwLock::new(None)),
        }
    }

    /// Create session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn create_session(&self, parent_id: Option<String>) -> anyhow::Result<SessionInfo> {
        let url = format!("{}/session", self.base_url);
        let request = CreateSessionRequest { parent_id };

        let response = self.client.post(&url).json(&request).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to create session: {status} - {text}");
        }

        let session: SessionInfo = response.json()?;
        Ok(session)
    }

    /// Get session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_session(&self, session_id: &str) -> anyhow::Result<SessionInfo> {
        let url = format!("{}/session/{}", self.base_url, session_id);

        let response = self.client.get(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get session: {status} - {text}");
        }

        let session: SessionInfo = response.json()?;
        Ok(session)
    }

    /// List sessions.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn list_sessions(&self) -> anyhow::Result<Vec<SessionInfo>> {
        self.list_sessions_filtered(None, None)
    }

    /// List sessions filtered.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn list_sessions_filtered(
        &self,
        search: Option<&str>,
        limit: Option<usize>,
    ) -> anyhow::Result<Vec<SessionInfo>> {
        let url = format!("{}/session", self.base_url);
        let mut params: Vec<(&str, String)> = Vec::new();
        if let Some(search) = search.map(str::trim).filter(|s| !s.is_empty()) {
            params.push(("search", search.to_string()));
        }
        if let Some(limit) = limit.filter(|l| *l > 0) {
            params.push(("limit", limit.to_string()));
        }

        let request = if params.is_empty() {
            self.client.get(&url)
        } else {
            self.client.get(&url).query(&params)
        };
        let response = request.send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to list sessions: {status} - {text}");
        }

        let sessions: Vec<SessionInfo> = response.json()?;
        Ok(sessions)
    }

    /// Get session status.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_session_status(&self) -> anyhow::Result<HashMap<String, SessionStatusInfo>> {
        let url = format!("{}/session/status", self.base_url);
        let response = self.client.get(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get session status: {status} - {text}");
        }
        Ok(response.json::<HashMap<String, SessionStatusInfo>>()?)
    }

    /// Update session title.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn update_session_title(
        &self,
        session_id: &str,
        title: &str,
    ) -> anyhow::Result<SessionInfo> {
        let url = format!("{}/session/{}", self.base_url, session_id);
        let request = UpdateSessionRequest {
            title: Some(title.to_string()),
        };
        let response = self.client.patch(&url).json(&request).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to update session `{session_id}` title: {status} - {text}");
        }
        let session: SessionInfo = response.json()?;
        Ok(session)
    }

    /// Delete session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn delete_session(&self, session_id: &str) -> anyhow::Result<bool> {
        let url = format!("{}/session/{}", self.base_url, session_id);
        let response = self.client.delete(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to delete session `{session_id}`: {status} - {text}");
        }
        let value = response.json::<serde_json::Value>()?;
        Ok(value
            .get("deleted")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true))
    }

    /// Send prompt.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn send_prompt(
        &self,
        session_id: &str,
        content: String,
        agent: Option<String>,
        model: Option<String>,
        variant: Option<String>,
    ) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/session/{}/prompt", self.base_url, session_id);
        let request = PromptRequest {
            message: content,
            agent,
            model,
            variant,
            command: None,
            arguments: None,
        };

        let response = self.client.post(&url).json(&request).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to send prompt to {url}: {status} - {text}");
        }

        let result: serde_json::Value = response.json()?;
        Ok(result)
    }

    /// Execute shell.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn execute_shell(
        &self,
        session_id: &str,
        command: String,
        workdir: Option<String>,
    ) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/session/{}/shell", self.base_url, session_id);
        let request = ExecuteShellRequest { command, workdir };
        let response = self.client.post(&url).json(&request).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to execute shell command: {status} - {text}");
        }

        Ok(response.json::<serde_json::Value>()?)
    }

    /// Abort session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn abort_session(&self, session_id: &str) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/session/{}/abort", self.base_url, session_id);
        let response = self.client.post(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to abort session: {status} - {text}");
        }

        Ok(response.json::<serde_json::Value>()?)
    }

    /// Get config providers.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_config_providers(&self) -> anyhow::Result<ProviderListResponse> {
        let url = format!("{}/config/providers", self.base_url);

        let response = self.client.get(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get providers: {status} - {text}");
        }

        let providers: ProviderListResponse = response.json()?;
        Ok(providers)
    }

    /// List providers.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn list_providers(&self) -> anyhow::Result<ProviderCatalogResponse> {
        let url = format!("{}/provider", self.base_url);

        let response = self
            .client
            .get(&url)
            .timeout(std::time::Duration::from_secs(5))
            .send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to list providers: {status} - {text}");
        }

        Ok(response.json::<ProviderCatalogResponse>()?)
    }

    /// Set auth.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn set_auth(&self, provider_id: &str, key: &str) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/auth/{}", self.base_url, provider_id);
        let response = self
            .client
            .put(&url)
            .timeout(std::time::Duration::from_secs(5))
            .json(&serde_json::json!({ "type": "api", "key": key }))
            .send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to connect provider: {status} - {text}");
        }

        Ok(response.json::<serde_json::Value>()?)
    }

    /// Clear context.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn clear_context(&self, session_id: Option<&str>) -> anyhow::Result<()> {
        self.clear_context_with_options(session_id, true, false)
    }

    /// Clear context with options.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn clear_context_with_options(
        &self,
        session_id: Option<&str>,
        save: bool,
        delete_cache: bool,
    ) -> anyhow::Result<()> {
        let url = format!("{}/provider/context/clear", self.base_url);
        let mut body = serde_json::json!({
            "save": save,
            "delete_cache": delete_cache,
        });
        if let Some(sid) = session_id.filter(|s| !s.trim().is_empty()) {
            body["session_id"] = serde_json::json!(sid);
        }
        let timeout = if save {
            std::time::Duration::from_secs(12)
        } else {
            std::time::Duration::from_secs(3)
        };
        let _unused = self.client.post(&url).timeout(timeout).json(&body).send();
        Ok(())
    }

    /// Estore context.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn restore_context(&self, session_id: &str) -> anyhow::Result<()> {
        let sid = session_id.trim();
        if sid.is_empty() {
            return Ok(());
        }
        let url = format!("{}/provider/context/restore", self.base_url);
        let _unused = self
            .client
            .post(&url)
            .timeout(std::time::Duration::from_secs(15))
            .json(&serde_json::json!({ "session_id": sid }))
            .send();
        Ok(())
    }

    /// Get cobalt server status.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_cobalt_server_status(&self) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/provider/cobalt/status", self.base_url);
        let response = self
            .client
            .get(&url)
            .timeout(std::time::Duration::from_secs(4))
            .send()?;
        if !response.status().is_success() {
            anyhow::bail!(
                "Failed to fetch Cobalt Server status: {}",
                response.status()
            );
        }
        Ok(response.json::<serde_json::Value>()?)
    }

    /// Switch cobalt model.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn switch_cobalt_model(&self, model_id: &str) -> anyhow::Result<serde_json::Value> {
        let url = format!("{}/provider/cobalt/switch", self.base_url);
        let response = self
            .client
            .post(&url)
            .timeout(std::time::Duration::from_secs(30))
            .json(&serde_json::json!({ "id": model_id }))
            .send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to switch Cobalt Server model: {status} - {text}");
        }
        Ok(response.json::<serde_json::Value>()?)
    }

    /// List agents.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn list_agents(&self) -> anyhow::Result<Vec<AgentInfo>> {
        let url = format!("{}/agent", self.base_url);

        // Bounded well below the client default: this runs during startup, and the
        // endpoint re-runs every plugin's `config` hook, which can take tens of seconds.
        // The UI already has agent models from the local config, so a slow answer must not
        // hold the first draw hostage.
        let response = self
            .client
            .get(&url)
            .timeout(std::time::Duration::from_secs(6))
            .send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to list agents: {status} - {text}");
        }

        let agents: Vec<AgentInfo> = response.json()?;
        Ok(agents)
    }

    /// List skills.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn list_skills(&self) -> anyhow::Result<Vec<String>> {
        let url = format!("{}/skill", self.base_url);
        let response = self.client.get(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to list skills: {status} - {text}");
        }

        Ok(response.json::<Vec<String>>()?)
    }

    /// Get mcp status.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_mcp_status(&self) -> anyhow::Result<Vec<McpStatusInfo>> {
        let url = format!("{}/mcp", self.base_url);

        let response = self.client.get(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to fetch MCP status: {status} - {text}");
        }

        let mut servers: Vec<McpStatusInfo> = response
            .json::<HashMap<String, McpStatusInfo>>()?
            .into_values()
            .collect();
        servers.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(servers)
    }

    /// Start mcp auth.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn start_mcp_auth(&self, name: &str) -> anyhow::Result<McpAuthStartInfo> {
        let url = format!("{}/mcp/{}/auth", self.base_url, name);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to start MCP auth `{name}`: {status} - {text}");
        }
        Ok(response.json::<McpAuthStartInfo>()?)
    }

    /// Authenticate mcp.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn authenticate_mcp(&self, name: &str) -> anyhow::Result<McpStatusInfo> {
        let url = format!("{}/mcp/{}/auth/authenticate", self.base_url, name);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to authenticate MCP `{name}`: {status} - {text}");
        }
        Ok(response.json::<McpStatusInfo>()?)
    }

    /// Emove mcp auth.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn remove_mcp_auth(&self, name: &str) -> anyhow::Result<bool> {
        let url = format!("{}/mcp/{}/auth", self.base_url, name);
        let response = self.client.delete(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to remove MCP auth `{name}`: {status} - {text}");
        }
        let value = response.json::<serde_json::Value>()?;
        Ok(value
            .get("success")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true))
    }

    /// Connect mcp.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn connect_mcp(&self, name: &str) -> anyhow::Result<bool> {
        let url = format!("{}/mcp/{}/connect", self.base_url, name);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to connect MCP `{name}`: {status} - {text}");
        }
        Ok(response.json::<bool>().unwrap_or(true))
    }

    /// Disconnect mcp.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn disconnect_mcp(&self, name: &str) -> anyhow::Result<bool> {
        let url = format!("{}/mcp/{}/disconnect", self.base_url, name);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to disconnect MCP `{name}`: {status} - {text}");
        }
        Ok(response.json::<bool>().unwrap_or(true))
    }

    /// Get messages.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_messages(&self, session_id: &str) -> anyhow::Result<Vec<ApiMessage>> {
        let url = format!("{}/session/{}/message", self.base_url, session_id);

        let response = self.client.get(&url).send()?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get messages: {status} - {text}");
        }

        let body = response.text()?;
        serde_json::from_str(&body).map_err(|err| {
            anyhow::anyhow!(
                "GET /session/{session_id}/message returned a body that is not a list of \
                 {{info, parts}} envelopes: {err}"
            )
        })
    }

    /// Get lsp servers.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_lsp_servers(&self) -> anyhow::Result<Vec<String>> {
        let url = format!("{}/lsp", self.base_url);
        let response = self.client.get(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get LSP status: {status} - {text}");
        }
        let status = response.json::<LspStatusResponse>()?;
        Ok(status.servers)
    }

    /// Get formatters.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_formatters(&self) -> anyhow::Result<Vec<String>> {
        let url = format!("{}/formatter", self.base_url);
        let response = self.client.get(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to get formatter status: {status} - {text}");
        }
        let status = response.json::<FormatterStatusResponse>()?;
        Ok(status.formatters)
    }

    /// Share session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn share_session(&self, session_id: &str) -> anyhow::Result<ShareResponse> {
        let url = format!("{}/session/{}/share", self.base_url, session_id);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to share session `{session_id}`: {status} - {text}");
        }
        Ok(response.json::<ShareResponse>()?)
    }

    /// Unshare session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn unshare_session(&self, session_id: &str) -> anyhow::Result<bool> {
        let url = format!("{}/session/{}/share", self.base_url, session_id);
        let response = self.client.delete(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to unshare session `{session_id}`: {status} - {text}");
        }
        let value = response.json::<serde_json::Value>()?;
        Ok(value
            .get("success")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true))
    }

    /// Compact session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn compact_session(&self, session_id: &str) -> anyhow::Result<CompactResponse> {
        let url = format!("{}/session/{}/compact", self.base_url, session_id);
        let response = self.client.post(&url).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to compact session `{session_id}`: {status} - {text}");
        }
        Ok(response.json::<CompactResponse>()?)
    }

    /// Evert session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn revert_session(
        &self,
        session_id: &str,
        message_id: &str,
    ) -> anyhow::Result<RevertResponse> {
        let url = format!("{}/session/{}/revert", self.base_url, session_id);
        let request = RevertRequest {
            message_id: message_id.to_string(),
        };
        let response = self.client.post(&url).json(&request).send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to revert session `{session_id}`: {status} - {text}");
        }
        Ok(response.json::<RevertResponse>()?)
    }

    /// Fork session.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn fork_session(
        &self,
        session_id: &str,
        message_id: Option<&str>,
    ) -> anyhow::Result<SessionInfo> {
        let mut params: Vec<(&str, String)> = Vec::new();
        if let Some(msg_id) = message_id {
            params.push(("message_id", msg_id.to_string()));
        }
        let url = format!("{}/session/{}/fork", self.base_url, session_id);
        let request = if params.is_empty() {
            self.client.post(&url)
        } else {
            self.client.post(&url).query(&params)
        };
        let response = request.send()?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            anyhow::bail!("Failed to fork session `{session_id}`: {status} - {text}");
        }
        Ok(response.json::<SessionInfo>()?)
    }

    /// Set current session.
    pub fn set_current_session(&self, session: SessionInfo) {
        let mut current = futures::executor::block_on(self.current_session.write());
        *current = Some(session);
    }

    #[must_use]
    /// Get current session.
    pub fn get_current_session(&self) -> Option<SessionInfo> {
        let current = futures::executor::block_on(self.current_session.read());
        current.clone()
    }
}
