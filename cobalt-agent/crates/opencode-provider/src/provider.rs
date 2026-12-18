use async_trait::async_trait;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

use crate::{ChatRequest, ChatResponse, StreamResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model info.
pub struct ModelInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Provider.
    pub provider: String,
    /// Context window.
    pub context_window: u64,
    /// Max output tokens.
    pub max_output_tokens: u64,
    /// Supports vision.
    pub supports_vision: bool,
    /// Supports tools.
    pub supports_tools: bool,
    /// Cost per million input.
    pub cost_per_million_input: f64,
    /// Cost per million output.
    pub cost_per_million_output: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider info.
pub struct ProviderInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Models.
    pub models: HashMap<String, ModelInfo>,
    /// Source.
    pub source: String,
    /// Options.
    pub options: HashMap<String, serde_json::Value>,
}

#[async_trait]
/// Provider trait.
pub trait Provider: Send + Sync {
    /// Id.
    fn id(&self) -> &str;
    /// Name.
    fn name(&self) -> &str;

    /// Models.
    fn models(&self) -> Vec<ModelInfo>;
    /// Get model.
    fn get_model(&self, id: &str) -> Option<&ModelInfo>;

    /// Look up a model by id, returning an owned `ModelInfo`.
    /// Dynamic providers override this so newly discovered models can be resolved
    /// without borrowing across an internal lock.
    fn get_model_owned(&self, id: &str) -> Option<ModelInfo> {
        self.get_model(id).cloned()
    }

    /// Refresh dynamically discovered models and loaded context limits from the backend.
    async fn refresh_models(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    /// Dynamically update the backend endpoint URL (e.g., for Local AI LAN servers).
    async fn set_endpoint(&self, _endpoint: &str) -> Result<(), ProviderError> {
        Ok(())
    }

    /// Clear backend KV cache / conversation context (for local inference servers).
    async fn clear_context(&self, session_id: Option<&str>) -> Result<(), ProviderError> {
        self.clear_context_with_options(session_id, false, false)
            .await
    }

    /// Clear backend KV cache with optional binary snapshot save (`save = true`) or
    /// permanent `.kvbin` cache deletion (`delete_cache = true`).
    async fn clear_context_with_options(
        &self,
        _session_id: Option<&str>,
        _save: bool,
        _delete_cache: bool,
    ) -> Result<(), ProviderError> {
        Ok(())
    }

    /// Restore a previously saved binary KV snapshot for `session_id` (saving/erasing the prior slot first).
    async fn restore_context(&self, _session_id: &str) -> Result<(), ProviderError> {
        Ok(())
    }

    /// Current backend endpoint URL, if applicable.
    fn endpoint(&self) -> Option<String> {
        None
    }

    /// Fetch live server status (engine, running state, active model, available models)
    /// for local managed servers like `cobalt-server`.
    async fn server_status(&self) -> Result<Option<serde_json::Value>, ProviderError> {
        Ok(None)
    }

    /// Request the remote/local server to switch its loaded model (e.g. `cobalt-server`).
    async fn switch_model(&self, _model_id: &str) -> Result<serde_json::Value, ProviderError> {
        Err(ProviderError::ApiError(
            "Model switching is not supported by this provider".to_string(),
        ))
    }

    /// Chat.
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ProviderError>;
    /// Chat stream.
    async fn chat_stream(&self, request: ChatRequest) -> Result<StreamResult, ProviderError>;
}

#[derive(Debug, thiserror::Error)]
/// Provider error.
#[expect(
    clippy::doc_markdown,
    reason = "documentation wording mirrors parameter names"
)]
pub enum ProviderError {
    #[error("API error (status {status_code}): {message}")]
    /// Api error with status variant.
    ApiErrorWithStatus {
        /// message.
        message: String,
        /// status_code.
        status_code: u16,
    },

    #[error("API error: {0}")]
    /// Api error variant.
    ApiError(String),

    #[error("Network error: {0}")]
    /// Network error variant.
    NetworkError(String),

    #[error("Authentication error: {0}")]
    /// Auth error variant.
    AuthError(String),

    #[error("Rate limit exceeded")]
    /// Rate limit variant.
    RateLimit,

    #[error("Model not found: {0}")]
    /// Model not found variant.
    ModelNotFound(String),

    #[error("Invalid request: {0}")]
    /// Invalid request variant.
    InvalidRequest(String),

    #[error("Stream error: {0}")]
    /// Stream error variant.
    StreamError(String),

    #[error("Timeout")]
    /// Timeout variant.
    Timeout,

    #[error("Provider not found: {0}")]
    /// Provider not found variant.
    ProviderNotFound(String),

    #[error("Configuration error: {0}")]
    /// Config error variant.
    ConfigError(String),

    #[error("Context overflow: {0}")]
    /// Context overflow variant.
    ContextOverflow(String),
}

impl crate::retry::IsRetryable for ProviderError {
    fn is_retryable(&self) -> Option<String> {
        match self {
            Self::RateLimit => Some("Rate limited".to_string()),
            Self::Timeout => Some("Request timed out".to_string()),
            Self::NetworkError(msg) => Some(format!("Network error: {msg}")),
            Self::ApiErrorWithStatus {
                status_code,
                message,
            } => {
                if matches!(status_code, 429 | 500 | 502 | 503 | 504) {
                    Some(format!("API error {status_code}: {message}"))
                } else {
                    None
                }
            }
            Self::ApiError(_)
            | Self::AuthError(_)
            | Self::ModelNotFound(_)
            | Self::InvalidRequest(_)
            | Self::StreamError(_)
            | Self::ProviderNotFound(_)
            | Self::ConfigError(_)
            | Self::ContextOverflow(_) => None,
        }
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "internal invariant validated by surrounding construction"
)]
static OVERFLOW_PATTERNS: std::sync::LazyLock<Vec<Regex>> = std::sync::LazyLock::new(|| {
    vec![
        Regex::new(r"(?i)prompt is too long").unwrap(),
        Regex::new(r"(?i)input is too long for requested model").unwrap(),
        Regex::new(r"(?i)exceeds the context window").unwrap(),
        Regex::new(r"(?i)input token count.*exceeds the maximum").unwrap(),
        Regex::new(r"(?i)maximum prompt length is \d+").unwrap(),
        Regex::new(r"(?i)reduce the length of the messages").unwrap(),
        Regex::new(r"(?i)maximum context length is \d+ tokens").unwrap(),
        Regex::new(r"(?i)exceeds the limit of \d+").unwrap(),
        Regex::new(r"(?i)exceeds the available context size").unwrap(),
        Regex::new(r"(?i)greater than the context length").unwrap(),
        Regex::new(r"(?i)context window exceeds limit").unwrap(),
        Regex::new(r"(?i)exceeded model token limit").unwrap(),
        Regex::new(r"(?i)context[_ ]length[_ ]exceeded").unwrap(),
    ]
});

#[expect(
    clippy::unwrap_used,
    reason = "internal invariant validated by surrounding construction"
)]
static NO_BODY_PATTERN: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"(?i)^4(00|13)\s*(status code)?\s*\(no body\)").unwrap()
});

impl ProviderError {
    /// Api error with status.
    pub fn api_error_with_status(message: impl Into<String>, status_code: u16) -> Self {
        Self::ApiErrorWithStatus {
            message: message.into(),
            status_code,
        }
    }

    /// Context overflow.
    pub fn context_overflow(message: impl Into<String>) -> Self {
        Self::ContextOverflow(message.into())
    }

    /// Is overflow.
    pub fn is_overflow(message: &str) -> bool {
        if OVERFLOW_PATTERNS.iter().any(|p| p.is_match(message)) {
            return true;
        }
        NO_BODY_PATTERN.is_match(message)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
/// Parsed api call error.
pub enum ParsedAPICallError {
    #[serde(rename = "context_overflow")]
    /// Context overflow variant.
    ContextOverflow {
        /// Message.
        message: String,
        /// Esponse body.
        response_body: Option<String>,
    },
    #[serde(rename = "api_error")]
    /// Api error variant.
    ApiError {
        /// Message.
        message: String,
        /// Status code.
        status_code: Option<u16>,
        /// Is retryable.
        is_retryable: bool,
        /// Esponse headers.
        response_headers: Option<HashMap<String, String>>,
        /// Esponse body.
        response_body: Option<String>,
        /// Metadata.
        metadata: Option<HashMap<String, String>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
/// Parsed stream error.
pub enum ParsedStreamError {
    #[serde(rename = "context_overflow")]
    /// Context overflow variant.
    ContextOverflow {
        /// Message.
        message: String,
        /// Esponse body.
        response_body: String,
    },
    #[serde(rename = "api_error")]
    /// Api error variant.
    ApiError {
        /// Message.
        message: String,
        /// Is retryable.
        is_retryable: bool,
        /// Esponse body.
        response_body: String,
    },
}

#[must_use]
/// Parse api call error.
pub fn parse_api_call_error(provider_id: &str, error: &ProviderError) -> ParsedAPICallError {
    let message = format_error_message(provider_id, error);

    if ProviderError::is_overflow(&message) {
        return ParsedAPICallError::ContextOverflow {
            message,
            response_body: None,
        };
    }

    let (status_code, is_retryable) = match error {
        ProviderError::ApiErrorWithStatus { status_code, .. } => {
            let retryable = if provider_id.starts_with("openai") {
                is_openai_error_retryable(*status_code)
            } else {
                matches!(status_code, 429 | 500 | 502 | 503 | 504)
            };
            (Some(*status_code), retryable)
        }
        ProviderError::RateLimit => (Some(429), true),
        ProviderError::Timeout | ProviderError::NetworkError(_) => (None, true),
        _ => (None, false),
    };

    ParsedAPICallError::ApiError {
        message,
        status_code,
        is_retryable,
        response_headers: None,
        response_body: None,
        metadata: None,
    }
}

fn format_error_message(provider_id: &str, error: &ProviderError) -> String {
    // GitHub Copilot 403 special case
    if provider_id.contains("github-copilot") {
        if let ProviderError::ApiErrorWithStatus {
            status_code: 403, ..
        } = error
        {
            return "Please reauthenticate with the copilot provider to ensure your credentials work properly with Cobalt.".to_string();
        }
    }
    error.to_string()
}

const fn is_openai_error_retryable(status: u16) -> bool {
    // OpenAI sometimes returns 404 for models that are actually available
    status == 404 || matches!(status, 429 | 500 | 502 | 503 | 504)
}

#[must_use]
/// Parse stream error.
pub fn parse_stream_error(data: &str) -> Option<ParsedStreamError> {
    let body: serde_json::Value = serde_json::from_str(data).ok()?;

    if body.get("type")?.as_str()? != "error" {
        return None;
    }

    let error = body.get("error")?;
    let code = error.get("code")?.as_str()?;
    let response_body = serde_json::to_string(&body).unwrap_or_default();

    match code {
        "context_length_exceeded" => Some(ParsedStreamError::ContextOverflow {
            message: "Input exceeds context window of this model".to_string(),
            response_body,
        }),
        "insufficient_quota" => Some(ParsedStreamError::ApiError {
            message: "Quota exceeded. Check your plan and billing details.".to_string(),
            is_retryable: false,
            response_body,
        }),
        "usage_not_included" => Some(ParsedStreamError::ApiError {
            message: "To use Codex with your ChatGPT plan, upgrade to Plus: https://chatgpt.com/explore/plus.".to_string(),
            is_retryable: false,
            response_body,
        }),
        "invalid_prompt" => {
            let msg = error
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("Invalid prompt.")
                .to_string();
            Some(ParsedStreamError::ApiError {
                message: msg,
                is_retryable: false,
                response_body,
            })
        }
        _ => None,
    }
}

/// Provider registry.
pub struct ProviderRegistry {
    providers: HashMap<String, Arc<dyn Provider>>,
    provider_info: HashMap<String, ProviderInfo>,
}

impl ProviderRegistry {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            providers: HashMap::new(),
            provider_info: HashMap::new(),
        }
    }

    /// Egister.
    pub fn register<P: Provider + 'static>(&mut self, provider: P) {
        let id = provider.id().to_string();
        let models = provider.models();
        let info = ProviderInfo {
            id: id.clone(),
            name: provider.name().to_string(),
            models: models.into_iter().map(|m| (m.id.clone(), m)).collect(),
            source: "bundled".to_string(),
            options: HashMap::new(),
        };
        self.provider_info.insert(id.clone(), info);
        self.providers.insert(id, Arc::new(provider));
    }

    /// Egister arc.
    pub fn register_arc(&mut self, provider: Arc<dyn Provider>) {
        let id = provider.id().to_string();
        let models = provider.models();
        let info = ProviderInfo {
            id: id.clone(),
            name: provider.name().to_string(),
            models: models.into_iter().map(|m| (m.id.clone(), m)).collect(),
            source: "bundled".to_string(),
            options: HashMap::new(),
        };
        self.provider_info.insert(id.clone(), info);
        self.providers.insert(id, provider);
    }

    #[must_use]
    /// Get.
    pub fn get(&self, id: &str) -> Option<Arc<dyn Provider>> {
        self.providers.get(id).cloned()
    }

    #[must_use]
    /// Get info.
    pub fn get_info(&self, id: &str) -> Option<&ProviderInfo> {
        self.provider_info.get(id)
    }

    #[must_use]
    /// List.
    pub fn list(&self) -> Vec<Arc<dyn Provider>> {
        self.providers.values().cloned().collect()
    }

    #[must_use]
    /// List providers.
    pub fn list_providers(&self) -> Vec<&ProviderInfo> {
        self.provider_info.values().collect()
    }

    #[must_use]
    /// List models.
    pub fn list_models(&self) -> Vec<ModelInfo> {
        self.providers.values().flat_map(|p| p.models()).collect()
    }

    #[must_use]
    /// Find model.
    pub fn find_model(&self, model_id: &str) -> Option<(String, ModelInfo)> {
        for (provider_id, provider) in &self.providers {
            if let Some(model) = provider.get_model_owned(model_id) {
                return Some((provider_id.clone(), model));
            }
        }
        None
    }

    /// Refresh dynamically discovered models on all registered providers.
    pub async fn refresh_all_providers(&self) {
        let providers = self.list();
        for provider in providers {
            if let Err(err) = provider.refresh_models().await {
                tracing::debug!(
                    provider = provider.id(),
                    %err,
                    "Dynamic provider model refresh skipped/failed"
                );
            }
        }
    }

    /// Clear remote inference context on all registered providers that support it.
    pub async fn clear_all_contexts(&self, session_id: Option<&str>) {
        self.clear_all_contexts_with_options(session_id, false, false)
            .await;
    }

    /// Clear remote inference context with explicit `save/delete_cache` flags.
    pub async fn clear_all_contexts_with_options(
        &self,
        session_id: Option<&str>,
        save: bool,
        delete_cache: bool,
    ) {
        let providers = self.list();
        for provider in providers {
            if let Err(err) = provider
                .clear_context_with_options(session_id, save, delete_cache)
                .await
            {
                tracing::debug!(
                    provider = provider.id(),
                    %err,
                    "Provider context clear skipped/failed"
                );
            }
        }
    }

    /// Restore a saved KV snapshot for `session_id` on all registered providers that support it.
    pub async fn restore_all_contexts(&self, session_id: &str) {
        let providers = self.list();
        for provider in providers {
            if let Err(err) = provider.restore_context(session_id).await {
                tracing::debug!(
                    provider = provider.id(),
                    %err,
                    "Provider context restore skipped/failed"
                );
            }
        }
    }

    /// Merge config.
    pub fn merge_config(&mut self, provider_id: &str, options: HashMap<String, serde_json::Value>) {
        if let Some(info) = self.provider_info.get_mut(provider_id) {
            info.options.extend(options);
        }
    }

    /// Get provider.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_provider(&self, provider_id: &str) -> Result<Arc<dyn Provider>, ProviderError> {
        self.providers
            .get(provider_id)
            .cloned()
            .ok_or_else(|| ProviderError::ProviderNotFound(provider_id.to_string()))
    }

    /// Get language model.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn get_language_model(
        &self,
        provider_id: &str,
        model_id: &str,
    ) -> Result<(Arc<dyn Provider>, ModelInfo), ProviderError> {
        let provider = self.get_provider(provider_id)?;
        let model = provider
            .get_model_owned(model_id)
            .ok_or_else(|| ProviderError::ModelNotFound(model_id.to_string()))?;
        Ok((provider, model))
    }

    #[must_use]
    /// Parse model string.
    #[expect(
        clippy::string_slice,
        reason = "boundaries derived from checked delimiters or ASCII positions"
    )]
    pub fn parse_model_string(&self, model_string: &str) -> Option<(String, String)> {
        model_string.find('/').map_or_else(
            || {
                self.find_model(model_string)
                    .map(|(provider_id, _)| (provider_id, model_string.to_string()))
            },
            |pos| {
                let provider_id = &model_string[..pos];
                let model_id = &model_string[pos + 1..];
                Some((provider_id.to_string(), model_id.to_string()))
            },
        )
    }
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[must_use]
/// Create default registry.
pub fn create_default_registry() -> ProviderRegistry {
    ProviderRegistry::new()
}

#[cfg(test)]
#[expect(
    clippy::items_after_test_module,
    reason = "helper module kept after tests for file history"
)]
mod tests {
    use super::*;

    #[test]
    fn test_overflow_detection_anthropic() {
        assert!(ProviderError::is_overflow("prompt is too long"));
        assert!(ProviderError::is_overflow(
            "The prompt is too long for this model"
        ));
    }

    #[test]
    fn test_overflow_detection_openai() {
        assert!(ProviderError::is_overflow(
            "This model's maximum context length is 128000 tokens"
        ));
    }

    #[test]
    fn test_overflow_detection_bedrock() {
        assert!(ProviderError::is_overflow(
            "input is too long for requested model"
        ));
    }

    #[test]
    fn test_overflow_detection_no_body() {
        assert!(ProviderError::is_overflow("400 (no body)"));
        assert!(ProviderError::is_overflow("413 (no body)"));
        assert!(ProviderError::is_overflow("400 status code (no body)"));
    }

    #[test]
    fn test_no_false_positive_overflow() {
        assert!(!ProviderError::is_overflow("rate limit exceeded"));
        assert!(!ProviderError::is_overflow("authentication failed"));
    }

    #[test]
    fn test_parse_api_call_error_overflow() {
        let error = ProviderError::ApiError("prompt is too long".to_string());
        let parsed = parse_api_call_error("anthropic", &error);
        assert!(matches!(parsed, ParsedAPICallError::ContextOverflow { .. }));
    }

    #[test]
    fn test_parse_api_call_error_github_copilot_403() {
        let error = ProviderError::api_error_with_status("Forbidden", 403);
        let parsed = parse_api_call_error("github-copilot", &error);
        if let ParsedAPICallError::ApiError { message, .. } = parsed {
            assert!(message.contains("reauthenticate"));
        }
    }

    #[test]
    fn test_openai_retryable_404() {
        assert!(is_openai_error_retryable(404));
        assert!(is_openai_error_retryable(429));
        assert!(!is_openai_error_retryable(401));
    }

    #[test]
    fn test_parse_stream_error_context_overflow() {
        let data =
            r#"{"type":"error","error":{"code":"context_length_exceeded","message":"too long"}}"#;
        let parsed = parse_stream_error(data).unwrap();
        assert!(matches!(parsed, ParsedStreamError::ContextOverflow { .. }));
    }

    #[test]
    fn test_parse_stream_error_quota() {
        let data =
            r#"{"type":"error","error":{"code":"insufficient_quota","message":"quota exceeded"}}"#;
        let parsed = parse_stream_error(data).unwrap();
        assert!(matches!(parsed, ParsedStreamError::ApiError { .. }));
    }

    #[test]
    fn test_parse_stream_error_non_error() {
        let data = r#"{"type":"message","content":"hello"}"#;
        assert!(parse_stream_error(data).is_none());
    }
}

impl std::fmt::Debug for ProviderRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderRegistry").finish_non_exhaustive()
    }
}
