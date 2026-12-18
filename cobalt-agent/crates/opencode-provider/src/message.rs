use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Chat request.
pub struct ChatRequest {
    /// Model.
    pub model: String,
    /// Messages.
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Max tokens.
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Temperature.
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Top p.
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// System.
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tools.
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Stream.
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Provider options.
    pub provider_options: Option<HashMap<String, serde_json::Value>>,
    #[serde(skip)]
    /// Variant.
    pub variant: Option<String>,
    /// Selects the session whose HTTP client this turn uses.
    #[serde(skip)]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Cache control.
pub struct CacheControl {
    #[serde(rename = "type")]
    /// Cache type.
    pub cache_type: String,
}

impl CacheControl {
    #[must_use]
    /// Ephemeral.
    pub fn ephemeral() -> Self {
        Self {
            cache_type: "ephemeral".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Message.
pub struct Message {
    /// Ole.
    pub role: Role,
    #[serde(default = "default_content", deserialize_with = "deserialize_content")]
    /// Content.
    pub content: Content,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Cache control.
    pub cache_control: Option<CacheControl>,
    #[serde(rename = "providerOptions", skip_serializing_if = "Option::is_none")]
    /// Provider options.
    pub provider_options: Option<HashMap<String, serde_json::Value>>,
}

const fn default_content() -> Content {
    Content::Text(String::new())
}

/// Deserialize content that may be null (some OpenAI-compatible APIs return
/// `"content": null` for tool-call-only responses).
fn deserialize_content<'de, D>(deserializer: D) -> Result<Content, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value: Option<Content> = Option::deserialize(deserializer)?;
    Ok(value.unwrap_or_else(|| Content::Text(String::new())))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
/// Role.
pub enum Role {
    /// System variant.
    System,
    /// User variant.
    User,
    /// Assistant variant.
    Assistant,
    /// Tool variant.
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
/// Content.
pub enum Content {
    /// Text variant.
    Text(String),
    /// Parts variant.
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Content part.
pub struct ContentPart {
    #[serde(rename = "type")]
    /// Content type.
    pub content_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Text.
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Image url.
    pub image_url: Option<ImageUrl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tool use.
    pub tool_use: Option<ToolUse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tool result.
    pub tool_result: Option<ToolResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Cache control.
    pub cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Filename.
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Media type.
    pub media_type: Option<String>,
    #[serde(rename = "providerOptions", skip_serializing_if = "Option::is_none")]
    /// Provider options.
    pub provider_options: Option<HashMap<String, serde_json::Value>>,
}

impl Default for ContentPart {
    fn default() -> Self {
        Self {
            content_type: "text".to_string(),
            text: None,
            image_url: None,
            tool_use: None,
            tool_result: None,
            cache_control: None,
            filename: None,
            media_type: None,
            provider_options: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Image url.
pub struct ImageUrl {
    /// Url.
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool use.
pub struct ToolUse {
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
    /// Tool use id.
    pub tool_use_id: String,
    /// Content.
    pub content: String,
    /// Is error.
    pub is_error: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool definition.
pub struct ToolDefinition {
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    /// Parameters.
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Chat response.
pub struct ChatResponse {
    #[serde(default)]
    /// Id.
    pub id: String,
    #[serde(default)]
    /// Model.
    pub model: String,
    #[serde(default)]
    /// Choices.
    pub choices: Vec<Choice>,
    /// Usage.
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Choice.
pub struct Choice {
    #[serde(default)]
    /// Index.
    pub index: u32,
    /// Message.
    pub message: Message,
    /// Finish reason.
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Usage.
pub struct Usage {
    #[serde(default)]
    /// Prompt tokens.
    pub prompt_tokens: u64,
    #[serde(default)]
    /// Completion tokens.
    pub completion_tokens: u64,
    #[serde(default)]
    /// Total tokens.
    pub total_tokens: u64,
    #[serde(default)]
    /// Cache read input tokens.
    pub cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    /// Cache creation input tokens.
    pub cache_creation_input_tokens: Option<u64>,
}

impl Message {
    /// User.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Content::Text(content.into()),
            cache_control: None,
            provider_options: None,
        }
    }

    /// Assistant.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: Content::Text(content.into()),
            cache_control: None,
            provider_options: None,
        }
    }

    /// System.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Content::Text(content.into()),
            cache_control: None,
            provider_options: None,
        }
    }

    #[must_use]
    /// With cache control.
    pub fn with_cache_control(mut self, cache_control: CacheControl) -> Self {
        self.cache_control = Some(cache_control);
        self
    }
}

impl ChatRequest {
    /// New.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens: None,
            temperature: None,
            top_p: None,
            system: None,
            tools: None,
            stream: Some(true),
            provider_options: None,
            variant: None,
            session_id: None,
        }
    }

    /// With session.
    #[must_use]
    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    #[must_use]
    /// With temperature.
    pub const fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    #[must_use]
    /// With top p.
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    #[must_use]
    /// With stream.
    pub const fn with_stream(mut self, stream: bool) -> Self {
        self.stream = Some(stream);
        self
    }

    #[must_use]
    /// With max tokens.
    pub const fn with_max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// With system.
    #[must_use]
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    #[must_use]
    /// With tools.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }
}
