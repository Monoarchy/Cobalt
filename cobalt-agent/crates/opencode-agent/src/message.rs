use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Agent message.
pub struct AgentMessage {
    /// Ole.
    pub role: MessageRole,
    /// Content.
    pub content: String,
    /// Tool calls.
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Message role.
pub enum MessageRole {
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
/// Tool call.
pub struct ToolCall {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Arguments.
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool result.
pub struct ToolResult {
    /// Tool call id.
    pub tool_call_id: String,
    /// Name.
    pub name: String,
    /// Content.
    pub content: String,
    /// Is error.
    pub is_error: bool,
}

impl AgentMessage {
    /// System.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    /// User.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    /// Assistant.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    /// Assistant with tools.
    pub fn assistant_with_tools(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            tool_calls,
        }
    }

    /// Tool result.
    pub fn tool_result(
        _tool_call_id: impl Into<String>,
        _name: impl Into<String>,
        content: impl Into<String>,
        _is_error: bool,
    ) -> Self {
        Self {
            role: MessageRole::Tool,
            content: content.into(),
            tool_calls: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Conversation.
pub struct Conversation {
    /// Messages.
    pub messages: Vec<AgentMessage>,
}

impl Conversation {
    #[must_use]
    /// New.
    pub const fn new() -> Self {
        Self {
            messages: Vec::new(),
        }
    }

    /// With system prompt.
    pub fn with_system_prompt(prompt: impl Into<String>) -> Self {
        let mut conv = Self::new();
        conv.messages.push(AgentMessage::system(prompt));
        conv
    }

    /// Add user message.
    pub fn add_user_message(&mut self, content: impl Into<String>) {
        self.messages.push(AgentMessage::user(content));
    }

    /// Add assistant message.
    pub fn add_assistant_message(&mut self, content: impl Into<String>) {
        self.messages.push(AgentMessage::assistant(content));
    }

    /// Add tool result.
    pub fn add_tool_result(
        &mut self,
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) {
        self.messages.push(AgentMessage::tool_result(
            tool_call_id,
            name,
            content,
            is_error,
        ));
    }

    #[must_use]
    /// To provider messages.
    pub fn to_provider_messages(&self) -> Vec<opencode_provider::Message> {
        self.messages
            .iter()
            .map(|m| match m.role {
                MessageRole::System => opencode_provider::Message::system(&m.content),
                MessageRole::User => opencode_provider::Message::user(&m.content),
                MessageRole::Assistant | MessageRole::Tool => {
                    opencode_provider::Message::assistant(&m.content)
                }
            })
            .collect()
    }
}

impl Default for Conversation {
    fn default() -> Self {
        Self::new()
    }
}
