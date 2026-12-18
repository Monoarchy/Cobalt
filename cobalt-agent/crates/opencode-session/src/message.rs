use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Usage statistics for a single message
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MessageUsage {
    /// Input tokens.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Easoning tokens.
    pub reasoning_tokens: u64,
    /// Cache write tokens.
    pub cache_write_tokens: u64,
    /// Cache read tokens.
    pub cache_read_tokens: u64,
    /// Total cost.
    pub total_cost: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session message.
pub struct SessionMessage {
    /// Id.
    pub id: String,
    /// Session id.
    pub session_id: String,
    /// Ole.
    pub role: MessageRole,
    /// Parts.
    pub parts: Vec<MessagePart>,
    /// Created at.
    pub created_at: DateTime<Utc>,
    /// Metadata.
    pub metadata: HashMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Usage.
    pub usage: Option<MessageUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
/// Message role.
pub enum MessageRole {
    /// User variant.
    User,
    /// Assistant variant.
    Assistant,
    /// System variant.
    System,
    /// Tool variant.
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
/// Message part.
pub struct MessagePart {
    /// Id.
    pub id: String,
    /// Part type.
    pub part_type: PartType,
    /// Created at.
    pub created_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Message id.
    pub message_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "camelCase")]
/// Part type.
pub enum PartType {
    /// Text variant.
    Text {
        /// Text.
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        /// Synthetic.
        synthetic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        /// Ignored.
        ignored: Option<bool>,
    },
    /// Tool call variant.
    ToolCall {
        /// Id.
        id: String,
        /// Name.
        name: String,
        /// Input.
        input: serde_json::Value,
    },
    /// Tool result variant.
    ToolResult {
        /// Tool call id.
        tool_call_id: String,
        /// Content.
        content: String,
        /// Is error.
        is_error: bool,
    },

    /// Reasoning variant.
    Reasoning {
        /// Text.
        text: String,
    },
    /// File variant.
    File {
        /// Url.
        url: String,
        /// Filename.
        filename: String,
        /// Mime.
        mime: String,
    },
    /// Step start variant.
    StepStart {
        /// Id.
        id: String,
        /// Name.
        name: String,
    },
    /// Step finish variant.
    StepFinish {
        /// Id.
        id: String,
        /// Output.
        output: Option<String>,
    },
    /// Snapshot variant.
    Snapshot {
        /// Content.
        content: String,
    },
    /// Patch variant.
    Patch {
        /// Old string.
        old_string: String,
        /// New string.
        new_string: String,
        /// Filepath.
        filepath: String,
    },
    /// Agent variant.
    Agent {
        /// Name.
        name: String,
        /// Status.
        status: String,
    },
    /// Subtask variant.
    Subtask {
        /// Id.
        id: String,
        /// Description.
        description: String,
        /// Status.
        status: String,
    },
    /// Retry variant.
    Retry {
        /// Count.
        count: u32,
        /// Eason.
        reason: String,
    },
    /// Compaction variant.
    Compaction {
        /// Summary.
        summary: String,
    },
}

impl SessionMessage {
    /// User.
    pub fn user(session_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: crate::identifier::message_id(),
            session_id: session_id.into(),
            role: MessageRole::User,
            parts: vec![MessagePart {
                id: crate::identifier::part_id(),
                part_type: PartType::Text {
                    text: text.into(),
                    synthetic: None,
                    ignored: None,
                },
                created_at: Utc::now(),
                message_id: None,
            }],
            created_at: Utc::now(),
            metadata: HashMap::new(),
            usage: None,
        }
    }

    /// Assistant.
    pub fn assistant(session_id: impl Into<String>) -> Self {
        Self {
            id: crate::identifier::message_id(),
            session_id: session_id.into(),
            role: MessageRole::Assistant,
            parts: Vec::new(),
            created_at: Utc::now(),
            metadata: HashMap::new(),
            usage: None,
        }
    }

    /// Add text.
    pub fn add_text(&mut self, text: impl Into<String>) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::Text {
                text: text.into(),
                synthetic: None,
                ignored: None,
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add reasoning.
    pub fn add_reasoning(&mut self, text: impl Into<String>) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::Reasoning { text: text.into() },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add tool call.
    pub fn add_tool_call(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        input: serde_json::Value,
    ) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::ToolCall {
                id: id.into(),
                name: name.into(),
                input,
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add tool result.
    pub fn add_tool_result(
        &mut self,
        tool_call_id: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::ToolResult {
                tool_call_id: tool_call_id.into(),
                content: content.into(),
                is_error,
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add file.
    pub fn add_file(
        &mut self,
        url: impl Into<String>,
        filename: impl Into<String>,
        mime: impl Into<String>,
    ) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::File {
                url: url.into(),
                filename: filename.into(),
                mime: mime.into(),
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add agent.
    pub fn add_agent(&mut self, name: impl Into<String>) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::Agent {
                name: name.into(),
                status: "pending".to_string(),
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    /// Add subtask.
    pub fn add_subtask(&mut self, id: impl Into<String>, description: impl Into<String>) {
        self.parts.push(MessagePart {
            id: crate::identifier::part_id(),
            part_type: PartType::Subtask {
                id: id.into(),
                description: description.into(),
                status: "pending".to_string(),
            },
            created_at: Utc::now(),
            message_id: None,
        });
    }

    #[must_use]
    /// Get text.
    pub fn get_text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match &p.part_type {
                PartType::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect::<String>()
    }

    #[must_use]
    /// Get reasoning.
    pub fn get_reasoning(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match &p.part_type {
                PartType::Reasoning { text } => Some(text.clone()),
                _ => None,
            })
            .collect::<String>()
    }
}
