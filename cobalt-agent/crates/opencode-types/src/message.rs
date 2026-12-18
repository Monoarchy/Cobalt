use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
/// Part type.
pub enum PartType {
    /// Text variant.
    Text {
        /// Text.
        text: String,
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
            id: format!("msg_{}", uuid::Uuid::new_v4()),
            session_id: session_id.into(),
            role: MessageRole::User,
            parts: vec![MessagePart {
                id: format!("prt_{}", uuid::Uuid::new_v4()),
                part_type: PartType::Text { text: text.into() },
                created_at: Utc::now(),
                message_id: None,
            }],
            created_at: Utc::now(),
            metadata: HashMap::new(),
        }
    }

    /// Assistant.
    pub fn assistant(session_id: impl Into<String>) -> Self {
        Self {
            id: format!("msg_{}", uuid::Uuid::new_v4()),
            session_id: session_id.into(),
            role: MessageRole::Assistant,
            parts: Vec::new(),
            created_at: Utc::now(),
            metadata: HashMap::new(),
        }
    }

    #[must_use]
    /// Get text.
    pub fn get_text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match &p.part_type {
                PartType::Text { text } => Some(text.clone()),
                _ => None,
            })
            .collect::<String>()
    }
}
