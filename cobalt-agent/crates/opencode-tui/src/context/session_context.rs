use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Session.
pub struct Session {
    /// Id.
    pub id: String,
    /// Title.
    pub title: String,
    /// Created at.
    pub created_at: DateTime<Utc>,
    /// Updated at.
    pub updated_at: DateTime<Utc>,
    /// Parent id.
    pub parent_id: Option<String>,
    /// Share.
    pub share: Option<ShareInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShareInfo {
    pub url: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Message.
pub struct Message {
    /// Id.
    pub id: String,
    /// Ole.
    pub role: MessageRole,
    /// Content.
    pub content: String,
    /// Created at.
    pub created_at: DateTime<Utc>,
    /// Agent.
    pub agent: Option<String>,
    /// Model.
    pub model: Option<String>,
    /// Mode.
    pub mode: Option<String>,
    /// Finish.
    pub finish: Option<String>,
    /// Error.
    pub error: Option<String>,
    /// Completed at.
    pub completed_at: Option<DateTime<Utc>>,
    /// Cost.
    pub cost: f64,
    /// Tokens.
    pub tokens: TokenUsage,
    /// Parts.
    pub parts: Vec<MessagePart>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Message role.
pub enum MessageRole {
    /// User variant.
    User,
    /// Assistant variant.
    Assistant,
    /// System variant.
    System,
}

pub(super) const OPTIMISTIC_USER_ID_PREFIX: &str = "local_user_";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
/// Token usage.
pub struct TokenUsage {
    /// Input.
    pub input: u64,
    /// Output.
    pub output: u64,
    /// Easoning.
    pub reasoning: u64,
    /// Cache read.
    pub cache_read: u64,
    /// Cache write.
    pub cache_write: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Message part.
pub enum MessagePart {
    /// Text variant.
    Text {
        /// Text.
        text: String,
    },
    /// Reasoning variant.
    Reasoning {
        /// Text.
        text: String,
    },
    /// File variant.
    File {
        /// Path.
        path: String,
        /// Mime.
        mime: String,
    },
    /// Image variant.
    Image {
        /// Url.
        url: String,
    },
    /// Tool call variant.
    ToolCall {
        /// Id.
        id: String,
        /// Name.
        name: String,
        /// Arguments.
        arguments: String,
    },
    /// Tool result variant.
    ToolResult {
        /// Id.
        id: String,
        /// Esult.
        result: String,
        /// Is error.
        is_error: bool,
    },
}

#[derive(Clone, Debug, Default)]
/// Session context.
pub struct SessionContext {
    /// Sessions.
    pub sessions: HashMap<String, Session>,
    /// Messages.
    pub messages: HashMap<String, Vec<Message>>,
    /// Deltas that arrived before their message existed in `messages`, keyed by
    /// `(session_id, message_id)`. Flushed once the message is present.
    pub pending_deltas: HashMap<(String, String), String>,
    /// Current session id.
    pub current_session_id: Option<String>,
    /// Session status.
    pub session_status: HashMap<String, SessionStatus>,
    /// Session diff.
    pub session_diff: HashMap<String, Vec<DiffEntry>>,
    /// Todos.
    pub todos: HashMap<String, Vec<TodoItem>>,
    /// Evert.
    pub revert: HashMap<String, RevertInfo>,
}

#[derive(Clone, Debug, Default)]
/// Session status.
pub enum SessionStatus {
    #[default]
    /// Idle variant.
    Idle,
    /// Running variant.
    Running,
    /// Retrying variant.
    Retrying {
        /// Message.
        message: String,
        /// Attempt.
        attempt: u32,
        /// Next.
        next: i64,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Diff entry.
pub struct DiffEntry {
    /// File.
    pub file: String,
    /// Additions.
    pub additions: u32,
    /// Deletions.
    pub deletions: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Revert info.
pub struct RevertInfo {
    /// Message id.
    pub message_id: String,
    /// Part id.
    pub part_id: Option<String>,
    /// Snapshot.
    pub snapshot: Option<String>,
    /// Diff.
    pub diff: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Todo item.
pub struct TodoItem {
    /// Content.
    pub content: String,
    /// Status.
    pub status: TodoStatus,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Todo status.
pub enum TodoStatus {
    /// Pending variant.
    Pending,
    /// In progress variant.
    InProgress,
    /// Completed variant.
    Completed,
    /// Cancelled variant.
    Cancelled,
}

impl SessionContext {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    /// Current session.
    pub fn current_session(&self) -> Option<&Session> {
        self.current_session_id
            .as_ref()
            .and_then(|id| self.sessions.get(id))
    }

    #[must_use]
    /// Current messages.
    pub fn current_messages(&self) -> Vec<&Message> {
        self.current_session_id
            .as_ref()
            .and_then(|id| self.messages.get(id))
            .map_or_default(|m| m.iter().collect())
    }

    /// Create session.
    pub fn create_session(&mut self, title: Option<String>) -> String {
        let id = uuid::Uuid::new_v4().to_string();
        let now = Utc::now();
        let session = Session {
            id: id.clone(),
            title: title.unwrap_or_else(|| "New Session".to_string()),
            created_at: now,
            updated_at: now,
            parent_id: None,
            share: None,
        };
        self.sessions.insert(id.clone(), session);
        self.messages.insert(id.clone(), Vec::new());
        self.session_status.insert(id.clone(), SessionStatus::Idle);
        self.current_session_id = Some(id.clone());
        id
    }

    /// Upsert session.
    pub fn upsert_session(&mut self, session: Session) {
        let id = session.id.clone();
        self.sessions.insert(id.clone(), session);
        self.messages.entry(id.clone()).or_default();
        self.session_status
            .entry(id.clone())
            .or_insert(SessionStatus::Idle);
        self.current_session_id = Some(id);
    }

    /// Merge messages.
    pub fn merge_messages(&mut self, session_id: &str, server: Vec<Message>) {
        let user_content = |msg: &Message| {
            matches!(msg.role, MessageRole::User).then(|| msg.content.trim().to_string())
        };
        let is_running = matches!(self.status(session_id), SessionStatus::Running);
        let pending: Vec<Message> = self.messages.get(session_id).map_or_default(|local| {
            local
                .iter()
                .filter(|msg| {
                    let keep_optimistic_user = msg.id.starts_with(OPTIMISTIC_USER_ID_PREFIX)
                        && user_content(msg).is_some_and(|c| !c.is_empty())
                        && !server
                            .iter()
                            .any(|s| s.id == msg.id || (user_content(s) == user_content(msg)));
                    let keep_streaming_assistant = is_running
                        && matches!(msg.role, MessageRole::Assistant)
                        && msg.finish.is_none()
                        && msg.error.is_none()
                        && !server.iter().any(|s| s.id == msg.id);
                    keep_optimistic_user || keep_streaming_assistant
                })
                .cloned()
                .collect()
        });

        let mut merged = server;
        merged.extend(pending);
        self.messages.insert(session_id.to_string(), merged);
    }

    /// Set messages.
    pub fn set_messages(&mut self, session_id: &str, messages: Vec<Message>) {
        self.messages.insert(session_id.to_string(), messages);
    }

    /// Add message.
    pub fn add_message(&mut self, session_id: &str, message: Message) {
        if let Some(messages) = self.messages.get_mut(session_id) {
            messages.push(message);
        }
    }

    /// Set status.
    pub fn set_status(&mut self, session_id: &str, status: SessionStatus) {
        self.session_status.insert(session_id.to_string(), status);
    }

    #[must_use]
    /// Status.
    pub fn status(&self, session_id: &str) -> &SessionStatus {
        self.session_status
            .get(session_id)
            .unwrap_or(&SessionStatus::Idle)
    }
}
