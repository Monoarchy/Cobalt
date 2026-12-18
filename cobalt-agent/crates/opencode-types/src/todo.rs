use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Todo info.
pub struct TodoInfo {
    /// Content.
    pub content: String,
    /// Status.
    pub status: String,
    /// Priority.
    pub priority: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Todo item.
pub struct TodoItem {
    /// Session id.
    pub session_id: String,
    /// Content.
    pub content: String,
    /// Status.
    pub status: String,
    /// Priority.
    pub priority: String,
    /// Position.
    pub position: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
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

impl TodoStatus {
    #[must_use]
    /// As str.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl std::fmt::Display for TodoStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
/// Todo priority.
pub enum TodoPriority {
    /// High variant.
    High,
    /// Medium variant.
    Medium,
    /// Low variant.
    Low,
}

impl TodoPriority {
    #[must_use]
    /// As str.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

impl std::fmt::Display for TodoPriority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[must_use]
/// Parse status.
pub fn parse_status(status: &str) -> TodoStatus {
    match status.to_lowercase().as_str() {
        "in_progress" | "in progress" => TodoStatus::InProgress,
        "completed" => TodoStatus::Completed,
        "cancelled" => TodoStatus::Cancelled,
        _ => TodoStatus::Pending,
    }
}

#[must_use]
/// Parse priority.
pub fn parse_priority(priority: &str) -> TodoPriority {
    match priority.to_lowercase().as_str() {
        "high" => TodoPriority::High,
        "low" => TodoPriority::Low,
        _ => TodoPriority::Medium,
    }
}
