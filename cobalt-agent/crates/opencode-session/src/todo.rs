use opencode_core::bus::{Bus, BusEventDef};
use opencode_storage::TodoRepository;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
/// Todo info.
pub struct TodoInfo {
    /// Content.
    pub content: String,
    /// Status.
    pub status: String,
    /// Priority.
    pub priority: String,
}

/// Todo manager.
pub struct TodoManager {
    state: Arc<RwLock<HashMap<String, Vec<TodoInfo>>>>,
    db: Option<Arc<TodoRepository>>,
    bus: Option<Arc<Bus>>,
}

impl std::fmt::Debug for TodoManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TodoManager")
            .field("state", &self.state)
            .field("db", &self.db.as_ref().map(|_| "TodoRepository"))
            .field("bus", &self.bus)
            .finish()
    }
}

/// Todo updated event constant.
pub static TODO_UPDATED_EVENT: BusEventDef = BusEventDef::new("todo.updated");

impl TodoManager {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(HashMap::new())),
            db: None,
            bus: None,
        }
    }

    #[must_use]
    /// With database.
    pub fn with_database(pool: sqlx::SqlitePool) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashMap::new())),
            db: Some(Arc::new(TodoRepository::new(pool))),
            bus: None,
        }
    }

    #[must_use]
    /// With bus.
    pub fn with_bus(bus: Arc<Bus>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashMap::new())),
            db: None,
            bus: Some(bus),
        }
    }

    /// Update.
    pub async fn update(&self, session_id: &str, todos: Vec<TodoInfo>) {
        let todos_payload = todos.clone();
        if let Some(ref db) = self.db {
            let _unused = db.delete_for_session(session_id).await;
            for (i, todo) in todos.iter().enumerate() {
                let item = opencode_storage::TodoItem {
                    id: format!("{session_id}_{i}"),
                    content: todo.content.clone(),
                    status: todo.status.clone(),
                    priority: todo.priority.clone(),
                    position: i64::try_from(i).unwrap_or(i64::MAX),
                };
                let _unused = db.upsert(session_id, &item).await;
            }
        }

        let mut state = self.state.write().await;
        if todos.is_empty() {
            state.remove(session_id);
        } else {
            state.insert(session_id.to_string(), todos);
        }
        drop(state);

        if let Some(ref bus) = self.bus {
            bus.publish(
                &TODO_UPDATED_EVENT,
                serde_json::json!({
                    "sessionID": session_id,
                    "todos": todos_payload,
                }),
            )
            .await;
        }
    }

    /// Get.
    pub async fn get(&self, session_id: &str) -> Vec<TodoInfo> {
        if let Some(ref db) = self.db {
            if let Ok(items) = db.list_for_session(session_id).await {
                return items
                    .into_iter()
                    .map(|item| TodoInfo {
                        content: item.content,
                        status: item.status,
                        priority: item.priority,
                    })
                    .collect();
            }
        }

        let state = self.state.read().await;
        state.get(session_id).cloned().unwrap_or_default()
    }

    /// Clear.
    pub async fn clear(&self, session_id: &str) {
        if let Some(ref db) = self.db {
            let _unused = db.delete_for_session(session_id).await;
        }

        let mut state = self.state.write().await;
        state.remove(session_id);
    }

    /// Set status.
    pub async fn set_status(&self, session_id: &str, index: usize, status: &str) -> bool {
        let mut state = self.state.write().await;
        let item = state.get_mut(session_id).and_then(|todos| {
            let todo = todos.get_mut(index)?;
            todo.status = status.to_string();
            Some(opencode_storage::TodoItem {
                id: format!("{session_id}_{index}"),
                content: todo.content.clone(),
                status: status.to_string(),
                priority: todo.priority.clone(),
                position: i64::try_from(index).unwrap_or(i64::MAX),
            })
        });
        drop(state);

        let Some(item) = item else {
            return false;
        };

        if let Some(ref db) = self.db {
            let _unused = db.upsert(session_id, &item).await;
        }

        true
    }

    /// Add.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "lock guard intentionally spans the enclosing critical section"
    )]
    pub async fn add(&self, session_id: &str, todo: TodoInfo) {
        let position = {
            let mut state = self.state.write().await;
            let todos = state.entry(session_id.to_string()).or_default();
            let position = todos.len();
            todos.push(todo.clone());
            position
        };

        if let Some(ref db) = self.db {
            let item = opencode_storage::TodoItem {
                id: format!("{session_id}_{position}"),
                content: todo.content,
                status: todo.status,
                priority: todo.priority,
                position: i64::try_from(position).unwrap_or(i64::MAX),
            };
            let _unused = db.upsert(session_id, &item).await;
        }
    }

    /// Emove.
    pub async fn remove(&self, session_id: &str, index: usize) -> bool {
        let mut state = self.state.write().await;
        if let Some(todos) = state.get_mut(session_id) {
            if index < todos.len() {
                todos.remove(index);
                drop(state);

                if let Some(ref db) = self.db {
                    let todo_id = format!("{session_id}_{index}");
                    let _unused = db.delete(session_id, &todo_id).await;
                }

                return true;
            }
        }
        false
    }
}

impl Default for TodoManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::{timeout, Duration};

    #[tokio::test]
    async fn todo_updated_event_is_published() {
        let bus = Arc::new(Bus::new());
        let mut rx = bus.subscribe_channel();
        let manager = TodoManager::with_bus(bus.clone());

        manager
            .update(
                "session-1",
                vec![TodoInfo {
                    content: "write tests".to_string(),
                    status: "pending".to_string(),
                    priority: "high".to_string(),
                }],
            )
            .await;

        let event = timeout(Duration::from_secs(1), rx.recv())
            .await
            .expect("event timeout")
            .expect("event channel closed");
        assert_eq!(event.event_type, TODO_UPDATED_EVENT.event_type);
        assert_eq!(event.properties["sessionID"], "session-1");
        assert_eq!(event.properties["todos"][0]["content"], "write tests");
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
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

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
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
