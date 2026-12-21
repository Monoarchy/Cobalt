use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::ToolRegistry;

#[cfg(feature = "lsp")]
use opencode_lsp::LspClientRegistry;

/// Metadata type alias.
pub type Metadata = HashMap<String, serde_json::Value>;

#[expect(
    clippy::type_complexity,
    reason = "nested type mirrors external JSON/RPC schema"
)]
static FILE_LOCKS: std::sync::OnceLock<Arc<std::sync::Mutex<HashMap<String, Arc<Mutex<()>>>>>> =
    std::sync::OnceLock::new();

fn get_file_locks() -> Arc<std::sync::Mutex<HashMap<String, Arc<Mutex<()>>>>> {
    FILE_LOCKS
        .get_or_init(|| Arc::new(std::sync::Mutex::new(HashMap::new())))
        .clone()
}

/// With file lock.
///
/// # Panics
///
/// Panics if internal invariants are violated.
#[expect(
    clippy::unwrap_used,
    reason = "internal invariant validated by surrounding construction"
)]
pub async fn with_file_lock<F, Fut, T>(filepath: &str, f: F) -> T
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = T>,
{
    let lock = {
        let locks = get_file_locks();
        let mut locks_guard = locks.lock().unwrap();
        locks_guard
            .entry(filepath.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };

    let _guard = lock.lock().await;
    f().await
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Question def.
pub struct QuestionDef {
    /// Question.
    pub question: String,
    #[serde(default)]
    /// Header.
    pub header: Option<String>,
    #[serde(default)]
    /// Options.
    pub options: Vec<QuestionOption>,
    #[serde(default)]
    /// Multiple.
    pub multiple: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Question option.
pub struct QuestionOption {
    /// Label.
    pub label: String,
    #[serde(default)]
    /// Description.
    pub description: Option<String>,
}

/// Ask callback type alias.
pub type AskCallback = Arc<
    dyn (Fn(
            PermissionRequest,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Question callback type alias.
pub type QuestionCallback = Arc<
    dyn (Fn(
            Vec<QuestionDef>,
        )
            -> std::pin::Pin<Box<dyn Future<Output = Result<Vec<Vec<String>>, ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Switch agent callback type alias.
pub type SwitchAgentCallback = Arc<
    dyn (Fn(
            String,
            Option<String>,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Create subsession callback type alias.
pub type CreateSubsessionCallback = Arc<
    dyn (Fn(
            String,
            Option<String>,
            Option<String>,
            Vec<String>,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send>>)
        + Send
        + Sync,
>;
/// Prompt subsession callback type alias.
pub type PromptSubsessionCallback = Arc<
    dyn (Fn(
            String,
            String,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// File time assert callback type alias.
pub type FileTimeAssertCallback = Arc<
    dyn (Fn(String, String) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// File time read callback type alias.
pub type FileTimeReadCallback = Arc<
    dyn (Fn(String, String) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Publish bus callback type alias.
pub type PublishBusCallback = Arc<
    dyn (Fn(String, serde_json::Value) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>>)
        + Send
        + Sync,
>;

/// Update part callback type alias.
pub type UpdatePartCallback = Arc<
    dyn (Fn(
            serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Update message callback type alias.
pub type UpdateMessageCallback = Arc<
    dyn (Fn(
            serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Lsp touch file callback type alias.
pub type LspTouchFileCallback = Arc<
    dyn (Fn(String, bool) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Todo item data.
pub struct TodoItemData {
    /// Content.
    pub content: String,
    /// Status.
    pub status: String,
    /// Priority.
    pub priority: String,
}

/// Todo update callback type alias.
pub type TodoUpdateCallback = Arc<
    dyn (Fn(
            String,
            Vec<TodoItemData>,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Todo get callback type alias.
pub type TodoGetCallback = Arc<
    dyn (Fn(
            String,
        )
            -> std::pin::Pin<Box<dyn Future<Output = Result<Vec<TodoItemData>, ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Get last model callback type alias.
pub type GetLastModelCallback = Arc<
    dyn (Fn(
            String,
        )
            -> std::pin::Pin<Box<dyn Future<Output = Result<Option<String>, ToolError>> + Send>>)
        + Send
        + Sync,
>;

/// Create synthetic message callback type alias.
pub type CreateSyntheticMessageCallback = Arc<
    dyn (Fn(
            String,
            Option<String>,
            String,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send>>)
        + Send
        + Sync,
>;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Permission request.
pub struct PermissionRequest {
    /// Permission.
    pub permission: String,
    /// Patterns.
    pub patterns: Vec<String>,
    /// Metadata.
    pub metadata: HashMap<String, serde_json::Value>,
    /// Always.
    pub always: Vec<String>,
}

impl PermissionRequest {
    /// New.
    pub fn new(permission: impl Into<String>) -> Self {
        Self {
            permission: permission.into(),
            patterns: Vec::new(),
            metadata: HashMap::new(),
            always: Vec::new(),
        }
    }

    /// With pattern.
    #[must_use]
    pub fn with_pattern(mut self, pattern: impl Into<String>) -> Self {
        self.patterns.push(pattern.into());
        self
    }

    #[must_use]
    /// With patterns.
    pub fn with_patterns(mut self, patterns: Vec<String>) -> Self {
        self.patterns = patterns;
        self
    }

    /// With metadata.
    #[must_use]
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// With always.
    #[must_use]
    pub fn with_always(mut self, always: impl Into<String>) -> Self {
        self.always.push(always.into());
        self
    }

    #[must_use]
    /// Always allow.
    pub fn always_allow(mut self) -> Self {
        self.always.push("*".to_string());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool result.
pub struct ToolResult {
    /// Title.
    pub title: String,
    /// Output.
    pub output: String,
    /// Metadata.
    pub metadata: Metadata,
    /// Truncated.
    pub truncated: bool,
}

impl ToolResult {
    /// Simple.
    pub fn simple(title: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            output: output.into(),
            metadata: Metadata::new(),
            truncated: false,
        }
    }

    /// With metadata.
    #[must_use]
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

#[derive(Clone)]
/// Tool context.
pub struct ToolContext {
    /// Session id.
    pub session_id: String,
    /// Message id.
    pub message_id: String,
    /// Agent.
    pub agent: String,
    /// Call id.
    pub call_id: Option<String>,
    /// Directory.
    pub directory: String,
    /// Worktree.
    pub worktree: String,
    /// Abort.
    pub abort: CancellationToken,
    /// Extra.
    pub extra: HashMap<String, serde_json::Value>,
    /// Ask.
    pub ask: Option<AskCallback>,
    /// Permission.
    pub permission: Option<opencode_permission::PermissionRuleset>,
    /// Ask question.
    pub ask_question: Option<QuestionCallback>,
    /// Switch agent.
    pub switch_agent: Option<SwitchAgentCallback>,
    /// Create subsession.
    pub create_subsession: Option<CreateSubsessionCallback>,
    /// Prompt subsession.
    pub prompt_subsession: Option<PromptSubsessionCallback>,
    /// File time assert.
    pub file_time_assert: Option<FileTimeAssertCallback>,
    /// File time read.
    pub file_time_read: Option<FileTimeReadCallback>,
    /// Publish bus.
    pub publish_bus: Option<PublishBusCallback>,
    /// Update part.
    pub update_part: Option<UpdatePartCallback>,
    /// Update message.
    pub update_message: Option<UpdateMessageCallback>,
    /// Lsp touch file.
    pub lsp_touch_file: Option<LspTouchFileCallback>,
    /// Todo update.
    pub todo_update: Option<TodoUpdateCallback>,
    /// Todo get.
    pub todo_get: Option<TodoGetCallback>,
    /// Get last model.
    pub get_last_model: Option<GetLastModelCallback>,
    /// Create synthetic message.
    pub create_synthetic_message: Option<CreateSyntheticMessageCallback>,
    /// Project root.
    pub project_root: String,
    /// Egistry.
    pub registry: Option<Arc<ToolRegistry>>,
    #[cfg(feature = "lsp")]
    pub lsp_registry: Option<Arc<LspClientRegistry>>,
}

impl ToolContext {
    #[must_use]
    /// New.
    pub fn new(session_id: String, message_id: String, directory: String) -> Self {
        Self {
            session_id,
            message_id,
            agent: String::new(),
            call_id: None,
            directory: directory.clone(),
            worktree: directory.clone(),
            abort: CancellationToken::new(),
            extra: HashMap::new(),
            ask: None,
            permission: None,
            ask_question: None,
            switch_agent: None,
            create_subsession: None,
            prompt_subsession: None,
            file_time_assert: None,
            file_time_read: None,
            publish_bus: None,
            update_part: None,
            update_message: None,
            lsp_touch_file: None,
            todo_update: None,
            todo_get: None,
            get_last_model: None,
            create_synthetic_message: None,
            project_root: directory,
            registry: None,
            #[cfg(feature = "lsp")]
            lsp_registry: None,
        }
    }

    #[must_use]
    /// With agent.
    pub fn with_agent(mut self, agent: String) -> Self {
        self.agent = agent;
        self
    }

    #[must_use]
    /// With abort.
    pub fn with_abort(mut self, abort: CancellationToken) -> Self {
        self.abort = abort;
        self
    }

    #[must_use]
    /// With permission.
    pub fn with_permission(mut self, ruleset: opencode_permission::PermissionRuleset) -> Self {
        self.permission = Some(ruleset);
        self
    }

    /// With registry.
    #[must_use]
    pub fn with_registry(mut self, registry: Arc<ToolRegistry>) -> Self {
        self.registry = Some(registry);
        self
    }

    #[cfg(feature = "lsp")]
    pub fn with_lsp_registry(mut self, lsp_registry: Arc<LspClientRegistry>) -> Self {
        self.lsp_registry = Some(lsp_registry);
        self
    }

    /// With ask.
    #[must_use]
    pub fn with_ask<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(PermissionRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.ask = Some(Arc::new(move |req| Box::pin(callback(req))));
        self
    }

    /// Ask permission.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn ask_permission(&self, request: PermissionRequest) -> Result<(), ToolError> {
        if let Some(ref ruleset) = self.permission {
            // A tool that asked nothing (no pattern) is judged on its name alone, which
            // is all bash can offer — its command text is not a path.
            let patterns: Vec<String> = if request.patterns.is_empty() {
                vec!["*".to_string()]
            } else {
                request.patterns.clone()
            };
            for pattern in &patterns {
                let rule = opencode_permission::evaluate(
                    &request.permission,
                    pattern,
                    std::slice::from_ref(ruleset),
                );
                match rule.action {
                    opencode_permission::PermissionAction::Allow => {}
                    opencode_permission::PermissionAction::Ask => {
                        return Err(ToolError::PermissionDenied(format!(
                            "'{}' on '{}' needs approval from the user",
                            request.permission, pattern
                        )))
                    }
                    opencode_permission::PermissionAction::Deny => {
                        return Err(ToolError::PermissionDenied(format!(
                            "'{}' on '{}' is denied by the agent's permission rules",
                            request.permission, pattern
                        )))
                    }
                }
            }
            return Ok(());
        }
        if let Some(ref callback) = self.ask {
            callback(request).await
        } else {
            Ok(())
        }
    }

    /// With ask question.
    #[must_use]
    pub fn with_ask_question<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(Vec<QuestionDef>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Vec<Vec<String>>, ToolError>> + Send + 'static,
    {
        self.ask_question = Some(Arc::new(move |questions| Box::pin(callback(questions))));
        self
    }

    /// With a pre-built question callback.
    #[must_use]
    pub fn with_question_callback(mut self, callback: QuestionCallback) -> Self {
        self.ask_question = Some(callback);
        self
    }

    /// Question.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn question(
        &self,
        questions: Vec<QuestionDef>,
    ) -> Result<Vec<Vec<String>>, ToolError> {
        if let Some(ref callback) = self.ask_question {
            callback(questions).await
        } else {
            Err(ToolError::ExecutionError(
                "Question callback not configured".to_string(),
            ))
        }
    }

    /// With switch agent.
    #[must_use]
    pub fn with_switch_agent<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, Option<String>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.switch_agent = Some(Arc::new(move |agent, model| {
            Box::pin(callback(agent, model))
        }));
        self
    }

    /// Do switch agent.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_switch_agent(
        &self,
        agent: String,
        model: Option<String>,
    ) -> Result<(), ToolError> {
        if let Some(ref callback) = self.switch_agent {
            callback(agent, model).await
        } else {
            Ok(())
        }
    }

    /// With create subsession.
    #[must_use]
    pub fn with_create_subsession<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, Option<String>, Option<String>, Vec<String>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String, ToolError>> + Send + 'static,
    {
        self.create_subsession = Some(Arc::new(move |agent, title, model, disabled_tools| {
            Box::pin(callback(agent, title, model, disabled_tools))
        }));
        self
    }

    /// Do create subsession.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_create_subsession(
        &self,
        agent: String,
        title: Option<String>,
        model: Option<String>,
        disabled_tools: Vec<String>,
    ) -> Result<String, ToolError> {
        if let Some(ref callback) = self.create_subsession {
            callback(agent, title, model, disabled_tools).await
        } else {
            Ok(format!("task_{}_{}", agent, uuid::Uuid::new_v4()))
        }
    }

    /// With prompt subsession.
    #[must_use]
    pub fn with_prompt_subsession<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String, ToolError>> + Send + 'static,
    {
        self.prompt_subsession = Some(Arc::new(move |session_id, prompt| {
            Box::pin(callback(session_id, prompt))
        }));
        self
    }

    /// Do prompt subsession.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_prompt_subsession(
        &self,
        session_id: String,
        prompt: String,
    ) -> Result<String, ToolError> {
        if let Some(ref callback) = self.prompt_subsession {
            callback(session_id, prompt).await
        } else {
            Err(ToolError::ExecutionError(
                "Subsession prompt callback not configured".to_string(),
            ))
        }
    }

    /// With file time assert.
    #[must_use]
    pub fn with_file_time_assert<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.file_time_assert = Some(Arc::new(move |session_id, file_path| {
            Box::pin(callback(session_id, file_path))
        }));
        self
    }

    /// Do file time assert.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_file_time_assert(&self, file_path: String) -> Result<(), ToolError> {
        if let Some(ref callback) = self.file_time_assert {
            callback(self.session_id.clone(), file_path).await
        } else {
            Ok(())
        }
    }

    /// With file time read.
    #[must_use]
    pub fn with_file_time_read<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.file_time_read = Some(Arc::new(move |session_id, file_path| {
            Box::pin(callback(session_id, file_path))
        }));
        self
    }

    /// Do file time read.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_file_time_read(&self, file_path: String) -> Result<(), ToolError> {
        if let Some(ref callback) = self.file_time_read {
            callback(self.session_id.clone(), file_path).await
        } else {
            Ok(())
        }
    }

    /// With publish bus.
    #[must_use]
    pub fn with_publish_bus<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.publish_bus = Some(Arc::new(move |event_type, properties| {
            Box::pin(callback(event_type, properties))
        }));
        self
    }

    /// Do publish bus.
    pub async fn do_publish_bus(&self, event_type: &str, properties: serde_json::Value) {
        if let Some(ref callback) = self.publish_bus {
            callback(event_type.to_string(), properties).await;
        }
    }

    /// With update part.
    #[must_use]
    pub fn with_update_part<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.update_part = Some(Arc::new(move |part| Box::pin(callback(part))));
        self
    }

    /// Do update part.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_update_part(&self, part: serde_json::Value) -> Result<(), ToolError> {
        if let Some(ref callback) = self.update_part {
            callback(part).await
        } else {
            Ok(())
        }
    }

    /// With update message.
    #[must_use]
    pub fn with_update_message<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.update_message = Some(Arc::new(move |msg| Box::pin(callback(msg))));
        self
    }

    /// Do update message.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_update_message(&self, msg: serde_json::Value) -> Result<(), ToolError> {
        if let Some(ref callback) = self.update_message {
            callback(msg).await
        } else {
            Ok(())
        }
    }

    /// With lsp touch file.
    #[must_use]
    pub fn with_lsp_touch_file<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, bool) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.lsp_touch_file = Some(Arc::new(move |file_path, write| {
            Box::pin(callback(file_path, write))
        }));
        self
    }

    /// Do lsp touch file.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_lsp_touch_file(&self, file_path: String, write: bool) -> Result<(), ToolError> {
        if let Some(ref callback) = self.lsp_touch_file {
            callback(file_path, write).await
        } else {
            Ok(())
        }
    }

    /// With todo update.
    #[must_use]
    pub fn with_todo_update<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, Vec<TodoItemData>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.todo_update = Some(Arc::new(move |session_id, todos| {
            Box::pin(callback(session_id, todos))
        }));
        self
    }

    /// Do todo update.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_todo_update(&self, todos: Vec<TodoItemData>) -> Result<(), ToolError> {
        if let Some(ref callback) = self.todo_update {
            return callback(self.session_id.clone(), todos).await;
        }
        fallback_todo_write(&self.session_id, todos);
        Ok(())
    }

    /// With todo get.
    #[must_use]
    pub fn with_todo_get<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Vec<TodoItemData>, ToolError>> + Send + 'static,
    {
        self.todo_get = Some(Arc::new(move |session_id| Box::pin(callback(session_id))));
        self
    }

    /// Do todo get.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_todo_get(&self) -> Result<Vec<TodoItemData>, ToolError> {
        if let Some(ref callback) = self.todo_get {
            return callback(self.session_id.clone()).await;
        }
        Ok(fallback_todo_read(&self.session_id))
    }

    /// With get last model.
    #[must_use]
    pub fn with_get_last_model<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Option<String>, ToolError>> + Send + 'static,
    {
        self.get_last_model = Some(Arc::new(move |session_id| Box::pin(callback(session_id))));
        self
    }

    /// Do get last model.
    pub async fn do_get_last_model(&self) -> Option<String> {
        if let Some(ref callback) = self.get_last_model {
            callback(self.session_id.clone()).await.ok().flatten()
        } else {
            None
        }
    }

    /// With create synthetic message.
    #[must_use]
    pub fn with_create_synthetic_message<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(String, Option<String>, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), ToolError>> + Send + 'static,
    {
        self.create_synthetic_message = Some(Arc::new(move |session_id, agent, text| {
            Box::pin(callback(session_id, agent, text))
        }));
        self
    }

    /// Do create synthetic message.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn do_create_synthetic_message(
        &self,
        agent: Option<String>,
        text: String,
    ) -> Result<(), ToolError> {
        if let Some(ref callback) = self.create_synthetic_message {
            callback(self.session_id.clone(), agent, text).await
        } else {
            Ok(())
        }
    }

    #[must_use]
    /// Is cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.abort.is_cancelled()
    }

    #[must_use]
    /// Is external path.
    pub fn is_external_path(&self, path: &str) -> bool {
        let abs_path = if std::path::Path::new(path).is_absolute() {
            path.to_string()
        } else {
            format!("{}/{}", self.directory, path)
        };
        !abs_path.starts_with(&self.project_root)
    }
}

#[expect(
    clippy::type_complexity,
    reason = "nested type mirrors external JSON/RPC schema"
)]
static FALLBACK_TODO_STORE: std::sync::OnceLock<
    Arc<std::sync::Mutex<HashMap<String, Vec<TodoItemData>>>>,
> = std::sync::OnceLock::new();

type FallbackTodoMap = Arc<std::sync::Mutex<HashMap<String, Vec<TodoItemData>>>>;

fn fallback_todo_store() -> &'static FallbackTodoMap {
    FALLBACK_TODO_STORE.get_or_init(|| Arc::new(std::sync::Mutex::new(HashMap::new())))
}

fn fallback_todo_write(session_id: &str, todos: Vec<TodoItemData>) {
    let Ok(mut guard) = fallback_todo_store().lock() else {
        return;
    };
    if todos.is_empty() {
        guard.remove(session_id);
    } else {
        guard.insert(session_id.to_string(), todos);
    }
}

fn fallback_todo_read(session_id: &str) -> Vec<TodoItemData> {
    let Ok(guard) = fallback_todo_store().lock() else {
        return Vec::new();
    };
    guard.get(session_id).cloned().unwrap_or_default()
}

/// Reads a session's todos from the process-wide store that backs
/// `do_todo_update` when no `with_todo_update` callback is installed.
///
/// Every real dispatch path builds its `ToolContext` without those callbacks,
/// which is why the fallback exists at all: without it `do_todo_update`
/// discarded the list, `do_todo_get` answered empty, and
/// `GET /session/{id}/todo` could only ever return `[]`. Out-of-crate callers
/// read the same store through this function so there is one source of truth
/// rather than a second copy.
#[must_use]
pub fn fallback_todos(session_id: &str) -> Vec<TodoItemData> {
    fallback_todo_read(session_id)
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "Debug representation deliberately omits internal fields"
)]
impl std::fmt::Debug for ToolContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolContext")
            .field("session_id", &self.session_id)
            .field("message_id", &self.message_id)
            .field("agent", &self.agent)
            .field("directory", &self.directory)
            .field("worktree", &self.worktree)
            .finish()
    }
}

#[async_trait]
/// Tool trait.
pub trait Tool: Send + Sync {
    /// Id.
    fn id(&self) -> &str;
    /// Description.
    fn description(&self) -> &str;
    /// Parameters.
    fn parameters(&self) -> serde_json::Value;

    /// Execute.
    async fn execute(
        &self,
        args: serde_json::Value,
        ctx: ToolContext,
    ) -> Result<ToolResult, ToolError>;

    /// Validate.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    fn validate(&self, args: &serde_json::Value) -> Result<(), ToolError> {
        let _ = args;
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
/// Tool error.
pub enum ToolError {
    #[error("Validation error: {0}")]
    /// Validation error variant.
    ValidationError(String),

    #[error("Execution error: {0}")]
    /// Execution error variant.
    ExecutionError(String),

    #[error("Permission denied: {0}")]
    /// Permission denied variant.
    PermissionDenied(String),

    #[error("Question rejected: {0}")]
    /// Question rejected variant.
    QuestionRejected(String),

    #[error("File not found: {0}")]
    /// File not found variant.
    FileNotFound(String),

    #[error("Timeout: {0}")]
    /// Timeout variant.
    Timeout(String),

    #[error("Binary file: {0}")]
    /// Binary file variant.
    BinaryFile(String),

    #[error("Invalid arguments: {0}")]
    /// Invalid arguments variant.
    InvalidArguments(String),

    #[error("Cancelled")]
    /// Cancelled variant.
    Cancelled,
}

impl ToolError {
    /// With suggestions.
    pub fn with_suggestions(msg: impl Into<String>, suggestions: &[String]) -> Self {
        let msg = msg.into();
        if suggestions.is_empty() {
            Self::FileNotFound(msg)
        } else {
            Self::FileNotFound(format!(
                "{}\n\nDid you mean one of these?\n{}",
                msg,
                suggestions.join("\n")
            ))
        }
    }
}

#[cfg(test)]
mod fallback_todo_tests {
    use super::*;

    fn ctx(session_id: &str) -> ToolContext {
        ToolContext::new(
            session_id.to_string(),
            "message-1".to_string(),
            ".".to_string(),
        )
    }

    fn item(content: &str, status: &str) -> TodoItemData {
        TodoItemData {
            content: content.to_string(),
            status: status.to_string(),
            priority: "medium".to_string(),
        }
    }

    /// A dispatch-shaped `ToolContext` installs no todo callbacks, so before the
    /// fallback this was a silent no-op and read back empty.
    #[tokio::test]
    async fn write_then_read_round_trips_without_callbacks() {
        let id = format!("roundtrip-{}", uuid::Uuid::new_v4());
        let c = ctx(&id);

        c.do_todo_update(vec![item("first", "pending"), item("second", "completed")])
            .await
            .expect("update must succeed");

        let read = c.do_todo_get().await.expect("get must succeed");
        assert_eq!(read.len(), 2, "expected both items, got {read:?}");
        assert_eq!(read[0].content, "first");
        assert_eq!(read[1].status, "completed");
    }

    /// The out-of-crate accessor must observe the same data as `do_todo_get`, or
    /// the HTTP route would need a second store.
    #[tokio::test]
    async fn fallback_todos_sees_what_do_todo_update_wrote() {
        let id = format!("shared-{}", uuid::Uuid::new_v4());
        ctx(&id)
            .do_todo_update(vec![item("visible", "in_progress")])
            .await
            .expect("update must succeed");

        let via_accessor = fallback_todos(&id);
        assert_eq!(via_accessor.len(), 1);
        assert_eq!(via_accessor[0].content, "visible");
        assert_eq!(via_accessor[0].status, "in_progress");
    }

    #[tokio::test]
    async fn empty_write_clears_and_sessions_stay_isolated() {
        let a = format!("iso-a-{}", uuid::Uuid::new_v4());
        let b = format!("iso-b-{}", uuid::Uuid::new_v4());

        ctx(&a)
            .do_todo_update(vec![item("mine", "pending")])
            .await
            .expect("update must succeed");

        assert!(
            ctx(&b).do_todo_get().await.expect("get").is_empty(),
            "an untouched session must read empty"
        );
        assert!(
            fallback_todos(&format!("unknown-{}", uuid::Uuid::new_v4())).is_empty(),
            "an unknown session must read empty rather than fail"
        );

        ctx(&a).do_todo_update(Vec::new()).await.expect("clear");
        assert!(
            ctx(&a).do_todo_get().await.expect("get").is_empty(),
            "an empty write must clear the list"
        );
    }

    /// An installed callback must still win over the fallback, so this change
    /// does not hijack a host that deliberately owns its own store.
    #[tokio::test]
    async fn installed_callback_takes_precedence_over_the_fallback() {
        let id = format!("callback-{}", uuid::Uuid::new_v4());
        let c = ctx(&id).with_todo_update(|_session_id, _todos| async move { Ok(()) });
        c.do_todo_update(vec![item("routed", "pending")])
            .await
            .expect("update must succeed");
        assert!(
            fallback_todos(&id).is_empty(),
            "the callback path must not also write the fallback store"
        );
    }
}
