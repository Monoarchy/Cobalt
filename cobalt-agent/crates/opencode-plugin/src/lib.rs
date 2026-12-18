//! Opencode plugin crate.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::RwLock;

pub mod subprocess;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// Hook output.
pub struct HookOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Payload.
    pub payload: Option<serde_json::Value>,
}

impl HookOutput {
    #[must_use]
    /// With payload.
    pub const fn with_payload(payload: serde_json::Value) -> Self {
        Self {
            payload: Some(payload),
        }
    }
}

impl From<()> for HookOutput {
    fn from((): ()) -> Self {
        Self::default()
    }
}

impl From<serde_json::Value> for HookOutput {
    fn from(payload: serde_json::Value) -> Self {
        Self::with_payload(payload)
    }
}

/// Hook result type alias.
pub type HookResult = Result<HookOutput, HookError>;

/// Hook handler type alias.
pub type HookHandler =
    Box<dyn Fn(HookContext) -> Pin<Box<dyn Future<Output = HookResult> + Send>> + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
/// Hook event.
pub enum HookEvent {
    // Original events
    /// Config loaded variant.
    ConfigLoaded,
    /// Session start variant.
    SessionStart,
    /// Session end variant.
    SessionEnd,
    /// Tool call variant.
    ToolCall,
    /// Tool result variant.
    ToolResult,
    /// Message sent variant.
    MessageSent,
    /// Message received variant.
    MessageReceived,
    /// Error variant.
    Error,
    /// File change variant.
    FileChange,
    /// Provider change variant.
    ProviderChange,

    // Tool lifecycle hooks (matches TS "tool.execute.before" / "tool.execute.after")
    /// Tool execute before variant.
    ToolExecuteBefore,
    /// Tool execute after variant.
    ToolExecuteAfter,

    // Tool definition transform (matches TS "tool.definition")
    /// Tool definition variant.
    ToolDefinition,

    // Chat / LLM hooks
    /// Chat system transform variant.
    ChatSystemTransform,
    /// Chat messages transform variant.
    ChatMessagesTransform,
    /// Chat params variant.
    ChatParams,
    /// Chat headers variant.
    ChatHeaders,
    /// Chat message variant.
    ChatMessage,

    // Session compaction (matches TS "experimental.session.compacting")
    /// Session compacting variant.
    SessionCompacting,

    // Text completion (matches TS "experimental.text.complete")
    /// Text complete variant.
    TextComplete,

    // Shell environment (matches TS "shell.env")
    /// Shell env variant.
    ShellEnv,

    // Command execution (matches TS "command.execute.before")
    /// Command execute before variant.
    CommandExecuteBefore,

    // Permission (matches TS "permission.ask")
    /// Permission ask variant.
    PermissionAsk,

    /// Plugin event notification (matches TS `event`).
    ///
    /// Deliberately a unit variant: `HookEvent` derives `Eq`/`Hash`, which a
    /// `serde_json::Value` cannot satisfy. The event object itself travels in
    /// `HookContext::data` under the `event` key, which is what omo reads as
    /// `input.event.type` / `input.event.properties`.
    PluginEvent,
}

#[derive(Debug, Clone)]
/// Hook context.
pub struct HookContext {
    /// Event.
    pub event: HookEvent,
    /// Data.
    pub data: HashMap<String, serde_json::Value>,
    /// Session id.
    pub session_id: Option<String>,
    /// Timestamp.
    pub timestamp: DateTime<Utc>,
}

impl HookContext {
    #[must_use]
    /// New.
    pub fn new(event: HookEvent) -> Self {
        Self {
            event,
            data: HashMap::new(),
            session_id: None,
            timestamp: Utc::now(),
        }
    }

    #[must_use]
    /// With data.
    pub fn with_data(mut self, key: &str, value: serde_json::Value) -> Self {
        self.data.insert(key.to_string(), value);
        self
    }

    #[must_use]
    /// With session.
    pub fn with_session(mut self, session_id: &str) -> Self {
        self.session_id = Some(session_id.to_string());
        self
    }

    #[must_use]
    /// Get.
    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.data.get(key)
    }
}

#[derive(Debug, thiserror::Error)]
/// Hook error.
pub enum HookError {
    #[error("Hook execution failed: {0}")]
    /// Execution error variant.
    ExecutionError(String),

    #[error("Hook not found: {0}")]
    /// Not found variant.
    NotFound(String),

    #[error("Hook timeout")]
    /// Timeout variant.
    Timeout,
}

/// Hook.
pub struct Hook {
    /// Name.
    pub name: String,
    /// Event.
    pub event: HookEvent,
    /// Handler.
    pub handler: HookHandler,
    /// Priority.
    pub priority: i32,
    /// Enabled.
    pub enabled: bool,
}

impl Hook {
    /// New.
    pub fn new<F, Fut, R>(name: &str, event: HookEvent, handler: F) -> Self
    where
        F: Fn(HookContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<R, HookError>> + Send + 'static,
        R: Into<HookOutput> + Send + 'static,
    {
        Self {
            name: name.to_string(),
            event,
            handler: Box::new(move |ctx| {
                let future = handler(ctx);
                Box::pin(async move { future.await.map(Into::into) })
            }),
            priority: 0,
            enabled: true,
        }
    }

    #[must_use]
    /// With priority.
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    #[must_use]
    /// Enabled.
    pub const fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Plugin system.
#[derive(Debug)]
pub struct PluginSystem {
    hooks: RwLock<HashMap<HookEvent, Vec<Arc<Hook>>>>,
}

impl PluginSystem {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            hooks: RwLock::new(HashMap::new()),
        }
    }

    /// Egister.
    pub async fn register(&self, hook: Hook) {
        let mut hooks = self.hooks.write().await;
        let entry = hooks.entry(hook.event.clone()).or_insert_with(Vec::new);
        entry.push(Arc::new(hook));
        entry.sort_by_key(|a| std::cmp::Reverse(a.priority));
        drop(hooks);
    }

    /// Trigger.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is bounded by domain constraints; cast is intentional"
    )]
    pub async fn trigger(&self, context: HookContext) -> Vec<HookResult> {
        // Clone the handler list and DROP the guard before awaiting any of them.
        //
        // Holding a read guard across `.await` is the deadlock this replaced: the lock is
        // write-preferring, so one `register()` (a write) queues behind an in-flight
        // handler and every LATER trigger — including the one the turn needs to reach the
        // provider — blocks behind that writer forever. A stalled subprocess handler made
        // that permanent instead of rare.
        let hook_list: Vec<Arc<Hook>> = {
            let hooks = self.hooks.read().await;
            hooks
                .get(&context.event)
                .map_or_default(|list| list.iter().filter(|hook| hook.enabled).cloned().collect())
        };

        let mut results = Vec::new();
        for hook in hook_list {
            tracing::debug!(hook = %hook.name, event = ?context.event, "plugin hook handler start");
            let started = std::time::Instant::now();
            let result = (hook.handler)(context.clone()).await;
            let elapsed = started.elapsed();
            if elapsed > std::time::Duration::from_secs(5) {
                tracing::warn!(
                    hook = %hook.name,
                    event = ?context.event,
                    elapsed_ms = elapsed.as_millis() as u64,
                    "plugin hook handler was slow"
                );
            } else {
                tracing::debug!(
                    hook = %hook.name,
                    event = ?context.event,
                    elapsed_ms = elapsed.as_millis() as u64,
                    "plugin hook handler done"
                );
            }
            results.push(result);
        }

        results
    }

    /// Emove.
    pub async fn remove(&self, event: &HookEvent, name: &str) -> bool {
        let mut hooks = self.hooks.write().await;
        if let Some(hook_list) = hooks.get_mut(event) {
            let initial_len = hook_list.len();
            hook_list.retain(|h| h.name != name);
            return hook_list.len() < initial_len;
        }
        drop(hooks);
        false
    }

    /// List.
    pub async fn list(&self) -> Vec<(HookEvent, String, bool)> {
        let hooks = self.hooks.read().await;
        let mut result = Vec::new();

        for (event, hook_list) in hooks.iter() {
            for hook in hook_list {
                result.push((event.clone(), hook.name.clone(), hook.enabled));
            }
        }
        drop(hooks);

        result
    }
}

impl Default for PluginSystem {
    fn default() -> Self {
        Self::new()
    }
}

/// Plugin trait.
pub trait Plugin: Send + Sync {
    /// Name.
    fn name(&self) -> &str;
    /// Version.
    fn version(&self) -> &str;
    /// Egister hooks.
    fn register_hooks(
        &self,
        system: &PluginSystem,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>>;
}

/// Plugin registry.
pub struct PluginRegistry {
    plugins: RwLock<Vec<Arc<dyn Plugin>>>,
    hook_system: Arc<PluginSystem>,
}

impl PluginRegistry {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            plugins: RwLock::new(Vec::new()),
            hook_system: Arc::new(PluginSystem::new()),
        }
    }

    /// Egister.
    pub async fn register(&self, plugin: Arc<dyn Plugin>) {
        plugin.register_hooks(&self.hook_system).await;
        let mut plugins = self.plugins.write().await;
        plugins.push(plugin);
    }

    /// Hook system.
    pub fn hook_system(&self) -> Arc<PluginSystem> {
        self.hook_system.clone()
    }

    /// List.
    pub async fn list(&self) -> Vec<(String, String)> {
        let plugins = self.plugins.read().await;
        plugins
            .iter()
            .map(|p| (p.name().to_string(), p.version().to_string()))
            .collect()
    }
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Global Plugin System
// ============================================================================

static GLOBAL_PLUGIN_SYSTEM: std::sync::OnceLock<Arc<PluginSystem>> = std::sync::OnceLock::new();

/// Initialize the global plugin system. Call once at startup.
#[expect(
    clippy::needless_pass_by_value,
    reason = "signature keeps caller ergonomics and mirrors owned API"
)]
pub fn init_global(system: Arc<PluginSystem>) {
    let existing = GLOBAL_PLUGIN_SYSTEM.get_or_init(|| Arc::clone(&system));
    if !Arc::ptr_eq(existing, &system) {
        tracing::debug!("global plugin system already initialized; ignoring duplicate init");
    }
}

/// Get the global plugin system, creating a default one if not initialized.
pub fn global() -> Arc<PluginSystem> {
    GLOBAL_PLUGIN_SYSTEM
        .get_or_init(|| Arc::new(PluginSystem::new()))
        .clone()
}

/// Convenience: trigger a hook event on the global plugin system.
/// Errors from individual hooks are logged but do not propagate.
pub async fn trigger(context: HookContext) {
    let system = global();
    let results = system.trigger(context).await;
    for result in results {
        if let Err(e) = result {
            tracing::warn!("Plugin hook error: {}", e);
        }
    }
}

/// Convenience: trigger a hook event and collect successful outputs.
/// Errors from individual hooks are logged but do not propagate.
pub async fn trigger_collect(context: HookContext) -> Vec<HookOutput> {
    let system = global();
    let results = system.trigger(context).await;
    let mut outputs = Vec::new();
    for result in results {
        match result {
            Ok(output) => outputs.push(output),
            Err(e) => tracing::warn!("Plugin hook error: {}", e),
        }
    }
    outputs
}

/// Convenience: build a `HookContext` and trigger it on the global system.
pub async fn trigger_event(event: HookEvent) {
    trigger(HookContext::new(event)).await;
}

/// Convenience: build a `HookContext` with session and trigger it.
pub async fn trigger_session_event(event: HookEvent, session_id: &str) {
    trigger(HookContext::new(event).with_session(session_id)).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn hook_new_supports_unit_result() {
        let system = PluginSystem::new();
        system
            .register(Hook::new("unit", HookEvent::SessionStart, |_ctx| async {
                Ok(())
            }))
            .await;

        let result = system
            .trigger(HookContext::new(HookEvent::SessionStart))
            .await;
        assert_eq!(result.len(), 1);
        assert!(result[0].as_ref().unwrap().payload.is_none());
    }

    #[tokio::test]
    async fn hook_new_supports_payload_result() {
        let system = PluginSystem::new();
        system
            .register(Hook::new(
                "payload",
                HookEvent::SessionCompacting,
                |_ctx| async {
                    Ok(serde_json::json!({
                        "prompt": "override",
                        "context": ["ctx1"]
                    }))
                },
            ))
            .await;

        let result = system
            .trigger(HookContext::new(HookEvent::SessionCompacting))
            .await;
        assert_eq!(result.len(), 1);
        let payload = result[0]
            .as_ref()
            .unwrap()
            .payload
            .as_ref()
            .expect("payload should be present");
        assert_eq!(
            payload.get("prompt").and_then(|v| v.as_str()),
            Some("override")
        );
    }
}

/// Tools contributed by loaded TS/JS plugins.
///
/// `create_default_registry()` in `opencode-tool` rebuilds a fresh registry on every
/// prompt, so tools cannot be injected into one long-lived registry. They are recorded
/// here at load time and re-registered into each freshly built registry instead.
pub mod plugin_tools {
    use std::sync::{Arc, OnceLock};
    use tokio::sync::RwLock;

    use crate::subprocess::client::PluginSubprocess;

    #[derive(Clone)]
    /// Loaded plugin tool.
    #[derive(Debug)]
    pub struct LoadedPluginTool {
        /// Name.
        pub name: String,
        /// Description.
        pub description: String,
        /// Parameters.
        pub parameters: serde_json::Value,
        /// Client.
        pub client: Arc<PluginSubprocess>,
    }

    static REGISTRY: OnceLock<RwLock<Vec<LoadedPluginTool>>> = OnceLock::new();

    fn registry() -> &'static RwLock<Vec<LoadedPluginTool>> {
        REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
    }

    /// Record every tool a freshly initialized plugin contributed.
    pub async fn register(client: Arc<PluginSubprocess>) {
        let contributed: Vec<(String, serde_json::Value)> = client
            .tools()
            .iter()
            .map(|(name, def)| (name.clone(), def.clone()))
            .collect();

        if contributed.is_empty() {
            tracing::debug!(
                plugin = client.name(),
                "plugin contributed no tools (tools map empty)"
            );
            return;
        }

        let mut entries = registry().write().await;
        for (name, def) in contributed {
            if entries.iter().any(|e| e.name == name) {
                continue;
            }
            entries.push(LoadedPluginTool {
                description: def
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string(),
                parameters: def
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}})),
                name,
                client: Arc::clone(&client),
            });
        }
    }

    /// List.
    pub async fn list() -> Vec<LoadedPluginTool> {
        registry().read().await.clone()
    }
}

impl std::fmt::Debug for Hook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hook").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistry").finish_non_exhaustive()
    }
}
