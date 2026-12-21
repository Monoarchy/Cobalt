//! Drives one `opencode run` turn through the real session engine.
//!
//! The CLI used to call `AgentExecutor::execute_streaming`, which is a single provider call that
//! never executes a tool: the run printed `[Calling tool: …]` and exited. The TUI looked fine
//! because it never exits at all. Driving `SessionPrompt` instead gives `run` the same loop the
//! server uses — tools run, awaited subagents complete, pending subtasks drain — and returns only
//! once the turn is genuinely over.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::{Arc, Mutex};

use opencode_provider::message::ToolDefinition;
use opencode_provider::Provider;
use opencode_session::prompt::{AgentParams, PromptInput};
use opencode_session::session::Session;
use opencode_session::{PartType, SessionPrompt};

#[derive(Default)]
struct TranscriptTracker {
    text_offsets: HashMap<(String, String), usize>,
    emitted_parts: HashSet<(String, String)>,
    tool_names: HashMap<String, String>,
    part_status: HashMap<(String, String), String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Turn outcome.
pub enum TurnOutcome {
    /// Completed variant.
    Completed,
    /// The engine hit `MAX_STEPS` and returned `Ok(())` without telling anyone. The only way to
    /// notice is a tool call that was asked for but never answered, so that is what we look for.
    MaxStepsTruncated,
    /// Failed variant.
    Failed(String),
}

/// Run session driver.
pub struct RunSessionDriver {
    prompt: SessionPrompt,
    /// Session.
    pub session: Session,
    provider: Arc<dyn Provider>,
    provider_id: String,
    model_id: String,
    system_prompt: Option<String>,
    tools: Vec<ToolDefinition>,
    agent_params: AgentParams,
    sink: Arc<Mutex<Box<dyn Write + Send>>>,
    tracker: Arc<Mutex<TranscriptTracker>>,
    json_events: bool,
    agent_name: Option<String>,
    permission: Option<opencode_permission::PermissionRuleset>,
    variant: Option<String>,
}

impl RunSessionDriver {
    /// New.
    pub async fn new(
        provider: Arc<dyn Provider>,
        session: Session,
        system_prompt: Option<String>,
        agent_params: AgentParams,
    ) -> Self {
        Self::with_model(
            provider,
            session,
            system_prompt,
            agent_params,
            String::new(),
            String::new(),
        )
        .await
    }

    /// Without a model the session engine falls back to the literal string `default`, which every
    /// provider rejects — so `run` must carry the model the user asked for.
    pub async fn with_model(
        provider: Arc<dyn Provider>,
        session: Session,
        system_prompt: Option<String>,
        agent_params: AgentParams,
        provider_id: String,
        model_id: String,
    ) -> Self {
        Self {
            prompt: SessionPrompt::new(Arc::new(tokio::sync::RwLock::new(
                opencode_session::SessionStateManager::new(),
            ))),
            session,
            provider,
            provider_id,
            model_id,
            system_prompt,
            tools: opencode_session::default_tool_definitions().await,
            agent_params,
            sink: Arc::new(Mutex::new(Box::new(std::io::stdout()))),
            tracker: Arc::new(Mutex::new(TranscriptTracker::default())),
            json_events: false,
            agent_name: None,
            permission: None,
            variant: None,
        }
    }

    /// Installs a callback that lets tools (question / plan mode) ask the user for input.
    #[must_use]
    pub fn with_question_callback(mut self, callback: opencode_tool::QuestionCallback) -> Self {
        self.prompt.set_question_callback(callback);
        self
    }

    /// Applies the active agent's system prompt, sampling params, and permission ruleset.
    pub fn configure_agent(
        &mut self,
        agent_name: Option<String>,
        system_prompt: Option<String>,
        agent_params: AgentParams,
        permission: Option<opencode_permission::PermissionRuleset>,
    ) {
        self.agent_name = agent_name;
        self.system_prompt = system_prompt;
        self.agent_params = agent_params;
        self.permission = permission;
    }

    /// Sets the per-turn reasoning effort / model variant (None clears it).
    pub fn set_variant(&mut self, variant: Option<String>) {
        self.variant = variant;
    }

    /// Current reasoning effort / model variant.
    #[must_use]
    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }

    fn reset_tracker(&self) {
        if let Ok(mut state) = self.tracker.lock() {
            *state = TranscriptTracker::default();
        }
    }

    /// Removes the last user turn (user message + following assistant messages) and
    /// returns the restored prompt text, if any.
    pub fn undo_last_turn(&mut self) -> Option<String> {
        let idx = self
            .session
            .messages
            .iter()
            .rposition(|m| m.role == opencode_session::MessageRole::User)?;
        let restored = self.session.messages[idx]
            .parts
            .iter()
            .find_map(|p| match &p.part_type {
                PartType::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .unwrap_or_default();
        self.session.messages.truncate(idx);
        self.reset_tracker();
        Some(restored)
    }

    /// Collapses prior history into a single compaction checkpoint so the next turn
    /// starts from the summary instead of the full transcript.
    pub fn compact_session(&mut self) -> String {
        let mut lines: Vec<String> = Vec::new();
        for msg in self
            .session
            .messages
            .iter()
            .rev()
            .take(24)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            for part in &msg.parts {
                match &part.part_type {
                    PartType::Text { text, .. } if !text.trim().is_empty() => {
                        let role = match msg.role {
                            opencode_session::MessageRole::User => "User",
                            opencode_session::MessageRole::Assistant => "Assistant",
                            _ => "Context",
                        };
                        lines.push(format!("{role}: {}", text.trim()));
                    }
                    PartType::ToolResult { content, .. } if !content.trim().is_empty() => {
                        lines.push(format!("Tool: {}", content.trim()));
                    }
                    _ => {}
                }
            }
        }
        let joined = lines.join("\n");
        let truncated: String = joined.chars().take(4000).collect();
        let summary =
            format!("[Context Compaction Triggered]\nRecent conversation summary:\n{truncated}");
        let mut msg = opencode_session::SessionMessage::assistant(self.session.id.clone());
        msg.parts.push(opencode_session::MessagePart {
            id: format!(
                "prt_{}",
                chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
            ),
            part_type: PartType::Compaction {
                summary: summary.clone(),
            },
            created_at: chrono::Utc::now(),
            message_id: None,
        });
        self.session.messages.push(msg);
        self.session.time.compacting = Some(chrono::Utc::now().timestamp_millis());
        self.session.touch();
        self.reset_tracker();
        summary
    }

    /// Number of messages currently held in the session.
    #[must_use]
    pub const fn message_count(&self) -> usize {
        self.session.messages.len()
    }

    /// Redirects transcript output, so a test can assert on what a user would see.
    #[must_use]
    pub fn with_sink(mut self, sink: Box<dyn Write + Send>) -> Self {
        self.sink = Arc::new(Mutex::new(sink));
        self
    }

    /// Emits newline-delimited JSON events for reasoning, text, tool calls, tool results,
    /// patches, subtasks, agents, retries, and compaction as they stream.
    #[must_use]
    pub const fn with_json_events(mut self, enabled: bool) -> Self {
        self.json_events = enabled;
        self
    }

    /// Replaces the active session and resets transcript tracking (used by persistent worker resets).
    pub fn reset_session(&mut self, session: Session) {
        self.session = session;
        if let Ok(mut state) = self.tracker.lock() {
            *state = TranscriptTracker::default();
        }
    }

    /// Replaces the toolset. Only the definitions are swapped; the driver keeps driving the real
    /// session loop, which is what these tests exist to pin.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Un turn.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn run_turn(&mut self, text: &str) -> anyhow::Result<TurnOutcome> {
        let model = if self.model_id.is_empty() {
            None
        } else {
            Some(opencode_session::prompt::ModelRef {
                provider_id: self.provider_id.clone(),
                model_id: self.model_id.clone(),
            })
        };

        // SessionPrompt reads reasoning effort / agent metadata from the session, matching
        // the HTTP server path (which sets these before starting a turn).
        if let Some(ref variant) = self.variant {
            self.session
                .metadata
                .insert("model_variant".to_string(), serde_json::json!(variant));
        } else {
            self.session.metadata.remove("model_variant");
        }
        if !self.provider_id.is_empty() {
            self.session.metadata.insert(
                "model_provider".to_string(),
                serde_json::json!(&self.provider_id),
            );
        }
        if !self.model_id.is_empty() {
            self.session
                .metadata
                .insert("model_id".to_string(), serde_json::json!(&self.model_id));
        }
        if let Some(ref agent) = self.agent_name {
            self.session
                .metadata
                .insert("agent".to_string(), serde_json::json!(agent));
        }

        let input = PromptInput {
            session_id: self.session.id.clone(),
            message_id: None,
            model,
            agent: self.agent_name.clone(),
            no_reply: false,
            system: None,
            variant: self.variant.clone(),
            parts: vec![opencode_session::PartInput::Text {
                text: text.to_string(),
            }],
            tools: None,
            permission: self.permission.clone(),
        };

        let hook = self.transcript_hook();
        match self
            .prompt
            .prompt_with_update_hook(
                input,
                &mut self.session,
                self.provider.clone(),
                self.system_prompt.clone(),
                self.tools.clone(),
                self.agent_params.clone(),
                Some(hook),
            )
            .await
        {
            Ok(()) => Ok(classify(&self.session)),
            Err(e) => Ok(TurnOutcome::Failed(e.to_string())),
        }
    }

    /// Prints only what has not been printed yet. The hook runs on the engine task, so it must
    /// not await.
    #[expect(
        clippy::string_slice,
        reason = "boundaries validated with is_char_boundary before slicing"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive transcript diff emitter for text, reasoning, tools, and patches"
    )]
    fn transcript_hook(&self) -> opencode_session::prompt::SessionUpdateHook {
        let tracker = self.tracker.clone();
        let sink = self.sink.clone();
        let json_events = self.json_events;
        Arc::new(move |session: &Session| {
            let mut out = String::new();
            let mut state = tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            for msg in &session.messages {
                if msg.role != opencode_session::MessageRole::Assistant {
                    continue;
                }
                for part in &msg.parts {
                    let key = (msg.id.clone(), part.id.clone());
                    if !json_events {
                        if let PartType::Text { text, .. } = &part.part_type {
                            let prev = state.text_offsets.get(&key).copied().unwrap_or(0);
                            if text.len() > prev && text.is_char_boundary(prev) {
                                out.push_str(&text[prev..]);
                                state.text_offsets.insert(key, text.len());
                            }
                        }
                        continue;
                    }

                    match &part.part_type {
                        PartType::Reasoning { text } => {
                            let prev = state.text_offsets.get(&key).copied().unwrap_or(0);
                            if text.len() > prev && text.is_char_boundary(prev) {
                                let delta = &text[prev..];
                                state.text_offsets.insert(key, text.len());
                                let ev = serde_json::json!({
                                    "type": "reasoning_delta",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "delta": delta,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Text { text, .. } => {
                            let prev = state.text_offsets.get(&key).copied().unwrap_or(0);
                            if text.len() > prev && text.is_char_boundary(prev) {
                                let delta = &text[prev..];
                                state.text_offsets.insert(key, text.len());
                                let ev = serde_json::json!({
                                    "type": "text_delta",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "delta": delta,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::ToolCall { id, name, input } => {
                            state.tool_names.insert(id.clone(), name.clone());
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "tool_call",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "id": id,
                                    "name": name,
                                    "input": input,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::ToolResult {
                            tool_call_id,
                            content,
                            is_error,
                        } => {
                            if state.emitted_parts.insert(key) {
                                let tool_name = state
                                    .tool_names
                                    .get(tool_call_id)
                                    .cloned()
                                    .unwrap_or_default();
                                let ev = serde_json::json!({
                                    "type": "tool_result",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "tool_call_id": tool_call_id,
                                    "name": tool_name,
                                    "content": content,
                                    "is_error": is_error,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Patch {
                            filepath,
                            old_string,
                            new_string,
                        } => {
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "patch",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "filepath": filepath,
                                    "old_string": old_string,
                                    "new_string": new_string,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Subtask {
                            id,
                            description,
                            status,
                        } => {
                            if state.part_status.get(&key).map(String::as_str)
                                != Some(status.as_str())
                            {
                                state.part_status.insert(key, status.clone());
                                let ev = serde_json::json!({
                                    "type": "subtask",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "id": id,
                                    "description": description,
                                    "status": status,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Agent { name, status } => {
                            if state.part_status.get(&key).map(String::as_str)
                                != Some(status.as_str())
                            {
                                state.part_status.insert(key, status.clone());
                                let ev = serde_json::json!({
                                    "type": "agent",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "name": name,
                                    "status": status,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Retry { count, reason } => {
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "retry",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "count": count,
                                    "reason": reason,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::Compaction { summary } => {
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "compaction",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "summary": summary,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::StepStart { id, name } => {
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "step_start",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "id": id,
                                    "name": name,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::StepFinish { id, output } => {
                            if state.emitted_parts.insert(key) {
                                let ev = serde_json::json!({
                                    "type": "step_finish",
                                    "message_id": msg.id,
                                    "part_id": part.id,
                                    "id": id,
                                    "output": output,
                                });
                                out.push_str(&ev.to_string());
                                out.push('\n');
                            }
                        }
                        PartType::File { .. } | PartType::Snapshot { .. } => {}
                    }
                }
            }
            drop(state);

            if !out.is_empty() {
                if let Ok(mut w) = sink.lock() {
                    let _unused = w.write_all(out.as_bytes());
                    let _unused = w.flush();
                }
            }
        })
    }
}

/// Mirrors `MAX_STEPS` in `opencode-session::prompt`. When that ceiling is hit the engine logs
/// and breaks with `Ok(())`, indistinguishable from a clean finish — the only observable
/// difference is that every assistant message asked for another tool.
const ENGINE_MAX_STEPS: usize = 100;

/// A turn is truncated when it kept asking for tools right up to the engine's step ceiling.
fn classify(session: &Session) -> TurnOutcome {
    let tool_requests = session
        .messages
        .iter()
        .filter(|m| m.role == opencode_session::MessageRole::Assistant)
        .filter(|m| {
            m.parts
                .iter()
                .any(|p| matches!(p.part_type, PartType::ToolCall { .. }))
        })
        .count();

    if tool_requests >= ENGINE_MAX_STEPS {
        TurnOutcome::MaxStepsTruncated
    } else {
        TurnOutcome::Completed
    }
}

impl std::fmt::Debug for RunSessionDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunSessionDriver").finish_non_exhaustive()
    }
}
