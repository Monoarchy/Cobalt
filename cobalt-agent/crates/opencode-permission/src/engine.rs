use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use opencode_plugin::{HookContext, HookEvent};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Permission info.
pub struct PermissionInfo {
    /// Id.
    pub id: String,
    /// Permission type.
    pub permission_type: String,
    /// Pattern.
    pub pattern: Option<Pattern>,
    /// Session id.
    pub session_id: String,
    /// Message id.
    pub message_id: String,
    /// Call id.
    pub call_id: Option<String>,
    /// Message.
    pub message: String,
    /// Metadata.
    pub metadata: HashMap<String, serde_json::Value>,
    /// Time.
    pub time: TimeInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Time info.
pub struct TimeInfo {
    /// Created.
    pub created: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
/// Pattern.
pub enum Pattern {
    /// Single variant.
    Single(String),
    /// Multiple variant.
    Multiple(Vec<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Response.
pub enum Response {
    /// Once variant.
    Once,
    /// Always variant.
    Always,
    /// Reject variant.
    Reject,
}

#[derive(Debug, Clone)]
/// Pending permission.
pub struct PendingPermission {
    /// Info.
    pub info: PermissionInfo,
}

#[derive(Debug)]
/// Permission engine.
pub struct PermissionEngine {
    pending: HashMap<String, HashMap<String, PendingPermission>>,
    approved: HashMap<String, HashMap<String, bool>>,
}

impl PermissionEngine {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            pending: HashMap::new(),
            approved: HashMap::new(),
        }
    }

    #[must_use]
    /// Pending.
    pub const fn pending(&self) -> &HashMap<String, HashMap<String, PendingPermission>> {
        &self.pending
    }

    #[must_use]
    /// List.
    pub fn list(&self) -> Vec<&PermissionInfo> {
        let mut result: Vec<&PermissionInfo> = Vec::new();
        for items in self.pending.values() {
            for item in items.values() {
                result.push(&item.info);
            }
        }
        result.sort_by(|a, b| a.id.cmp(&b.id));
        result
    }

    fn to_keys(pattern: Option<&Pattern>, permission_type: &str) -> Vec<String> {
        match pattern {
            None => vec![permission_type.to_string()],
            Some(Pattern::Single(s)) => vec![s.clone()],
            Some(Pattern::Multiple(v)) => v.clone(),
        }
    }

    fn covered(keys: &[String], approved: &HashMap<String, bool>) -> bool {
        let patterns: Vec<&String> = approved.keys().collect();
        keys.iter()
            .all(|k| patterns.iter().any(|p| wildcard_match(k, p)))
    }

    #[must_use]
    /// Is approved.
    pub fn is_approved(
        &self,
        session_id: &str,
        pattern: Option<&Pattern>,
        permission_type: &str,
    ) -> bool {
        let empty = HashMap::new();
        let approved_for_session = self.approved.get(session_id).unwrap_or(&empty);
        let keys = Self::to_keys(pattern, permission_type);
        Self::covered(&keys, approved_for_session)
    }

    /// Ask.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn ask(&mut self, info: PermissionInfo) -> Result<(), PermissionError> {
        let session_id = info.session_id.clone();
        let permission_id = info.id.clone();

        if self.is_approved(&session_id, info.pattern.as_ref(), &info.permission_type) {
            return Ok(());
        }

        // Plugin hook: permission.ask — plugins may decide "ask" | "deny" | "allow".
        let mut hook_ctx = HookContext::new(HookEvent::PermissionAsk)
            .with_session(&session_id)
            .with_data("permission_type", serde_json::json!(&info.permission_type))
            .with_data("permission_id", serde_json::json!(&permission_id))
            .with_data("permission", serde_json::json!(&info))
            .with_data("status", serde_json::json!("ask"));
        if let Some(call_id) = &info.call_id {
            hook_ctx = hook_ctx.with_data("call_id", serde_json::json!(call_id));
        }

        let mut status = "ask".to_string();
        let hook_outputs = opencode_plugin::trigger_collect(hook_ctx).await;
        for output in hook_outputs {
            let Some(payload) = output.payload.as_ref() else {
                continue;
            };
            if let Some(next_status) = extract_permission_status(payload) {
                status = next_status;
            }
        }

        match status.as_str() {
            "allow" => return Ok(()),
            "deny" => {
                return Err(PermissionError::Rejected {
                    session_id: session_id.clone(),
                    permission_id: permission_id.clone(),
                    tool_call_id: info.call_id.clone(),
                });
            }
            _ => {}
        }

        self.pending
            .entry(session_id.clone())
            .or_default()
            .insert(permission_id, PendingPermission { info });

        Ok(())
    }

    /// Espond.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub fn respond(
        &mut self,
        session_id: &str,
        permission_id: &str,
        response: Response,
    ) -> Result<(), PermissionError> {
        let session_pending = self.pending.get_mut(session_id).ok_or_else(|| {
            PermissionError::NotFound(session_id.to_string(), permission_id.to_string())
        })?;

        let match_item = session_pending.remove(permission_id).ok_or_else(|| {
            PermissionError::NotFound(session_id.to_string(), permission_id.to_string())
        })?;

        if response == Response::Reject {
            return Err(PermissionError::Rejected {
                session_id: session_id.to_string(),
                permission_id: permission_id.to_string(),
                tool_call_id: match_item.info.call_id,
            });
        }

        if response == Response::Always {
            let approved_session = self.approved.entry(session_id.to_string()).or_default();
            let approve_keys = Self::to_keys(
                match_item.info.pattern.as_ref(),
                &match_item.info.permission_type,
            );
            for k in approve_keys {
                approved_session.insert(k, true);
            }
        }

        Ok(())
    }

    /// Clear session.
    pub fn clear_session(&mut self, session_id: &str) {
        self.pending.remove(session_id);
        self.approved.remove(session_id);
    }
}

impl Default for PermissionEngine {
    fn default() -> Self {
        Self::new()
    }
}

fn hook_payload_object(
    payload: &serde_json::Value,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    payload
        .get("output")
        .and_then(|value| value.as_object())
        .or_else(|| payload.as_object())
        .or_else(|| payload.get("data").and_then(|value| value.as_object()))
}

fn extract_permission_status(payload: &serde_json::Value) -> Option<String> {
    hook_payload_object(payload)
        .and_then(|object| object.get("status"))
        .and_then(|value| value.as_str())
        .filter(|status| matches!(*status, "ask" | "deny" | "allow"))
        .map(ToString::to_string)
}

fn wildcard_match(text: &str, pattern: &str) -> bool {
    if pattern == "*" {
        return true;
    }

    if let Some(middle) = pattern.strip_prefix('*').and_then(|s| s.strip_suffix('*')) {
        return text.contains(middle);
    }

    if let Some(suffix) = pattern.strip_prefix('*') {
        return text.ends_with(suffix);
    }

    if let Some(prefix) = pattern.strip_suffix('*') {
        return text.starts_with(prefix);
    }

    text == pattern
}

#[derive(Debug, thiserror::Error)]
/// Permission error.
pub enum PermissionError {
    #[error("Permission not found: {0}/{1}")]
    /// Not found variant.
    NotFound(String, String),

    #[error("Permission rejected")]
    /// Rejected variant.
    Rejected {
        /// Session id.
        session_id: String,
        /// Permission id.
        permission_id: String,
        /// Tool call id.
        tool_call_id: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_permission_engine() {
        let mut engine = PermissionEngine::new();

        let info = PermissionInfo {
            id: "per_test".to_string(),
            permission_type: "bash".to_string(),
            pattern: Some(Pattern::Single("ls".to_string())),
            session_id: "ses_test".to_string(),
            message_id: "msg_test".to_string(),
            call_id: None,
            message: "Execute ls command".to_string(),
            metadata: HashMap::new(),
            time: TimeInfo { created: 0 },
        };

        engine.ask(info).await.unwrap();
        assert!(!engine.list().is_empty());

        engine
            .respond("ses_test", "per_test", Response::Once)
            .unwrap();
        assert!(engine.list().is_empty());
    }

    #[test]
    fn test_wildcard_match() {
        assert!(wildcard_match("foo", "*"));
        assert!(wildcard_match("foo/bar", "foo/*"));
        assert!(wildcard_match("foo/bar/baz", "*/baz"));
        assert!(wildcard_match("foo/bar/baz", "*bar*"));
        assert!(!wildcard_match("foo", "bar"));
    }
}
