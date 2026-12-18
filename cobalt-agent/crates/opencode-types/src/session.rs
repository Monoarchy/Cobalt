use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// Session summary.
pub struct SessionSummary {
    /// Additions.
    pub additions: u64,
    /// Deletions.
    pub deletions: u64,
    /// Files.
    pub files: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Diffs.
    pub diffs: Option<Vec<FileDiff>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// File diff.
pub struct FileDiff {
    /// Path.
    pub path: String,
    /// Additions.
    pub additions: u64,
    /// Deletions.
    pub deletions: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session share.
pub struct SessionShare {
    /// Url.
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session revert.
pub struct SessionRevert {
    /// Message id.
    pub message_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Part id.
    pub part_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Snapshot.
    pub snapshot: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Diff.
    pub diff: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// Permission ruleset.
pub struct PermissionRuleset {
    #[serde(default)]
    /// Allow.
    pub allow: Vec<String>,
    #[serde(default)]
    /// Deny.
    pub deny: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Mode.
    pub mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session time.
pub struct SessionTime {
    /// Created.
    pub created: i64,
    /// Updated.
    pub updated: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Compacting.
    pub compacting: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Archived.
    pub archived: Option<i64>,
}

impl Default for SessionTime {
    fn default() -> Self {
        let now = Utc::now().timestamp_millis();
        Self {
            created: now,
            updated: now,
            compacting: None,
            archived: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// Session usage.
pub struct SessionUsage {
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
/// Session status.
pub enum SessionStatus {
    #[default]
    /// Active variant.
    Active,
    /// Completed variant.
    Completed,
    /// Archived variant.
    Archived,
    /// Compacting variant.
    Compacting,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
/// Run status.
pub enum RunStatus {
    /// Idle variant.
    Idle,
    /// Busy variant.
    Busy,
    /// Retrying variant.
    Retrying {
        /// Current retry attempt number.
        attempt: u32,
    },
}

use crate::message::SessionMessage;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Session.
pub struct Session {
    /// Id.
    pub id: String,
    /// Slug.
    pub slug: String,
    /// Project id.
    pub project_id: String,
    /// Directory.
    pub directory: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Parent id.
    pub parent_id: Option<String>,
    /// Title.
    pub title: String,
    /// Version.
    pub version: String,
    /// Time.
    pub time: SessionTime,
    /// Messages.
    pub messages: Vec<SessionMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Summary.
    pub summary: Option<SessionSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Share.
    pub share: Option<SessionShare>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Evert.
    pub revert: Option<SessionRevert>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Permission.
    pub permission: Option<PermissionRuleset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Usage.
    pub usage: Option<SessionUsage>,
    #[serde(default)]
    /// Status.
    pub status: SessionStatus,
    #[serde(default)]
    /// Metadata.
    pub metadata: HashMap<String, serde_json::Value>,
    #[serde(default, skip_serializing)]
    /// Created at.
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing)]
    /// Updated at.
    pub updated_at: DateTime<Utc>,
}

impl Session {
    /// Touch.
    pub fn touch(&mut self) {
        let now = Utc::now();
        self.time.updated = now.timestamp_millis();
        self.updated_at = now;
    }
}
