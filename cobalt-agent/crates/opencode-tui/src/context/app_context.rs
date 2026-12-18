use parking_lot::RwLock;
use ratatui::layout::Rect;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use crate::api::ApiClient;
use crate::context::{KeybindRegistry, SessionContext};
use crate::event::EventBus;
use crate::router::Router;
use crate::theme::Theme;

#[derive(Clone)]
/// Provider info.
#[derive(Debug)]
pub struct ProviderInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Models.
    pub models: Vec<ModelInfo>,
}

#[derive(Clone)]
/// Model info.
#[derive(Debug)]
pub struct ModelInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Context window.
    pub context_window: u64,
    /// Max output tokens.
    pub max_output_tokens: u64,
    /// Supports vision.
    pub supports_vision: bool,
    /// Supports tools.
    pub supports_tools: bool,
}

#[derive(Clone)]
/// Mcp server status.
#[derive(Debug)]
pub struct McpServerStatus {
    /// Name.
    pub name: String,
    /// Status.
    pub status: McpConnectionStatus,
    /// Error.
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
/// Mcp connection status.
pub enum McpConnectionStatus {
    /// Connected variant.
    Connected,
    /// Disconnected variant.
    Disconnected,
    /// Failed variant.
    Failed,
    /// Needs auth variant.
    NeedsAuth,
    /// Needs client registration variant.
    NeedsClientRegistration,
    /// Disabled variant.
    Disabled,
}

#[derive(Clone)]
/// Lsp status.
#[derive(Debug)]
pub struct LspStatus {
    /// Id.
    pub id: String,
    /// Oot.
    pub root: String,
    /// Status.
    pub status: LspConnectionStatus,
}

#[derive(Clone, Debug)]
/// Lsp connection status.
pub enum LspConnectionStatus {
    /// Connected variant.
    Connected,
    /// Error variant.
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Sidebar mode.
pub enum SidebarMode {
    /// Auto variant.
    Auto,
    /// Show variant.
    Show,
    /// Hide variant.
    Hide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Message density.
pub enum MessageDensity {
    /// Compact variant.
    Compact,
    /// Cozy variant.
    Cozy,
}

impl MessageDensity {
    #[must_use]
    /// From str lossy.
    pub const fn from_str_lossy(s: &str) -> Self {
        if s.eq_ignore_ascii_case("cozy") {
            Self::Cozy
        } else {
            Self::Compact
        }
    }

    #[must_use]
    /// As str.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Cozy => "cozy",
        }
    }
}

/// App context.
#[derive(Debug)]
pub struct AppContext {
    /// Theme.
    pub theme: RwLock<Theme>,
    /// Rect the prompt input occupies in the last frame, published by whichever
    /// view rendered it so overlays can anchor to the input instead of the frame.
    pub prompt_area: RwLock<Option<Rect>>,
    /// Theme name.
    pub theme_name: RwLock<String>,
    /// Outer.
    pub router: RwLock<Router>,
    /// Keybind.
    pub keybind: RwLock<KeybindRegistry>,
    /// Session.
    pub session: RwLock<SessionContext>,
    /// Providers.
    pub providers: RwLock<Vec<ProviderInfo>>,
    /// Mcp servers.
    pub mcp_servers: RwLock<Vec<McpServerStatus>>,
    /// Lsp status.
    pub lsp_status: RwLock<Vec<LspStatus>>,
    /// Event bus.
    pub event_bus: EventBus,
    /// Current agent.
    pub current_agent: RwLock<String>,
    /// Current model.
    pub current_model: RwLock<Option<String>>,
    /// Current provider.
    pub current_provider: RwLock<Option<String>>,
    /// Current variant.
    pub current_variant: RwLock<Option<String>>,
    /// Directory.
    pub directory: RwLock<String>,
    /// Git branch.
    pub git_branch: RwLock<Option<String>>,
    /// Mini mode.
    pub mini_mode: RwLock<bool>,
    /// Auto approve.
    pub auto_approve: RwLock<bool>,
    /// Show sidebar.
    pub show_sidebar: RwLock<bool>,
    /// Show header.
    pub show_header: RwLock<bool>,
    /// Show scrollbar.
    pub show_scrollbar: RwLock<bool>,
    /// Tips hidden.
    pub tips_hidden: RwLock<bool>,
    /// Sidebar mode.
    pub sidebar_mode: RwLock<SidebarMode>,
    /// Animations enabled.
    pub animations_enabled: RwLock<bool>,
    /// Pending permissions.
    pub pending_permissions: RwLock<usize>,
    /// Show timestamps.
    pub show_timestamps: RwLock<bool>,
    /// Show thinking.
    pub show_thinking: RwLock<bool>,
    /// Show tool details.
    pub show_tool_details: RwLock<bool>,
    /// Message density.
    pub message_density: RwLock<MessageDensity>,
    /// Semantic highlight.
    pub semantic_highlight: RwLock<bool>,
    /// Has connected provider.
    pub has_connected_provider: RwLock<bool>,
    ui_kv: RwLock<UiKv>,
    /// Api client.
    pub api_client: RwLock<Option<Arc<ApiClient>>>,
}

impl AppContext {
    /// New.
    pub fn new() -> Self {
        let ui_kv = UiKv::load();
        let default_theme_name = format!("opencode@{}", detect_terminal_theme_mode());
        let default_theme = Theme::by_name(&default_theme_name).unwrap_or_else(Theme::dark);
        Self {
            theme: RwLock::new(default_theme),
            prompt_area: RwLock::new(None),
            theme_name: RwLock::new(default_theme_name),
            router: RwLock::new(Router::new()),
            keybind: RwLock::new(KeybindRegistry::new()),
            session: RwLock::new(SessionContext::new()),
            providers: RwLock::new(Vec::new()),
            mcp_servers: RwLock::new(Vec::new()),
            lsp_status: RwLock::new(Vec::new()),
            event_bus: EventBus::new(),
            current_agent: RwLock::new("build".to_string()),
            current_model: RwLock::new(None),
            current_provider: RwLock::new(None),
            current_variant: RwLock::new(None),
            directory: RwLock::new(String::new()),
            git_branch: RwLock::new(None),
            mini_mode: RwLock::new(false),
            auto_approve: RwLock::new(false),
            show_sidebar: RwLock::new(true),
            show_header: RwLock::new(ui_kv.get_bool("header_visible", true)),
            show_scrollbar: RwLock::new(ui_kv.get_bool("scrollbar_visible", false)),
            tips_hidden: RwLock::new(ui_kv.get_bool("tips_hidden", false)),
            sidebar_mode: RwLock::new(SidebarMode::Auto),
            animations_enabled: RwLock::new(true),
            pending_permissions: RwLock::new(0),
            show_timestamps: RwLock::new(ui_kv.get_timestamps()),
            show_thinking: RwLock::new(ui_kv.get_bool("thinking_visibility", true)),
            show_tool_details: RwLock::new(ui_kv.get_bool("tool_details_visibility", true)),
            message_density: RwLock::new(MessageDensity::from_str_lossy(
                &ui_kv.get_string("message_density", "compact"),
            )),
            semantic_highlight: RwLock::new(ui_kv.get_bool("semantic_highlight", true)),
            has_connected_provider: RwLock::new(false),
            ui_kv: RwLock::new(ui_kv),
            api_client: RwLock::new(None),
        }
    }

    /// Navigate.
    pub fn navigate(&self, route: crate::router::Route) {
        self.router.write().navigate(route);
    }

    /// Current route.
    pub fn current_route(&self) -> crate::router::Route {
        self.router.read().current().clone()
    }

    /// Toggle sidebar.
    pub fn toggle_sidebar(&self) {
        let mut sidebar = self.show_sidebar.write();
        *sidebar = !*sidebar;
    }

    /// Toggle header.
    pub fn toggle_header(&self) {
        let mut show = self.show_header.write();
        *show = !*show;
        self.ui_kv.write().set_bool("header_visible", *show);
    }

    /// Toggle scrollbar.
    pub fn toggle_scrollbar(&self) {
        let mut show = self.show_scrollbar.write();
        *show = !*show;
        self.ui_kv.write().set_bool("scrollbar_visible", *show);
    }

    /// Toggle tips hidden.
    pub fn toggle_tips_hidden(&self) {
        let mut hidden = self.tips_hidden.write();
        *hidden = !*hidden;
        self.ui_kv.write().set_bool("tips_hidden", *hidden);
    }

    /// Set model.
    pub fn set_model(&self, model: String, provider: String) {
        self.set_model_selection(model, Some(provider));
    }

    /// Set model selection.
    pub fn set_model_selection(&self, model: String, provider: Option<String>) {
        *self.current_model.write() = Some(model);
        *self.current_provider.write() = provider;
    }

    /// Set model variant.
    pub fn set_model_variant(&self, variant: Option<String>) {
        *self.current_variant.write() = variant;
    }

    /// Current model variant.
    pub fn current_model_variant(&self) -> Option<String> {
        self.current_variant.read().clone()
    }

    /// Set agent.
    pub fn set_agent(&self, agent: String) {
        *self.current_agent.write() = agent;
    }

    /// Toggle animations.
    pub fn toggle_animations(&self) {
        let mut enabled = self.animations_enabled.write();
        *enabled = !*enabled;
    }

    /// Set pending permissions.
    pub fn set_pending_permissions(&self, count: usize) {
        *self.pending_permissions.write() = count;
    }

    /// Set has connected provider.
    pub fn set_has_connected_provider(&self, connected: bool) {
        *self.has_connected_provider.write() = connected;
    }

    /// Set directory.
    pub fn set_directory(&self, dir: String) {
        let branch = detect_git_branch(std::path::Path::new(&dir));
        *self.directory.write() = dir;
        *self.git_branch.write() = branch;
    }

    /// Display directory.
    pub fn display_directory(&self) -> String {
        let dir = self.directory.read().clone();
        let shortened = shorten_home_path(&dir);
        if let Some(branch) = self.git_branch.read().as_ref() {
            if !branch.is_empty() {
                return format!("{shortened}:{branch}");
            }
        }
        shortened
    }

    /// Toggle timestamps.
    pub fn toggle_timestamps(&self) {
        let mut show = self.show_timestamps.write();
        *show = !*show;
        self.ui_kv.write().set_timestamps(*show);
    }

    /// Toggle thinking.
    pub fn toggle_thinking(&self) {
        let mut show = self.show_thinking.write();
        *show = !*show;
        self.ui_kv.write().set_bool("thinking_visibility", *show);
    }

    /// Toggle tool details.
    pub fn toggle_tool_details(&self) {
        let mut show = self.show_tool_details.write();
        *show = !*show;
        self.ui_kv
            .write()
            .set_bool("tool_details_visibility", *show);
    }

    /// Toggle message density.
    pub fn toggle_message_density(&self) {
        let mut density = self.message_density.write();
        *density = match *density {
            MessageDensity::Compact => MessageDensity::Cozy,
            MessageDensity::Cozy => MessageDensity::Compact,
        };
        self.ui_kv
            .write()
            .set_string("message_density", density.as_str());
    }

    /// Toggle semantic highlight.
    pub fn toggle_semantic_highlight(&self) {
        let mut enabled = self.semantic_highlight.write();
        *enabled = !*enabled;
        self.ui_kv.write().set_bool("semantic_highlight", *enabled);
    }

    /// Toggle theme mode.
    pub fn toggle_theme_mode(&self) -> bool {
        let current = normalize_theme_name(&self.current_theme_name());
        let Some((base, variant)) = split_theme_variant(&current) else {
            return false;
        };
        let next = if variant == "dark" { "light" } else { "dark" };
        self.set_theme_by_name(&format!("{base}@{next}"))
    }

    /// Set theme by name.
    pub fn set_theme_by_name(&self, name: &str) -> bool {
        if let Some(theme) = Theme::by_name(name) {
            *self.theme.write() = theme;
            *self.theme_name.write() = normalize_theme_name(name);
            return true;
        }
        false
    }

    /// Current theme name.
    pub fn current_theme_name(&self) -> String {
        self.theme_name.read().clone()
    }

    /// Available theme names.
    pub fn available_theme_names(&self) -> Vec<String> {
        let mut names = Theme::builtin_theme_names()
            .into_iter()
            .flat_map(|name| [format!("{name}@dark"), format!("{name}@light")])
            .collect::<Vec<_>>();
        names.sort_by_key(|a| a.to_lowercase());
        names
    }

    /// Set api client.
    pub fn set_api_client(&self, client: Arc<ApiClient>) {
        *self.api_client.write() = Some(client);
    }

    /// Get api client.
    pub fn get_api_client(&self) -> Option<Arc<ApiClient>> {
        self.api_client.read().clone()
    }
}

impl Default for AppContext {
    fn default() -> Self {
        Self::new()
    }
}

fn normalize_theme_name(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return format!("opencode@{}", detect_terminal_theme_mode());
    }

    if let Some((base, variant)) = split_theme_variant(trimmed) {
        return format!("{base}@{variant}");
    }

    if trimmed.eq_ignore_ascii_case("dark") {
        return "opencode@dark".to_string();
    }
    if trimmed.eq_ignore_ascii_case("light") {
        return "opencode@light".to_string();
    }

    format!("{trimmed}@dark")
}

fn detect_terminal_theme_mode() -> &'static str {
    if let Ok(mode) = std::env::var("OPENCODE_THEME_MODE") {
        if mode.eq_ignore_ascii_case("light") {
            return "light";
        }
        if mode.eq_ignore_ascii_case("dark") {
            return "dark";
        }
    }

    // Common terminal convention: COLORFGBG="fg;bg", where bg in 0..=6 is dark
    // and 7..=15 is light.
    if let Ok(colorfgbg) = std::env::var("COLORFGBG") {
        if let Some(last) = colorfgbg.split(';').next_back() {
            if let Ok(code) = last.parse::<u8>() {
                return if code <= 6 { "dark" } else { "light" };
            }
        }
    }

    "dark"
}

fn split_theme_variant(name: &str) -> Option<(&str, &str)> {
    let (base, variant) = name.rsplit_once('@').or_else(|| name.rsplit_once(':'))?;
    if base.is_empty() || !matches!(variant, "dark" | "light") {
        return None;
    }
    Some((base, variant))
}

#[derive(Debug, Default)]
struct UiKv {
    path: Option<PathBuf>,
    values: HashMap<String, Value>,
}

impl UiKv {
    fn load() -> Self {
        let Some(path) = ui_kv_path() else {
            return Self::default();
        };

        let values = fs::read_to_string(&path)
            .ok()
            .and_then(|content| serde_json::from_str::<HashMap<String, Value>>(&content).ok())
            .unwrap_or_default();

        Self {
            path: Some(path),
            values,
        }
    }

    fn get_bool(&self, key: &str, default: bool) -> bool {
        match self.values.get(key) {
            Some(Value::Bool(flag)) => *flag,
            _ => default,
        }
    }

    fn get_timestamps(&self) -> bool {
        match self.values.get("timestamps") {
            Some(Value::String(value)) if value.eq_ignore_ascii_case("show") => true,
            Some(Value::Bool(value)) => *value,
            _ => false,
        }
    }

    fn set_timestamps(&mut self, show: bool) {
        let value = if show { "show" } else { "hide" };
        self.values
            .insert("timestamps".to_string(), Value::String(value.to_string()));
        self.persist();
    }

    fn set_bool(&mut self, key: &str, value: bool) {
        self.values.insert(key.to_string(), Value::Bool(value));
        self.persist();
    }

    fn get_string(&self, key: &str, default: &str) -> String {
        match self.values.get(key) {
            Some(Value::String(s)) => s.clone(),
            _ => default.to_string(),
        }
    }

    fn set_string(&mut self, key: &str, value: &str) {
        self.values
            .insert(key.to_string(), Value::String(value.to_string()));
        self.persist();
    }

    fn persist(&self) {
        let Some(path) = &self.path else {
            return;
        };
        if let Some(parent) = path.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                tracing::warn!(%err, "failed to create TUI kv directory");
                return;
            }
        }

        let payload = match serde_json::to_string_pretty(&self.values) {
            Ok(payload) => payload,
            Err(err) => {
                tracing::warn!(%err, "failed to encode TUI kv state");
                return;
            }
        };

        if let Err(err) = fs::write(path, payload) {
            tracing::warn!(%err, "failed to persist TUI kv state");
        }
    }
}

fn ui_kv_path() -> Option<PathBuf> {
    dirs::state_dir()
        .map(|dir| dir.join("cobalt").join("kv.json"))
        .or_else(|| {
            dirs::home_dir().map(|home| {
                home.join(".local")
                    .join("state")
                    .join("cobalt")
                    .join("kv.json")
            })
        })
}

fn shorten_home_path(path: &str) -> String {
    if let Some(home) = dirs::home_dir() {
        let home_str = home.display().to_string();
        if let Some(rest) = path.strip_prefix(&home_str) {
            if rest.is_empty() {
                return "~".to_string();
            }
            if rest.starts_with('/') || rest.starts_with('\\') {
                return format!("~{rest}");
            }
        }
    }
    path.to_string()
}

#[expect(
    clippy::string_slice,
    reason = "boundaries derived from checked delimiters or ASCII positions"
)]
fn detect_git_branch(start_dir: &std::path::Path) -> Option<String> {
    let mut dir = Some(start_dir);
    while let Some(current) = dir {
        let dot_git = current.join(".git");
        let head_path = if dot_git.is_dir() {
            Some(dot_git.join("HEAD"))
        } else if dot_git.is_file() {
            // Worktree or submodule: `.git` contains `gitdir: <path>`
            fs::read_to_string(&dot_git).ok().and_then(|content| {
                let raw = content.trim().strip_prefix("gitdir:")?.trim();
                let p = std::path::Path::new(raw);
                let resolved = if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    current.join(p)
                };
                Some(resolved.join("HEAD"))
            })
        } else {
            None
        };

        if let Some(head) = head_path {
            if let Ok(content) = fs::read_to_string(head) {
                let trimmed = content.trim();
                if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
                    return Some(branch.to_string());
                }
                if trimmed.len() >= 7 {
                    return Some(trimmed[..7].to_string());
                }
            }
            return None;
        }
        dir = current.parent();
    }
    None
}
