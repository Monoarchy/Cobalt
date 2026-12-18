use std::cell::Cell;

use ratatui::prelude::Stylize;
use ratatui::{
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug, PartialEq, Eq)]
/// Permission type.
pub enum PermissionType {
    /// Read file variant.
    ReadFile,
    /// Write file variant.
    WriteFile,
    /// Edit variant.
    Edit,
    /// Execute command variant.
    ExecuteCommand,
    /// Bash variant.
    Bash,
    /// Network request variant.
    NetworkRequest,
    /// Glob variant.
    Glob,
    /// Grep variant.
    Grep,
    /// List variant.
    List,
    /// Task variant.
    Task,
    /// Web fetch variant.
    WebFetch,
    /// Web search variant.
    WebSearch,
    /// Code search variant.
    CodeSearch,
    /// External directory variant.
    ExternalDirectory,
}

impl PermissionType {
    #[must_use]
    /// Label.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::ReadFile => "Read file",
            Self::WriteFile => "Write file",
            Self::Edit => "Edit file",
            Self::ExecuteCommand => "Execute command",
            Self::Bash => "Run shell command",
            Self::NetworkRequest => "Network request",
            Self::Glob => "Glob search",
            Self::Grep => "Grep search",
            Self::List => "List directory",
            Self::Task => "Task operation",
            Self::WebFetch => "Fetch web content",
            Self::WebSearch => "Web search",
            Self::CodeSearch => "Code search",
            Self::ExternalDirectory => "External directory access",
        }
    }

    #[must_use]
    /// Icon.
    pub const fn icon(&self) -> &'static str {
        match self {
            Self::ReadFile => "[R]",
            Self::WriteFile => "[W]",
            Self::Edit => "[E]",
            Self::ExecuteCommand => "[X]",
            Self::Bash => "[!]",
            Self::NetworkRequest => "[N]",
            Self::Glob => "[G]",
            Self::Grep => "[S]",
            Self::List => "[L]",
            Self::Task => "[T]",
            Self::WebFetch => "[F]",
            Self::WebSearch => "[Q]",
            Self::CodeSearch => "[C]",
            Self::ExternalDirectory => "[D]",
        }
    }
}

#[derive(Clone, Debug)]
/// Permission request.
pub struct PermissionRequest {
    /// Id.
    pub id: String,
    /// Permission type.
    pub permission_type: PermissionType,
    /// Esource.
    pub resource: String,
    /// Tool name.
    pub tool_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Permission action.
pub enum PermissionAction {
    /// Approve variant.
    Approve,
    /// Deny variant.
    Deny,
    /// Approve always variant.
    ApproveAlways,
}

/// Permission prompt.
#[derive(Debug)]
pub struct PermissionPrompt {
    requests: Vec<PermissionRequest>,
    current_index: usize,
    /// Is open.
    pub is_open: bool,
    last_rendered_area: Cell<Option<Rect>>,
    pending_action: Option<PermissionAction>,
}

impl PermissionPrompt {
    #[must_use]
    /// New.
    pub const fn new() -> Self {
        Self {
            requests: Vec::new(),
            current_index: 0,
            is_open: false,
            last_rendered_area: Cell::new(None),
            pending_action: None,
        }
    }

    /// Add request.
    pub fn add_request(&mut self, request: PermissionRequest) {
        self.requests.push(request);
        self.is_open = !self.requests.is_empty();
    }

    /// Current request.
    pub fn current_request(&self) -> Option<&PermissionRequest> {
        self.requests.get(self.current_index)
    }

    /// Approve.
    pub fn approve(&mut self) -> Option<PermissionRequest> {
        if self.current_index < self.requests.len() {
            let request = self.requests.remove(self.current_index);
            if self.requests.is_empty() {
                self.is_open = false;
            }
            Some(request)
        } else {
            None
        }
    }

    /// Deny.
    pub fn deny(&mut self) -> Option<PermissionRequest> {
        if self.current_index < self.requests.len() {
            let request = self.requests.remove(self.current_index);
            if self.requests.is_empty() {
                self.is_open = false;
            }
            Some(request)
        } else {
            None
        }
    }

    /// Approve always.
    pub fn approve_always(&mut self) -> Option<PermissionRequest> {
        let mut request = self.approve()?;
        request.id = format!("{}_always", request.id);
        Some(request)
    }

    /// Close.
    pub fn close(&mut self) {
        self.requests.clear();
        self.current_index = 0;
        self.is_open = false;
    }

    /// Is empty.
    pub const fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Pending count.
    pub const fn pending_count(&self) -> usize {
        self.requests.len()
    }

    /// Handle click.
    pub const fn handle_click(&mut self, col: u16, row: u16) {
        if !self.is_open || self.requests.is_empty() {
            return;
        }
        // Button row is the last content line inside the border.
        // We store the last rendered area to check clicks.
        // For simplicity, check if the click is on the button hints row
        // and map x-position to the three buttons.
        if let Some(area) = self.last_rendered_area.get() {
            if row < area.y
                || row >= area.y + area.height
                || col < area.x
                || col >= area.x + area.width
            {
                return;
            }
            // The button line is at the bottom of the content (area.y + area.height - 2 for border)
            let button_row = area.y + area.height - 2;
            if row == button_row {
                // "[y] Allow  [n] Deny  [a] Always allow"
                // Rough column ranges inside the border:
                let inner_col = col.saturating_sub(area.x + 1);
                if inner_col < 11 {
                    // [y] Allow
                    self.pending_action = Some(PermissionAction::Approve);
                } else if inner_col < 21 {
                    // [n] Deny
                    self.pending_action = Some(PermissionAction::Deny);
                } else {
                    // [a] Always allow
                    self.pending_action = Some(PermissionAction::ApproveAlways);
                }
            }
        }
    }

    /// Take pending action.
    pub const fn take_pending_action(&mut self) -> Option<PermissionAction> {
        self.pending_action.take()
    }

    /// Ender.
    #[expect(
        clippy::manual_let_else,
        reason = "explicit branch provides clearer control flow here"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.is_open || self.requests.is_empty() {
            return;
        }

        let request = match self.current_request() {
            Some(r) => r,
            None => return,
        };

        let height = 8u16;
        let width = area.width.saturating_sub(2).min(80);

        // Render inline at the bottom of the session area
        let popup_area = Rect::new(
            area.x + 1,
            area.y + area.height.saturating_sub(height + 1),
            width,
            height,
        );

        self.last_rendered_area.set(Some(popup_area));

        let title = format!(
            "{} {} - Permission Request",
            request.permission_type.icon(),
            request.permission_type.label()
        );

        let content = vec![
            Line::from(Span::styled(
                &title,
                Style::default().fg(theme.primary).bold(),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("Tool: ", Style::default().fg(theme.text_muted)),
                Span::styled(&request.tool_name, Style::default().fg(theme.text)),
            ]),
            Line::from(vec![
                Span::styled("Resource: ", Style::default().fg(theme.text_muted)),
                Span::styled(&request.resource, Style::default().fg(theme.text)),
            ]),
            Line::from(""),
            Line::from(vec![
                Span::styled("[y] Allow  ", Style::default().fg(theme.success)),
                Span::styled("[n] Deny  ", Style::default().fg(theme.error)),
                Span::styled("[a] Always allow", Style::default().fg(theme.primary)),
            ]),
        ];

        let paragraph = Paragraph::new(content)
            .block(
                Block::default()
                    .title(" Permission ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(theme.warning)),
            )
            .style(Style::default().bg(theme.background_panel));

        frame.render_widget(Clear, popup_area);
        frame.render_widget(paragraph, popup_area);
    }
}

impl Default for PermissionPrompt {
    fn default() -> Self {
        Self::new()
    }
}
