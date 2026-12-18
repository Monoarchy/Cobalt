use ratatui::prelude::Stylize;
use ratatui::{
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug)]
/// Subagent info.
pub struct SubagentInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Category.
    pub category: String,
    /// Messages.
    pub messages: Vec<SubagentMessage>,
}

#[derive(Clone, Debug)]
/// Subagent message.
pub struct SubagentMessage {
    /// Ole.
    pub role: String,
    /// Content.
    pub content: String,
}

/// Subagent dialog.
#[derive(Debug)]
pub struct SubagentDialog {
    /// Subagent.
    pub subagent: Option<SubagentInfo>,
    /// Open.
    pub open: bool,
    /// Scroll offset.
    pub scroll_offset: u16,
}

impl SubagentDialog {
    #[must_use]
    /// New.
    pub const fn new() -> Self {
        Self {
            subagent: None,
            open: false,
            scroll_offset: 0,
        }
    }

    /// Open.
    pub fn open(&mut self, subagent: SubagentInfo) {
        self.subagent = Some(subagent);
        self.open = true;
        self.scroll_offset = 0;
    }

    /// Close.
    pub fn close(&mut self) {
        self.open = false;
        self.subagent = None;
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Scroll up.
    pub const fn scroll_up(&mut self) {
        if self.scroll_offset > 0 {
            self.scroll_offset -= 1;
        }
    }

    /// Scroll down.
    pub const fn scroll_down(&mut self, max: u16) {
        if self.scroll_offset < max {
            self.scroll_offset += 1;
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let Some(subagent) = &self.subagent else {
            return;
        };

        let height = area.height.saturating_sub(4).min(20);
        let width = area.width.saturating_sub(4).min(80);
        let popup_area = super::centered_rect(width, height, area);
        frame.render_widget(Clear, popup_area);

        let title = format!(" Subagent: {} [{}] ", subagent.name, subagent.category);

        let mut lines = Vec::new();
        lines.push(Line::from(Span::styled(
            &title,
            Style::default().fg(theme.primary).bold(),
        )));
        lines.push(Line::from(""));

        for msg in &subagent.messages {
            let role_style = if msg.role == "user" {
                Style::default().fg(theme.primary)
            } else {
                Style::default().fg(theme.success)
            };
            lines.push(Line::from(vec![
                Span::styled(&msg.role, role_style.bold()),
                Span::raw(":"),
            ]));
            lines.push(Line::from(Span::styled(
                &msg.content,
                Style::default().fg(theme.text),
            )));
            lines.push(Line::from(""));
        }

        let block = Block::default()
            .title(" Subagent ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));
        let content_area = super::dialog_inner(block.inner(popup_area));
        frame.render_widget(block, popup_area);

        let paragraph = Paragraph::new(lines)
            .style(Style::default().bg(theme.background_panel))
            .scroll((self.scroll_offset, 0));

        frame.render_widget(paragraph, content_area);
    }
}

impl Default for SubagentDialog {
    fn default() -> Self {
        Self::new()
    }
}
