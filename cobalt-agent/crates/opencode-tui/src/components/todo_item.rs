use ratatui::{
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::Paragraph,
    Frame,
};

use crate::context::TodoStatus;

/// Todo item.
#[derive(Debug)]
pub struct TodoItem {
    /// Content.
    pub content: String,
    /// Status.
    pub status: TodoStatus,
}

impl TodoItem {
    #[must_use]
    /// New.
    pub fn new(content: &str, status: TodoStatus) -> Self {
        Self {
            content: content.to_string(),
            status,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect) {
        let (icon, color) = match &self.status {
            TodoStatus::Pending => ("○", ratatui::style::Color::Gray),
            TodoStatus::InProgress => ("◐", ratatui::style::Color::Yellow),
            TodoStatus::Completed => ("●", ratatui::style::Color::Green),
            TodoStatus::Cancelled => ("○", ratatui::style::Color::DarkGray),
        };

        let line = Line::from(vec![
            Span::styled(icon, Style::default().fg(color)),
            Span::raw(" "),
            Span::styled(&self.content, Style::default()),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}
