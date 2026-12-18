use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};

use crate::theme::Theme;

/// Thinking block.
#[derive(Debug)]
pub struct ThinkingBlock {
    /// Content.
    pub content: String,
    /// Duration ms.
    pub duration_ms: Option<u64>,
    /// Collapsed.
    pub collapsed: bool,
    /// Visible.
    pub visible: bool,
}

impl ThinkingBlock {
    #[must_use]
    /// New.
    pub fn new(content: &str) -> Self {
        // Strip [REDACTED] markers from content
        let cleaned = content.replace("[REDACTED]", "").trim().to_string();
        Self {
            content: cleaned,
            duration_ms: None,
            collapsed: true,
            visible: true,
        }
    }

    #[must_use]
    /// With duration.
    pub const fn with_duration(mut self, ms: u64) -> Self {
        self.duration_ms = Some(ms);
        self
    }

    /// Toggle.
    pub const fn toggle(&mut self) {
        self.collapsed = !self.collapsed;
    }

    /// Expand.
    pub const fn expand(&mut self) {
        self.collapsed = false;
    }

    /// Collapse.
    pub const fn collapse(&mut self) {
        self.collapsed = true;
    }

    /// Set visible.
    pub const fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.visible {
            return;
        }

        let title = self.duration_ms.map_or_else(
            || "Thinking...".to_string(),
            |ms| {
                if ms < 1000 {
                    format!("Thinking... ({ms}ms)")
                } else {
                    format!(
                        "Thinking... ({:.1}s)",
                        std::time::Duration::from_millis(ms).as_secs_f64()
                    )
                }
            },
        );

        let expand_icon = if self.collapsed { "▶" } else { "▼" };

        let lines = if self.collapsed {
            vec![Line::from(vec![
                Span::styled(expand_icon, Style::default().fg(theme.primary)),
                Span::raw(" "),
                Span::styled(title, Style::default().fg(theme.text_muted)),
            ])]
        } else {
            let mut lines = vec![Line::from(vec![
                Span::styled(expand_icon, Style::default().fg(theme.primary)),
                Span::raw(" "),
                Span::styled(
                    title,
                    Style::default()
                        .fg(theme.primary)
                        .add_modifier(Modifier::BOLD),
                ),
            ])];

            lines.push(Line::from(""));
            // Show full content when expanded (no 10-line limit)
            for line in self.content.lines() {
                lines.push(Line::from(Span::styled(
                    line.to_string(),
                    Style::default().fg(theme.text_muted),
                )));
            }
            lines
        };

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(theme.info)),
        );

        frame.render_widget(paragraph, area);
    }
}
