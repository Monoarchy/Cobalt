use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
    Frame,
};

use crate::theme::Theme;

/// Confirm dialog.
#[derive(Debug)]
pub struct ConfirmDialog {
    title: String,
    message: String,
    confirm_text: String,
    cancel_text: String,
    focused: bool,
    open: bool,
}

impl ConfirmDialog {
    #[must_use]
    /// New.
    pub fn new(title: &str, message: &str) -> Self {
        Self {
            title: title.to_string(),
            message: message.to_string(),
            confirm_text: "Confirm".to_string(),
            cancel_text: "Cancel".to_string(),
            focused: false,
            open: false,
        }
    }

    /// Open.
    pub const fn open(&mut self) {
        self.open = true;
        self.focused = false;
    }

    /// Close.
    pub const fn close(&mut self) {
        self.open = false;
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Toggle focus.
    pub const fn toggle_focus(&mut self) {
        self.focused = !self.focused;
    }

    #[must_use]
    /// Is confirm.
    pub const fn is_confirm(&self) -> bool {
        self.focused
    }

    /// Handle left.
    pub const fn handle_left(&mut self) {
        self.focused = false;
    }

    /// Handle right.
    pub const fn handle_right(&mut self) {
        self.focused = true;
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let dialog_width = 50;
        let dialog_height = 7;
        let dialog_area = centered_rect(dialog_width, dialog_height, area);

        frame.render_widget(Clear, dialog_area);

        let block = Block::default()
            .title(Span::styled(
                format!(" {} ", self.title),
                Style::default()
                    .fg(theme.warning)
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));

        let inner = super::dialog_inner(block.inner(dialog_area));
        frame.render_widget(block, dialog_area);

        let message_line = Line::from(Span::styled(&self.message, Style::default().fg(theme.text)));
        frame.render_widget(
            Paragraph::new(message_line).centered(),
            Rect {
                x: inner.x,
                y: inner.y + 1,
                width: inner.width,
                height: 2,
            },
        );

        let cancel_style = if self.focused {
            Style::default().fg(theme.text_muted)
        } else {
            Style::default().fg(theme.text).bg(theme.primary)
        };

        let confirm_style = if self.focused {
            Style::default().fg(theme.text).bg(theme.error)
        } else {
            Style::default().fg(theme.text_muted)
        };

        let buttons = Line::from(vec![
            Span::styled(format!(" {} ", self.cancel_text), cancel_style),
            Span::raw("   "),
            Span::styled(format!(" {} ", self.confirm_text), confirm_style),
        ]);

        frame.render_widget(
            Paragraph::new(buttons).centered(),
            Rect {
                x: inner.x,
                y: inner.y + inner.height.saturating_sub(2),
                width: inner.width,
                height: 1,
            },
        );
    }
}

impl Default for ConfirmDialog {
    fn default() -> Self {
        Self::new("Confirm", "Are you sure?")
    }
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    super::centered_rect(width, height, area)
}
