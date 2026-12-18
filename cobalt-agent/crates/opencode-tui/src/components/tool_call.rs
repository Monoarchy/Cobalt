use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug, PartialEq, Eq)]
/// Tool render mode.
pub enum ToolRenderMode {
    /// Inline variant.
    Inline,
    /// Block variant.
    Block,
}

#[derive(Clone, Debug)]
/// Tool call.
pub struct ToolCall {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Arguments.
    pub arguments: String,
    /// Status.
    pub status: ToolCallStatus,
}

impl ToolCall {
    #[must_use]
    /// Ender mode.
    pub fn render_mode(&self) -> ToolRenderMode {
        match self.name.as_str() {
            "glob" | "grep" | "list" | "webfetch" | "websearch" | "skill" | "read" => {
                ToolRenderMode::Inline
            }
            "bash" | "write" | "edit" | "apply_patch" | "task" | "todowrite" | "question" => {
                ToolRenderMode::Block
            }
            _ => ToolRenderMode::Block,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Tool call status.
pub enum ToolCallStatus {
    /// Pending variant.
    Pending,
    /// Running variant.
    Running,
    /// Completed variant.
    Completed,
    /// Failed variant.
    Failed,
}

/// Tool call view.
#[derive(Debug)]
pub struct ToolCallView {
    tool_call: ToolCall,
}

impl ToolCallView {
    #[must_use]
    /// New.
    pub const fn new(tool_call: ToolCall) -> Self {
        Self { tool_call }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let status_icon = match self.tool_call.status {
            ToolCallStatus::Pending => "◯",
            ToolCallStatus::Running => "◐",
            ToolCallStatus::Completed => "●",
            ToolCallStatus::Failed => "✗",
        };

        let status_color = match self.tool_call.status {
            ToolCallStatus::Pending => theme.text_muted,
            ToolCallStatus::Running => theme.warning,
            ToolCallStatus::Completed => theme.success,
            ToolCallStatus::Failed => theme.error,
        };

        let title_line = Line::from(vec![
            Span::styled(status_icon, Style::default().fg(status_color)),
            Span::raw(" "),
            Span::styled(
                &self.tool_call.name,
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                match self.tool_call.status {
                    ToolCallStatus::Pending => " (pending)",
                    ToolCallStatus::Running => " (running...)",
                    ToolCallStatus::Completed => " (completed)",
                    ToolCallStatus::Failed => " (failed)",
                },
                Style::default().fg(theme.text_muted),
            ),
        ]);

        let mut lines = vec![title_line];

        if !self.tool_call.arguments.is_empty() {
            lines.push(Line::from(""));
            for line in self.tool_call.arguments.lines().take(5) {
                lines.push(Line::from(Span::styled(
                    format!("  {line}"),
                    Style::default().fg(theme.text_muted),
                )));
            }
            if self.tool_call.arguments.lines().count() > 5 {
                lines.push(Line::from(Span::styled(
                    "  ...",
                    Style::default().fg(theme.text_muted),
                )));
            }
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(status_color)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Tool result view.
#[derive(Debug)]
pub struct ToolResultView {
    /// Tool name.
    pub tool_name: String,
    /// Esult.
    pub result: String,
    /// Is error.
    pub is_error: bool,
    /// Truncated.
    pub truncated: bool,
}

impl ToolResultView {
    #[must_use]
    /// New.
    pub fn new(tool_name: String, result: String, is_error: bool) -> Self {
        let line_count = result.lines().count();
        Self {
            tool_name,
            result,
            is_error,
            truncated: line_count > 20,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let icon = if self.is_error { "✗" } else { "✓" };
        let color = if self.is_error {
            theme.error
        } else {
            theme.success
        };

        let display_result = if self.truncated {
            self.result.lines().take(20).collect::<Vec<_>>().join("\n")
        } else {
            self.result.clone()
        };

        let mut lines = vec![Line::from(vec![
            Span::styled(icon, Style::default().fg(color)),
            Span::raw(" "),
            Span::styled(
                &self.tool_name,
                Style::default().fg(theme.text).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" result", Style::default().fg(theme.text_muted)),
        ])];

        lines.push(Line::from(""));

        for line in display_result.lines() {
            let styled_line = if self.is_error {
                Span::styled(line.to_string(), Style::default().fg(theme.error))
            } else {
                Span::styled(line.to_string(), Style::default().fg(theme.text))
            };
            lines.push(Line::from(styled_line));
        }

        if self.truncated {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "... (truncated)",
                Style::default().fg(theme.text_muted),
            )));
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(color)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Bash tool view.
#[derive(Debug)]
pub struct BashToolView {
    /// Command.
    pub command: String,
    /// Output.
    pub output: Option<String>,
    /// Exit code.
    pub exit_code: Option<i32>,
    /// Unning.
    pub running: bool,
}

impl BashToolView {
    #[must_use]
    /// New.
    pub const fn new(command: String) -> Self {
        Self {
            command,
            output: None,
            exit_code: None,
            running: false,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let status_color = if self.running {
            theme.warning
        } else if self.exit_code.is_some_and(|c| c != 0) {
            theme.error
        } else {
            theme.success
        };

        let mut lines = vec![Line::from(vec![
            Span::styled(
                "$ ",
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(&self.command, Style::default().fg(theme.text)),
        ])];

        if let Some(ref output) = self.output {
            lines.push(Line::from(""));
            for line in output.lines().take(15) {
                lines.push(Line::from(Span::styled(
                    line.to_string(),
                    Style::default().fg(theme.text),
                )));
            }
            if output.lines().count() > 15 {
                lines.push(Line::from(Span::styled(
                    "... (output truncated)",
                    Style::default().fg(theme.text_muted),
                )));
            }
        }

        if let Some(code) = self.exit_code {
            lines.push(Line::from(""));
            let status_text = if code == 0 {
                format!("Exit code: {code}")
            } else {
                format!("Exit code: {code} (failed)")
            };
            lines.push(Line::from(Span::styled(
                status_text,
                Style::default().fg(status_color),
            )));
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(status_color)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Read tool view.
#[derive(Debug)]
pub struct ReadToolView {
    /// File path.
    pub file_path: String,
    /// Content.
    pub content: Option<String>,
    /// Line range.
    pub line_range: Option<(usize, usize)>,
}

impl ReadToolView {
    #[must_use]
    /// New.
    pub const fn new(file_path: String) -> Self {
        Self {
            file_path,
            content: None,
            line_range: None,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let mut lines = vec![Line::from(vec![
            Span::styled("📖 ", Style::default()),
            Span::styled(&self.file_path, Style::default().fg(theme.primary)),
            if let Some((start, end)) = self.line_range {
                Span::styled(
                    format!(" (lines {start}-{end})"),
                    Style::default().fg(theme.text_muted),
                )
            } else {
                Span::raw("")
            },
        ])];

        if let Some(ref content) = self.content {
            lines.push(Line::from(""));
            for (i, line) in content.lines().take(20).enumerate() {
                let line_num = if let Some((start, _)) = self.line_range {
                    start + i
                } else {
                    i + 1
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("{line_num:4} "),
                        Style::default().fg(theme.text_muted),
                    ),
                    Span::styled(line.to_string(), Style::default().fg(theme.text)),
                ]));
            }
            if content.lines().count() > 20 {
                lines.push(Line::from(Span::styled(
                    "... (content truncated)",
                    Style::default().fg(theme.text_muted),
                )));
            }
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(theme.info)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Write tool view.
#[derive(Debug)]
pub struct WriteToolView {
    /// File path.
    pub file_path: String,
    /// Content preview.
    pub content_preview: Option<String>,
    /// Written.
    pub written: bool,
}

impl WriteToolView {
    #[must_use]
    /// New.
    pub const fn new(file_path: String) -> Self {
        Self {
            file_path,
            content_preview: None,
            written: false,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let status_icon = if self.written { "✓" } else { "..." };
        let status_color = if self.written {
            theme.success
        } else {
            theme.text_muted
        };

        let mut lines = vec![Line::from(vec![
            Span::styled(status_icon, Style::default().fg(status_color)),
            Span::raw(" "),
            Span::styled(&self.file_path, Style::default().fg(theme.primary)),
        ])];

        if let Some(ref preview) = self.content_preview {
            lines.push(Line::from(""));
            for line in preview.lines().take(5) {
                lines.push(Line::from(Span::styled(
                    format!("  {line}"),
                    Style::default().fg(theme.text_muted),
                )));
            }
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(status_color)),
        );

        frame.render_widget(paragraph, area);
    }
}
