use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};

use super::diff::DiffView;
use super::tool_call::ToolCallStatus;
use crate::context::TodoStatus;
use crate::theme::Theme;

/// Glob tool view.
#[derive(Debug)]
pub struct GlobToolView {
    /// Pattern.
    pub pattern: String,
    /// Matches.
    pub matches: Option<Vec<String>>,
}

impl GlobToolView {
    #[must_use]
    /// New.
    pub const fn new(pattern: String) -> Self {
        Self {
            pattern,
            matches: None,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let count = self.matches.as_ref().map_or(0, Vec::len);

        let line = Line::from(vec![
            Span::styled("glob ", Style::default().fg(theme.primary)),
            Span::styled(&self.pattern, Style::default().fg(theme.text)),
            Span::styled(
                format!(" ({count} matches)"),
                Style::default().fg(theme.text_muted),
            ),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// Grep tool view.
#[derive(Debug)]
pub struct GrepToolView {
    /// Pattern.
    pub pattern: String,
    /// Path.
    pub path: Option<String>,
    /// Matches.
    pub matches: Option<u32>,
}

impl GrepToolView {
    #[must_use]
    /// New.
    pub const fn new(pattern: String) -> Self {
        Self {
            pattern,
            path: None,
            matches: None,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let count = self.matches.unwrap_or(0);

        let line = Line::from(vec![
            Span::styled("grep ", Style::default().fg(theme.primary)),
            Span::styled(&self.pattern, Style::default().fg(theme.text)),
            self.path.as_ref().map_or_else(
                || Span::raw(""),
                |p| Span::styled(format!(" in {p}"), Style::default().fg(theme.text_muted)),
            ),
            Span::styled(
                format!(" ({count} matches)"),
                Style::default().fg(theme.text_muted),
            ),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// List tool view.
#[derive(Debug)]
pub struct ListToolView {
    /// Path.
    pub path: String,
}

impl ListToolView {
    #[must_use]
    /// New.
    pub const fn new(path: String) -> Self {
        Self { path }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let line = Line::from(vec![
            Span::styled("list ", Style::default().fg(theme.primary)),
            Span::styled(&self.path, Style::default().fg(theme.text)),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// Webfetch tool view.
#[derive(Debug)]
pub struct WebfetchToolView {
    /// Url.
    pub url: String,
}

impl WebfetchToolView {
    #[must_use]
    /// New.
    pub const fn new(url: String) -> Self {
        Self { url }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let display_url = if self.url.chars().count() > 50 {
            format!("{}...", self.url.chars().take(47).collect::<String>())
        } else {
            self.url.clone()
        };

        let line = Line::from(vec![
            Span::styled("webfetch ", Style::default().fg(theme.primary)),
            Span::styled(display_url, Style::default().fg(theme.text)),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// Websearch tool view.
#[derive(Debug)]
pub struct WebsearchToolView {
    /// Query.
    pub query: String,
    /// Esults.
    pub results: Option<u32>,
}

impl WebsearchToolView {
    #[must_use]
    /// New.
    pub const fn new(query: String) -> Self {
        Self {
            query,
            results: None,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let count = self.results.unwrap_or(0);

        let line = Line::from(vec![
            Span::styled("websearch ", Style::default().fg(theme.primary)),
            Span::styled(&self.query, Style::default().fg(theme.text)),
            Span::styled(
                format!(" ({count} results)"),
                Style::default().fg(theme.text_muted),
            ),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// Task tool view.
#[derive(Debug)]
pub struct TaskToolView {
    /// Task name.
    pub task_name: String,
    /// Category.
    pub category: Option<String>,
    /// Status.
    pub status: ToolCallStatus,
}

impl TaskToolView {
    #[must_use]
    /// New.
    pub const fn new(task_name: String) -> Self {
        Self {
            task_name,
            category: None,
            status: ToolCallStatus::Running,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let status_icon = match self.status {
            ToolCallStatus::Pending => "◯",
            ToolCallStatus::Running => "◐",
            ToolCallStatus::Completed => "●",
            ToolCallStatus::Failed => "✗",
        };

        let status_color = match self.status {
            ToolCallStatus::Pending => theme.text_muted,
            ToolCallStatus::Running => theme.warning,
            ToolCallStatus::Completed => theme.success,
            ToolCallStatus::Failed => theme.error,
        };

        let lines = vec![Line::from(vec![
            Span::styled(status_icon, Style::default().fg(status_color)),
            Span::raw(" "),
            Span::styled("task ", Style::default().fg(theme.primary)),
            Span::styled(
                &self.task_name,
                Style::default().fg(theme.text).add_modifier(Modifier::BOLD),
            ),
            self.category.as_ref().map_or_else(
                || Span::raw(""),
                |cat| Span::styled(format!(" [{cat}]"), Style::default().fg(theme.text_muted)),
            ),
        ])];

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(status_color)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Skill tool view.
#[derive(Debug)]
pub struct SkillToolView {
    /// Skill name.
    pub skill_name: String,
}

impl SkillToolView {
    #[must_use]
    /// New.
    pub const fn new(skill_name: String) -> Self {
        Self { skill_name }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let line = Line::from(vec![
            Span::styled("skill ", Style::default().fg(theme.primary)),
            Span::styled(&self.skill_name, Style::default().fg(theme.text)),
        ]);

        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, area);
    }
}

/// Edit tool view.
#[derive(Debug)]
pub struct EditToolView {
    /// File path.
    pub file_path: String,
    /// Diff content.
    pub diff_content: String,
    /// Diagnostics.
    pub diagnostics: Vec<String>,
}

impl EditToolView {
    #[must_use]
    /// New.
    pub const fn new(file_path: String, diff_content: String) -> Self {
        Self {
            file_path,
            diff_content,
            diagnostics: Vec::new(),
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let mut lines = vec![Line::from(vec![
            Span::styled(
                "edit ",
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(&self.file_path, Style::default().fg(theme.text)),
        ])];

        // Render diff using DiffView
        if !self.diff_content.is_empty() {
            let diff_view = DiffView::new().with_content(&self.diff_content);
            lines.extend(diff_view.to_lines(theme));
        }

        // Render diagnostics if any
        if !self.diagnostics.is_empty() {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "Diagnostics:",
                Style::default()
                    .fg(theme.warning)
                    .add_modifier(Modifier::BOLD),
            )));
            for diag in &self.diagnostics {
                lines.push(Line::from(Span::styled(
                    format!("  {diag}"),
                    Style::default().fg(theme.warning),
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

/// Apply patch tool view.
#[derive(Debug)]
pub struct ApplyPatchToolView {
    /// Files.
    pub files: Vec<String>,
    /// Diff content.
    pub diff_content: String,
}

impl ApplyPatchToolView {
    #[must_use]
    /// New.
    pub fn new(diff_content: String) -> Self {
        // Extract file paths from diff headers
        let files: Vec<String> = diff_content
            .lines()
            .filter_map(|line| {
                line.strip_prefix("+++ b/")
                    .or_else(|| line.strip_prefix("+++ "))
                    .map(ToString::to_string)
            })
            .collect();

        Self {
            files,
            diff_content,
        }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let mut lines = vec![Line::from(vec![
            Span::styled(
                "apply_patch ",
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({} files)", self.files.len()),
                Style::default().fg(theme.text_muted),
            ),
        ])];

        // List affected files
        for file in &self.files {
            lines.push(Line::from(vec![
                Span::styled("  ", Style::default()),
                Span::styled(file.as_str(), Style::default().fg(theme.info)),
            ]));
        }

        // Render diff
        if !self.diff_content.is_empty() {
            lines.push(Line::from(""));
            let diff_view = DiffView::new().with_content(&self.diff_content);
            lines.extend(diff_view.to_lines(theme));
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(theme.info)),
        );

        frame.render_widget(paragraph, area);
    }
}

/// Todo write tool view.
#[derive(Debug)]
pub struct TodoWriteToolView {
    /// Items.
    pub items: Vec<(String, TodoStatus)>,
}

impl TodoWriteToolView {
    #[must_use]
    /// New.
    pub const fn new(items: Vec<(String, TodoStatus)>) -> Self {
        Self { items }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let mut lines = vec![Line::from(Span::styled(
            "Todo List",
            Style::default()
                .fg(theme.primary)
                .add_modifier(Modifier::BOLD),
        ))];

        for (content, status) in &self.items {
            let (icon, color) = match status {
                TodoStatus::InProgress => ("◐", theme.warning),
                TodoStatus::Completed => ("●", theme.success),
                TodoStatus::Pending | TodoStatus::Cancelled => ("○", theme.text_muted),
            };

            lines.push(Line::from(vec![
                Span::styled(format!("  {icon} "), Style::default().fg(color)),
                Span::styled(content.as_str(), Style::default().fg(theme.text)),
            ]));
        }

        let paragraph = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(theme.primary)),
        );

        frame.render_widget(paragraph, area);
    }
}
