use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug)]
/// Stash item.
pub struct StashItem {
    /// Input.
    pub input: String,
    /// Created at.
    pub created_at: i64,
}

/// Prompt stash dialog.
#[derive(Debug)]
pub struct PromptStashDialog {
    entries: Vec<StashItem>,
    filtered: Vec<usize>,
    query: String,
    state: ListState,
    open: bool,
}

impl PromptStashDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        let mut state = ListState::default();
        state.select(Some(0));
        Self {
            entries: Vec::new(),
            filtered: Vec::new(),
            query: String::new(),
            state,
            open: false,
        }
    }

    /// Set entries.
    pub fn set_entries(&mut self, entries: Vec<StashItem>) {
        self.entries = entries;
        self.filter();
    }

    /// Open.
    pub fn open(&mut self) {
        self.open = true;
        self.query.clear();
        self.filter();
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

    /// Handle input.
    pub fn handle_input(&mut self, c: char) {
        self.query.push(c);
        self.filter();
    }

    /// Handle backspace.
    pub fn handle_backspace(&mut self) {
        self.query.pop();
        self.filter();
    }

    /// Move up.
    pub fn move_up(&mut self) {
        if let Some(selected) = self.state.selected() {
            if selected > 0 {
                self.state.select(Some(selected - 1));
            }
        }
    }

    /// Move down.
    pub fn move_down(&mut self) {
        if let Some(selected) = self.state.selected() {
            if selected < self.filtered.len().saturating_sub(1) {
                self.state.select(Some(selected + 1));
            }
        }
    }

    #[must_use]
    /// Selected index.
    pub fn selected_index(&self) -> Option<usize> {
        self.state
            .selected()
            .and_then(|idx| self.filtered.get(idx))
            .copied()
    }

    /// Emove selected.
    pub fn remove_selected(&mut self) -> Option<usize> {
        let index = self.selected_index()?;
        if index >= self.entries.len() {
            return None;
        }
        self.entries.remove(index);
        self.filter();
        Some(index)
    }

    fn filter(&mut self) {
        let query = self.query.to_ascii_lowercase();
        self.filtered = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.input.to_ascii_lowercase().contains(&query))
            .map(|(idx, _)| idx)
            .collect();
        self.state.select(if self.filtered.is_empty() {
            None
        } else {
            Some(0)
        });
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let dialog_area = centered_rect(84, 20, area);
        frame.render_widget(Clear, dialog_area);

        let block = Block::default()
            .title(Span::styled(
                " Prompt Stash ",
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));
        let inner = super::dialog_inner(block.inner(dialog_area));
        frame.render_widget(block, dialog_area);

        let layout = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(1),
                Constraint::Length(1),
            ])
            .split(inner);

        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("> ", Style::default().fg(theme.primary)),
                Span::styled(&self.query, Style::default().fg(theme.text)),
                Span::styled("▏", Style::default().fg(theme.primary)),
            ])),
            layout[0],
        );

        let items = self
            .filtered
            .iter()
            .filter_map(|idx| self.entries.get(*idx))
            .map(|entry| {
                let preview = entry.input.lines().next().unwrap_or_default().trim();
                let time = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(entry.created_at)
                    .map_or_else(
                        || "-".to_string(),
                        |dt| {
                            dt.with_timezone(&chrono::Local)
                                .format("%m-%d %H:%M")
                                .to_string()
                        },
                    );
                ListItem::new(Line::from(vec![
                    Span::styled(preview, Style::default().fg(theme.text)),
                    Span::styled(format!("  {time}"), Style::default().fg(theme.text_muted)),
                ]))
            })
            .collect::<Vec<_>>();

        frame.render_stateful_widget(
            List::new(items).highlight_style(
                Style::default()
                    .bg(theme.background_element)
                    .add_modifier(Modifier::BOLD),
            ),
            layout[1],
            &mut self.state.clone(),
        );

        frame.render_widget(
            Paragraph::new("Enter load  d delete  Esc close")
                .style(Style::default().fg(theme.text_muted)),
            layout[2],
        );
    }
}

impl Default for PromptStashDialog {
    fn default() -> Self {
        Self::new()
    }
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    super::centered_rect(width, height, area)
}
