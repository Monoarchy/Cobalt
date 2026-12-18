use ratatui::{
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug)]
/// Tag.
pub struct Tag {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Color.
    pub color: Option<String>,
}

/// Tag dialog.
#[derive(Debug)]
pub struct TagDialog {
    /// Tags.
    pub tags: Vec<Tag>,
    /// Selected tags.
    pub selected_tags: Vec<String>,
    /// State.
    pub state: ListState,
    /// Open.
    pub open: bool,
}

impl TagDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            tags: Vec::new(),
            selected_tags: Vec::new(),
            state: ListState::default(),
            open: false,
        }
    }

    /// Open.
    pub fn open(&mut self) {
        self.open = true;
        self.state.select(Some(0));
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

    /// Set tags.
    pub fn set_tags(&mut self, tags: Vec<Tag>) {
        self.tags = tags;
    }

    /// Toggle selection.
    pub fn toggle_selection(&mut self) {
        if let Some(selected) = self.state.selected() {
            if let Some(tag) = self.tags.get(selected) {
                if self.selected_tags.contains(&tag.id) {
                    self.selected_tags.retain(|id| id != &tag.id);
                } else {
                    self.selected_tags.push(tag.id.clone());
                }
            }
        }
    }

    /// Move up.
    pub fn move_up(&mut self) {
        if let Some(selected) = self.state.selected() {
            let new = selected.saturating_sub(1);
            self.state.select(Some(new));
        }
    }

    /// Move down.
    pub fn move_down(&mut self) {
        if let Some(selected) = self.state.selected() {
            let new = (selected + 1).min(self.tags.len().saturating_sub(1));
            self.state.select(Some(new));
        }
    }

    #[must_use]
    /// Selected tags.
    pub fn selected_tags(&self) -> &[String] {
        &self.selected_tags
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open || self.tags.is_empty() {
            return;
        }

        let height = u16::try_from(self.tags.len())
            .unwrap_or(u16::MAX)
            .saturating_add(2)
            .min(15);
        let width = 40u16;
        let popup_area = super::centered_rect(width, height, area);
        frame.render_widget(Clear, popup_area);
        let block = Block::default()
            .title(" Select Tags ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));
        let content_area = super::dialog_inner(block.inner(popup_area));

        let items: Vec<ListItem<'_>> = self
            .tags
            .iter()
            .map(|tag| {
                let is_checked = self.selected_tags.contains(&tag.id);
                let check_mark = if is_checked { "☑" } else { "☐" };
                ListItem::new(Line::from(vec![
                    Span::styled(check_mark, Style::default().fg(theme.primary)),
                    Span::styled(format!(" {}", tag.name), Style::default().fg(theme.text)),
                ]))
            })
            .collect();

        frame.render_widget(block, popup_area);

        let list = List::new(items).highlight_style(Style::default().fg(theme.primary));

        frame.render_widget(list, content_area);
    }
}

impl Default for TagDialog {
    fn default() -> Self {
        Self::new()
    }
}
