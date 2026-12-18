use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph},
    Frame,
};

use crate::theme::Theme;

#[derive(Clone, Debug)]
/// Model.
pub struct Model {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Provider.
    pub provider: String,
    /// Context window.
    pub context_window: u64,
    /// Is running.
    pub is_running: bool,
    /// Engine.
    pub engine: Option<String>,
}

#[derive(Clone, Debug, Default)]
/// Cobalt server header.
pub struct CobaltServerHeader {
    /// Connected.
    pub connected: bool,
    /// Origin.
    pub origin: Option<String>,
    /// Engine.
    pub engine: Option<String>,
    /// Unning.
    pub running: bool,
    /// Active model.
    pub active_model: Option<String>,
}

#[derive(Clone, Debug)]
enum DisplayRow {
    Header(String),
    Placeholder(String),
    Model(usize),
}

/// Model select dialog.
#[derive(Debug)]
pub struct ModelSelectDialog {
    models: Vec<Model>,
    rows: Vec<DisplayRow>,
    query: String,
    state: ListState,
    open: bool,
    cobalt: CobaltServerHeader,
}

impl ModelSelectDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            models: Vec::new(),
            rows: Vec::new(),
            query: String::new(),
            state: ListState::default(),
            open: false,
            cobalt: CobaltServerHeader::default(),
        }
    }

    /// Set cobalt header.
    pub fn set_cobalt_header(&mut self, header: CobaltServerHeader) {
        self.cobalt = header;
    }

    /// Set models.
    pub fn set_models(&mut self, models: Vec<Model>) {
        self.models = models;
        self.rebuild_rows();
    }

    /// Open.
    pub fn open(&mut self) {
        self.open = true;
        self.query.clear();
        self.rebuild_rows();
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
        self.rebuild_rows();
    }

    /// Handle backspace.
    pub fn handle_backspace(&mut self) {
        self.query.pop();
        self.rebuild_rows();
    }

    /// Move up.
    pub fn move_up(&mut self) {
        let Some(current) = self.state.selected() else {
            self.select_first_model();
            return;
        };
        for idx in (0..current).rev() {
            if matches!(self.rows.get(idx), Some(DisplayRow::Model(_))) {
                self.state.select(Some(idx));
                return;
            }
        }
    }

    /// Move down.
    pub fn move_down(&mut self) {
        let Some(current) = self.state.selected() else {
            self.select_first_model();
            return;
        };
        for idx in (current + 1)..self.rows.len() {
            if matches!(self.rows.get(idx), Some(DisplayRow::Model(_))) {
                self.state.select(Some(idx));
                return;
            }
        }
    }

    #[must_use]
    /// Selected model.
    pub fn selected_model(&self) -> Option<&Model> {
        self.state
            .selected()
            .and_then(|row_idx| self.rows.get(row_idx))
            .and_then(|row| match row {
                DisplayRow::Model(model_idx) => self.models.get(*model_idx),
                _ => None,
            })
    }

    fn select_first_model(&mut self) {
        let first = self
            .rows
            .iter()
            .position(|r| matches!(r, DisplayRow::Model(_)));
        self.state.select(first);
    }

    fn rebuild_rows(&mut self) {
        let query_lower = self.query.to_lowercase();
        let matches_query = |m: &Model| {
            query_lower.is_empty()
                || m.name.to_lowercase().contains(&query_lower)
                || m.provider.to_lowercase().contains(&query_lower)
                || m.id.to_lowercase().contains(&query_lower)
                || m.engine
                    .as_deref()
                    .is_some_and(|e| e.to_lowercase().contains(&query_lower))
        };

        let mut running_local: Vec<usize> = Vec::new();
        let mut available_local: Vec<usize> = Vec::new();
        let mut cloud: Vec<usize> = Vec::new();

        for (idx, m) in self.models.iter().enumerate() {
            if !matches_query(m) {
                continue;
            }
            if m.provider == "local-ai" {
                if m.is_running && running_local.is_empty() {
                    running_local.push(idx);
                } else {
                    available_local.push(idx);
                }
            } else {
                cloud.push(idx);
            }
        }

        let mut rows = Vec::new();

        // Category 1: Current running model on Cobalt Server (at most one)
        rows.push(DisplayRow::Header("CURRENT MODEL (RUNNING)".to_string()));
        if running_local.is_empty() {
            let msg = if self.cobalt.connected {
                "  (no model currently running — select one below to load)"
            } else {
                "  (Cobalt Server not connected — run /connect)"
            };
            rows.push(DisplayRow::Placeholder(msg.to_string()));
        } else {
            for idx in running_local {
                rows.push(DisplayRow::Model(idx));
            }
        }

        // Category 2: Available models on Cobalt Server to switch to
        rows.push(DisplayRow::Header(
            "AVAILABLE MODELS (SELECT TO SWITCH)".to_string(),
        ));
        if available_local.is_empty() {
            let msg = if self.cobalt.connected {
                "  (no other models found on Cobalt Server)"
            } else {
                "  (connect to Cobalt Server via /connect to list models)"
            };
            rows.push(DisplayRow::Placeholder(msg.to_string()));
        } else {
            for idx in available_local {
                rows.push(DisplayRow::Model(idx));
            }
        }

        // Optional Category 3: Cloud models (only if any cloud providers are connected)
        if !cloud.is_empty() {
            rows.push(DisplayRow::Header("CLOUD MODELS".to_string()));
            for idx in cloud {
                rows.push(DisplayRow::Model(idx));
            }
        }

        self.rows = rows;
        self.select_first_model();
    }

    /// Ender.
    #[expect(
        clippy::too_many_lines,
        reason = "single dialog render composing status, search, list and footer in one layout"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let dialog_width = 72u16.min(area.width.saturating_sub(4)).max(44);
        let dialog_height = (u16::try_from(self.rows.len())
            .unwrap_or(u16::MAX)
            .saturating_add(8))
        .clamp(12, area.height.saturating_sub(4).max(12))
        .min(24);
        let dialog_area = centered_rect(dialog_width, dialog_height, area);

        frame.render_widget(Clear, dialog_area);

        let block = Block::default()
            .title(Span::styled(
                " Models — Cobalt Server ",
                Style::default()
                    .fg(theme.primary)
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));

        let inner_area = super::dialog_inner(block.inner(dialog_area));
        frame.render_widget(block, dialog_area);

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1), // Cobalt Server status line
                Constraint::Length(1), // Search input
                Constraint::Length(1), // Spacer
                Constraint::Min(1),    // Categorized model list
                Constraint::Length(1), // Footer help
            ])
            .split(inner_area);

        // Status banner showing engine & connection state
        let origin = self
            .cobalt
            .origin
            .as_deref()
            .unwrap_or("http://debian.local:8080");
        let status_line = if self.cobalt.connected {
            let engine = self.cobalt.engine.as_deref().unwrap_or("unknown");
            let state_label = if self.cobalt.running {
                "running"
            } else {
                "idle"
            };
            let state_color = if self.cobalt.running {
                theme.success
            } else {
                theme.warning
            };
            Line::from(vec![
                Span::styled("● ", Style::default().fg(theme.success)),
                Span::styled(
                    format!("Cobalt Server ({origin})  "),
                    Style::default().fg(theme.text),
                ),
                Span::styled("Engine: ", Style::default().fg(theme.text_muted)),
                Span::styled(
                    engine.to_uppercase(),
                    Style::default()
                        .fg(theme.primary)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" ({state_label})"),
                    Style::default().fg(state_color),
                ),
            ])
        } else {
            Line::from(vec![
                Span::styled("◯ ", Style::default().fg(theme.text_muted)),
                Span::styled(
                    format!("Cobalt Server ({origin}) — disconnected  "),
                    Style::default().fg(theme.text_muted),
                ),
                Span::styled("/connect", Style::default().fg(theme.primary)),
            ])
        };
        frame.render_widget(Paragraph::new(status_line), chunks[0]);

        let search_line = Line::from(vec![
            Span::styled("> ", Style::default().fg(theme.primary)),
            Span::styled(&self.query, Style::default().fg(theme.text)),
            Span::styled("▏", Style::default().fg(theme.primary)),
        ]);
        frame.render_widget(Paragraph::new(search_line), chunks[1]);

        let selected_row = self.state.selected();
        let items: Vec<ListItem<'_>> = self
            .rows
            .iter()
            .enumerate()
            .map(|(row_idx, row)| match row {
                DisplayRow::Header(title) => ListItem::new(Line::from(Span::styled(
                    title.as_str(),
                    Style::default()
                        .fg(theme.primary)
                        .add_modifier(Modifier::BOLD),
                ))),
                DisplayRow::Placeholder(msg) => ListItem::new(Line::from(Span::styled(
                    msg.as_str(),
                    Style::default().fg(theme.text_muted),
                ))),
                DisplayRow::Model(model_idx) => {
                    let m = &self.models[*model_idx];
                    let is_selected = selected_row == Some(row_idx);
                    let row_bg = if is_selected {
                        Style::default().bg(theme.background_element)
                    } else {
                        Style::default()
                    };
                    let name_style = if is_selected {
                        Style::default()
                            .fg(theme.primary)
                            .bg(theme.background_element)
                            .add_modifier(Modifier::BOLD)
                    } else if m.is_running {
                        Style::default()
                            .fg(theme.success)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(theme.text)
                    };

                    let icon = if m.is_running {
                        Span::styled("  ● ", Style::default().fg(theme.success).patch(row_bg))
                    } else {
                        Span::styled("  ○ ", Style::default().fg(theme.text_muted).patch(row_bg))
                    };

                    let mut meta_parts = Vec::new();
                    if let Some(ref eng) = m.engine {
                        meta_parts.push(eng.clone());
                    } else if m.provider != "local-ai" {
                        meta_parts.push(m.provider.clone());
                    }
                    if m.context_window > 0 {
                        meta_parts.push(format!("{}k ctx", m.context_window / 1024));
                    }
                    let meta = if meta_parts.is_empty() {
                        String::new()
                    } else {
                        format!("  [{}]", meta_parts.join(" • "))
                    };

                    let mut spans = vec![
                        icon,
                        Span::styled(&m.name, name_style),
                        Span::styled(meta, Style::default().fg(theme.text_muted).patch(row_bg)),
                    ];
                    if m.is_running {
                        spans.push(Span::styled(
                            "  ACTIVE",
                            Style::default()
                                .fg(theme.success)
                                .add_modifier(Modifier::BOLD)
                                .patch(row_bg),
                        ));
                    }
                    ListItem::new(Line::from(spans))
                }
            })
            .collect();

        let list = List::new(items);
        frame.render_stateful_widget(list, chunks[3], &mut self.state.clone());

        let footer = Paragraph::new(Line::from(vec![
            Span::styled("[↑↓] Select  ", Style::default().fg(theme.text_muted)),
            Span::styled(
                "[Enter] Load / Switch  ",
                Style::default().fg(theme.success),
            ),
            Span::styled("[Esc] Close", Style::default().fg(theme.text_muted)),
        ]));
        frame.render_widget(footer, chunks[4]);
    }
}

impl Default for ModelSelectDialog {
    fn default() -> Self {
        Self::new()
    }
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    super::centered_rect(width, height, area)
}
