use ratatui::prelude::Stylize;
use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::Style,
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph},
    Frame,
};
use serde_json::{json, Value};

use crate::theme::Theme;

#[derive(Clone, Debug)]
pub struct RemoteModelFile {
    pub name: String,
    pub path: String,
}

#[derive(Clone, Debug)]
pub struct RemoteModelItem {
    pub id: String,
    pub is_ngram_folder: bool,
    pub folder_files: Vec<RemoteModelFile>,
    pub model_file: String,
    pub engram_table_file: Option<String>,
    pub ngram_storage: String, // "nvme" | "ram"
    pub ctx_size: u32,
    pub is_active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelConfigView {
    List,
    Edit,
}

/// Model config dialog.
#[derive(Debug)]
pub struct ModelConfigDialog {
    /// Open.
    pub open: bool,
    /// Server origin.
    pub server_origin: String,
    /// Models.
    pub models: Vec<RemoteModelItem>,
    /// List state.
    pub list_state: ListState,
    /// View.
    pub view: ModelConfigView,
    /// Edit cursor.
    pub edit_cursor: usize,
    /// Editing.
    pub editing: Option<RemoteModelItem>,
    /// Status msg.
    pub status_msg: Option<String>,
}

impl ModelConfigDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            open: false,
            server_origin: "http://debian.local:8080".to_string(),
            models: Vec::new(),
            list_state: ListState::default(),
            view: ModelConfigView::List,
            edit_cursor: 0,
            editing: None,
            status_msg: None,
        }
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Close.
    pub fn close(&mut self) {
        self.open = false;
        self.view = ModelConfigView::List;
        self.editing = None;
        self.status_msg = None;
    }

    /// Open with origin.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "signature keeps caller ergonomics and mirrors owned API"
    )]
    pub fn open_with_origin(&mut self, origin: String) {
        self.server_origin = origin.trim_end_matches('/').to_string();
        self.open = true;
        self.view = ModelConfigView::List;
        self.editing = None;
        self.status_msg = None;
        self.refresh_from_server();
    }

    /// Efresh from server.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is bounded by domain constraints; cast is intentional"
    )]
    pub fn refresh_from_server(&mut self) {
        let url = format!("{}/api/v1/cobalt/models", self.server_origin);
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());

        match client.get(&url).send() {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(val) = resp.json::<Value>() {
                    let active = val
                        .get("active_model")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let mut items = Vec::new();
                    if let Some(arr) = val.get("models").and_then(Value::as_array) {
                        for m in arr {
                            let id = m
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            if id.is_empty() {
                                continue;
                            }
                            let is_ngram_folder = m
                                .get("is_ngram_folder")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let folder_files = m
                                .get("folder_files")
                                .and_then(Value::as_array)
                                .map_or_default(|ff| {
                                    ff.iter()
                                        .filter_map(|f| {
                                            Some(RemoteModelFile {
                                                name: f.get("name")?.as_str()?.to_string(),
                                                path: f.get("path")?.as_str()?.to_string(),
                                            })
                                        })
                                        .collect()
                                });
                            let cfg = m.get("config");
                            let model_file = cfg
                                .and_then(|c| c.get("model_file"))
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let engram_table_file = cfg
                                .and_then(|c| c.get("engram_table_file"))
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let ngram_storage = cfg
                                .and_then(|c| c.get("ngram_storage"))
                                .and_then(Value::as_str)
                                .unwrap_or("nvme")
                                .to_string();
                            let ctx_size = cfg
                                .and_then(|c| c.get("ctx_size"))
                                .and_then(Value::as_u64)
                                .unwrap_or(8192) as u32;
                            let is_active = active.as_deref() == Some(id.as_str());
                            items.push(RemoteModelItem {
                                id,
                                is_ngram_folder,
                                folder_files,
                                model_file,
                                engram_table_file,
                                ngram_storage,
                                ctx_size,
                                is_active,
                            });
                        }
                    }
                    self.models = items;
                    if self.models.is_empty() {
                        self.list_state.select(None);
                    } else {
                        self.list_state.select(Some(0));
                    }
                    self.status_msg = Some(format!(
                        "Connected to Cobalt Server ({})",
                        self.server_origin
                    ));
                }
            }
            Ok(resp) => {
                self.models.clear();
                self.status_msg = Some(format!(
                    "Cobalt Server returned {} — make sure cobalt-server is running at {}",
                    resp.status(),
                    self.server_origin
                ));
            }
            Err(err) => {
                self.models.clear();
                self.status_msg = Some(format!(
                    "Cannot reach Cobalt Server at {}: {}",
                    self.server_origin, err
                ));
            }
        }
    }

    /// Move up.
    pub fn move_up(&mut self) {
        match self.view {
            ModelConfigView::List => {
                if let Some(i) = self.list_state.selected() {
                    self.list_state.select(Some(i.saturating_sub(1)));
                }
            }
            ModelConfigView::Edit => {
                self.edit_cursor = self.edit_cursor.saturating_sub(1);
            }
        }
    }

    /// Move down.
    pub fn move_down(&mut self) {
        match self.view {
            ModelConfigView::List => {
                if let Some(i) = self.list_state.selected() {
                    let next = (i + 1).min(self.models.len().saturating_sub(1));
                    self.list_state.select(Some(next));
                }
            }
            ModelConfigView::Edit => {
                self.edit_cursor = (self.edit_cursor + 1).min(4);
            }
        }
    }

    /// Returns `Some(message)` when a remote save or switch occurred (so App can refresh models).
    pub fn handle_enter(&mut self) -> Option<String> {
        match self.view {
            ModelConfigView::List => {
                let selected = self
                    .list_state
                    .selected()
                    .and_then(|i| self.models.get(i))
                    .cloned()?;
                self.editing = Some(selected);
                self.edit_cursor = 0;
                self.view = ModelConfigView::Edit;
                None
            }
            ModelConfigView::Edit => {
                let mut item = self.editing.clone()?;
                match self.edit_cursor {
                    0 => {
                        // Cycle engram table (Not the Model)
                        if !item.folder_files.is_empty() {
                            let mut options: Vec<Option<String>> = item
                                .folder_files
                                .iter()
                                .map(|f| Some(f.path.clone()))
                                .collect();
                            options.push(None);
                            let cur_idx = options
                                .iter()
                                .position(|o| o == &item.engram_table_file)
                                .unwrap_or(options.len() - 1);
                            let next = options[(cur_idx + 1) % options.len()].clone();
                            item.engram_table_file.clone_from(&next);
                            if let Some(ref et) = next {
                                if item.model_file == *et {
                                    if let Some(other) =
                                        item.folder_files.iter().find(|f| f.path != *et)
                                    {
                                        item.model_file.clone_from(&other.path);
                                    }
                                }
                            }
                            self.editing = Some(item);
                        }
                        None
                    }
                    1 => {
                        item.ngram_storage = if item.ngram_storage == "nvme" {
                            "ram".to_string()
                        } else {
                            "nvme".to_string()
                        };
                        self.editing = Some(item);
                        None
                    }
                    2 => {
                        item.ctx_size = match item.ctx_size {
                            4096 => 8192,
                            8192 => 16384,
                            16384 => 32768,
                            32768 => 65536,
                            _ => 4096,
                        };
                        self.editing = Some(item);
                        None
                    }
                    3 => {
                        // Save to cobalt-server
                        let res = self.post_model_config(&item);
                        self.refresh_from_server();
                        self.view = ModelConfigView::List;
                        Some(res)
                    }
                    4 => {
                        // Save + switch active model on cobalt-server
                        let _unused = self.post_model_config(&item);
                        let res = self.post_switch_model(&item.id);
                        self.refresh_from_server();
                        self.view = ModelConfigView::List;
                        Some(res)
                    }
                    _ => None,
                }
            }
        }
    }

    /// Handle esc.
    pub fn handle_esc(&mut self) {
        match self.view {
            ModelConfigView::Edit => {
                self.view = ModelConfigView::List;
                self.editing = None;
            }
            ModelConfigView::List => {
                self.close();
            }
        }
    }

    fn post_model_config(&self, item: &RemoteModelItem) -> String {
        let url = format!("{}/api/v1/cobalt/modelconfig", self.server_origin);
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());

        let payload = json!({
            "id": item.id,
            "model_file": item.model_file,
            "engram_table_file": item.engram_table_file,
            "clear_engram_table": item.engram_table_file.is_none(),
            "ngram_storage": item.ngram_storage,
            "ctx_size": item.ctx_size,
            "reload": item.is_active,
        });

        match client.post(&url).json(&payload).send() {
            Ok(resp) if resp.status().is_success() => format!(
                "Saved /modelconfig for {} (ngram={})",
                item.id,
                item.ngram_storage.to_uppercase()
            ),
            Ok(resp) => format!("Failed saving /modelconfig ({})", resp.status()),
            Err(e) => format!("Failed saving /modelconfig: {e}"),
        }
    }

    fn post_switch_model(&self, model_id: &str) -> String {
        let url = format!("{}/api/v1/cobalt/switch", self.server_origin);
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());

        let payload = json!({
            "id": model_id,
            "wait_healthy": false,
        });

        match client.post(&url).json(&payload).send() {
            Ok(resp) if resp.status().is_success() => {
                format!("Switched Cobalt Server to {model_id}")
            }
            Ok(resp) => format!("Failed switching model ({})", resp.status()),
            Err(e) => format!("Failed switching model: {e}"),
        }
    }

    /// Ender.
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive single-purpose routine kept together for readability"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let popup_area = super::centered_rect(76, 19, area);
        frame.render_widget(Clear, popup_area);

        let title = match self.view {
            ModelConfigView::List => " /modelconfig — Cobalt Server Models ",
            ModelConfigView::Edit => " /modelconfig — Edit Model & Engram Table ",
        };
        let block = Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .style(Style::default().bg(theme.background_panel));
        let content_area = super::dialog_inner(block.inner(popup_area));
        frame.render_widget(block, popup_area);

        match self.view {
            ModelConfigView::List => {
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(2),
                        Constraint::Min(1),
                        Constraint::Length(1),
                    ])
                    .split(content_area);

                let status_line = self
                    .status_msg
                    .as_deref()
                    .unwrap_or("Select a model to configure engram table & NVMe/SSD settings:");
                frame.render_widget(
                    Paragraph::new(Line::from(Span::styled(
                        status_line,
                        Style::default().fg(theme.text_muted),
                    )))
                    .style(Style::default().bg(theme.background_panel)),
                    chunks[0],
                );

                let items: Vec<ListItem<'_>> = self
                    .models
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        let is_selected = self.list_state.selected() == Some(i);
                        let style = if is_selected {
                            Style::default()
                                .fg(theme.primary)
                                .bg(theme.background_element)
                        } else {
                            Style::default().fg(theme.text)
                        };
                        let mut spans = vec![
                            Span::styled(
                                if m.is_active { "● " } else { "◯ " },
                                Style::default().fg(if m.is_active {
                                    theme.success
                                } else {
                                    theme.text_muted
                                }),
                            ),
                            Span::styled(&m.id, style),
                        ];
                        if m.is_ngram_folder {
                            spans.push(Span::styled(
                                format!("  [NGRAM/{}]", m.ngram_storage.to_uppercase()),
                                Style::default().fg(theme.primary),
                            ));
                        }
                        ListItem::new(Line::from(spans))
                    })
                    .collect();

                let list = List::new(items).style(Style::default().bg(theme.background_panel));
                frame.render_widget(list, chunks[1]);

                let footer = Paragraph::new(Line::from(vec![
                    Span::styled("[↑↓] Select  ", Style::default().fg(theme.text_muted)),
                    Span::styled("[Enter] Configure  ", Style::default().fg(theme.success)),
                    Span::styled("[Esc] Close", Style::default().fg(theme.text_muted)),
                ]))
                .style(Style::default().bg(theme.background_panel));
                frame.render_widget(footer, chunks[2]);
            }

            ModelConfigView::Edit => {
                let Some(item) = &self.editing else {
                    return;
                };
                let engram_label = item
                    .engram_table_file
                    .as_deref()
                    .and_then(|p| p.rsplit('/').next())
                    .unwrap_or("None");

                let rows = [
                    format!("Which One is the engram table? (Not the Model): {engram_label}"),
                    format!(
                        "Ngram Storage: {} (default NVMe/SSD)",
                        item.ngram_storage.to_uppercase()
                    ),
                    format!("Context Window (n_ctx): {}", item.ctx_size),
                    "Save & Apply to Cobalt Server".to_string(),
                    "Load / Switch Active Model on Cobalt Server".to_string(),
                ];

                let mut lines = vec![
                    Line::from(Span::styled(
                        format!("Model: {}", item.id),
                        Style::default().fg(theme.primary).bold(),
                    )),
                    Line::from(Span::styled(
                        format!("Model File: {}", item.model_file),
                        Style::default().fg(theme.text_muted),
                    )),
                    Line::from(""),
                ];

                for (i, row) in rows.iter().enumerate() {
                    let active = i == self.edit_cursor;
                    let prefix = if active { "> " } else { "  " };
                    let style = if active {
                        Style::default()
                            .fg(if i >= 3 { theme.success } else { theme.primary })
                            .bg(theme.background_element)
                    } else {
                        Style::default().fg(theme.text)
                    };
                    lines.push(Line::from(Span::styled(format!("{prefix}{row}"), style)));
                }

                lines.push(Line::from(""));
                lines.push(Line::from(vec![
                    Span::styled("[↑↓] Select  ", Style::default().fg(theme.text_muted)),
                    Span::styled(
                        "[Enter] Toggle / Save  ",
                        Style::default().fg(theme.success),
                    ),
                    Span::styled("[Esc] Back", Style::default().fg(theme.text_muted)),
                ]));

                let p = Paragraph::new(lines).style(Style::default().bg(theme.background_panel));
                frame.render_widget(p, content_area);
            }
        }
    }
}

impl Default for ModelConfigDialog {
    fn default() -> Self {
        Self::new()
    }
}
