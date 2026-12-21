use ratatui::prelude::Stylize;
use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::Style,
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph},
    Frame,
};

use crate::theme::Theme;

pub(super) const DEFAULT_LOCAL_AI_HOST: &str = "debian.local";
pub(super) const DEFAULT_LOCAL_AI_PORT: &str = "8080";

#[derive(Clone, Debug)]
/// Provider.
pub struct Provider {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Status.
    pub status: ProviderStatus,
    /// Endpoint.
    pub endpoint: Option<String>,
    /// Detail.
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Provider status.
pub enum ProviderStatus {
    /// Connected variant.
    Connected,
    /// Disconnected variant.
    Disconnected,
    /// Error variant.
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalAiField {
    Ip,
    Port,
}

/// Provider dialog.
#[derive(Debug)]
pub struct ProviderDialog {
    /// Providers.
    pub providers: Vec<Provider>,
    /// State.
    pub state: ListState,
    /// Open.
    pub open: bool,
    /// Setup mode.
    pub setup_mode: bool,
    /// Selected provider.
    pub selected_provider: Option<Provider>,
    /// Api key input.
    pub api_key_input: String,
    /// Local ip input.
    pub local_ip_input: String,
    /// Local port input.
    pub local_port_input: String,
    /// Active field.
    pub active_field: LocalAiField,
    /// Input mode.
    pub input_mode: bool,
}

impl ProviderDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            providers: Vec::new(),
            state: ListState::default(),
            open: false,
            setup_mode: false,
            selected_provider: None,
            api_key_input: String::new(),
            local_ip_input: DEFAULT_LOCAL_AI_HOST.to_string(),
            local_port_input: DEFAULT_LOCAL_AI_PORT.to_string(),
            active_field: LocalAiField::Ip,
            input_mode: false,
        }
    }

    /// Open.
    pub fn open(&mut self) {
        self.open = true;
        self.setup_mode = false;
        self.input_mode = false;
        self.state.select(Some(0));
    }

    /// Open setup directly into the Cobalt Server IP/Port prompt.
    pub fn open_setup(&mut self) {
        self.open = true;
        self.setup_mode = true;
        self.state.select(Some(0));
        if let Some(provider) = self.providers.first().cloned() {
            let (host, port) = if provider
                .endpoint
                .as_deref()
                .is_some_and(|e| !e.trim().is_empty())
            {
                split_host_and_port(provider.endpoint.as_deref())
            } else {
                (String::new(), DEFAULT_LOCAL_AI_PORT.to_string())
            };
            self.local_ip_input = host;
            self.local_port_input = port;
            self.active_field = LocalAiField::Ip;
            self.selected_provider = Some(provider);
            self.input_mode = true;
        } else {
            self.input_mode = false;
        }
    }

    /// Close.
    pub fn close(&mut self) {
        self.open = false;
        self.setup_mode = false;
        self.input_mode = false;
        self.selected_provider = None;
        self.api_key_input.clear();
        self.local_ip_input = DEFAULT_LOCAL_AI_HOST.to_string();
        self.local_port_input = DEFAULT_LOCAL_AI_PORT.to_string();
        self.active_field = LocalAiField::Ip;
    }

    /// Exit input mode.
    pub fn exit_input_mode(&mut self) {
        self.input_mode = false;
        self.api_key_input.clear();
        self.active_field = LocalAiField::Ip;
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Set providers.
    pub fn set_providers(&mut self, providers: Vec<Provider>) {
        self.providers = providers;
        if self.state.selected().is_none() && !self.providers.is_empty() {
            self.state.select(Some(0));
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
            let new = (selected + 1).min(self.providers.len().saturating_sub(1));
            self.state.select(Some(new));
        }
    }

    #[must_use]
    /// Selected provider.
    pub fn selected_provider(&self) -> Option<&Provider> {
        self.state.selected().and_then(|i| self.providers.get(i))
    }

    #[must_use]
    /// Is local ai selected.
    pub fn is_local_ai_selected(&self) -> bool {
        self.selected_provider
            .as_ref()
            .or_else(|| self.selected_provider())
            .is_some_and(|p| p.id == "local-ai")
    }

    /// Begin input.
    pub fn begin_input(&mut self, provider: Provider) {
        if provider.id == "local-ai" {
            let (host, port) = split_host_and_port(provider.endpoint.as_deref());
            self.local_ip_input = host;
            self.local_port_input = port;
            self.active_field = LocalAiField::Ip;
        } else {
            self.api_key_input.clear();
        }
        self.selected_provider = Some(provider);
        self.input_mode = true;
    }

    /// Toggle local field.
    pub const fn toggle_local_field(&mut self) {
        self.active_field = match self.active_field {
            LocalAiField::Ip => LocalAiField::Port,
            LocalAiField::Port => LocalAiField::Ip,
        };
    }

    /// Focus ip.
    pub const fn focus_ip(&mut self) {
        self.active_field = LocalAiField::Ip;
    }

    /// Focus port.
    pub const fn focus_port(&mut self) {
        self.active_field = LocalAiField::Port;
    }

    /// Active input mut.
    pub fn active_input_mut(&mut self) -> &mut String {
        if self.is_local_ai_selected() {
            match self.active_field {
                LocalAiField::Ip => &mut self.local_ip_input,
                LocalAiField::Port => &mut self.local_port_input,
            }
        } else {
            &mut self.api_key_input
        }
    }

    /// Push input char.
    pub fn push_input_char(&mut self, c: char) {
        if self.is_local_ai_selected() && self.active_field == LocalAiField::Port {
            if c.is_ascii_digit() && self.local_port_input.len() < 5 {
                self.local_port_input.push(c);
            }
        } else {
            self.active_input_mut().push(c);
        }
    }

    #[must_use]
    /// Build connect input.
    pub fn build_connect_input(&self) -> String {
        if self.is_local_ai_selected() {
            let raw_host = self.local_ip_input.trim();
            let host = if raw_host.is_empty() {
                DEFAULT_LOCAL_AI_HOST
            } else {
                raw_host
            };
            let raw_port = self.local_port_input.trim();
            let port = if raw_port.is_empty() {
                DEFAULT_LOCAL_AI_PORT
            } else {
                raw_port
            };

            if host.starts_with("http://") || host.starts_with("https://") {
                let (scheme, rest) = host.split_once("://").unwrap_or(("http", host));
                let authority = rest.split('/').next().unwrap_or(rest);
                let path = rest.strip_prefix(authority).unwrap_or("");
                let has_port = authority
                    .rsplit_once(':')
                    .is_some_and(|(_, p)| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
                return if has_port {
                    host.trim_end_matches('/').to_string()
                } else {
                    format!("{scheme}://{authority}:{port}{path}")
                        .trim_end_matches('/')
                        .to_string()
                };
            }

            // If user typed host:port directly in the IP field, preserve it.
            let has_explicit_port = host
                .rsplit_once(':')
                .is_some_and(|(_, p)| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
            if has_explicit_port {
                host.to_string()
            } else {
                format!("{}:{}", host.trim_end_matches('/'), port)
            }
        } else {
            self.api_key_input.trim().to_string()
        }
    }

    /// Ender.
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive single-purpose routine kept together for readability"
    )]
    #[expect(
        clippy::if_same_then_else,
        reason = "branches intentionally kept separate for clarity/documentation"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open {
            return;
        }

        let is_local_ai = self.is_local_ai_selected();
        let height = if self.input_mode && is_local_ai {
            19u16
        } else {
            19u16
        };
        let width = 72u16;
        let popup_area = super::centered_rect(width, height, area);
        frame.render_widget(Clear, popup_area);

        let title = if self.input_mode && is_local_ai {
            " Connect Cobalt Server (Local) "
        } else if self.setup_mode {
            " Setup Cobalt Server "
        } else {
            " Connect Cobalt Server "
        };
        let block = Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border));
        let content_area = super::dialog_inner(block.inner(popup_area));

        if self.input_mode {
            let active = self
                .selected_provider
                .as_ref()
                .or_else(|| self.selected_provider());

            if is_local_ai {
                let ip_active = self.active_field == LocalAiField::Ip;
                let port_active = self.active_field == LocalAiField::Port;

                let ip_style = if ip_active {
                    Style::default().fg(theme.primary)
                } else {
                    Style::default().fg(theme.text_muted)
                };
                let port_style = if port_active {
                    Style::default().fg(theme.primary)
                } else {
                    Style::default().fg(theme.text_muted)
                };

                let ip_display = if ip_active {
                    format!("> {}▏", self.local_ip_input)
                } else if self.local_ip_input.is_empty() {
                    "  (e.g. 192.168.1.50)".to_string()
                } else {
                    format!("  {}", self.local_ip_input)
                };
                let port_display = if port_active {
                    format!("> {}▏", self.local_port_input)
                } else if self.local_port_input.is_empty() {
                    format!("  {DEFAULT_LOCAL_AI_PORT}")
                } else {
                    format!("  {}", self.local_port_input)
                };

                let mut content = vec![
                    Line::from(Span::styled(
                        "Connect Cobalt Server (Local)",
                        Style::default().fg(theme.primary).bold(),
                    )),
                    Line::from(Span::styled(
                        "Enter the IP / hostname and port of your cobalt-server instance.",
                        Style::default().fg(theme.text_muted),
                    )),
                    Line::from(""),
                    Line::from(Span::styled(
                        "Server IP / Hostname:",
                        if ip_active {
                            Style::default().fg(theme.text).bold()
                        } else {
                            Style::default().fg(theme.text_muted)
                        },
                    )),
                    Line::from(Span::styled(ip_display, ip_style)),
                    Line::from(""),
                    Line::from(Span::styled(
                        "Port (default 8080):",
                        if port_active {
                            Style::default().fg(theme.text).bold()
                        } else {
                            Style::default().fg(theme.text_muted)
                        },
                    )),
                    Line::from(Span::styled(port_display, port_style)),
                    Line::from(""),
                    Line::from(vec![
                        Span::styled("[Tab/↑↓] Switch  ", Style::default().fg(theme.text_muted)),
                        Span::styled("[Ctrl+U] Clear  ", Style::default().fg(theme.text_muted)),
                        Span::styled("[Enter] Connect  ", Style::default().fg(theme.success)),
                        Span::styled("[Esc] Back", Style::default().fg(theme.text_muted)),
                    ]),
                ];

                if let Some(ep) = active.and_then(|p| p.endpoint.as_deref()) {
                    content.insert(
                        2,
                        Line::from(Span::styled(
                            format!("Current: {ep}"),
                            Style::default().fg(theme.text_muted),
                        )),
                    );
                }

                frame.render_widget(
                    block.style(Style::default().bg(theme.background_panel)),
                    popup_area,
                );
                let paragraph =
                    Paragraph::new(content).style(Style::default().bg(theme.background_panel));
                frame.render_widget(paragraph, content_area);
            } else {
                let content = vec![
                    Line::from(Span::styled(
                        "Connect Provider",
                        Style::default().fg(theme.primary).bold(),
                    )),
                    Line::from(""),
                    Line::from(vec![
                        Span::styled("Provider: ", Style::default().fg(theme.text_muted)),
                        Span::styled(
                            active.map_or("", |p| p.name.as_str()),
                            Style::default().fg(theme.text),
                        ),
                    ]),
                    Line::from(""),
                    Line::from("Enter API Key:"),
                    Line::from(Span::styled(
                        format!("> {}▏", self.api_key_input),
                        Style::default().fg(theme.primary),
                    )),
                    Line::from(""),
                    Line::from(vec![
                        Span::styled("[Enter] Connect  ", Style::default().fg(theme.success)),
                        Span::styled("[Esc] Back", Style::default().fg(theme.text_muted)),
                    ]),
                ];

                frame.render_widget(
                    block.style(Style::default().bg(theme.background_panel)),
                    popup_area,
                );
                let paragraph =
                    Paragraph::new(content).style(Style::default().bg(theme.background_panel));
                frame.render_widget(paragraph, content_area);
            }
        } else {
            let mut items: Vec<ListItem<'_>> = Vec::new();
            let mut cloud_header_inserted = false;
            for (i, p) in self.providers.iter().enumerate() {
                if i == 0 && p.id == "local-ai" {
                    items.push(ListItem::new(Line::from(Span::styled(
                        "COBALT SERVER (LOCAL)",
                        Style::default().fg(theme.primary).bold(),
                    ))));
                } else if p.id != "local-ai" && !cloud_header_inserted {
                    cloud_header_inserted = true;
                    items.push(ListItem::new(Line::from("")));
                    items.push(ListItem::new(Line::from(Span::styled(
                        "CLOUD PROVIDERS",
                        Style::default().fg(theme.text_muted).bold(),
                    ))));
                }

                let status_icon = match p.status {
                    ProviderStatus::Connected => "●",
                    ProviderStatus::Disconnected => "◯",
                    ProviderStatus::Error => "✗",
                };
                let status_color = match p.status {
                    ProviderStatus::Connected => theme.success,
                    ProviderStatus::Disconnected => theme.text_muted,
                    ProviderStatus::Error => theme.error,
                };
                let is_selected = self.state.selected() == Some(i);
                let row_bg = if is_selected {
                    Style::default().bg(theme.background_element)
                } else {
                    Style::default()
                };
                let style = if is_selected {
                    Style::default()
                        .fg(theme.primary)
                        .bg(theme.background_element)
                        .bold()
                } else {
                    Style::default().fg(theme.text)
                };
                let mut spans = vec![
                    Span::styled("  ", row_bg),
                    Span::styled(status_icon, Style::default().fg(status_color).patch(row_bg)),
                    Span::styled(" ", row_bg),
                    Span::styled(&p.name, style),
                ];
                if let Some(detail) = &p.detail {
                    spans.push(Span::styled(
                        format!("  [{detail}]"),
                        Style::default().fg(theme.success).patch(row_bg),
                    ));
                }
                if let Some(ep) = &p.endpoint {
                    spans.push(Span::styled(
                        format!("  ({ep})"),
                        Style::default().fg(theme.text_muted).patch(row_bg),
                    ));
                }
                items.push(ListItem::new(Line::from(spans)));
            }

            frame.render_widget(
                block.style(Style::default().bg(theme.background_panel)),
                popup_area,
            );

            let chunks = if self.setup_mode {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(2),
                        Constraint::Min(1),
                        Constraint::Length(1),
                    ])
                    .split(content_area)
            } else {
                Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(0),
                        Constraint::Min(1),
                        Constraint::Length(1),
                    ])
                    .split(content_area)
            };

            if self.setup_mode {
                let header = Paragraph::new(Line::from(Span::styled(
                    "No provider configured yet. Connect Cobalt Server (Local) or a cloud provider:",
                    Style::default().fg(theme.text_muted),
                )))
                .style(Style::default().bg(theme.background_panel));
                frame.render_widget(header, chunks[0]);
            }

            let list = List::new(items)
                .style(Style::default().bg(theme.background_panel))
                .highlight_style(Style::default().fg(theme.primary));
            frame.render_widget(list, chunks[1]);

            let footer = Paragraph::new(Line::from(vec![
                Span::styled("[↑↓] Select  ", Style::default().fg(theme.text_muted)),
                Span::styled("[Enter] Connect  ", Style::default().fg(theme.success)),
                Span::styled("[Esc] Close", Style::default().fg(theme.text_muted)),
            ]))
            .style(Style::default().bg(theme.background_panel));
            frame.render_widget(footer, chunks[2]);
        }
    }
}

impl Default for ProviderDialog {
    fn default() -> Self {
        Self::new()
    }
}

fn split_host_and_port(endpoint: Option<&str>) -> (String, String) {
    let Some(raw) = endpoint.map(str::trim).filter(|s| !s.is_empty()) else {
        return (
            DEFAULT_LOCAL_AI_HOST.to_string(),
            DEFAULT_LOCAL_AI_PORT.to_string(),
        );
    };

    let without_scheme = raw
        .strip_prefix("http://")
        .or_else(|| raw.strip_prefix("https://"))
        .unwrap_or(raw);
    let authority = without_scheme
        .split('/')
        .next()
        .unwrap_or(without_scheme)
        .trim();

    if let Some((host, port)) = authority.rsplit_once(':') {
        if !host.is_empty() && !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) {
            return (host.to_string(), port.to_string());
        }
    }

    if !authority.is_empty() {
        return (authority.to_string(), DEFAULT_LOCAL_AI_PORT.to_string());
    }

    (
        DEFAULT_LOCAL_AI_HOST.to_string(),
        DEFAULT_LOCAL_AI_PORT.to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_host_and_port_parses_defaults_and_custom_endpoints() {
        assert_eq!(
            split_host_and_port(None),
            ("debian.local".to_string(), "8080".to_string())
        );
        assert_eq!(
            split_host_and_port(Some("http://debian.local:8080/v1")),
            ("debian.local".to_string(), "8080".to_string())
        );
        assert_eq!(
            split_host_and_port(Some("http://192.168.1.42:9090/v1")),
            ("192.168.1.42".to_string(), "9090".to_string())
        );
        assert_eq!(
            split_host_and_port(Some("192.168.1.42")),
            ("192.168.1.42".to_string(), "8080".to_string())
        );
    }

    #[test]
    fn build_connect_input_combines_ip_and_port() {
        let mut dialog = ProviderDialog::new();
        dialog.begin_input(Provider {
            id: "local-ai".to_string(),
            name: "Cobalt Server (Local)".to_string(),
            status: ProviderStatus::Disconnected,
            endpoint: None,
            detail: None,
        });
        assert_eq!(dialog.build_connect_input(), "debian.local:8080");

        dialog.local_ip_input = "192.168.12.67".to_string();
        dialog.local_port_input = "8081".to_string();
        assert_eq!(dialog.build_connect_input(), "192.168.12.67:8081");

        dialog.local_port_input.clear();
        assert_eq!(dialog.build_connect_input(), "192.168.12.67:8080");
    }
}
