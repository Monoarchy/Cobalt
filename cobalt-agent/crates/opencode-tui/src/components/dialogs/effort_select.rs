use ratatui::{
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
    Frame,
};

use super::{centered_rect, dialog_inner};
use crate::theme::Theme;

/// Cobalt signature blue palette for the snap slider.
const COBALT_BLUE: Color = Color::Rgb(59, 130, 246);
const COBALT_BLUE_BRIGHT: Color = Color::Rgb(96, 165, 250);

#[derive(Clone, Debug)]
/// Effort level.
pub struct EffortLevel {
    /// Id.
    pub id: String,
    /// Label.
    pub label: String,
    /// Description.
    pub description: String,
}

/// Effort select dialog.
#[derive(Debug)]
pub struct EffortSelectDialog {
    open: bool,
    model_id: String,
    levels: Vec<EffortLevel>,
    selected: usize,
}

impl EffortSelectDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            open: false,
            model_id: String::new(),
            levels: default_levels_for_model(""),
            selected: 0,
        }
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Open for model.
    pub fn open_for_model(&mut self, model_id: &str, current_effort: Option<&str>) {
        self.model_id = model_id.to_string();
        self.levels = default_levels_for_model(model_id);
        let default_target = current_effort
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "high".to_string());

        self.selected = self
            .levels
            .iter()
            .position(|l| l.id == default_target)
            .or_else(|| {
                // Map aliases like "none" -> "off", "max" -> "xhigh"
                let mapped = match default_target.as_str() {
                    "none" => "off",
                    "max" => "xhigh",
                    "med" => "medium",
                    other => other,
                };
                self.levels.iter().position(|l| l.id == mapped)
            })
            .or_else(|| self.levels.iter().position(|l| l.id == "high"))
            .unwrap_or(0);
        self.open = true;
    }

    /// Close.
    pub const fn close(&mut self) {
        self.open = false;
    }

    /// Move left.
    pub const fn move_left(&mut self) {
        if self.selected > 0 {
            self.selected -= 1;
        }
    }

    /// Move right.
    pub const fn move_right(&mut self) {
        if self.selected + 1 < self.levels.len() {
            self.selected += 1;
        }
    }

    /// Move start.
    pub const fn move_start(&mut self) {
        self.selected = 0;
    }

    /// Move end.
    pub const fn move_end(&mut self) {
        if !self.levels.is_empty() {
            self.selected = self.levels.len() - 1;
        }
    }

    /// Select index.
    pub const fn select_index(&mut self, index: usize) {
        if index < self.levels.len() {
            self.selected = index;
        }
    }

    #[must_use]
    /// Selected effort.
    pub fn selected_effort(&self) -> Option<&EffortLevel> {
        self.levels.get(self.selected)
    }

    /// Ender.
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive single-purpose routine kept together for readability"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is bounded by domain constraints; cast is intentional"
    )]
    #[expect(
        clippy::needless_range_loop,
        reason = "index-based loop mirrors arithmetic algorithm"
    )]
    #[expect(
        clippy::comparison_chain,
        reason = "audited single-site exception; see surrounding invariants"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open || self.levels.is_empty() {
            return;
        }

        let dialog_area = centered_rect(62, 11, area);
        frame.render_widget(Clear, dialog_area);

        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(COBALT_BLUE))
            .style(Style::default().bg(theme.background_panel));
        frame.render_widget(block, dialog_area);

        let inner = dialog_inner(Rect {
            x: dialog_area.x.saturating_add(1),
            y: dialog_area.y.saturating_add(1),
            width: dialog_area.width.saturating_sub(2),
            height: dialog_area.height.saturating_sub(2),
        });

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1), // Title + esc
                Constraint::Length(1), // Model subtitle
                Constraint::Length(1), // Spacer
                Constraint::Length(1), // Cobalt snap slider bar
                Constraint::Length(1), // Snap stop labels
                Constraint::Length(1), // Spacer
                Constraint::Length(1), // Selected level description
                Constraint::Length(1), // Spacer
                Constraint::Length(1), // Key hints
            ])
            .split(inner);

        // Title bar
        let title_left = " Thinking Effort";
        let title_right = "esc ";
        let pad = inner
            .width
            .saturating_sub((title_left.len() + title_right.len()) as u16)
            as usize;
        let title_line = Line::from(vec![
            Span::styled(
                title_left,
                Style::default()
                    .fg(COBALT_BLUE_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" ".repeat(pad)),
            Span::styled(title_right, Style::default().fg(theme.text_muted)),
        ]);
        frame.render_widget(Paragraph::new(title_line), chunks[0]);

        // Model subtitle
        let model_display = if self.model_id.is_empty() {
            "Active Model".to_string()
        } else {
            self.model_id
                .rsplit('/')
                .next()
                .unwrap_or(&self.model_id)
                .to_string()
        };
        let current_label = self.selected_effort().map_or("high", |l| l.label.as_str());
        let subtitle = Line::from(vec![
            Span::styled(
                format!(" {model_display}  "),
                Style::default().fg(theme.text_muted),
            ),
            Span::styled("·", Style::default().fg(theme.border_subtle)),
            Span::styled(
                format!("  {current_label}"),
                Style::default()
                    .fg(COBALT_BLUE_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
        ]);
        frame.render_widget(Paragraph::new(subtitle), chunks[1]);

        // Cobalt snap slide bar
        let count = self.levels.len();
        let avail_w = chunks[3].width as usize;
        let margin = 4usize.min(avail_w / 6);
        let track_span = avail_w.saturating_sub(margin * 2).max(count);
        let step_widths: Vec<usize> = if count > 1 {
            let gaps = count - 1;
            let usable = track_span.saturating_sub(count);
            let base = usable / gaps;
            let rem = usable % gaps;
            (0..gaps).map(|i| base + usize::from(i < rem)).collect()
        } else {
            Vec::new()
        };

        let mut bar_spans: Vec<Span<'static>> = Vec::new();
        bar_spans.push(Span::raw(" ".repeat(margin)));

        for i in 0..count {
            if i == self.selected {
                bar_spans.push(Span::styled(
                    "◉",
                    Style::default()
                        .fg(COBALT_BLUE_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                ));
            } else if i < self.selected {
                bar_spans.push(Span::styled("●", Style::default().fg(COBALT_BLUE)));
            } else {
                bar_spans.push(Span::styled("○", Style::default().fg(theme.text_muted)));
            }

            if i + 1 < count {
                let seg_w = step_widths[i];
                if i < self.selected {
                    bar_spans.push(Span::styled(
                        "━".repeat(seg_w),
                        Style::default().fg(COBALT_BLUE),
                    ));
                } else {
                    bar_spans.push(Span::styled(
                        "─".repeat(seg_w),
                        Style::default().fg(theme.border_subtle),
                    ));
                }
            }
        }
        frame.render_widget(Paragraph::new(Line::from(bar_spans)), chunks[3]);

        // Aligned labels underneath each snap stop
        let mut stop_positions: Vec<usize> = Vec::with_capacity(count);
        let mut pos = margin;
        for i in 0..count {
            stop_positions.push(pos);
            if i + 1 < count {
                pos += 1 + step_widths[i];
            }
        }

        let mut label_buf: Vec<(usize, String, bool)> = Vec::with_capacity(count);
        for (i, lvl) in self.levels.iter().enumerate() {
            let text = lvl.label.clone();
            let center = stop_positions[i];
            let start = center.saturating_sub(text.len() / 2);
            label_buf.push((start, text, i == self.selected));
        }

        let mut label_spans: Vec<Span<'static>> = Vec::new();
        let mut cursor = 0usize;
        for (desired_start, text, is_sel) in label_buf {
            let start = desired_start.max(cursor + usize::from(cursor != 0));
            if start > cursor {
                label_spans.push(Span::raw(" ".repeat(start - cursor)));
            }
            let style = if is_sel {
                Style::default()
                    .fg(COBALT_BLUE_BRIGHT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme.text_muted)
            };
            cursor = start + text.len();
            label_spans.push(Span::styled(text, style));
        }
        frame.render_widget(Paragraph::new(Line::from(label_spans)), chunks[4]);

        // Description for the selected level
        if let Some(lvl) = self.selected_effort() {
            let desc = Line::from(vec![
                Span::styled(" ▸ ", Style::default().fg(COBALT_BLUE)),
                Span::styled(lvl.description.clone(), Style::default().fg(theme.text)),
            ]);
            frame.render_widget(Paragraph::new(desc), chunks[6]);
        }

        // Footer hints
        let hints = Line::from(vec![
            Span::styled("←/→", Style::default().fg(COBALT_BLUE)),
            Span::styled(" snap   ", Style::default().fg(theme.text_muted)),
            Span::styled("1-6", Style::default().fg(COBALT_BLUE)),
            Span::styled(" jump   ", Style::default().fg(theme.text_muted)),
            Span::styled("Enter", Style::default().fg(COBALT_BLUE)),
            Span::styled(" apply   ", Style::default().fg(theme.text_muted)),
            Span::styled("Esc", Style::default().fg(COBALT_BLUE)),
            Span::styled(" cancel", Style::default().fg(theme.text_muted)),
        ]);
        frame.render_widget(
            Paragraph::new(hints).alignment(Alignment::Center),
            chunks[8],
        );
    }
}

impl Default for EffortSelectDialog {
    fn default() -> Self {
        Self::new()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "table of default effort levels per supported model family"
)]
pub(super) fn default_levels_for_model(model_id: &str) -> Vec<EffortLevel> {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4") {
        vec![
            EffortLevel {
                id: "off".into(),
                label: "off".into(),
                description: "No thinking — instant direct responses".into(),
            },
            EffortLevel {
                id: "low".into(),
                label: "low".into(),
                description: "Short, focused thinking for fast coding turns".into(),
            },
            EffortLevel {
                id: "high".into(),
                label: "high".into(),
                description: "Deep reasoning (Qwen4 built-in default)".into(),
            },
            EffortLevel {
                id: "xhigh".into(),
                label: "xhigh".into(),
                description: "Maximum thinking depth for hardest problems".into(),
            },
        ]
    } else if lower.contains("inkling2")
        || lower.contains("inkling-2")
        || lower.contains("inkling_2")
    {
        vec![
            EffortLevel {
                id: "off".into(),
                label: "off".into(),
                description: "Effort 0.0 — no thinking".into(),
            },
            EffortLevel {
                id: "minimal".into(),
                label: "min".into(),
                description: "Effort 0.1 — minimal thinking".into(),
            },
            EffortLevel {
                id: "low".into(),
                label: "low".into(),
                description: "Effort 0.2 — light thinking".into(),
            },
            EffortLevel {
                id: "medium".into(),
                label: "med".into(),
                description: "Effort 0.7 — balanced thinking".into(),
            },
            EffortLevel {
                id: "high".into(),
                label: "high".into(),
                description: "Effort 0.9 — deep thinking (Inkling 2 default)".into(),
            },
            EffortLevel {
                id: "xhigh".into(),
                label: "xhigh".into(),
                description: "Effort 0.99 — maximum thinking".into(),
            },
        ]
    } else if lower.contains("muse-glimmer")
        || lower.contains("muse_glimmer")
        || lower.contains("museglimmer")
    {
        vec![
            EffortLevel {
                id: "low".into(),
                label: "low".into(),
                description: "Quick answers and light reasoning".into(),
            },
            EffortLevel {
                id: "medium".into(),
                label: "med".into(),
                description: "Balanced reasoning effort".into(),
            },
            EffortLevel {
                id: "high".into(),
                label: "high".into(),
                description: "Deep reasoning for coding and multi-step tool calls".into(),
            },
            EffortLevel {
                id: "xhigh".into(),
                label: "xhigh".into(),
                description: "Maximum reasoning depth (Muse Glimmer 1.5 default)".into(),
            },
        ]
    } else {
        vec![
            EffortLevel {
                id: "off".into(),
                label: "off".into(),
                description: "Disable thinking / reasoning".into(),
            },
            EffortLevel {
                id: "low".into(),
                label: "low".into(),
                description: "Light reasoning for faster responses".into(),
            },
            EffortLevel {
                id: "medium".into(),
                label: "med".into(),
                description: "Balanced reasoning effort".into(),
            },
            EffortLevel {
                id: "high".into(),
                label: "high".into(),
                description: "Deep reasoning effort".into(),
            },
            EffortLevel {
                id: "xhigh".into(),
                label: "xhigh".into(),
                description: "Maximum reasoning effort".into(),
            },
        ]
    }
}
