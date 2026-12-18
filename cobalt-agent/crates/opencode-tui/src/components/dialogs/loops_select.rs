use std::cmp::Ordering;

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

pub(super) fn supports_looping(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("inkling2")
        || lower.contains("inkling-2")
        || lower.contains("inkling_2")
        || lower.contains("qwen4exp")
        || lower.contains("pxa-loop")
        || lower.contains("luceloop")
        || lower.contains("sensenova_loop")
        || lower.contains("loop-9b")
}

pub(super) fn default_loops_for_model(model_id: &str) -> u32 {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("inkling2") || lower.contains("inkling-2") || lower.contains("inkling_2") {
        3
    } else {
        2
    }
}

/// Loops select dialog.
#[derive(Debug)]
pub struct LoopsSelectDialog {
    open: bool,
    model_id: String,
    server_origin: String,
    stops: Vec<u32>,
    selected: usize,
}

impl LoopsSelectDialog {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            open: false,
            model_id: String::new(),
            server_origin: "http://127.0.0.1:8080".to_string(),
            stops: vec![1, 2, 3, 4, 5, 6],
            selected: 2, // 3x default
        }
    }

    #[must_use]
    /// Is open.
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Returns `false` if the model does not support looping.
    pub fn open_for_model(
        &mut self,
        model_id: &str,
        server_origin: String,
        current_loops: Option<u32>,
    ) -> bool {
        if !supports_looping(model_id) {
            self.open = false;
            return false;
        }
        self.model_id = model_id.to_string();
        self.server_origin = server_origin;
        self.stops = vec![1, 2, 3, 4, 5, 6];
        let target = current_loops.unwrap_or_else(|| default_loops_for_model(model_id));
        self.selected = self.stops.iter().position(|&v| v == target).unwrap_or(2);
        self.open = true;
        true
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
        if self.selected + 1 < self.stops.len() {
            self.selected += 1;
        }
    }

    /// Move start.
    pub const fn move_start(&mut self) {
        self.selected = 0;
    }

    /// Move end.
    pub const fn move_end(&mut self) {
        if !self.stops.is_empty() {
            self.selected = self.stops.len() - 1;
        }
    }

    /// Select index.
    pub const fn select_index(&mut self, index: usize) {
        if index < self.stops.len() {
            self.selected = index;
        }
    }

    #[must_use]
    /// Selected loops.
    pub fn selected_loops(&self) -> u32 {
        self.stops.get(self.selected).copied().unwrap_or(3)
    }

    #[must_use]
    /// Server origin.
    pub fn server_origin(&self) -> &str {
        &self.server_origin
    }

    #[must_use]
    /// Bare model id.
    pub fn bare_model_id(&self) -> String {
        self.model_id
            .rsplit('/')
            .next()
            .unwrap_or(&self.model_id)
            .to_string()
    }

    fn description_for(&self, loops: u32) -> String {
        let is_default = loops == default_loops_for_model(&self.model_id);
        let base = match loops {
            1 => "1x — Single pass (fastest, no recurrent refinement)",
            2 => "2x — Two recurrent passes (faster than default)",
            3 => "3x — Three recurrent passes",
            4 => "4x — Four recurrent passes (deeper reasoning)",
            5 => "5x — Five recurrent passes (heavy refinement)",
            6 => "6x — Six recurrent passes (maximum depth, slowest)",
            _ => "Custom recurrent pass count",
        };
        if is_default {
            format!("{base} (model default)")
        } else {
            base.to_string()
        }
    }

    /// Ender.
    #[expect(
        clippy::too_many_lines,
        reason = "single dialog render composing a slider, labels and hints in one layout"
    )]
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        if !self.open || self.stops.is_empty() {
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
                Constraint::Length(1), // Snap stop labels (1x 2x 3x ...)
                Constraint::Length(1), // Spacer
                Constraint::Length(1), // Selected loop description
                Constraint::Length(1), // Spacer
                Constraint::Length(1), // Key hints
            ])
            .split(inner);

        // Title bar
        let title_left = " Recurrent Loops";
        let title_right = "esc ";
        let title_len = u16::try_from(title_left.len() + title_right.len()).unwrap_or(u16::MAX);
        let pad = usize::from(inner.width.saturating_sub(title_len));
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
        let model_display = self.bare_model_id();
        let current_loops = self.selected_loops();
        let subtitle = Line::from(vec![
            Span::styled(
                format!(" {model_display}  "),
                Style::default().fg(theme.text_muted),
            ),
            Span::styled("·", Style::default().fg(theme.border_subtle)),
            Span::styled(
                format!("  {current_loops}x"),
                Style::default()
                    .fg(COBALT_BLUE_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
        ]);
        frame.render_widget(Paragraph::new(subtitle), chunks[1]);

        // Cobalt snap slide bar
        let count = self.stops.len();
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
            match i.cmp(&self.selected) {
                Ordering::Equal => bar_spans.push(Span::styled(
                    "◉",
                    Style::default()
                        .fg(COBALT_BLUE_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                )),
                Ordering::Less => {
                    bar_spans.push(Span::styled("●", Style::default().fg(COBALT_BLUE)));
                }
                Ordering::Greater => {
                    bar_spans.push(Span::styled("○", Style::default().fg(theme.text_muted)));
                }
            }

            if i + 1 < count {
                if let Some(&seg_w) = step_widths.get(i) {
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
        }
        frame.render_widget(Paragraph::new(Line::from(bar_spans)), chunks[3]);

        // Aligned labels underneath each snap stop (1x, 2x, 3x, ...)
        let mut stop_positions: Vec<usize> = Vec::with_capacity(count);
        let mut pos = margin;
        for &seg_w in &step_widths {
            stop_positions.push(pos);
            pos += 1 + seg_w;
        }
        stop_positions.push(pos);

        let mut label_buf: Vec<(usize, String, bool)> = Vec::with_capacity(count);
        for (i, &val) in self.stops.iter().enumerate() {
            let text = format!("{val}x");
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

        // Description for the selected loop count
        let desc = Line::from(vec![
            Span::styled(" ▸ ", Style::default().fg(COBALT_BLUE)),
            Span::styled(
                self.description_for(current_loops),
                Style::default().fg(theme.text),
            ),
        ]);
        frame.render_widget(Paragraph::new(desc), chunks[6]);

        // Footer hints
        let hints = Line::from(vec![
            Span::styled("←/→", Style::default().fg(COBALT_BLUE)),
            Span::styled(" snap   ", Style::default().fg(theme.text_muted)),
            Span::styled("1-6", Style::default().fg(COBALT_BLUE)),
            Span::styled(" jump   ", Style::default().fg(theme.text_muted)),
            Span::styled("Enter", Style::default().fg(COBALT_BLUE)),
            Span::styled(" apply & reload   ", Style::default().fg(theme.text_muted)),
            Span::styled("Esc", Style::default().fg(COBALT_BLUE)),
            Span::styled(" cancel", Style::default().fg(theme.text_muted)),
        ]);
        frame.render_widget(
            Paragraph::new(hints).alignment(Alignment::Center),
            chunks[8],
        );
    }
}

impl Default for LoopsSelectDialog {
    fn default() -> Self {
        Self::new()
    }
}
