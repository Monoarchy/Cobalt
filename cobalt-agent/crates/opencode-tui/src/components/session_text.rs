use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};

use super::markdown::MarkdownRenderer;
use crate::theme::Theme;

/// Render a text part using markdown rendering
pub(super) fn render_text_part(
    text: &str,
    theme: &Theme,
    marker_color: Color,
) -> Vec<Line<'static>> {
    let renderer = MarkdownRenderer::new(theme.clone());
    let mut with_marker = Vec::new();
    for (idx, line) in renderer.to_lines(text).into_iter().enumerate() {
        let marker = if idx == 0 { "▸ " } else { "  " };
        let mut spans = vec![Span::styled(marker, Style::default().fg(marker_color))];
        spans.extend(line.spans);
        with_marker.push(Line::from(spans));
    }
    with_marker
}

/// Render a reasoning/thinking part with muted styling and a DeepSeek-harness style
/// rolling viewport window so new lines continuously push the top line out while streaming.
pub(super) struct ReasoningRender {
    pub lines: Vec<Line<'static>>,
    pub collapsible: bool,
}

fn wrap_reasoning_text(text: &str, max_width: usize) -> Vec<String> {
    let width = max_width.max(16);
    let mut wrapped = Vec::new();
    for raw_line in text.lines() {
        if raw_line.is_empty() {
            wrapped.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_len = 0usize;
        for word in raw_line.split_inclusive(' ') {
            let word_len = word.chars().count();
            if current_len > 0 && current_len + word_len > width {
                wrapped.push(current.trim_end().to_string());
                current.clear();
                current_len = 0;
            }
            if word_len > width {
                // Hard-wrap very long tokens/URLs
                for ch in word.chars() {
                    if current_len >= width {
                        wrapped.push(std::mem::take(&mut current));
                        current_len = 0;
                    }
                    current.push(ch);
                    current_len += 1;
                }
            } else {
                current.push_str(word);
                current_len += word_len;
            }
        }
        if !current.is_empty() {
            wrapped.push(current.trim_end().to_string());
        }
    }
    wrapped
}

pub(super) fn render_reasoning_part(
    text: &str,
    theme: &Theme,
    expanded: bool,
    window_lines: usize,
    max_width: usize,
    streaming: bool,
) -> ReasoningRender {
    let cleaned = text.replace("[REDACTED]", "").trim().to_string();
    if cleaned.is_empty() {
        return ReasoningRender {
            lines: Vec::new(),
            collapsible: false,
        };
    }

    let wrapped_lines = wrap_reasoning_text(&cleaned, max_width);
    let total_lines = wrapped_lines.len();
    let window = window_lines.max(1);
    let has_overflow = total_lines > window;
    let hidden_top = if !expanded && has_overflow {
        total_lines - window
    } else {
        0
    };

    let mut lines = Vec::new();
    let header = if streaming {
        if hidden_top > 0 {
            format!("▼ Thinking... (↑ {hidden_top} lines · live)")
        } else {
            "▼ Thinking...".to_string()
        }
    } else if has_overflow && !expanded {
        format!("▼ Thinking (↑ {hidden_top} earlier lines · click for all)")
    } else if has_overflow && expanded {
        format!("▼ Thinking ({total_lines} lines · click for rolling view)")
    } else {
        "Thinking".to_string()
    };

    lines.push(Line::from(Span::styled(
        header,
        Style::default()
            .fg(theme.text_muted)
            .add_modifier(Modifier::ITALIC),
    )));

    // Always stream/display the rolling tail (DeepSeek-harness style) when not expanded,
    // or all lines when explicitly expanded by clicking.
    let visible_iter = wrapped_lines.into_iter().skip(hidden_top);
    for line_text in visible_iter {
        lines.push(Line::from(vec![
            Span::styled("  ", Style::default().fg(theme.text_muted)),
            Span::styled(line_text, Style::default().fg(theme.text_muted)),
        ]));
    }

    ReasoningRender {
        lines,
        collapsible: has_overflow,
    }
}
