use std::sync::Arc;

use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::Style,
    text::{Line, Span},
    widgets::Paragraph,
    Frame,
};

use crate::branding::{APP_SHORT_NAME, APP_TAGLINE, APP_VERSION_DATE};
use crate::components::{Logo, Prompt};
use crate::context::{AppContext, McpConnectionStatus};

const HOME_TIPS: &[&str] = &[
    "Press {highlight}Tab{/highlight} to cycle agents",
    "Press {highlight}Shift+Tab{/highlight} to cycle agents backward",
    "Press {highlight}Ctrl+P{/highlight} to open command palette",
    "Type {highlight}/help{/highlight} to browse all commands",
    "Use {highlight}/themes{/highlight} to switch visual themes",
    "Use {highlight}/sessions{/highlight} to resume older work",
    "Use {highlight}/timeline{/highlight} to jump to any message",
    "Use {highlight}/status{/highlight} to inspect runtime status",
    "Use {highlight}/mcps{/highlight} to inspect MCP connections",
    "Use {highlight}/editor{/highlight} to write prompts externally",
    "Use {highlight}/compact{/highlight} when context gets too long",
    "Use {highlight}/new{/highlight} to start a clean session",
    "Use {highlight}/copy{/highlight} to copy current session summary",
    "Use {highlight}/fork{/highlight} to branch from a message",
    "Use {highlight}/rename{/highlight} to rename this session",
    "Use {highlight}/share{/highlight} to generate share links",
    "Use {highlight}/unshare{/highlight} to revoke share links",
    "Use {highlight}/timestamps{/highlight} to show or hide times",
    "Use {highlight}/thinking{/highlight} to toggle reasoning blocks",
    "Use {highlight}/density{/highlight} for cozy or compact layout",
    "Use {highlight}/highlight{/highlight} to toggle semantic styling",
    "Use {highlight}/sidebar{/highlight} to toggle sidebar visibility",
    "Use {highlight}/header{/highlight} to toggle session header",
    "Use {highlight}/scrollbar{/highlight} to toggle scrollbar",
    "Use {highlight}/tips.toggle{/highlight} to hide or show tips",
    "Use {highlight}/stash{/highlight} to save current draft",
    "Use {highlight}/export{/highlight} to export chat transcript",
    "Use {highlight}Esc{/highlight} twice to interrupt running tasks",
    "Use {highlight}Alt+Up{/highlight} and {highlight}Alt+Down{/highlight} for prompt history",
    "Use {highlight}Ctrl+V{/highlight} to paste into the prompt",
    "Use {highlight}Ctrl+Shift+C{/highlight} to copy selected text",
    "Use {highlight}@path{/highlight} to reference files in prompt",
    "Use {highlight}/connect{/highlight} to add a new provider",
    "Use {highlight}/models{/highlight} to switch active model",
    "Use {highlight}/agents{/highlight} to switch active agent",
    "Use {highlight}/skills{/highlight} to inspect installed skills",
];
const TIP_ROTATE_SECONDS: i64 = 12;
const HOME_MAX_CONTENT_WIDTH: u16 = 75;
const HOME_OUTER_H_PADDING: u16 = 2;
const HOME_OUTER_V_PADDING: u16 = 1;

/// Home view.
#[derive(Debug)]
pub struct HomeView {
    context: Arc<AppContext>,
}

impl HomeView {
    /// New.
    pub const fn new(context: Arc<AppContext>) -> Self {
        Self { context }
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect) {
        let prompt = Prompt::new(self.context.clone())
            .with_placeholder("Ask anything... \"Fix a TODO in the codebase\"");
        self.render_with_prompt(frame, area, &prompt);
    }

    /// Ender with prompt.
    pub fn render_with_prompt(&self, frame: &mut Frame<'_>, area: Rect, prompt: &Prompt) {
        let area = Rect {
            x: area.x.saturating_add(HOME_OUTER_H_PADDING),
            y: area.y.saturating_add(HOME_OUTER_V_PADDING),
            width: area
                .width
                .saturating_sub(HOME_OUTER_H_PADDING.saturating_mul(2)),
            height: area
                .height
                .saturating_sub(HOME_OUTER_V_PADDING.saturating_mul(2)),
        };
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.context.theme.read();

        let prompt_width = area.width.min(HOME_MAX_CONTENT_WIDTH);
        let prompt_height = prompt.desired_height(prompt_width).max(6);

        let layout = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(6),
                Constraint::Length(1),
                Constraint::Length(prompt_height),
                Constraint::Length(4),
                Constraint::Min(0),
                Constraint::Length(3),
            ])
            .split(area);

        let logo = Logo::new(theme.text, theme.text_muted, theme.background).with_animated(false);
        drop(theme);
        logo.render(frame, layout[1]);
        self.render_tagline(frame, layout[2]);

        let prompt_width = layout[3].width.min(HOME_MAX_CONTENT_WIDTH);
        let left_pad = (layout[3].width.saturating_sub(prompt_width)) / 2;
        let prompt_area = Rect {
            x: layout[3].x + left_pad,
            y: layout[3].y,
            width: prompt_width,
            height: layout[3].height,
        };

        *self.context.prompt_area.write() = Some(prompt_area);
        prompt.render(frame, prompt_area);

        if self.should_show_tips() {
            self.render_tips(frame, layout[4]);
        }

        self.render_footer(frame, layout[6]);
    }

    #[expect(
        clippy::significant_drop_tightening,
        reason = "lock guard intentionally spans the enclosing critical section"
    )]
    fn render_tagline(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.context.theme.read();
        let line = Paragraph::new(Line::from(Span::styled(
            APP_TAGLINE,
            Style::default().fg(theme.text_muted),
        )))
        .alignment(ratatui::layout::Alignment::Center);

        frame.render_widget(line, area);
    }

    #[expect(
        clippy::significant_drop_tightening,
        reason = "lock guard intentionally spans the enclosing critical section"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is bounded by domain constraints; cast is intentional"
    )]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "value is bounded and fits target signed range; cast is intentional"
    )]
    fn render_tips(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.context.theme.read();
        let tip_width = area.width.min(HOME_MAX_CONTENT_WIDTH);
        let left_pad = (area.width.saturating_sub(tip_width)) / 2;
        let tip_area = Rect {
            x: area.x + left_pad,
            y: area.y,
            width: tip_width,
            height: area.height,
        };
        if tip_area.height == 0 || tip_area.width == 0 {
            return;
        }

        let top_padding = 3u16.min(tip_area.height.saturating_sub(1));
        let tip_render_area = Rect {
            x: tip_area.x,
            y: tip_area.y.saturating_add(top_padding),
            width: tip_area.width,
            height: tip_area.height.saturating_sub(top_padding).max(1),
        };

        let slot = chrono::Utc::now()
            .timestamp()
            .div_euclid(TIP_ROTATE_SECONDS);
        let tip_idx = slot.rem_euclid(HOME_TIPS.len() as i64) as usize;
        let tip = HOME_TIPS
            .get(tip_idx)
            .copied()
            .unwrap_or("Use /help to open command guide");
        let mut spans = vec![Span::styled("● Tip ", Style::default().fg(theme.warning))];
        spans.extend(parse_tip_highlights(tip, &theme));
        let paragraph = Paragraph::new(Line::from(spans));

        frame.render_widget(paragraph, tip_render_area);
    }

    fn render_footer(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.context.theme.read();
        let mcp_servers = self.context.mcp_servers.read();

        let horizontal_padding = 2u16.min(area.width / 2);
        let vertical_padding = u16::from(area.height >= 3);
        let content_area = Rect {
            x: area.x.saturating_add(horizontal_padding),
            y: area.y.saturating_add(vertical_padding),
            width: area
                .width
                .saturating_sub(horizontal_padding.saturating_mul(2)),
            height: area
                .height
                .saturating_sub(vertical_padding.saturating_mul(2)),
        };
        if content_area.width == 0 || content_area.height == 0 {
            return;
        }

        let connected_count = mcp_servers
            .iter()
            .filter(|s| matches!(s.status, McpConnectionStatus::Connected))
            .count();
        let has_errors = mcp_servers.iter().any(|s| {
            matches!(
                s.status,
                McpConnectionStatus::Failed | McpConnectionStatus::NeedsClientRegistration
            )
        });
        drop(mcp_servers);
        let dot_color = if has_errors {
            theme.error
        } else if connected_count > 0 {
            theme.success
        } else {
            theme.text_muted
        };

        // v2 footer: left `⊙ N MCP /mcps`, right version
        let mcp_label = format!("{connected_count} MCP");
        let version_text = format!("{APP_SHORT_NAME} {APP_VERSION_DATE}");
        let left_width = 2 + mcp_label.len() + 6; // "⊙ " + label + " /mcps"
        let right_width = version_text.len();
        let available = content_area.width as usize;

        let mut spans: Vec<Span<'_>> = vec![
            Span::styled("⊙ ", Style::default().fg(dot_color)),
            Span::styled(mcp_label, Style::default().fg(theme.text)),
            Span::styled(" /mcps", Style::default().fg(theme.text_muted)),
        ];

        let right_padding = available.saturating_sub(left_width + right_width);
        if right_padding > 0 {
            spans.push(Span::raw(" ".repeat(right_padding)));
        } else {
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(
            version_text,
            Style::default().fg(theme.text_muted),
        ));
        drop(theme);

        let line = Line::from(spans);
        let paragraph = Paragraph::new(line);
        frame.render_widget(paragraph, content_area);
    }

    fn should_show_tips(&self) -> bool {
        let is_first_time_user = self.context.session.read().sessions.is_empty();
        let tips_hidden = *self.context.tips_hidden.read();
        !is_first_time_user && !tips_hidden
    }
}

#[expect(
    clippy::string_slice,
    reason = "slice offsets come from find() of ASCII markers just matched above"
)]
fn parse_tip_highlights(tip: &str, theme: &crate::theme::Theme) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut remaining = tip;
    #[expect(
        clippy::items_after_statements,
        reason = "local helper kept near usage for readability"
    )]
    const START: &str = "{highlight}";
    #[expect(
        clippy::items_after_statements,
        reason = "local helper kept near usage for readability"
    )]
    const END: &str = "{/highlight}";

    loop {
        let Some(start_idx) = remaining.find(START) else {
            if !remaining.is_empty() {
                spans.push(Span::styled(
                    remaining.to_string(),
                    Style::default().fg(theme.text_muted),
                ));
            }
            break;
        };

        let (plain, after_start_marker) = remaining.split_at(start_idx);
        if !plain.is_empty() {
            spans.push(Span::styled(
                plain.to_string(),
                Style::default().fg(theme.text_muted),
            ));
        }

        let highlighted_tail = &after_start_marker[START.len()..];
        let Some(end_idx) = highlighted_tail.find(END) else {
            spans.push(Span::styled(
                START.to_string(),
                Style::default().fg(theme.text_muted),
            ));
            if !highlighted_tail.is_empty() {
                spans.push(Span::styled(
                    highlighted_tail.to_string(),
                    Style::default().fg(theme.text_muted),
                ));
            }
            break;
        };

        let (highlighted, after_end_marker) = highlighted_tail.split_at(end_idx);
        if !highlighted.is_empty() {
            spans.push(Span::styled(
                highlighted.to_string(),
                Style::default().fg(theme.text),
            ));
        }
        remaining = &after_end_marker[END.len()..];
    }

    spans
}
