use std::sync::Arc;

use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::Paragraph,
    Frame,
};
use unicode_width::UnicodeWidthStr;

use crate::context::AppContext;
use crate::router::Route;

const MAX_TAB_TITLE_CHARS: usize = 24;
const MAX_VISIBLE_SESSION_TABS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Tab action.
pub enum TabAction {
    /// Home variant.
    Home,
    /// Select session variant.
    SelectSession(String),
    /// New session variant.
    NewSession,
}

#[derive(Debug, Clone)]
struct TabHit {
    area: Rect,
    action: TabAction,
}

#[derive(Default)]
/// Tab bar.
#[derive(Debug)]
pub struct TabBar {
    hits: Vec<TabHit>,
}

impl TabBar {
    #[must_use]
    /// New.
    pub const fn new() -> Self {
        Self { hits: Vec::new() }
    }

    #[must_use]
    /// Hit test.
    pub fn hit_test(&self, col: u16, row: u16) -> Option<TabAction> {
        self.hits.iter().find_map(|hit| {
            let a = hit.area;
            if col >= a.x
                && col < a.x.saturating_add(a.width)
                && row >= a.y
                && row < a.y.saturating_add(a.height)
            {
                Some(hit.action.clone())
            } else {
                None
            }
        })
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
    pub fn render(&mut self, frame: &mut Frame<'_>, area: Rect, context: &Arc<AppContext>) {
        self.hits.clear();
        if area.width == 0 || area.height == 0 {
            return;
        }

        let theme = context.theme.read();
        let route = context.current_route();
        let active_session_id = match &route {
            Route::Session { session_id } => Some(session_id.as_str()),
            _ => None,
        };

        // Collect recent top-level sessions (sorted by updated_at desc), ensuring active is included.
        let mut sessions: Vec<(String, String, i64)> = {
            let session_ctx = context.session.read();
            session_ctx
                .sessions
                .values()
                .filter(|s| s.parent_id.is_none())
                .map(|s| {
                    (
                        s.id.clone(),
                        s.title.clone(),
                        s.updated_at.timestamp_millis(),
                    )
                })
                .collect()
        };
        sessions.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut visible_sessions: Vec<(String, String)> = sessions
            .into_iter()
            .take(MAX_VISIBLE_SESSION_TABS)
            .map(|(id, title, _)| (id, title))
            .collect();

        if let Some(active_id) = active_session_id {
            if !visible_sessions.iter().any(|(id, _)| id == active_id) {
                let title = context
                    .session
                    .read()
                    .sessions
                    .get(active_id)
                    .map_or_else(|| "Session".to_string(), |s| s.title.clone());
                if visible_sessions.len() >= MAX_VISIBLE_SESSION_TABS {
                    visible_sessions.pop();
                }
                visible_sessions.insert(0, (active_id.to_string(), title));
            }
        }

        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut cursor_x = area.x;
        let max_x = area.x.saturating_add(area.width);

        // Leading margin
        let left_margin = 2u16.min(area.width);
        if left_margin > 0 {
            spans.push(Span::styled(
                " ".repeat(left_margin as usize),
                Style::default().bg(theme.background),
            ));
            cursor_x = cursor_x.saturating_add(left_margin);
        }

        let new_btn_label = " + New session ";
        let new_btn_width = UnicodeWidthStr::width(new_btn_label) as u16;
        // Reserve room for "+ New session" at the right of the tab strip.
        let tabs_max_x = max_x.saturating_sub(new_btn_width.saturating_add(2));

        // Tab 1: Greeting (Home)
        let home_active = matches!(route, Route::Home);
        let home_label = " Greeting ";
        let home_width = UnicodeWidthStr::width(home_label) as u16;
        if cursor_x.saturating_add(home_width) <= tabs_max_x {
            let style = if home_active {
                Style::default()
                    .fg(theme.text)
                    .bg(theme.background_panel)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme.text_muted).bg(theme.background)
            };
            spans.push(Span::styled(home_label, style));
            self.hits.push(TabHit {
                area: Rect::new(cursor_x, area.y, home_width, 1),
                action: TabAction::Home,
            });
            cursor_x = cursor_x.saturating_add(home_width);
        }

        // Session tabs
        for (id, title) in visible_sessions {
            let is_active = active_session_id == Some(id.as_str());
            let clean_title = if title.trim().is_empty() {
                "Session".to_string()
            } else {
                truncate_tab_title(title.trim(), MAX_TAB_TITLE_CHARS)
            };
            let label = format!(" {clean_title} ");
            let label_width = UnicodeWidthStr::width(label.as_str()) as u16;

            // 1-space separator between tabs
            if cursor_x.saturating_add(1 + label_width) > tabs_max_x {
                break;
            }
            spans.push(Span::styled(" ", Style::default().bg(theme.background)));
            cursor_x = cursor_x.saturating_add(1);

            let style = if is_active {
                Style::default()
                    .fg(theme.text)
                    .bg(theme.background_panel)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme.text_muted).bg(theme.background)
            };
            spans.push(Span::styled(label, style));
            self.hits.push(TabHit {
                area: Rect::new(cursor_x, area.y, label_width, 1),
                action: TabAction::SelectSession(id),
            });
            cursor_x = cursor_x.saturating_add(label_width);
        }

        // "+ New session" button
        if cursor_x.saturating_add(2 + new_btn_width) <= max_x {
            spans.push(Span::styled("  ", Style::default().bg(theme.background)));
            cursor_x = cursor_x.saturating_add(2);
            spans.push(Span::styled(
                new_btn_label,
                Style::default().fg(theme.text_muted).bg(theme.background),
            ));
            self.hits.push(TabHit {
                area: Rect::new(cursor_x, area.y, new_btn_width, 1),
                action: TabAction::NewSession,
            });
            cursor_x = cursor_x.saturating_add(new_btn_width);
        }

        // Fill remainder of top bar with background
        let remaining = max_x.saturating_sub(cursor_x);
        if remaining > 0 {
            spans.push(Span::styled(
                " ".repeat(remaining as usize),
                Style::default().bg(theme.background),
            ));
        }

        let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(theme.background));
        drop(theme);
        frame.render_widget(bar, area);
    }
}

fn truncate_tab_title(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out = String::with_capacity(max_chars + 1);
    for ch in input.chars().take(max_chars.saturating_sub(1)) {
        out.push(ch);
    }
    out.push('…');
    out
}
