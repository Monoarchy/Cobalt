use std::time::{SystemTime, UNIX_EPOCH};

use ratatui::{
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::Paragraph,
    Frame,
};

/// 20-pixel clockwise perimeter of the inner 6x6 square (x=2..=7, y=2..=7)
/// around the 2x2 center (4..=5, 4..=5). 20 / 4 = 5, so 4 symmetric 2px bars
/// orbit seamlessly in a 5-step loop!
const INNER_PERIMETER: [(usize, usize); 20] = [
    (2, 2),
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 2),
    (7, 2), // top edge (0..6)
    (7, 3),
    (7, 4),
    (7, 5),
    (7, 6), // right edge (6..10)
    (7, 7),
    (6, 7),
    (5, 7),
    (4, 7),
    (3, 7),
    (2, 7), // bottom edge (10..16)
    (2, 6),
    (2, 5),
    (2, 4),
    (2, 3), // left edge (16..20)
];

/// "COBALT" block lettering (35 cols x 5 rows)
const WORDMARK_ART: [&str; 5] = [
    "▄████ ▄███▄ ████▄ ▄███▄ █     █████",
    "█     █   █ █   █ █   █ █       █  ",
    "█     █   █ ████  █████ █       █  ",
    "█     █   █ █   █ █   █ █       █  ",
    "▀████ ▀███▀ ████▀ █   █ █████   █  ",
];

/// Cobalt Blue (#3B82F6) + Cream (#F0E6D2) from the SVG
const LOGO_BLUE: Color = Color::Rgb(59, 130, 246); // #3B82F6
const LOGO_CREAM: Color = Color::Rgb(240, 230, 210); // #F0E6D2

/// Build the exact 10x10 SVG pixel grid for animation step `0..5`.
/// Step 0 is the exact static SVG layout.
fn build_svg_grid(step: usize) -> [[Option<Color>; 10]; 10] {
    let mut grid = [[None; 10]; 10];

    // Outer rounded square ring (10x10) in Cobalt Blue
    for x in 2..8 {
        grid[0][x] = Some(LOGO_BLUE);
        grid[1][x] = Some(LOGO_BLUE);
        grid[8][x] = Some(LOGO_BLUE);
        grid[9][x] = Some(LOGO_BLUE);
    }
    for row in grid.iter_mut().take(9).skip(1) {
        row[1] = Some(LOGO_BLUE);
        row[8] = Some(LOGO_BLUE);
    }

    // Center 2x2 cream square (x=4..=5, y=4..=5)
    for row in grid.iter_mut().take(6).skip(4) {
        for cell in row.iter_mut().take(6).skip(4) {
            *cell = Some(LOGO_CREAM);
        }
    }

    // 4 rotating 2-pixel cream bars along the inner 6x6 perimeter
    let shift = step % 5;
    for bar in 0..4 {
        let base = (2 + bar * 5 + shift) % 20;
        let next = (base + 1) % 20;
        let (x0, y0) = INNER_PERIMETER[base];
        let (x1, y1) = INNER_PERIMETER[next];
        grid[y0][x0] = Some(LOGO_CREAM);
        grid[y1][x1] = Some(LOGO_CREAM);
    }

    grid
}

fn svg_row_spans(grid: &[[Option<Color>; 10]; 10], pair_row: usize) -> Vec<Span<'static>> {
    let top = &grid[pair_row * 2];
    let bot = &grid[pair_row * 2 + 1];
    let mut spans = Vec::with_capacity(10);
    for x in 0..10 {
        let span = match (top[x], bot[x]) {
            (None, None) => Span::raw(" "),
            (Some(t), None) => Span::styled("▀", Style::default().fg(t)),
            (None, Some(b)) => Span::styled("▄", Style::default().fg(b)),
            (Some(t), Some(b)) if t == b => Span::styled("█", Style::default().fg(t)),
            (Some(t), Some(b)) => Span::styled("▀", Style::default().fg(t).bg(b)),
        };
        spans.push(span);
    }
    spans
}

/// Logo.
#[derive(Debug)]
pub struct Logo {
    _primary_color: Color,
    _muted_color: Color,
    _background_color: Color,
    animated: bool,
}

impl Logo {
    #[must_use]
    /// New.
    pub const fn new(text_color: Color, text_muted_color: Color, bg_color: Color) -> Self {
        Self {
            _primary_color: text_color,
            _muted_color: text_muted_color,
            _background_color: bg_color,
            animated: true,
        }
    }

    #[must_use]
    /// With animated.
    pub const fn with_animated(mut self, animated: bool) -> Self {
        self.animated = animated;
        self
    }

    /// Current rotation step (0..5), advancing every 140ms.
    #[must_use]
    pub fn animation_step() -> usize {
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        ((ms / 140) % 5) as usize
    }

    /// Ender.
    pub fn render(&self, frame: &mut Frame<'_>, area: Rect) {
        let word_style = Style::default().fg(LOGO_BLUE).add_modifier(Modifier::BOLD);
        let step = if self.animated {
            Self::animation_step()
        } else {
            0
        };
        let grid = build_svg_grid(step);

        let lines: Vec<Line<'static>> = (0..5)
            .map(|row| {
                let mut spans = svg_row_spans(&grid, row);
                spans.push(Span::raw("  "));
                spans.push(Span::styled(WORDMARK_ART[row], word_style));
                Line::from(spans)
            })
            .collect();

        let paragraph =
            Paragraph::new(Text::from(lines)).alignment(ratatui::layout::Alignment::Center);

        frame.render_widget(paragraph, area);
    }
}
