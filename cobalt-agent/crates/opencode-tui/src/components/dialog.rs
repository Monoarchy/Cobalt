use ratatui::{layout::Rect, Frame};

/// Dialog.
#[derive(Debug)]
pub struct Dialog {
    _title: String,
    open: bool,
}

impl Dialog {
    #[must_use]
    /// New.
    pub fn new(title: &str) -> Self {
        Self {
            _title: title.to_string(),
            open: false,
        }
    }

    /// Open.
    pub const fn open(&mut self) {
        self.open = true;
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

    /// Ender.
    pub const fn render(&self, _frame: &mut Frame<'_>, _area: Rect) {}
}
