/// Border chars.
#[derive(Debug)]
pub struct BorderChars {
    /// Top left.
    pub top_left: char,
    /// Top right.
    pub top_right: char,
    /// Bottom left.
    pub bottom_left: char,
    /// Bottom right.
    pub bottom_right: char,
    /// Horizontal.
    pub horizontal: char,
    /// Vertical.
    pub vertical: char,
}

impl Clone for BorderChars {
    fn clone(&self) -> Self {
        Self {
            top_left: self.top_left,
            top_right: self.top_right,
            bottom_left: self.bottom_left,
            bottom_right: self.bottom_right,
            horizontal: self.horizontal,
            vertical: self.vertical,
        }
    }
}

impl Default for BorderChars {
    fn default() -> Self {
        Self::rounded()
    }
}

impl BorderChars {
    #[must_use]
    /// Ounded.
    pub const fn rounded() -> Self {
        Self {
            top_left: '╭',
            top_right: '╮',
            bottom_left: '╰',
            bottom_right: '╯',
            horizontal: '─',
            vertical: '│',
        }
    }

    #[must_use]
    /// Squared.
    pub const fn squared() -> Self {
        Self {
            top_left: '┌',
            top_right: '┐',
            bottom_left: '└',
            bottom_right: '┘',
            horizontal: '─',
            vertical: '│',
        }
    }

    #[must_use]
    /// Thick.
    pub const fn thick() -> Self {
        Self {
            top_left: '┏',
            top_right: '┓',
            bottom_left: '┗',
            bottom_right: '┛',
            horizontal: '━',
            vertical: '┃',
        }
    }

    #[must_use]
    /// Empty.
    pub const fn empty() -> Self {
        Self {
            top_left: ' ',
            top_right: ' ',
            bottom_left: ' ',
            bottom_right: ' ',
            horizontal: ' ',
            vertical: ' ',
        }
    }

    #[must_use]
    /// Custom.
    pub const fn custom(vertical: char, bottom_left: char) -> Self {
        Self {
            top_left: ' ',
            top_right: ' ',
            bottom_left,
            bottom_right: ' ',
            horizontal: ' ',
            vertical,
        }
    }
}

#[derive(Debug, Clone)]
/// Border style.
pub enum BorderStyle {
    /// None variant.
    None,
    /// Single variant.
    Single,
    /// Double variant.
    Double,
    /// Rounded variant.
    Rounded,
    /// Thick variant.
    Thick,
    /// Custom variant.
    Custom(BorderChars),
}
