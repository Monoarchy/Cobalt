use std::io;

use crate::branding::{APP_NAME, APP_VERSION_DATE};

/// Set title.
///
/// # Errors
///
/// Returns an error if the operation fails.
pub fn set_title(title: &str) -> io::Result<()> {
    crossterm::execute!(io::stdout(), crossterm::terminal::SetTitle(title))
}

/// Set session title.
///
/// # Errors
///
/// Returns an error if the operation fails.
pub fn set_session_title(session_title: &str) -> io::Result<()> {
    set_title(&format!("{APP_NAME} {APP_VERSION_DATE} - {session_title}"))
}

/// Eset title.
///
/// # Errors
///
/// Returns an error if the operation fails.
pub fn reset_title() -> io::Result<()> {
    set_title(&format!("{APP_NAME} {APP_VERSION_DATE}"))
}

/// Estore terminal.
pub fn restore_terminal() {
    let _unused = crossterm::terminal::disable_raw_mode();
    let _unused = crossterm::execute!(
        io::stdout(),
        crossterm::terminal::LeaveAlternateScreen,
        crossterm::event::DisableMouseCapture,
    );
}
