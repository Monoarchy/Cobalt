use ratatui::{backend::CrosstermBackend, Terminal};
use std::io::{self, Stdout};

pub(super) type Tui = Terminal<CrosstermBackend<Stdout>>;

pub(super) fn init() -> io::Result<Tui> {
    crossterm::terminal::enable_raw_mode()?;
    crossterm::execute!(
        io::stdout(),
        crossterm::terminal::EnterAlternateScreen,
        crossterm::event::EnableMouseCapture,
        crossterm::event::EnableBracketedPaste,
    )?;
    let backend = CrosstermBackend::new(io::stdout());
    Terminal::new(backend)
}

pub(super) fn restore() -> io::Result<()> {
    crossterm::execute!(
        io::stdout(),
        crossterm::terminal::LeaveAlternateScreen,
        crossterm::event::DisableMouseCapture,
        crossterm::event::DisableBracketedPaste,
    )?;
    crossterm::terminal::disable_raw_mode()?;
    Ok(())
}
