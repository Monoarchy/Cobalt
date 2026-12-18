//! Terminal user interface for Cobalt.

/// Api module.
pub mod api;
/// App module.
pub mod app;
/// Branding module.
pub mod branding;
/// Command module.
pub mod command;
/// Components module.
pub mod components;
/// Context module.
pub mod context;
/// Event module.
pub mod event;
/// File index module.
pub mod file_index;
/// Hooks module.
pub mod hooks;
/// Outer module.
pub mod router;
/// Terminal module.
pub mod terminal;
/// Theme module.
pub mod theme;
/// Ui module.
pub mod ui;

pub use api::ApiClient;
pub use app::App;
pub use event::Event;
pub use router::{Route, Router};
pub use terminal::{reset_title, set_session_title, set_title};
pub use theme::Theme;

fn setup_panic_hook() {
    std::panic::set_hook(Box::new(|panic_info| {
        let _unused = crossterm::terminal::disable_raw_mode();
        let _unused = crossterm::execute!(
            std::io::stdout(),
            crossterm::terminal::LeaveAlternateScreen,
            crossterm::event::DisableMouseCapture,
        );
        eprintln!("\n\nPANIC: {panic_info}");
    }));
}

/// Un tui.
///
/// # Errors
///
/// Returns an error if the operation fails.
pub fn run_tui() -> anyhow::Result<()> {
    setup_panic_hook();

    let mut app = App::new()?;
    app.run()
}
