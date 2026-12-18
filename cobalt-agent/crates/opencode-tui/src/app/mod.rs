#[expect(
    clippy::module_inception,
    reason = "app submodule implements the App type"
)]
mod app;
mod state;
mod terminal;

pub use app::agent_that_names_a_model;
pub use app::App;
pub use state::AppState;
