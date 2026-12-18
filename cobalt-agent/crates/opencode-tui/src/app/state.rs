#[derive(Clone, Debug, Default, PartialEq, Eq)]
/// App state.
pub enum AppState {
    #[default]
    /// Running variant.
    Running,
    /// Exiting variant.
    Exiting,
    /// Prompt focused variant.
    PromptFocused,
    /// Dialog open variant.
    DialogOpen,
    /// Command palette variant.
    CommandPalette,
}
