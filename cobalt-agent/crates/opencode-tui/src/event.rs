use crossterm::event::{KeyEvent, MouseEvent};

#[derive(Clone, Debug)]
/// Event.
pub enum Event {
    /// Key variant.
    Key(KeyEvent),
    /// Mouse variant.
    Mouse(MouseEvent),
    /// Resize variant.
    Resize(u16, u16),
    /// Tick variant.
    Tick,
    /// Focus gained variant.
    FocusGained,
    /// Focus lost variant.
    FocusLost,
    /// Paste variant.
    Paste(String),
    /// Custom variant.
    Custom(CustomEvent),
}

#[derive(Clone, Debug)]
/// Custom event.
pub enum CustomEvent {
    /// Message variant.
    Message(String),
    /// Stream chunk variant.
    StreamChunk(String),
    /// Stream complete variant.
    StreamComplete,
    /// Stream error variant.
    StreamError(String),
    /// Tool call start variant.
    ToolCallStart {
        /// Tool call id.
        id: String,
        /// Tool name.
        name: String,
    },
    /// Tool call complete variant.
    ToolCallComplete {
        /// Tool call id.
        id: String,
        /// Tool call result.
        result: String,
    },
    /// State changed variant.
    StateChanged(StateChange),
}

#[derive(Clone, Debug)]
/// State change.
pub enum StateChange {
    /// Session created variant.
    SessionCreated(String),
    /// Session updated variant.
    SessionUpdated(String),
    /// Transcript appended variant.
    TranscriptAppended(String),
    /// Session status busy variant.
    SessionStatusBusy(String),
    /// Session status idle variant.
    SessionStatusIdle(String),
    /// Session status retrying variant.
    SessionStatusRetrying {
        /// Session id.
        session_id: String,
        /// Attempt.
        attempt: u32,
        /// Message.
        message: String,
        /// Next.
        next: i64,
    },
    /// Session deleted variant.
    SessionDeleted(String),
    /// Model changed variant.
    ModelChanged(String),
    /// Agent changed variant.
    AgentChanged(String),
    /// Provider connected variant.
    ProviderConnected(String),
    /// Provider disconnected variant.
    ProviderDisconnected(String),
    /// Mcp server status changed variant.
    McpServerStatusChanged {
        /// Name.
        name: String,
        /// Status.
        status: String,
    },
    /// Todo updated variant.
    TodoUpdated,
    /// Diff updated variant.
    DiffUpdated,
}

/// Event bus.
#[derive(Debug)]
pub struct EventBus {
    tx: std::sync::mpsc::Sender<Event>,
}

impl Clone for EventBus {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
        }
    }
}

impl EventBus {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        let (tx, _rx) = std::sync::mpsc::channel();
        Self { tx }
    }

    #[must_use]
    /// Sender.
    pub fn sender(&self) -> std::sync::mpsc::Sender<Event> {
        self.tx.clone()
    }

    /// Send.
    pub fn send(&self, event: Event) {
        let _unused = self.tx.send(event);
    }

    /// Send custom.
    pub fn send_custom(&self, event: CustomEvent) {
        let _unused = self.tx.send(Event::Custom(event));
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}
