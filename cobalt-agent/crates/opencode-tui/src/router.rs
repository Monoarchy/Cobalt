use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
/// Route.
pub enum Route {
    #[default]
    /// Home variant.
    Home,
    /// Session variant.
    Session {
        /// Session id.
        session_id: String,
    },
    /// Settings variant.
    Settings,
    /// Help variant.
    Help,
}

impl std::fmt::Display for Route {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Home => write!(f, "Home"),
            Self::Session { session_id } => write!(f, "Session: {session_id}"),
            Self::Settings => write!(f, "Settings"),
            Self::Help => write!(f, "Help"),
        }
    }
}

#[derive(Clone, Debug, Default)]
/// Router.
pub struct Router {
    history: Vec<Route>,
    current: Route,
}

impl Router {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            history: vec![Route::Home],
            current: Route::Home,
        }
    }

    #[must_use]
    /// Current.
    pub const fn current(&self) -> &Route {
        &self.current
    }

    /// Navigate.
    pub fn navigate(&mut self, route: Route) {
        if self.current != route {
            self.history.push(self.current.clone());
            self.current = route;
        }
    }

    /// Go back.
    pub fn go_back(&mut self) -> bool {
        if self.history.len() > 1 {
            self.history.pop();
            if let Some(prev) = self.history.last() {
                self.current = prev.clone();
                return true;
            }
        }
        false
    }

    #[must_use]
    /// Is home.
    pub const fn is_home(&self) -> bool {
        matches!(self.current, Route::Home)
    }

    #[must_use]
    /// Is session.
    pub const fn is_session(&self) -> bool {
        matches!(self.current, Route::Session { .. })
    }

    #[must_use]
    /// Session id.
    pub fn session_id(&self) -> Option<&str> {
        match &self.current {
            Route::Session { session_id } => Some(session_id),
            _ => None,
        }
    }
}
