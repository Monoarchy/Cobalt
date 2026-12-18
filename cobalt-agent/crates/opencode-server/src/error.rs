use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

#[derive(Debug, thiserror::Error)]
/// Api error.
pub enum ApiError {
    #[error("Session not found: {0}")]
    /// Session not found variant.
    SessionNotFound(String),

    #[error("Not found: {0}")]
    /// Not found variant.
    NotFound(String),

    #[error("Bad request: {0}")]
    /// Bad request variant.
    BadRequest(String),

    #[error("Provider error: {0}")]
    /// Provider error variant.
    ProviderError(String),

    #[error("Invalid request: {0}")]
    /// Invalid request variant.
    InvalidRequest(String),

    #[error("Internal error: {0}")]
    /// Internal error variant.
    InternalError(String),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message, error_type) = match self {
            Self::SessionNotFound(id) => (
                StatusCode::NOT_FOUND,
                format!("Session not found: {id}"),
                "session_not_found",
            ),
            Self::NotFound(msg) => (StatusCode::NOT_FOUND, msg, "not_found"),
            Self::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg, "bad_request"),
            Self::ProviderError(msg) => (
                StatusCode::BAD_GATEWAY,
                format!("Provider error: {msg}"),
                "provider_error",
            ),
            Self::InvalidRequest(msg) => (
                StatusCode::BAD_REQUEST,
                format!("Invalid request: {msg}"),
                "invalid_request",
            ),
            Self::InternalError(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Internal error: {msg}"),
                "internal_error",
            ),
        };

        let body = Json(json!({
            "error": {
                "message": message,
                "type": error_type
            }
        }));

        (status, body).into_response()
    }
}

/// Result type alias.
pub type Result<T> = std::result::Result<T, ApiError>;
