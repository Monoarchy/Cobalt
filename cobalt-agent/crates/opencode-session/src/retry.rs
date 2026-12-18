use std::time::Duration;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;

/// Retry initial delay constant.
pub const RETRY_INITIAL_DELAY: u64 = 2000;
/// Retry backoff factor constant.
pub const RETRY_BACKOFF_FACTOR: u64 = 2;
/// Retry max delay no headers constant.
pub const RETRY_MAX_DELAY_NO_HEADERS: u64 = 30_000;
/// Retry max delay constant.
pub const RETRY_MAX_DELAY: u64 = 2_147_483_647;

#[derive(Debug, thiserror::Error)]
#[error("Sleep cancelled")]
/// Sleep cancelled.
pub struct SleepCancelled;

/// Sleep with cancel.
///
/// # Errors
///
/// Returns an error if the operation fails.
pub async fn sleep_with_cancel(ms: u64, cancel: CancellationToken) -> Result<(), SleepCancelled> {
    let duration = Duration::from_millis(ms.min(RETRY_MAX_DELAY));

    tokio::select! {
        () = sleep(duration) => Ok(()),
        () = cancel.cancelled() => Err(SleepCancelled),
    }
}

fn millis_from_f64(value: f64) -> Option<u64> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is checked finite and non-negative; saturating float-to-int conversion handles the upper bound"
    )]
    Some(value as u64)
}

#[must_use]
/// Delay.
pub fn delay(attempt: u32, error: Option<&ApiErrorInfo>) -> u64 {
    if let Some(err) = error {
        if let Some(ref headers) = err.response_headers {
            if let Some(retry_after_ms) = headers.get("retry-after-ms") {
                if let Ok(parsed_ms) = retry_after_ms.parse::<f64>() {
                    if let Some(ms) = millis_from_f64(parsed_ms) {
                        return ms;
                    }
                }
            }

            if let Some(retry_after) = headers.get("retry-after") {
                if let Ok(parsed_seconds) = retry_after.parse::<f64>() {
                    if let Some(ms) = millis_from_f64((parsed_seconds * 1000.0).ceil()) {
                        return ms;
                    }
                }

                if let Ok(parsed_date) = chrono::DateTime::parse_from_rfc2822(retry_after) {
                    let now = chrono::Utc::now();
                    let diff = parsed_date.with_timezone(&chrono::Utc) - now;
                    let diff_ms = diff.num_milliseconds();
                    if diff_ms > 0 {
                        if let Ok(ms) = u64::try_from(diff_ms) {
                            return ms;
                        }
                    }
                }
            }

            return RETRY_INITIAL_DELAY * RETRY_BACKOFF_FACTOR.pow(attempt - 1);
        }
    }

    let calculated = RETRY_INITIAL_DELAY * RETRY_BACKOFF_FACTOR.pow(attempt - 1);
    calculated.min(RETRY_MAX_DELAY_NO_HEADERS)
}

#[derive(Debug, Clone)]
/// Api error info.
pub struct ApiErrorInfo {
    /// Message.
    pub message: String,
    /// Is retryable.
    pub is_retryable: bool,
    /// Esponse headers.
    pub response_headers: Option<std::collections::HashMap<String, String>>,
    /// Esponse body.
    pub response_body: Option<String>,
}

#[must_use]
/// Etryable.
pub fn retryable(error: &crate::MessageError) -> Option<String> {
    match error {
        crate::MessageError::ApiError {
            message,
            is_retryable,
            response_body,
            ..
        } => {
            if !is_retryable {
                return None;
            }

            if let Some(body) = response_body {
                if body.contains("FreeUsageLimitError") {
                    return Some(
                        "Free usage exceeded, add credits https://opencode.ai/zen".to_string(),
                    );
                }
            }

            if message.contains("Overloaded") {
                Some("Provider is overloaded".to_string())
            } else {
                Some(message.clone())
            }
        }
        crate::MessageError::Unknown { message } => {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(message) {
                if let Some(obj) = json.as_object() {
                    let code = obj.get("code").and_then(|c| c.as_str()).unwrap_or("");

                    if obj.get("type").and_then(|t| t.as_str()) == Some("error") {
                        if let Some(error_obj) = obj.get("error").and_then(|e| e.as_object()) {
                            if error_obj.get("type").and_then(|t| t.as_str())
                                == Some("too_many_requests")
                            {
                                return Some("Too Many Requests".to_string());
                            }
                            if error_obj
                                .get("code")
                                .and_then(|c| c.as_str())
                                .is_some_and(|c| c.contains("rate_limit"))
                            {
                                return Some("Rate Limited".to_string());
                            }
                        }
                    }

                    if code.contains("exhausted") || code.contains("unavailable") {
                        return Some("Provider is overloaded".to_string());
                    }

                    return Some(message.clone());
                }
            }
            None
        }
        _ => None,
    }
}

/// Retry state.
#[derive(Debug)]
pub struct RetryState {
    /// Attempt.
    pub attempt: u32,
    /// Max attempts.
    pub max_attempts: u32,
    /// Last error.
    pub last_error: Option<String>,
}

impl RetryState {
    #[must_use]
    /// New.
    pub const fn new(max_attempts: u32) -> Self {
        Self {
            attempt: 0,
            max_attempts,
            last_error: None,
        }
    }

    #[must_use]
    /// Should retry.
    pub const fn should_retry(&self) -> bool {
        self.attempt < self.max_attempts
    }

    /// Increment.
    pub fn increment(&mut self, error: String) {
        self.attempt += 1;
        self.last_error = Some(error);
    }

    #[must_use]
    /// Next delay.
    pub fn next_delay(&self, error_info: Option<&ApiErrorInfo>) -> u64 {
        delay(self.attempt, error_info)
    }
}
