use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use futures::Stream;

use crate::provider::ProviderError;

/// Custom fetch chunk stream type alias.
pub type CustomFetchChunkStream = Pin<Box<dyn Stream<Item = Result<String, ProviderError>> + Send>>;

#[derive(Debug, Clone)]
/// Custom fetch request.
pub struct CustomFetchRequest {
    /// Url.
    pub url: String,
    /// Method.
    pub method: String,
    /// Headers.
    pub headers: HashMap<String, String>,
    /// Body.
    pub body: Option<String>,
}

#[derive(Debug, Clone)]
/// Custom fetch response.
pub struct CustomFetchResponse {
    /// Status.
    pub status: u16,
    /// Headers.
    pub headers: HashMap<String, String>,
    /// Body.
    pub body: String,
}

/// Custom fetch stream response.
pub struct CustomFetchStreamResponse {
    /// Status.
    pub status: u16,
    /// Headers.
    pub headers: HashMap<String, String>,
    /// Stream.
    pub stream: CustomFetchChunkStream,
}

impl std::fmt::Debug for CustomFetchStreamResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomFetchStreamResponse")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .field("stream", &"<chunk stream>")
            .finish()
    }
}

#[async_trait]
/// Custom fetch proxy trait.
pub trait CustomFetchProxy: Send + Sync {
    /// Fetch.
    async fn fetch(
        &self,
        request: CustomFetchRequest,
    ) -> Result<CustomFetchResponse, ProviderError>;

    /// Fetch stream.
    async fn fetch_stream(
        &self,
        request: CustomFetchRequest,
    ) -> Result<CustomFetchStreamResponse, ProviderError>;
}

static CUSTOM_FETCH_PROXIES: std::sync::LazyLock<
    RwLock<HashMap<String, Arc<dyn CustomFetchProxy>>>,
> = std::sync::LazyLock::new(|| RwLock::new(HashMap::new()));

/// Egister custom fetch proxy.
pub fn register_custom_fetch_proxy(
    provider_id: impl Into<String>,
    proxy: Arc<dyn CustomFetchProxy>,
) {
    if let Ok(mut guard) = CUSTOM_FETCH_PROXIES.write() {
        guard.insert(provider_id.into(), proxy);
    }
}

/// Unregister custom fetch proxy.
pub fn unregister_custom_fetch_proxy(provider_id: &str) {
    if let Ok(mut guard) = CUSTOM_FETCH_PROXIES.write() {
        guard.remove(provider_id);
    }
}

/// Clear custom fetch proxies.
pub fn clear_custom_fetch_proxies() {
    if let Ok(mut guard) = CUSTOM_FETCH_PROXIES.write() {
        guard.clear();
    }
}

/// Get custom fetch proxy.
pub fn get_custom_fetch_proxy(provider_id: &str) -> Option<Arc<dyn CustomFetchProxy>> {
    CUSTOM_FETCH_PROXIES
        .read()
        .ok()
        .and_then(|guard| guard.get(provider_id).cloned())
}
