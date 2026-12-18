use async_trait::async_trait;
use parking_lot::RwLock;
use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;

use crate::openai::{OpenAIConfig, OpenAIProvider};
use crate::{ChatRequest, ChatResponse, ModelInfo, Provider, ProviderError, StreamResult};

/// Local ai provider id constant.
pub const LOCAL_AI_PROVIDER_ID: &str = "local-ai";
/// Local ai provider name constant.
pub const LOCAL_AI_PROVIDER_NAME: &str = "Cobalt Server (Local)";
/// Default local ai host constant.
pub const DEFAULT_LOCAL_AI_HOST: &str = "debian.local";
/// Default local ai url constant.
pub const DEFAULT_LOCAL_AI_URL: &str = "http://debian.local:8080/v1";
/// Default local ai port constant.
pub const DEFAULT_LOCAL_AI_PORT: u16 = 8080;
/// Default local ai api key constant.
pub const DEFAULT_LOCAL_AI_API_KEY: &str = "not-needed";

/// Normalize a user-supplied IP, hostname, or URL into an OpenAI-compatible `/v1` base URL.
///
/// Examples:
/// - `""` -> `"http://debian.local:8080/v1"`
/// - `"debian.local"` -> `"http://debian.local:8080/v1"`
/// - `"192.168.12.67"` -> `"http://192.168.12.67:8080/v1"`
/// - `"192.168.12.67:8080"` -> `"http://192.168.12.67:8080/v1"`
/// - `"http://192.168.12.67:8080"` -> `"http://192.168.12.67:8080/v1"`
/// - `"http://192.168.12.67:8080/v1/"` -> `"http://192.168.12.67:8080/v1"`
#[must_use]
pub fn normalize_local_ai_url(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return DEFAULT_LOCAL_AI_URL.to_string();
    }

    let with_scheme = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };

    if let Ok(mut parsed) = url::Url::parse(&with_scheme) {
        if parsed.port().is_none() && parsed.scheme() == "http" {
            let _ = parsed.set_port(Some(DEFAULT_LOCAL_AI_PORT));
        }
        let path = parsed.path().trim_end_matches('/').to_string();
        if path.is_empty() {
            parsed.set_path("/v1");
        } else if let Some(stripped) = path.strip_suffix("/v1/chat/completions") {
            parsed.set_path(&format!("{stripped}/v1"));
        } else if let Some(stripped) = path.strip_suffix("/chat/completions") {
            parsed.set_path(if stripped.is_empty() { "/v1" } else { stripped });
        } else {
            parsed.set_path(&path);
        }
        return parsed.to_string().trim_end_matches('/').to_string();
    }

    let cleaned = with_scheme.trim_end_matches('/');
    if cleaned.ends_with("/v1") {
        cleaned.to_string()
    } else {
        format!("{cleaned}/v1")
    }
}

/// Split an optional `endpoint|api_key` string into `(normalized_base_url, optional_api_key)`.
#[must_use]
pub fn parse_endpoint_and_key(input: &str) -> (String, Option<String>) {
    if let Some((raw_url, raw_key)) = input.split_once('|') {
        let key = raw_key.trim();
        (
            normalize_local_ai_url(raw_url),
            if key.is_empty() {
                None
            } else {
                Some(key.to_string())
            },
        )
    } else {
        (normalize_local_ai_url(input), None)
    }
}

/// Derive the server origin (without trailing `/v1`) for non-v1 llama.cpp/llmserve endpoints
/// like `/props`, `/slots`, `/health`, and `/v1/context/clear`.
#[must_use]
pub fn server_origin_from_base_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    trimmed.strip_suffix("/v1").map_or_else(
        || trimmed.to_string(),
        |stripped| stripped.trim_end_matches('/').to_string(),
    )
}

/// Clean a raw model ID returned by llama-server / pxa-server (which may be a full
/// filesystem path like `/home/albert/Models/PXA/Inkling-2-Mini-UD-Q2_K_XL.gguf`)
/// into a clean, slash-free model identifier for OPR (`Inkling-2-Mini-UD-Q2_K_XL`).
#[must_use]
#[expect(
    clippy::too_long_first_doc_paragraph,
    reason = "summary paragraph intentionally carries full context"
)]
pub fn clean_model_id(raw_id: &str) -> String {
    let trimmed = raw_id.trim();
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed);
    base.strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .unwrap_or(base)
        .to_string()
}

/// Dynamic provider for local/LAN `cobalt-server` instances running PXA, llama.cpp, or Scream-P100.
pub struct LocalAIProvider {
    base_url: RwLock<String>,
    api_key: RwLock<String>,
    models: RwLock<Vec<ModelInfo>>,
    /// Maps clean model IDs (e.g. `Inkling-2-Mini-UD-Q2_K_XL`) back to the exact wire ID
    /// reported by `/v1/models` (e.g. `/home/albert/Models/PXA/Inkling-2-Mini-UD-Q2_K_XL.gguf`).
    wire_model_ids: RwLock<HashMap<String, String>>,
    active_model_id: RwLock<Option<String>>,
    running_engine: RwLock<Option<String>>,
    backend_running: RwLock<bool>,
    discovery_client: Client,
    switch_client: Client,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "Debug representation deliberately omits internal fields"
)]
impl std::fmt::Debug for LocalAIProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalAIProvider")
            .field("base_url", &*self.base_url.read())
            .field("model_count", &self.models.read().len())
            .finish()
    }
}

impl LocalAIProvider {
    #[must_use]
    /// New.
    pub fn new(base_url: Option<String>, api_key: Option<String>) -> Self {
        let raw_url = base_url
            .or_else(|| std::env::var("LOCAL_AI_URL").ok())
            .or_else(|| std::env::var("LLMSERVE_URL").ok())
            .unwrap_or_else(|| DEFAULT_LOCAL_AI_URL.to_string());

        let (normalized_url, inline_key) = parse_endpoint_and_key(&raw_url);
        let resolved_key = api_key
            .filter(|k| !k.trim().is_empty())
            .or(inline_key)
            .or_else(|| std::env::var("LOCAL_AI_API_KEY").ok())
            .filter(|k| !k.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LOCAL_AI_API_KEY.to_string());

        let discovery_client = Client::builder()
            .connect_timeout(Duration::from_millis(1500))
            .timeout(Duration::from_millis(3000))
            .build()
            .unwrap_or_else(|_| Client::new());

        let switch_client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            base_url: RwLock::new(normalized_url),
            api_key: RwLock::new(resolved_key),
            models: RwLock::new(Vec::new()),
            wire_model_ids: RwLock::new(HashMap::new()),
            active_model_id: RwLock::new(None),
            running_engine: RwLock::new(None),
            backend_running: RwLock::new(false),
            discovery_client,
            switch_client,
        }
    }

    /// Current base url.
    pub fn current_base_url(&self) -> String {
        self.base_url.read().clone()
    }

    /// Current origin.
    pub fn current_origin(&self) -> String {
        server_origin_from_base_url(&self.current_base_url())
    }

    fn build_openai_client(&self, session_id: Option<&str>) -> OpenAIProvider {
        let base_url = self.base_url.read().clone();
        let api_key = self.api_key.read().clone();
        let mut extra_headers = Vec::new();
        if let Some(sid) = session_id {
            if !sid.trim().is_empty() {
                extra_headers.push(("X-Session-ID".to_string(), sid.to_string()));
            }
        }
        OpenAIProvider::openai_compatible_with_config(OpenAIConfig {
            api_key,
            base_url: Some(base_url),
            organization: None,
            extra_headers,
            requires_agent_shape: false,
        })
    }

    fn auth_header(&self) -> Option<String> {
        let key = self.api_key.read().clone();
        if key.is_empty() || key == DEFAULT_LOCAL_AI_API_KEY {
            None
        } else {
            Some(format!("Bearer {key}"))
        }
    }

    async fn fetch_json(&self, url: &str) -> Result<Value, ProviderError> {
        let mut req = self.discovery_client.get(url);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::NetworkError(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(ProviderError::api_error_with_status(
                format!("GET {} returned {}", url, resp.status()),
                resp.status().as_u16(),
            ));
        }
        resp.json::<Value>()
            .await
            .map_err(|e| ProviderError::ApiError(format!("Invalid JSON from {url}: {e}")))
    }

    /// Query `/props` and `/slots` to determine the exact loaded `n_ctx` on llmserve.
    async fn detect_loaded_context_window(&self, origin: &str) -> Option<u64> {
        if let Ok(props) = self.fetch_json(&format!("{origin}/props")).await {
            if let Some(n_ctx) = props
                .pointer("/default_generation_settings/n_ctx")
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
            {
                return Some(n_ctx);
            }
            if let Some(n_ctx) = props
                .get("n_ctx")
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
            {
                return Some(n_ctx);
            }
        }

        if let Ok(slots) = self.fetch_json(&format!("{origin}/slots")).await {
            if let Some(n_ctx) = slots
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|slot| slot.get("n_ctx"))
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
            {
                return Some(n_ctx);
            }
        }

        None
    }

    /// Query `cobalt-server` (`/api/v1/cobalt/status` + `/api/v1/cobalt/models`),
    /// falling back to `/v1/models` + `/props`/`/slots`, and update the live model catalog.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive single-purpose routine kept together for readability"
    )]
    pub async fn discover_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        let base_url = self.current_base_url();
        let origin = server_origin_from_base_url(&base_url);

        // Prefer Cobalt Server's native remote management API so we see the active engine,
        // running model, and ALL loadable models on the server.
        let status_url = format!("{origin}/api/v1/cobalt/status");
        let cobalt_models_url = format!("{origin}/api/v1/cobalt/models");

        if let Ok(cobalt_models) = self.fetch_json(&cobalt_models_url).await {
            let status_json = self.fetch_json(&status_url).await.ok();
            let backend_running = status_json
                .as_ref()
                .and_then(|s| s.pointer("/backend/running").and_then(Value::as_bool))
                .unwrap_or(false);
            let engine = status_json
                .as_ref()
                .and_then(|s| {
                    s.pointer("/backend/engine")
                        .and_then(Value::as_str)
                        .or_else(|| s.get("engine").and_then(Value::as_str))
                })
                .map(str::to_string);
            let active_model = status_json
                .as_ref()
                .and_then(|s| {
                    if backend_running {
                        s.pointer("/backend/model_id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if backend_running {
                        cobalt_models
                            .get("active_model")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    } else {
                        None
                    }
                });

            *self.backend_running.write() = backend_running;
            *self.running_engine.write() = engine;
            (*self.active_model_id.write()).clone_from(&active_model);

            let loaded_ctx = self.detect_loaded_context_window(&origin).await;
            let mut discovered = Vec::new();
            let mut wire_ids = HashMap::new();

            if let Some(items) = cobalt_models.get("models").and_then(Value::as_array) {
                for item in items {
                    let Some(raw_id) = item.get("id").and_then(Value::as_str) else {
                        continue;
                    };
                    if raw_id.trim().is_empty() {
                        continue;
                    }
                    let id = clean_model_id(raw_id);
                    wire_ids.insert(id.clone(), raw_id.to_string());

                    let cfg_ctx = item
                        .pointer("/config/ctx_size")
                        .and_then(Value::as_u64)
                        .filter(|&v| v > 0);
                    let is_active = active_model.as_deref() == Some(raw_id)
                        || active_model.as_deref() == Some(id.as_str());
                    let context_window = if is_active {
                        loaded_ctx.or(cfg_ctx).unwrap_or(8192)
                    } else {
                        cfg_ctx.unwrap_or(8192)
                    };
                    let max_output_tokens = (context_window / 2).clamp(1024, 16384);

                    discovered.push(ModelInfo {
                        id: id.clone(),
                        name: id,
                        provider: LOCAL_AI_PROVIDER_ID.to_string(),
                        context_window,
                        max_output_tokens,
                        supports_vision: false,
                        supports_tools: true,
                        cost_per_million_input: 0.0,
                        cost_per_million_output: 0.0,
                    });
                }
            }

            // Ensure the currently running model is first in the list.
            if let Some(ref active) = active_model {
                let active_clean = clean_model_id(active);
                if let Some(pos) = discovered
                    .iter()
                    .position(|m| m.id == *active || m.id == active_clean)
                {
                    let item = discovered.remove(pos);
                    discovered.insert(0, item);
                }
            }

            *self.wire_model_ids.write() = wire_ids;
            (*self.models.write()).clone_from(&discovered);
            return Ok(discovered);
        }

        // Fallback: plain OpenAI-compatible /v1/models endpoint
        let models_url = format!("{}/models", base_url.trim_end_matches('/'));
        let models_json = match self.fetch_json(&models_url).await {
            Ok(v) => v,
            Err(err) => {
                self.models.write().clear();
                *self.backend_running.write() = false;
                *self.active_model_id.write() = None;
                return Err(err);
            }
        };

        let loaded_ctx = self.detect_loaded_context_window(&origin).await;

        let mut discovered = Vec::new();
        let mut wire_ids = HashMap::new();
        if let Some(items) = models_json.get("data").and_then(Value::as_array) {
            for item in items {
                let Some(raw_id) = item.get("id").and_then(Value::as_str) else {
                    continue;
                };
                if raw_id.trim().is_empty() {
                    continue;
                }
                let id = clean_model_id(raw_id);
                wire_ids.insert(id.clone(), raw_id.to_string());

                let model_meta_ctx = item
                    .pointer("/meta/n_ctx")
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
                    .or_else(|| {
                        item.get("context_length")
                            .and_then(Value::as_u64)
                            .filter(|&v| v > 0)
                    })
                    .or_else(|| {
                        item.get("max_model_len")
                            .and_then(Value::as_u64)
                            .filter(|&v| v > 0)
                    })
                    .or_else(|| {
                        item.pointer("/meta/n_ctx_train")
                            .and_then(Value::as_u64)
                            .filter(|&v| v > 0)
                    });

                let context_window = loaded_ctx.or(model_meta_ctx).unwrap_or(8192);
                let max_output_tokens = (context_window / 2).clamp(1024, 16384);

                let display_name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map_or_else(|| id.clone(), clean_model_id);

                discovered.push(ModelInfo {
                    id,
                    name: display_name,
                    provider: LOCAL_AI_PROVIDER_ID.to_string(),
                    context_window,
                    max_output_tokens,
                    supports_vision: false,
                    supports_tools: true,
                    cost_per_million_input: 0.0,
                    cost_per_million_output: 0.0,
                });
            }
        }

        *self.backend_running.write() = !discovered.is_empty();
        *self.active_model_id.write() = discovered.first().map(|m| m.id.clone());
        *self.wire_model_ids.write() = wire_ids;
        (*self.models.write()).clone_from(&discovered);
        Ok(discovered)
    }

    /// Fetch full live Cobalt Server status (engine, running state, active model, and all loadable models).
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn fetch_cobalt_status(&self) -> Result<Value, ProviderError> {
        let base_url = self.current_base_url();
        let origin = server_origin_from_base_url(&base_url);
        let status_url = format!("{origin}/api/v1/cobalt/status");
        let models_url = format!("{origin}/api/v1/cobalt/models");

        let status_json = self.fetch_json(&status_url).await?;
        let models_json = self.fetch_json(&models_url).await.ok();

        let running = status_json
            .pointer("/backend/running")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let engine = status_json
            .pointer("/backend/engine")
            .and_then(Value::as_str)
            .or_else(|| status_json.get("engine").and_then(Value::as_str))
            .unwrap_or("unknown")
            .to_string();
        let active_model = if running {
            status_json
                .pointer("/backend/model_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    models_json
                        .as_ref()
                        .and_then(|m| m.get("active_model").and_then(Value::as_str))
                        .map(str::to_string)
                })
        } else {
            None
        };
        let last_error = status_json
            .pointer("/backend/last_error")
            .and_then(Value::as_str)
            .map(str::to_string);

        *self.backend_running.write() = running;
        *self.running_engine.write() = Some(engine.clone());
        (*self.active_model_id.write()).clone_from(&active_model);

        let loaded_ctx = self.detect_loaded_context_window(&origin).await;
        let mut models_out = Vec::new();
        if let Some(arr) = models_json
            .as_ref()
            .and_then(|m| m.get("models").and_then(Value::as_array))
        {
            for item in arr {
                let Some(id) = item.get("id").and_then(Value::as_str) else {
                    continue;
                };
                if id.trim().is_empty() {
                    continue;
                }
                let is_active = running && active_model.as_deref() == Some(id);
                let cfg_ctx = item
                    .pointer("/config/ctx_size")
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0);
                let ctx_size = if is_active {
                    loaded_ctx.or(cfg_ctx).unwrap_or(8192)
                } else {
                    cfg_ctx.unwrap_or(8192)
                };
                let model_engine = item
                    .pointer("/config/engine")
                    .and_then(Value::as_str)
                    .unwrap_or(&engine)
                    .to_string();
                let is_ngram_folder = item
                    .get("is_ngram_folder")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                models_out.push(serde_json::json!({
                    "id": id,
                    "ctx_size": ctx_size,
                    "engine": model_engine,
                    "is_ngram_folder": is_ngram_folder,
                    "is_active": is_active,
                }));
            }
        }

        // Refresh internal catalog too
        let _unused = self.discover_models().await;

        Ok(serde_json::json!({
            "connected": true,
            "origin": origin,
            "endpoint": base_url,
            "engine": engine,
            "running": running,
            "active_model": active_model,
            "last_error": last_error,
            "models": models_out,
        }))
    }

    /// Ask `cobalt-server` to switch to a different model (`POST /api/v1/cobalt/switch`).
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn switch_remote_model(&self, model_id: &str) -> Result<Value, ProviderError> {
        let origin = self.current_origin();
        let url = format!("{origin}/api/v1/cobalt/switch");
        let wire_id = self
            .wire_model_ids
            .read()
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| model_id.to_string());

        let mut req = self.switch_client.post(&url).json(&serde_json::json!({
            "id": wire_id,
            "wait_healthy": false,
        }));
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::NetworkError(e.to_string()))?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let parsed: Value =
            serde_json::from_str(&text).unwrap_or_else(|_| serde_json::json!({ "raw": text }));

        if !status.is_success() {
            let msg = parsed
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("Failed to switch model on cobalt-server");
            return Err(ProviderError::api_error_with_status(
                msg.to_string(),
                status.as_u16(),
            ));
        }

        *self.active_model_id.write() = Some(model_id.to_string());
        *self.backend_running.write() = true;
        let _unused = self.discover_models().await;

        Ok(parsed)
    }

    /// Clear remote context.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn clear_remote_context(
        &self,
        session_id: Option<&str>,
        save: bool,
        delete_cache: bool,
    ) -> Result<(), ProviderError> {
        let origin = self.current_origin();
        let url = format!("{origin}/v1/context/clear");
        let mut body = serde_json::json!({
            "save": save,
            "delete_cache": delete_cache,
        });
        if let Some(sid) = session_id.filter(|s| !s.trim().is_empty()) {
            body["session_id"] = serde_json::json!(sid);
        }

        // Use `switch_client` (30s timeout) when saving KV snapshot to disk; fast `discovery_client` otherwise.
        let client = if save {
            &self.switch_client
        } else {
            &self.discovery_client
        };
        let mut req = client.post(&url).json(&body);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }
        if let Some(sid) = session_id.filter(|s| !s.trim().is_empty()) {
            req = req.header("X-Session-ID", sid);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::NetworkError(e.to_string()))?;

        if !resp.status().is_success() {
            tracing::debug!(
                url = %url,
                status = %resp.status(),
                "cobalt-server context clear returned non-success status"
            );
        }
        Ok(())
    }

    /// Estore remote context.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation fails.
    pub async fn restore_remote_context(&self, session_id: &str) -> Result<(), ProviderError> {
        let sid = session_id.trim();
        if sid.is_empty() {
            return Ok(());
        }
        let origin = self.current_origin();
        let url = format!("{origin}/v1/context/restore");
        let body = serde_json::json!({
            "session_id": sid,
            "save_previous": true,
        });

        let mut req = self.switch_client.post(&url).json(&body);
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }
        req = req.header("X-Session-ID", sid);

        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::NetworkError(e.to_string()))?;

        if !resp.status().is_success() {
            tracing::debug!(
                url = %url,
                status = %resp.status(),
                "cobalt-server context restore returned non-success status"
            );
        }
        Ok(())
    }
}

#[async_trait]
impl Provider for LocalAIProvider {
    fn id(&self) -> &str {
        LOCAL_AI_PROVIDER_ID
    }

    fn name(&self) -> &str {
        LOCAL_AI_PROVIDER_NAME
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.models.read().clone()
    }

    fn get_model(&self, _id: &str) -> Option<&ModelInfo> {
        // Dynamic models live behind RwLock; callers use `get_model_owned`.
        None
    }

    fn get_model_owned(&self, id: &str) -> Option<ModelInfo> {
        let models = self.models.read();
        if let Some(found) = models.iter().find(|m| m.id == id) {
            return Some(found.clone());
        }
        // Fallback: if the user switched models on llmserve mid-session, still allow
        // resolving against the first active model if the requested id matches suffix.
        if let Some((_, suffix)) = id.rsplit_once('/') {
            if let Some(found) = models.iter().find(|m| m.id == suffix) {
                return Some(found.clone());
            }
        }
        None
    }

    async fn refresh_models(&self) -> Result<(), ProviderError> {
        let _unused = self.discover_models().await?;
        Ok(())
    }

    async fn set_endpoint(&self, endpoint: &str) -> Result<(), ProviderError> {
        let (normalized_url, inline_key) = parse_endpoint_and_key(endpoint);
        *self.base_url.write() = normalized_url;
        if let Some(key) = inline_key {
            *self.api_key.write() = key;
        }
        Ok(())
    }

    async fn clear_context(&self, session_id: Option<&str>) -> Result<(), ProviderError> {
        self.clear_remote_context(session_id, false, false).await
    }

    async fn clear_context_with_options(
        &self,
        session_id: Option<&str>,
        save: bool,
        delete_cache: bool,
    ) -> Result<(), ProviderError> {
        self.clear_remote_context(session_id, save, delete_cache)
            .await
    }

    async fn restore_context(&self, session_id: &str) -> Result<(), ProviderError> {
        self.restore_remote_context(session_id).await
    }

    fn endpoint(&self) -> Option<String> {
        Some(self.current_base_url())
    }

    async fn server_status(&self) -> Result<Option<Value>, ProviderError> {
        let status = self.fetch_cobalt_status().await?;
        Ok(Some(status))
    }

    async fn switch_model(&self, model_id: &str) -> Result<Value, ProviderError> {
        self.switch_remote_model(model_id).await
    }

    async fn chat(&self, mut request: ChatRequest) -> Result<ChatResponse, ProviderError> {
        let value = self.wire_model_ids.read().get(&request.model).cloned();
        if let Some(wire_id) = value {
            request.model = wire_id;
        }
        let client = self.build_openai_client(request.session_id.as_deref());
        client.chat(request).await
    }

    async fn chat_stream(&self, mut request: ChatRequest) -> Result<StreamResult, ProviderError> {
        let value = self.wire_model_ids.read().get(&request.model).cloned();
        if let Some(wire_id) = value {
            request.model = wire_id;
        }
        let client = self.build_openai_client(request.session_id.as_deref());
        client.chat_stream(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_various_user_inputs() {
        assert_eq!(normalize_local_ai_url(""), "http://debian.local:8080/v1");
        assert_eq!(
            normalize_local_ai_url("debian.local"),
            "http://debian.local:8080/v1"
        );
        assert_eq!(
            normalize_local_ai_url("192.168.12.67"),
            "http://192.168.12.67:8080/v1"
        );
        assert_eq!(
            normalize_local_ai_url("192.168.12.67:8080"),
            "http://192.168.12.67:8080/v1"
        );
        assert_eq!(
            normalize_local_ai_url("192.168.12.67:9090"),
            "http://192.168.12.67:9090/v1"
        );
        assert_eq!(
            normalize_local_ai_url("http://192.168.12.67:8080/v1/"),
            "http://192.168.12.67:8080/v1"
        );
        assert_eq!(
            normalize_local_ai_url("https://llm.example.com"),
            "https://llm.example.com/v1"
        );
    }

    #[test]
    fn derives_origin_from_base_url() {
        assert_eq!(
            server_origin_from_base_url("http://debian.local:8080/v1"),
            "http://debian.local:8080"
        );
        assert_eq!(
            server_origin_from_base_url("http://192.168.12.67:8080/v1/"),
            "http://192.168.12.67:8080"
        );
    }

    #[test]
    fn parses_endpoint_and_optional_api_key() {
        let (url, key) = parse_endpoint_and_key("192.168.12.67|my-secret");
        assert_eq!(url, "http://192.168.12.67:8080/v1");
        assert_eq!(key.as_deref(), Some("my-secret"));

        let (url2, key2) = parse_endpoint_and_key("debian.local");
        assert_eq!(url2, "http://debian.local:8080/v1");
        assert_eq!(key2, None);
    }

    #[test]
    fn cleans_gguf_path_model_ids() {
        assert_eq!(
            clean_model_id("/home/albert/Models/PXA/Inkling-2-Mini-UD-Q2_K_XL.gguf"),
            "Inkling-2-Mini-UD-Q2_K_XL"
        );
        assert_eq!(
            clean_model_id("qwen4-35b-abliterated"),
            "qwen4-35b-abliterated"
        );
    }
}
