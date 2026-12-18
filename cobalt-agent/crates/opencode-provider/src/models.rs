use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Models dev url constant.
pub const MODELS_DEV_URL: &str = "https://models.dev";

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model cost.
pub struct ModelCost {
    /// Input.
    pub input: f64,
    /// Output.
    pub output: f64,
    #[serde(default)]
    /// Cache read.
    pub cache_read: Option<f64>,
    #[serde(default)]
    /// Cache write.
    pub cache_write: Option<f64>,
    #[serde(default)]
    /// Context over 200k.
    pub context_over_200k: Option<Box<Self>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model limit.
pub struct ModelLimit {
    /// Context.
    pub context: u64,
    #[serde(default)]
    /// Input.
    pub input: Option<u64>,
    /// Output.
    pub output: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model modalities.
pub struct ModelModalities {
    /// Input.
    pub input: Vec<String>,
    /// Output.
    pub output: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model provider.
pub struct ModelProvider {
    #[serde(default)]
    /// Npm.
    pub npm: Option<String>,
    #[serde(default)]
    /// Api.
    pub api: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
/// Model interleaved.
pub enum ModelInterleaved {
    /// Bool variant.
    Bool(bool),
    /// Field variant.
    Field {
        /// field.
        field: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Model info.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors configuration schema with independent flags"
)]
pub struct ModelInfo {
    /// Id.
    pub id: String,
    /// Name.
    pub name: String,
    #[serde(default)]
    /// Family.
    pub family: Option<String>,
    #[serde(default)]
    /// Elease date.
    pub release_date: Option<String>,
    #[serde(default)]
    /// Attachment.
    pub attachment: bool,
    #[serde(default)]
    /// Easoning.
    pub reasoning: bool,
    #[serde(default)]
    /// Temperature.
    pub temperature: bool,
    #[serde(default)]
    /// Tool call.
    pub tool_call: bool,
    #[serde(default)]
    /// Interleaved.
    pub interleaved: Option<ModelInterleaved>,
    #[serde(default)]
    /// Cost.
    pub cost: Option<ModelCost>,
    /// Limit.
    pub limit: ModelLimit,
    #[serde(default)]
    /// Modalities.
    pub modalities: Option<ModelModalities>,
    /// models.dev used to send a bool here; it now sends a rich object.
    /// Accept either so the catalogue still deserialises.
    #[serde(default, deserialize_with = "flexible_experimental")]
    pub experimental: Option<bool>,
    #[serde(default)]
    /// Status.
    pub status: Option<String>,
    #[serde(default)]
    /// Options.
    pub options: HashMap<String, serde_json::Value>,
    #[serde(default)]
    /// Headers.
    pub headers: Option<HashMap<String, String>>,
    #[serde(default)]
    /// Provider.
    pub provider: Option<ModelProvider>,
    #[serde(default)]
    /// Variants.
    pub variants: Option<HashMap<String, HashMap<String, serde_json::Value>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Provider info.
pub struct ProviderInfo {
    #[serde(default)]
    /// Api.
    pub api: Option<String>,
    /// Name.
    pub name: String,
    /// Env.
    pub env: Vec<String>,
    /// Id.
    pub id: String,
    #[serde(default)]
    /// Npm.
    pub npm: Option<String>,
    /// Models.
    pub models: HashMap<String, ModelInfo>,
}

/// Models data type alias.
pub type ModelsData = HashMap<String, ProviderInfo>;

/// Models registry.
#[derive(Debug)]
pub struct ModelsRegistry {
    data: Arc<RwLock<Option<ModelsData>>>,
    cache_path: PathBuf,
}

impl ModelsRegistry {
    #[must_use]
    /// New.
    pub fn new(cache_path: PathBuf) -> Self {
        Self {
            data: Arc::new(RwLock::new(None)),
            cache_path,
        }
    }

    /// Get.
    pub async fn get(&self) -> ModelsData {
        let data = self.data.read().await;
        if let Some(ref d) = *data {
            return d.clone();
        }
        drop(data);

        self.load().await
    }

    async fn load(&self) -> ModelsData {
        if let Ok(content) = tokio::fs::read_to_string(&self.cache_path).await {
            if let Ok(parsed) = serde_json::from_str::<ModelsData>(&content) {
                let mut data = self.data.write().await;
                *data = Some(parsed.clone());
                drop(data);
                return parsed;
            }
        }

        self.fetch().await
    }

    async fn fetch(&self) -> ModelsData {
        let url = format!("{MODELS_DEV_URL}/api.json");

        match reqwest::Client::new()
            .get(&url)
            .header("User-Agent", "opencode-rust")
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {
                if let Ok(text) = response.text().await {
                    if let Ok(parsed) = serde_json::from_str::<ModelsData>(&text) {
                        let _unused = tokio::fs::write(&self.cache_path, &text).await;
                        let mut data = self.data.write().await;
                        *data = Some(parsed.clone());
                        drop(data);
                        return parsed;
                    }
                }
            }
            _ => {}
        }

        HashMap::new()
    }

    /// Efresh.
    pub async fn refresh(&self) {
        self.fetch().await;
    }

    /// Get provider.
    pub async fn get_provider(&self, provider_id: &str) -> Option<ProviderInfo> {
        let data = self.get().await;
        data.get(provider_id).cloned()
    }

    /// Get model.
    pub async fn get_model(&self, provider_id: &str, model_id: &str) -> Option<ModelInfo> {
        let data = self.get().await;
        data.get(provider_id)
            .and_then(|p| p.models.get(model_id).cloned())
    }

    /// List models for provider.
    pub async fn list_models_for_provider(&self, provider_id: &str) -> Vec<ModelInfo> {
        let data = self.get().await;
        data.get(provider_id)
            .map_or_default(|p| p.models.values().cloned().collect())
    }

    /// Apply custom loaders and filtering to the loaded models data
    pub async fn get_with_customization(&self, enable_experimental: bool) -> ModelsData {
        let mut data = self.get().await;
        crate::bootstrap::apply_custom_loaders(&mut data);
        crate::bootstrap::filter_models_by_status(&mut data, enable_experimental);
        data
    }
}

impl Default for ModelsRegistry {
    fn default() -> Self {
        let cache_path = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("cobalt")
            .join("models.json");
        Self::new(cache_path)
    }
}

#[must_use]
/// Default model limits.
pub const fn default_model_limits() -> (u64, u64) {
    (4096, 128_000)
}

#[must_use]
/// Get model context limit.
pub fn get_model_context_limit(model_id: &str) -> u64 {
    let lower = model_id.to_lowercase();

    if lower.contains("gpt-4") || lower.contains("gpt-4") {
        if lower.contains("32k") {
            return 32768;
        }
        if lower.contains("128k") || lower.contains("turbo") {
            return 128_000;
        }
        return 8192;
    }

    if lower.contains("claude-3") || lower.contains("claude-3") {
        return 200_000;
    }

    if lower.contains("claude-2") {
        return 100_000;
    }

    if lower.contains("gemini") {
        if lower.contains("pro") || lower.contains("ultra") {
            return 1_000_000;
        }
        return 32000;
    }

    if lower.contains("llama") {
        return 128_000;
    }

    128_000
}

#[must_use]
/// Supports vision.
pub fn supports_vision(model_id: &str) -> bool {
    let lower = model_id.to_lowercase();

    lower.contains("vision")
        || lower.contains("gpt-4")
        || lower.contains("claude-3")
        || lower.contains("gemini")
        || lower.contains("qwen-vl")
}

#[must_use]
/// Supports function calling.
pub fn supports_function_calling(model_id: &str) -> bool {
    let lower = model_id.to_lowercase();

    !lower.contains("embedding") && !lower.contains("whisper") && !lower.contains("tts")
}
/// models.dev sends "experimental" either as a bool or as a mode map.
/// Collapse the map to true: any content means the model is flagged experimental.
fn flexible_experimental<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<serde_json::Value>::deserialize(deserializer)?
        .map(|v| !v.is_null() && v != serde_json::Value::Bool(false)))
}

#[cfg(test)]
mod models_dev_compat_tests {
    use super::ModelInfo;
    use serde_json::json;

    fn minimal() -> serde_json::Value {
        json!({
            "id": "vendor/model",
            "name": "Vendor Model",
            "attachment": true,
            "reasoning": false,
            "temperature": true,
            "tool_call": true,
            "release_date": "2026-01-01",
            "knowledge": "2026-01",
            "modalities": { "input": ["text"], "output": ["text"] },
            "open_weights": false,
            "limit": { "context": 128_000, "output": 8192 },
            "cost": { "input": 1.0, "output": 2.0 }
        })
    }

    #[test]
    fn experimental_accepts_legacy_bool() {
        let mut v = minimal();
        v["experimental"] = json!(true);
        let m: ModelInfo = serde_json::from_value(v).expect("bool form must still parse");
        assert_eq!(m.experimental, Some(true));
    }

    #[test]
    fn experimental_accepts_new_object_form() {
        let mut v = minimal();
        v["experimental"] = json!({ "reasoning": true, "tool_call": false });
        let m: ModelInfo = serde_json::from_value(v).expect("object form must parse");
        assert_eq!(m.experimental, Some(true));
    }

    #[test]
    fn experimental_absent_is_none() {
        let m: ModelInfo = serde_json::from_value(minimal()).expect("absent must parse");
        assert_eq!(m.experimental, None);
    }
}
