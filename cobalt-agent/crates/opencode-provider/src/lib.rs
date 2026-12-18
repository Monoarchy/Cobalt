//! Provider implementations and shared plumbing for the OpenCode-compatible
//! model providers (Anthropic, `OpenAI`, Google, Bedrock, and local engines).

/// Anthropic module.
pub mod anthropic;
/// Auth module.
pub mod auth;
/// Azure module.
pub mod azure;
/// Bedrock module.
pub mod bedrock;
/// Bootstrap module.
pub mod bootstrap;
/// Cerebras module.
pub mod cerebras;
/// Cohere module.
pub mod cohere;
/// Custom fetch module.
pub mod custom_fetch;
/// Deepinfra module.
pub mod deepinfra;
/// Deepseek module.
pub mod deepseek;
/// Github copilot module.
pub mod github_copilot;
/// Gitlab module.
pub mod gitlab;
/// Google module.
pub mod google;
/// Groq module.
pub mod groq;
pub mod identifier;
/// Local ai module.
pub mod local_ai;
/// Message module.
pub mod message;
/// Mistral module.
pub mod mistral;
/// Models module.
pub mod models;
/// Openai module.
pub mod openai;
/// Openrouter module.
pub mod openrouter;
/// Perplexity module.
pub mod perplexity;
/// Provider module.
pub mod provider;
pub mod responses;
/// Esponses convert module.
pub mod responses_convert;
/// Etry module.
pub mod retry;
pub mod session_client;
/// Stream module.
pub mod stream;
/// Together module.
pub mod together;
pub mod tools;
/// Transform module.
pub mod transform;
/// Vercel module.
pub mod vercel;
/// Vertex module.
pub mod vertex;
/// Xai module.
pub mod xai;

pub use auth::*;
pub use bootstrap::create_registry_from_env;
pub use bootstrap::create_registry_from_env_with_auth_store;
pub use bootstrap::{
    apply_custom_loaders, bootstrap_config_from_raw, create_registry_from_bootstrap_config,
    filter_models_by_status, BootstrapConfig, ConfigModel, ConfigProvider, CustomLoaderResult,
};
pub use custom_fetch::*;
pub use local_ai::*;
pub use message::*;
pub use provider::*;
pub use retry::{with_retry, with_retry_and_hook, IsRetryable, RetryConfig};
pub use stream::*;
pub use tools::*;
pub use transform::{
    apply_caching, apply_caching_per_part, extract_reasoning_from_response, max_output_tokens,
    mime_to_modality, normalize_interleaved_thinking, normalize_messages,
    normalize_messages_for_caching, normalize_messages_with_interleaved_field, options,
    provider_options_map, schema, sdk_key, small_options, temperature_for_model, top_k_for_model,
    top_p_for_model, transform_messages, unsupported_parts, variants, Modality, ProviderType,
    OUTPUT_TOKEN_MAX,
};

pub use models::{
    get_model_context_limit, supports_function_calling, supports_vision, ModelCost,
    ModelInfo as ModelsDevInfo, ModelLimit, ModelModalities, ModelsData, ModelsRegistry,
    ProviderInfo as ModelsProviderInfo,
};
