use crate::provider::ProviderError;
use futures::Stream;
use serde::{Deserialize, Serialize};
use std::pin::Pin;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Stream event.
pub enum StreamEvent {
    /// Stream has started.
    Start,
    /// Incremental text content.
    TextDelta(String),
    /// Start of a text block.
    TextStart,
    /// End of a text block.
    TextEnd,
    /// Start of a reasoning/thinking block.
    ReasoningStart {
        /// Id.
        id: String,
    },
    /// Incremental reasoning text.
    ReasoningDelta {
        /// Id.
        id: String,
        /// Text.
        text: String,
    },
    /// End of a reasoning/thinking block.
    ReasoningEnd {
        /// Id.
        id: String,
    },
    /// Start of tool input streaming (tool-input-start in TS).
    ToolInputStart {
        /// Id.
        id: String,
        /// Tool name.
        tool_name: String,
    },
    /// Incremental tool input JSON (tool-input-delta in TS).
    ToolInputDelta {
        /// Id.
        id: String,
        /// Delta.
        delta: String,
    },
    /// End of tool input streaming (tool-input-end in TS).
    ToolInputEnd {
        /// Id.
        id: String,
    },
    /// Full tool call event (after input is fully assembled).
    ToolCallStart {
        /// Id.
        id: String,
        /// Name.
        name: String,
    },
    /// Tool call delta variant.
    ToolCallDelta {
        /// Id.
        id: String,
        /// Input.
        input: String,
    },
    /// Tool call end variant.
    ToolCallEnd {
        /// Id.
        id: String,
        /// Name.
        name: String,
        /// Input.
        input: serde_json::Value,
    },
    /// Tool result received.
    ToolResult {
        /// Tool call id.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Input.
        input: Option<serde_json::Value>,
        /// Output.
        output: ToolResultOutput,
    },
    /// Tool error received.
    ToolError {
        /// Tool call id.
        tool_call_id: String,
        /// Tool name.
        tool_name: String,
        /// Input.
        input: Option<serde_json::Value>,
        /// Error.
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        /// Kind.
        kind: Option<ToolErrorKind>,
    },
    /// Start of a processing step (maps to start-step in TS).
    StartStep,
    /// End of a processing step with usage info (maps to finish-step in TS).
    FinishStep {
        /// Finish reason.
        finish_reason: Option<String>,
        /// Usage.
        usage: StreamUsage,
        /// Provider metadata.
        provider_metadata: Option<serde_json::Value>,
    },
    /// Usage variant.
    Usage {
        /// Prompt tokens.
        prompt_tokens: u64,
        /// Completion tokens.
        completion_tokens: u64,
    },
    /// Stream finished (maps to "finish" in TS).
    Finish,
    /// Done variant.
    Done,
    /// Error variant.
    Error(String),
}

/// Type-safe tool error category for streaming tool failures.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolErrorKind {
    /// Permission denied variant.
    PermissionDenied,
    /// Question rejected variant.
    QuestionRejected,
    /// Execution error variant.
    ExecutionError,
}

/// Output from a tool result event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResultOutput {
    /// Output.
    pub output: String,
    #[serde(default)]
    /// Title.
    pub title: String,
    #[serde(default)]
    /// Metadata.
    pub metadata: std::collections::HashMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Attachments.
    pub attachments: Option<Vec<serde_json::Value>>,
}

/// Usage information from a step completion.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StreamUsage {
    /// Prompt tokens.
    pub prompt_tokens: u64,
    /// Completion tokens.
    pub completion_tokens: u64,
    #[serde(default)]
    /// Easoning tokens.
    pub reasoning_tokens: u64,
    #[serde(default)]
    /// Cache read tokens.
    pub cache_read_tokens: u64,
    #[serde(default)]
    /// Cache write tokens.
    pub cache_write_tokens: u64,
}

/// Stream result type alias.
pub type StreamResult = Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Open aiss event.
pub struct OpenAISSEvent {
    #[serde(default)]
    /// Choices.
    pub choices: Vec<OpenAIChoice>,
    /// Usage.
    pub usage: Option<OpenAIUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Open ai choice.
pub struct OpenAIChoice {
    #[serde(default)]
    /// Delta.
    pub delta: Option<OpenAIDelta>,
    /// Finish reason.
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Open ai delta.
pub struct OpenAIDelta {
    /// Content.
    pub content: Option<String>,
    /// Tool calls.
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
    /// Easoning text.
    pub reasoning_text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Open ai tool call.
pub struct OpenAIToolCall {
    #[serde(default)]
    /// Index.
    pub index: u32,
    /// Id.
    pub id: Option<String>,
    #[serde(default)]
    /// Function.
    pub function: Option<OpenAIFunction>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// Open ai function.
pub struct OpenAIFunction {
    /// Name.
    pub name: Option<String>,
    /// Arguments.
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Open ai usage.
pub struct OpenAIUsage {
    #[serde(default)]
    /// Prompt tokens.
    pub prompt_tokens: u64,
    #[serde(default)]
    /// Completion tokens.
    pub completion_tokens: u64,
}

fn openai_tool_call_id(tc: &OpenAIToolCall) -> String {
    tc.id
        .clone()
        .unwrap_or_else(|| format!("tool-call-{}", tc.index))
}

#[must_use]
/// Parse openai sse.
pub fn parse_openai_sse(data: &str) -> Option<StreamEvent> {
    if data == "[DONE]" {
        return Some(StreamEvent::Done);
    }

    let event: OpenAISSEvent = serde_json::from_str(data).ok()?;

    for choice in event.choices {
        if let Some(delta) = &choice.delta {
            if let Some(content) = &delta.content {
                if !content.is_empty() {
                    return Some(StreamEvent::TextDelta(content.clone()));
                }
            }

            if let Some(tool_calls) = &delta.tool_calls {
                for tc in tool_calls {
                    if let Some(func) = &tc.function {
                        if let Some(name) = &func.name {
                            return Some(StreamEvent::ToolCallStart {
                                id: openai_tool_call_id(tc),
                                name: name.clone(),
                            });
                        }
                        if let Some(args) = &func.arguments {
                            if !args.is_empty() {
                                return Some(StreamEvent::ToolCallDelta {
                                    id: openai_tool_call_id(tc),
                                    input: args.clone(),
                                });
                            }
                        }
                    }
                }
            }
        }

        if let Some(reason) = &choice.finish_reason {
            if reason == "tool_calls" {
                return Some(StreamEvent::Done);
            }
        }
    }

    if let Some(usage) = event.usage {
        return Some(StreamEvent::Usage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
        });
    }

    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Anthropic event.
pub struct AnthropicEvent {
    #[serde(rename = "type")]
    /// Event type.
    pub event_type: String,
    /// Index.
    pub index: Option<u32>,
    /// Delta.
    pub delta: Option<AnthropicDelta>,
    /// Content block.
    pub content_block: Option<AnthropicContentBlock>,
    /// Message.
    pub message: Option<AnthropicMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Anthropic delta.
pub struct AnthropicDelta {
    #[serde(rename = "type")]
    /// Delta type.
    pub delta_type: Option<String>,
    /// Text.
    pub text: Option<String>,
    /// Partial json.
    pub partial_json: Option<String>,
    /// Stop reason.
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Anthropic content block.
pub struct AnthropicContentBlock {
    #[serde(rename = "type")]
    /// Block type.
    pub block_type: String,
    /// Id.
    pub id: Option<String>,
    /// Name.
    pub name: Option<String>,
    /// Input.
    pub input: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Anthropic message.
pub struct AnthropicMessage {
    /// Usage.
    pub usage: Option<AnthropicUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Anthropic usage.
pub struct AnthropicUsage {
    /// Input tokens.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
}

#[must_use]
/// Parse anthropic sse.
pub fn parse_anthropic_sse(data: &str) -> Option<StreamEvent> {
    let event: AnthropicEvent = serde_json::from_str(data).ok()?;

    match event.event_type.as_str() {
        "content_block_delta" => {
            if let Some(delta) = event.delta {
                if let Some(text) = delta.text {
                    return Some(StreamEvent::TextDelta(text));
                }
                if let Some(json) = delta.partial_json {
                    return Some(StreamEvent::ToolCallDelta {
                        id: String::new(),
                        input: json,
                    });
                }
            }
        }
        "content_block_start" => {
            if let Some(block) = event.content_block {
                if block.block_type == "tool_use" {
                    return Some(StreamEvent::ToolCallStart {
                        id: block.id.unwrap_or_default(),
                        name: block.name.unwrap_or_default(),
                    });
                }
            }
        }
        "content_block_stop" => {
            return Some(StreamEvent::Done);
        }
        "message_delta" => {
            if let Some(delta) = event.delta {
                if delta.stop_reason.is_some() {
                    return Some(StreamEvent::Done);
                }
            }
        }
        "message_start" => {
            if let Some(msg) = event.message {
                if let Some(usage) = msg.usage {
                    return Some(StreamEvent::Usage {
                        prompt_tokens: usage.input_tokens,
                        completion_tokens: usage.output_tokens,
                    });
                }
            }
        }
        _ => {}
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_openai_sse_uses_fallback_id_for_tool_start() {
        let data =
            r#"{"choices":[{"delta":{"tool_calls":[{"index":2,"function":{"name":"bash"}}]}}]}"#;
        let event = parse_openai_sse(data).expect("event should parse");
        match event {
            StreamEvent::ToolCallStart { id, name } => {
                assert_eq!(id, "tool-call-2");
                assert_eq!(name, "bash");
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn parse_openai_sse_uses_fallback_id_for_tool_delta() {
        let data = r#"{"choices":[{"delta":{"tool_calls":[{"index":2,"function":{"arguments":"{\"x\":1}"}}]}}]}"#;
        let event = parse_openai_sse(data).expect("event should parse");
        match event {
            StreamEvent::ToolCallDelta { id, input } => {
                assert_eq!(id, "tool-call-2");
                assert_eq!(input, "{\"x\":1}");
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
}
