use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;

use crate::{Metadata, Tool, ToolContext, ToolError, ToolRegistry, ToolResult};

const MAX_BATCH_SIZE: usize = 25;
const DISALLOWED_TOOLS: &[&str] = &["batch"];

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Batch params.
pub struct BatchParams {
    /// Tool calls.
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Tool call.
pub struct ToolCall {
    /// Tool.
    pub tool: String,
    /// Parameters.
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Batch result.
pub struct BatchResult {
    /// Tool.
    pub tool: String,
    /// Success.
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Output.
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Title.
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Error.
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Metadata.
    pub metadata: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Attachment.
    pub attachment: Option<serde_json::Value>,
}

/// Batch tool.
#[derive(Debug)]
pub struct BatchTool;

type BatchFuture = Pin<Box<dyn Future<Output = BatchResult> + Send>>;

fn now_millis() -> u64 {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    u64::try_from(millis).unwrap_or(u64::MAX)
}

const fn failed_result(tool: String, error: String) -> BatchResult {
    BatchResult {
        tool,
        success: false,
        output: None,
        title: None,
        error: Some(error),
        metadata: None,
        attachment: None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors external API/CLI signature"
)]
async fn execute_single_call(
    registry: std::sync::Arc<ToolRegistry>,
    tool_name: String,
    tool_params: serde_json::Value,
    ctx: ToolContext,
    session_id: String,
    message_id: String,
    call_id: String,
    call_start_time: u64,
) -> BatchResult {
    let _unused = ctx
        .do_update_part(serde_json::json!({
            "id": call_id,
            "messageID": message_id,
            "sessionID": session_id,
            "type": "tool",
            "tool": tool_name,
            "callID": call_id,
            "state": {
                "status": "running",
                "input": tool_params,
                "time": {
                    "start": call_start_time
                }
            }
        }))
        .await;

    if let Some(tool) = registry.get(&tool_name).await {
        match tool.execute(tool_params.clone(), ctx.clone()).await {
            Ok(res) => {
                let call_end_time = now_millis();

                let _unused = ctx
                    .do_update_part(serde_json::json!({
                        "id": call_id,
                        "messageID": message_id,
                        "sessionID": session_id,
                        "type": "tool",
                        "tool": tool_name,
                        "callID": call_id,
                        "state": {
                            "status": "completed",
                            "input": tool_params,
                            "output": res.output,
                            "title": res.title,
                            "metadata": res.metadata,
                            "time": {
                                "start": call_start_time,
                                "end": call_end_time
                            }
                        }
                    }))
                    .await;

                let attachment = res.metadata.get("attachment").cloned();
                let metadata_value = if res.metadata.is_empty() {
                    None
                } else {
                    Some(serde_json::to_value(&res.metadata).ok()).flatten()
                };

                BatchResult {
                    tool: tool_name,
                    success: true,
                    output: Some(res.output),
                    title: Some(res.title),
                    error: None,
                    metadata: metadata_value,
                    attachment,
                }
            }
            Err(e) => {
                let call_end_time = now_millis();

                let _unused = ctx
                    .do_update_part(serde_json::json!({
                        "id": call_id,
                        "messageID": message_id,
                        "sessionID": session_id,
                        "type": "tool",
                        "tool": tool_name,
                        "callID": call_id,
                        "state": {
                            "status": "error",
                            "input": tool_params,
                            "error": e.to_string(),
                            "time": {
                                "start": call_start_time,
                                "end": call_end_time
                            }
                        }
                    }))
                    .await;

                failed_result(tool_name, e.to_string())
            }
        }
    } else {
        let available = registry.suggest_tools(&tool_name).await;
        let err_msg = format!(
            "Tool '{}' not in registry. External tools (MCP, environment) cannot be batched - call them directly. Available tools: {}",
            tool_name,
            available.join(", ")
        );
        failed_result(tool_name, err_msg)
    }
}

fn build_tool_result(mut final_results: Vec<BatchResult>, discarded_count: usize) -> ToolResult {
    if discarded_count > 0 {
        final_results.push(failed_result(
            "batch".to_string(),
            format!(
                "{discarded_count} additional calls discarded (max {MAX_BATCH_SIZE} per batch)"
            ),
        ));
    }

    let successful = final_results.iter().filter(|r| r.success).count();
    let failed = final_results.len() - successful;
    let json_results = serde_json::to_string_pretty(&final_results).unwrap_or_default();

    let output = if failed > 0 {
        format!(
            "Batch execution: {}/{} tools succeeded. {} failed.\n\nResults:\n{}",
            successful,
            final_results.len(),
            failed,
            json_results
        )
    } else {
        format!(
            "All {successful} tools executed successfully.\n\nKeep using the batch tool for optimal performance!\n\nResults:\n{json_results}"
        )
    };

    let tools_list: Vec<&str> = final_results.iter().map(|r| r.tool.as_str()).collect();

    let mut metadata = Metadata::new();
    metadata.insert("total".to_string(), serde_json::json!(final_results.len()));
    metadata.insert("successful".to_string(), serde_json::json!(successful));
    metadata.insert("failed".to_string(), serde_json::json!(failed));
    metadata.insert("tools".to_string(), serde_json::json!(tools_list));
    metadata.insert(
        "details".to_string(),
        serde_json::json!(final_results
            .iter()
            .map(|r| serde_json::json!({
                "tool": r.tool,
                "success": r.success
            }))
            .collect::<Vec<_>>()),
    );

    ToolResult {
        output,
        title: format!("Batch execution ({}/{})", successful, final_results.len()),
        metadata,
        truncated: false,
    }
}

#[async_trait]
impl Tool for BatchTool {
    fn id(&self) -> &'static str {
        "batch"
    }

    fn description(&self) -> &'static str {
        "Execute multiple tool calls in parallel. Maximum 25 tools per batch. Use this for optimal performance when you need to run multiple independent operations."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "toolCalls": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 25,
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "description": "The name of the tool to execute"
                            },
                            "parameters": {
                                "type": "object",
                                "description": "Parameters for the tool"
                            }
                        },
                        "required": ["tool", "parameters"]
                    },
                    "description": "Array of tool calls to execute in parallel"
                }
            },
            "required": ["toolCalls"]
        })
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        ctx: ToolContext,
    ) -> Result<ToolResult, ToolError> {
        let params: BatchParams = serde_json::from_value(args)
            .map_err(|e| ToolError::InvalidArguments(format!("Invalid parameters: {e}")))?;

        let total_calls = params.tool_calls.len();
        let tool_calls: Vec<_> = params.tool_calls.into_iter().take(MAX_BATCH_SIZE).collect();
        let discarded_count = total_calls.saturating_sub(MAX_BATCH_SIZE);

        if tool_calls.is_empty() {
            return Err(ToolError::ValidationError(
                "Provide at least one tool call".to_string(),
            ));
        }

        let registry = match &ctx.registry {
            Some(r) => r.clone(),
            None => {
                return Err(ToolError::ExecutionError(
                    "Tool registry not available. Batch execution requires registry access."
                        .to_string(),
                ));
            }
        };

        let mut futures: Vec<BatchFuture> = Vec::new();

        for call in tool_calls {
            if DISALLOWED_TOOLS.contains(&call.tool.as_str()) {
                let tool_name = call.tool;
                let err_msg = format!(
                    "Tool '{}' is not allowed in batch. Disallowed: {}",
                    tool_name,
                    DISALLOWED_TOOLS.join(", ")
                );
                let future: BatchFuture = Box::pin(async move {
                    BatchResult {
                        tool: tool_name,
                        success: false,
                        output: None,
                        title: None,
                        error: Some(err_msg),
                        metadata: None,
                        attachment: None,
                    }
                });
                futures.push(future);
                continue;
            }

            let registry = registry.clone();
            let tool_name = call.tool.clone();
            let tool_params = call.parameters;
            let ctx_clone = ctx.clone();
            let session_id = ctx.session_id.clone();
            let message_id = ctx.message_id.clone();
            let call_id = uuid::Uuid::new_v4().to_string();
            let call_start_time = now_millis();

            let future: BatchFuture = Box::pin(execute_single_call(
                registry,
                tool_name,
                tool_params,
                ctx_clone,
                session_id,
                message_id,
                call_id,
                call_start_time,
            ));
            futures.push(future);
        }

        let results: Vec<BatchResult> = futures::future::join_all(futures).await;

        Ok(build_tool_result(results, discarded_count))
    }
}
