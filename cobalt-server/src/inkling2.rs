use serde_json::{Map, Value};

pub(crate) const INK2_DEFAULT_STOPS: &[&str] = &[
    "<|content_model_end_sampling|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
];

pub(crate) const INK2_PRESERVED_TOKENS: &[&str] = &[
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];

const MARKERS: &[&str] = &[
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|endoftext|>",
];

fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonical_json(&map[*k]));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json(item));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
    }
}

fn emit_thinking_effort(effort: Option<&Value>) -> String {
    let num = match effort {
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            other => other.parse::<f64>().unwrap_or(0.9),
        },
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.9),
        _ => 0.9,
    }
    .clamp(0.0, 0.99);

    let num_s = if num == 0.0 {
        "0".to_string()
    } else {
        format!("{num}")
    };
    format!("<|message_system|><|content_text|>Thinking effort level: {num_s}<|end_message|>")
}

fn role_token(role: &str) -> Option<&'static str> {
    match role {
        "user" => Some("<|message_user|>"),
        "assistant" => Some("<|message_model|>"),
        "system" | "developer" => Some("<|message_system|>"),
        "tool" => Some("<|message_tool|>"),
        _ => None,
    }
}

fn render_tool_declarations(tools: &[Value]) -> Option<String> {
    let mut specs: Vec<Value> = Vec::new();
    for tool in tools {
        let fn_obj = tool
            .get("function")
            .filter(|v| v.is_object())
            .unwrap_or(tool);
        let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let desc = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let params = fn_obj
            .get("parameters")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let ttype = tool
            .get("type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("function");
        let mut spec = Map::new();
        spec.insert("description".to_string(), Value::String(desc.to_string()));
        spec.insert("name".to_string(), Value::String(name.to_string()));
        spec.insert("parameters".to_string(), params);
        spec.insert("type".to_string(), Value::String(ttype.to_string()));
        specs.push(Value::Object(spec));
    }
    if specs.is_empty() {
        None
    } else {
        Some(format!(
            "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
            canonical_json(&Value::Array(specs))
        ))
    }
}

fn find_tool_call_name<'a>(prev_messages: &'a [Value], tcid: &str) -> Option<&'a str> {
    prev_messages.iter().rev().find_map(|prev| {
        if prev.get("role").and_then(Value::as_str) != Some("assistant") {
            return None;
        }
        prev.get("tool_calls")
            .and_then(Value::as_array)?
            .iter()
            .find_map(|tc| {
                if tc.get("id").and_then(Value::as_str) == Some(tcid) {
                    tc.pointer("/function/name").and_then(Value::as_str)
                } else {
                    None
                }
            })
    })
}

fn render_assistant_tool_calls(message: &Value, parts: &mut Vec<String>) {
    if let Some(tcs) = message.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let Some(fname) = tc.pointer("/function/name").and_then(Value::as_str) else {
                continue;
            };
            let raw_args = tc.pointer("/function/arguments");
            let args_obj = match raw_args {
                Some(Value::Object(m)) => Value::Object(m.clone()),
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| Value::Object(Map::new())),
                _ => Value::Object(Map::new()),
            };
            let payload = format!(
                "{{\"name\":{},\"args\":{}}}",
                serde_json::to_string(fname).unwrap_or_default(),
                canonical_json(&args_obj)
            );
            parts.push(format!(
                "<|message_model|>{fname}<|content_invoke_tool_json|>{payload}<|end_message|>"
            ));
        }
    }
}

pub(crate) fn render_inkling2_prompt(
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&Value>,
) -> String {
    let mut parts: Vec<String> = Vec::new();

    if let Some(decl) = tools.and_then(render_tool_declarations) {
        parts.push(decl);
    }

    let mut effort_emitted = false;
    for (idx, message) in messages.iter().enumerate() {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let Some(rtok) = role_token(role) else {
            continue;
        };
        if !effort_emitted && role != "system" && role != "developer" {
            parts.push(emit_thinking_effort(reasoning_effort));
            effort_emitted = true;
        }

        let mut header = rtok.to_string();
        if role == "tool" {
            if let Some(name) = message.get("name").and_then(Value::as_str) {
                header.push_str(name);
            } else if let Some(fname) = message
                .get("tool_call_id")
                .and_then(Value::as_str)
                .and_then(|tcid| {
                    messages
                        .get(..idx)
                        .and_then(|prev| find_tool_call_name(prev, tcid))
                })
            {
                header.push_str(fname);
            }
        } else if role == "assistant" {
            if let Some(name) = message.get("name").and_then(Value::as_str) {
                header.push_str(name);
            }
        }

        if role == "assistant" {
            if let Some(rc) = message.get("reasoning_content").and_then(Value::as_str) {
                if !rc.is_empty() {
                    parts.push(format!("{header}<|content_thinking|>{rc}<|end_message|>"));
                }
            }
        }

        let has_tc_or_r = role == "assistant"
            && (message
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
                || message
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()));

        match message.get("content") {
            Some(Value::String(s)) => {
                if !s.is_empty() || !has_tc_or_r {
                    parts.push(format!("{header}<|content_text|>{s}<|end_message|>"));
                }
            }
            Some(Value::Array(arr)) => {
                for part in arr {
                    if let Some(s) = part.as_str() {
                        parts.push(format!("{header}<|content_text|>{s}<|end_message|>"));
                    } else if let Some(obj) = part.as_object() {
                        let ptype = obj.get("type").and_then(Value::as_str).unwrap_or("text");
                        if matches!(ptype, "text" | "input_text") {
                            let txt = obj.get("text").and_then(Value::as_str).unwrap_or("");
                            parts.push(format!("{header}<|content_text|>{txt}<|end_message|>"));
                        } else if matches!(ptype, "image" | "input_image" | "image_url") {
                            parts.push(format!(
                                "{header}<|content_image|><|unused_200054|><|end_message|>"
                            ));
                        }
                    }
                }
            }
            _ => {}
        }

        if role == "assistant" {
            render_assistant_tool_calls(message, &mut parts);
            parts.push("<|content_model_end_sampling|>".to_string());
        }
    }

    if !effort_emitted {
        parts.push(emit_thinking_effort(reasoning_effort));
    }

    parts.concat()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ink2Event {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Idle,
    Head,
    Reasoning,
    Content,
    Tool,
    Done,
}

pub(crate) struct Ink2StreamParser {
    mode: ParserMode,
    buf: String,
    head_name: String,
    tool_buf: String,
}

impl Ink2StreamParser {
    pub(crate) const fn new() -> Self {
        Self {
            mode: ParserMode::Idle,
            buf: String::new(),
            head_name: String::new(),
            tool_buf: String::new(),
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        self.mode == ParserMode::Done
    }

    pub(crate) fn feed(&mut self, text: &str) -> Vec<Ink2Event> {
        let mut events = Vec::new();
        if text.is_empty() || self.mode == ParserMode::Done {
            return events;
        }
        self.buf.push_str(text);

        while !self.buf.is_empty() && self.mode != ParserMode::Done {
            let mut earliest: Option<(usize, &str)> = None;
            for &m in MARKERS {
                if let Some(pos) = self.buf.find(m) {
                    if earliest.is_none_or(|(p, _)| pos < p) {
                        earliest = Some((pos, m));
                    }
                }
            }

            let Some((pos, marker)) = earliest else {
                let safe = Self::safe_prefix_len(&self.buf);
                if safe > 0 {
                    let chunk: String = self.buf.drain(..safe).collect();
                    self.consume_text(&chunk, &mut events);
                }
                break;
            };

            if pos > 0 {
                let chunk: String = self.buf.drain(..pos).collect();
                self.consume_text(&chunk, &mut events);
            }

            self.buf.drain(..marker.len());
            match marker {
                "<|message_model|>" => {
                    if self.mode == ParserMode::Tool {
                        self.emit_tool(&mut events);
                    }
                    self.mode = ParserMode::Head;
                    self.head_name.clear();
                }
                "<|content_thinking|>" => self.mode = ParserMode::Reasoning,
                "<|content_text|>" => self.mode = ParserMode::Content,
                "<|content_invoke_tool_json|>" | "<|content_invoke_tool_text|>" => {
                    self.mode = ParserMode::Tool;
                    self.tool_buf.clear();
                }
                "<|end_message|>" => {
                    if self.mode == ParserMode::Tool {
                        self.emit_tool(&mut events);
                    }
                    self.mode = ParserMode::Idle;
                    self.head_name.clear();
                }
                _ => {
                    if self.mode == ParserMode::Tool {
                        self.emit_tool(&mut events);
                    }
                    self.mode = ParserMode::Done;
                }
            }
        }
        events
    }

    pub(crate) fn finish(&mut self) -> Vec<Ink2Event> {
        let mut events = Vec::new();
        if !self.buf.is_empty() && self.mode != ParserMode::Done {
            let rem = std::mem::take(&mut self.buf);
            self.consume_text(&rem, &mut events);
        }
        if self.mode == ParserMode::Tool {
            self.emit_tool(&mut events);
        }
        self.mode = ParserMode::Done;
        events
    }

    fn safe_prefix_len(s: &str) -> usize {
        let Some(idx) = s.rfind('<') else {
            return s.len();
        };
        let Some(tail) = s.get(idx..) else {
            return s.len();
        };
        if MARKERS.iter().any(|m| m.starts_with(tail)) {
            idx
        } else {
            s.len()
        }
    }

    fn consume_text(&mut self, chunk: &str, events: &mut Vec<Ink2Event>) {
        match self.mode {
            ParserMode::Head => self.head_name.push_str(chunk),
            ParserMode::Reasoning => events.push(Ink2Event::Reasoning(chunk.to_string())),
            ParserMode::Content => events.push(Ink2Event::Content(chunk.to_string())),
            ParserMode::Tool => self.tool_buf.push_str(chunk),
            ParserMode::Idle | ParserMode::Done => {}
        }
    }

    fn emit_tool(&mut self, events: &mut Vec<Ink2Event>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if raw.is_empty() {
            return;
        }
        let mut name = self.head_name.trim().to_string();
        let args_str = if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&raw) {
            if let Some(n) = obj.get("name").and_then(Value::as_str) {
                if !n.is_empty() {
                    name = n.to_string();
                }
            }
            obj.get("args")
                .or_else(|| obj.get("arguments"))
                .map_or_else(
                    || serde_json::to_string(&obj).unwrap_or_else(|_| "{}".to_string()),
                    |a| match a {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                    },
                )
        } else {
            if name.is_empty() {
                events.push(Ink2Event::Content(raw));
                return;
            }
            raw
        };
        if !name.is_empty() {
            events.push(Ink2Event::ToolCall {
                name,
                arguments: args_str,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink2_parser_splits_thinking_content_and_tool_call() {
        let mut p = Ink2StreamParser::new();
        let mut ev = p.feed("<|message_model|><|content_thinking|>plan<|end_message|>");
        ev.extend(p.feed("<|message_model|><|content_text|>hi!<|end_message|>"));
        ev.extend(p.feed(
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.rs\"}}<|end_message|><|content_model_end_sampling|>",
        ));
        assert_eq!(ev.len(), 3);
        assert_eq!(ev[0], Ink2Event::Reasoning("plan".to_string()));
        assert_eq!(ev[1], Ink2Event::Content("hi!".to_string()));
        assert_eq!(
            ev[2],
            Ink2Event::ToolCall {
                name: "read".to_string(),
                arguments: "{\"path\":\"a.rs\"}".to_string()
            }
        );
    }
}
