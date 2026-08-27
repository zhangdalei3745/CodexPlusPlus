//! Codex Responses API 与 OpenAI Chat Completions 的本地协议转换。
//!
//! Codex Chat 与 Responses 协议之间的转换实现。

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use anyhow::Context;
use serde_json::{Value, json};

use crate::relay_rotation::{RotationContext, RotationEvent};
use crate::settings::{RelayProtocol, SettingsStore};

pub const DEFAULT_PROTOCOL_PROXY_PORT: u16 = 57321;
pub const NO_AUTH_PROXY_BEARER_TOKEN: &str = "codex-plus-no-auth";
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const UPSTREAM_HEADER_TIMEOUT: Duration = Duration::from_secs(30);
const UPSTREAM_STREAM_HEADER_TIMEOUT: Duration = Duration::from_secs(120);
/// 对 502/503/429 等临时错误的最大重试次数
const TRANSIENT_ERROR_MAX_RETRIES: u32 = 3;
/// 首次重试的退避基数（秒）
const TRANSIENT_ERROR_BACKOFF_BASE_SECS: u64 = 5;
const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const EXTRA_CHAT_PASSTHROUGH_FIELDS: &[&str] = &[
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "metadata",
    "n",
    "presence_penalty",
    "response_format",
    "seed",
    "service_tier",
    "stop",
    "stream_options",
    "top_logprobs",
    "user",
];
const ERROR_BODY_PREVIEW_LIMIT: usize = 1024;
pub(crate) const JOYCODE_CLIENT_VERSION: &str = "3.8.67";
const JOYCODE_RESPONSE_SESSION_TTL: Duration = Duration::from_secs(6 * 60 * 60);
const JOYCODE_RESPONSE_SESSION_LIMIT: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatReasoningStyle {
    Default,
    DeepSeek,
    LowHigh,
    OpenRouter,
    Thinking,
    EnableThinking,
    ReasoningSplit,
}

#[derive(Debug, Clone, Default)]
struct CodexToolContext {
    custom_tools: BTreeMap<String, CodexCustomToolSpec>,
    function_tools: BTreeMap<String, CodexFunctionToolSpec>,
    has_custom_tools: bool,
    has_namespace_tools: bool,
}

#[derive(Debug, Clone)]
struct CodexCustomToolSpec {
    openai_name: String,
    kind: CodexCustomToolKind,
    proxy_action: Option<CodexPatchProxyAction>,
}

#[derive(Debug, Clone, Default)]
struct CodexFunctionToolSpec {
    namespace: String,
    name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodexCustomToolKind {
    Raw,
    ApplyPatch,
    BuiltIn,
}

impl Default for CodexCustomToolKind {
    fn default() -> Self {
        Self::Raw
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodexPatchProxyAction {
    AddFile,
    DeleteFile,
    UpdateFile,
    ReplaceFile,
    Batch,
}

impl CodexPatchProxyAction {
    fn suffix(self) -> &'static str {
        match self {
            Self::AddFile => "add_file",
            Self::DeleteFile => "delete_file",
            Self::UpdateFile => "update_file",
            Self::ReplaceFile => "replace_file",
            Self::Batch => "batch",
        }
    }
}

impl CodexToolContext {
    fn is_custom_tool_proxy(&self, upstream_name: &str) -> bool {
        self.custom_tools.contains_key(upstream_name)
    }

    fn original_custom_tool_name(&self, upstream_name: &str) -> String {
        self.custom_tools
            .get(upstream_name)
            .map(|spec| spec.openai_name.clone())
            .unwrap_or_else(|| upstream_name.to_string())
    }

    fn openai_name_for_function_tool(&self, upstream_name: &str) -> (String, String) {
        let Some(spec) = self.function_tools.get(upstream_name) else {
            return (upstream_name.to_string(), String::new());
        };
        let name = if spec.name.is_empty() {
            upstream_name.to_string()
        } else {
            spec.name.clone()
        };
        (name, spec.namespace.clone())
    }
}

pub fn local_responses_proxy_base_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/v1")
}

pub fn responses_to_chat_completions(body: Value) -> anyhow::Result<Value> {
    let mut result = json!({});

    if let Some(model) = body.get("model") {
        result["model"] = model.clone();
    }

    let mut messages = Vec::new();
    if let Some(instructions) = body.get("instructions") {
        let text = instruction_text(instructions);
        if !text.is_empty() {
            messages.push(json!({ "role": "system", "content": text }));
        }
    }

    if let Some(input) = body.get("input") {
        append_responses_input(input, &mut messages);
    }
    enforce_tool_call_pairing(&mut messages);
    // 必须在 enforce_tool_call_pairing 之后：它依赖 tool 消息的连续性，
    // 而这一步会往中间插入 user 消息。
    relocate_tool_output_images(&mut messages);
    ensure_tool_call_reasoning_content(&mut messages);
    normalize_chat_messages(&mut messages);
    let mut messages = collapse_system_messages_to_head(messages);
    prune_historical_base64_media(&mut messages);
    result["messages"] = json!(messages);

    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    if let Some(value) = body.get("max_output_tokens") {
        if is_openai_o_series(model) {
            result["max_completion_tokens"] = value.clone();
        } else {
            result["max_tokens"] = value.clone();
        }
    }
    if let Some(value) = body.get("max_tokens") {
        result["max_tokens"] = value.clone();
    }
    if let Some(value) = body.get("max_completion_tokens") {
        result["max_completion_tokens"] = value.clone();
    }

    for key in ["temperature", "top_p", "stream"] {
        if let Some(value) = body.get(key) {
            result[key] = value.clone();
        }
    }
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        let mut stream_options = body
            .get("stream_options")
            .cloned()
            .unwrap_or_else(|| json!({}));
        stream_options["include_usage"] = json!(true);
        result["stream_options"] = stream_options;
    }

    apply_chat_reasoning_options(&mut result, &body, model);

    let tool_context = build_codex_tool_context(body.get("tools"));
    let mut has_chat_tools = false;
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let converted = responses_tools_to_chat_tools(tools, &tool_context);
        if !converted.is_empty() {
            has_chat_tools = true;
            result["tools"] = json!(converted);
        }
    }

    if has_chat_tools {
        if let Some(tool_choice) = body
            .get("tool_choice")
            .and_then(|value| responses_tool_choice_to_chat(value, &tool_context))
        {
            result["tool_choice"] = tool_choice;
        }
        if let Some(value) = body.get("parallel_tool_calls") {
            result["parallel_tool_calls"] = value.clone();
        }
    }

    for key in EXTRA_CHAT_PASSTHROUGH_FIELDS {
        if *key == "stream_options" && result.get("stream_options").is_some() {
            continue;
        }
        if let Some(value) = body.get(*key) {
            result[*key] = value.clone();
        }
    }

    Ok(result)
}

fn prune_historical_base64_media(messages: &mut [Value]) {
    if messages.len() <= 1 {
        return;
    }
    let history_len = messages.len() - 1;
    for message in &mut messages[..history_len] {
        if let Some(content) = message.get_mut("content") {
            prune_base64_from_content(content);
        }
    }
}

fn prune_base64_from_content(content: &mut Value) {
    match content {
        Value::Array(parts) => {
            let mut new_parts = Vec::new();
            let mut removed_any_media = false;
            for part in parts.iter() {
                let part_type = part.get("type").and_then(Value::as_str).unwrap_or("");
                if part_type == "image_url" {
                    if let Some(image_url) = part.get("image_url") {
                        if let Some(url_str) = image_url.get("url").and_then(Value::as_str) {
                            if url_str.starts_with("data:") && url_str.len() > 1024 {
                                removed_any_media = true;
                                continue;
                            }
                        }
                    }
                }
                new_parts.push(part.clone());
            }

            if new_parts.is_empty() && removed_any_media {
                new_parts.push(json!({ "type": "text", "text": "[已上传的图片/视频附件]" }));
            }

            *content = Value::Array(new_parts);
        }
        _ => {}
    }
}

pub fn chat_completion_to_response(body: Value) -> anyhow::Result<Value> {
    chat_completion_to_response_with_context(body, &CodexToolContext::default(), None)
}

pub fn chat_completion_to_response_with_request(
    body: Value,
    original_request: &Value,
) -> anyhow::Result<Value> {
    let context = build_codex_tool_context(original_request.get("tools"));
    chat_completion_to_response_with_context(body, &context, Some(original_request))
}

fn chat_completion_to_response_with_context(
    body: Value,
    tool_context: &CodexToolContext,
    original_request: Option<&Value>,
) -> anyhow::Result<Value> {
    let choices = body
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("chat response missing choices"))?;
    let choice = choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("chat response choices is empty"))?;
    let message = choice
        .get("message")
        .ok_or_else(|| anyhow::anyhow!("chat response choice missing message"))?;

    let response_id = response_id_from_chat_id(body.get("id").and_then(Value::as_str));
    let mut output = Vec::new();
    if let Some(reasoning) = chat_reasoning_to_response_output_item(message, &response_id) {
        output.push(reasoning);
    }
    if let Some(message) = chat_message_to_response_output_item(message, &response_id) {
        output.push(message);
    }
    output.extend(chat_tool_calls_to_response_output_items(
        message,
        tool_context,
    ));

    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    let conversation_id = original_request
        .and_then(|req| conversation_id_from_responses_request(req))
        .unwrap_or_default();

    if let Some(usage) = body.get("usage").filter(|v| !v.is_null()) {
        if let (Some(prompt), Some(completion), Some(total)) = (
            usage.get("prompt_tokens").and_then(Value::as_u64),
            usage.get("completion_tokens").and_then(Value::as_u64),
            usage.get("total_tokens").and_then(Value::as_u64),
        ) {
            set_latest_usage(LatestUsageInfo {
                model: model.to_string(),
                prompt_tokens: prompt as u32,
                completion_tokens: completion as u32,
                total_tokens: total as u32,
                conversation_id,
            });
        }
    }

    let mut response = json!({
        "id": response_id,
        "object": "response",
        "created_at": body.get("created").and_then(Value::as_u64).unwrap_or(0),
        "status": response_status(choice.get("finish_reason").and_then(Value::as_str)),
        "model": model,
        "output": output,
        "usage": chat_usage_to_responses_usage(body.get("usage"))
    });

    if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
        response["incomplete_details"] = json!({ "reason": "max_output_tokens" });
    }
    copy_response_request_fields(&mut response, original_request);

    Ok(response)
}

pub struct ProxyHttpResponse {
    pub status: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

pub struct UpstreamProxyResponse {
    pub status_code: u16,
    pub content_type: String,
    pub is_stream: bool,
    pub wire_api: UpstreamWireApi,
    pub response: Option<reqwest::Response>,
    pub custom_body: Option<Vec<u8>>,
    pub(crate) joycode_session_context: Option<JoycodeResponseSessionContext>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum UpstreamWireApi {
    Responses,
    JoycodeResponses,
    ChatCompletions,
    JoycodeAnthropic,
    AudioTranscriptions,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct JoycodeResponseSessionKey {
    relay_id: String,
    model: String,
    conversation_id: String,
}

#[derive(Debug, Clone)]
struct JoycodeResponseSession {
    response_id: String,
    request_input: Value,
    response_output: Vec<Value>,
    updated_at: Instant,
}

#[derive(Debug, Clone)]
pub(crate) struct JoycodeResponseSessionContext {
    key: JoycodeResponseSessionKey,
    original_input: Value,
}

#[derive(Debug, Clone, Default)]
struct JoycodePreparedResponseRequest {
    context: Option<JoycodeResponseSessionContext>,
    fallback_body: Option<Value>,
}

static JOYCODE_RESPONSE_SESSIONS: OnceLock<
    Mutex<HashMap<JoycodeResponseSessionKey, JoycodeResponseSession>>,
> = OnceLock::new();
static JOYCODE_CHAT_CACHE_KEY_UNSUPPORTED: OnceLock<Mutex<HashSet<(String, String)>>> =
    OnceLock::new();

/// JoyCode 的 Responses 网关会把标准 SSE 的每一行再次包装成一个 `data:`
/// 事件，例如 `data: event: response.created`。Codex 需要标准的 event/data
/// 组合，因此这里只移除 JoyCode 外层包装，不解析也不改写事件 JSON。
#[derive(Default)]
pub struct JoycodeResponsesSseNormalizer {
    buffer: String,
    utf8_remainder: Vec<u8>,
    pending_event: Option<String>,
    session_context: Option<JoycodeResponseSessionContext>,
}

impl JoycodeResponsesSseNormalizer {
    pub(crate) fn with_session_context(
        session_context: Option<JoycodeResponseSessionContext>,
    ) -> Self {
        Self {
            session_context,
            ..Self::default()
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        append_utf8_safe(&mut self.buffer, &mut self.utf8_remainder, bytes);
        let mut output = String::new();
        while let Some(block) = take_sse_block(&mut self.buffer) {
            self.handle_block(&block, &mut output);
        }
        output.into_bytes()
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if !self.utf8_remainder.is_empty() {
            self.buffer
                .push_str(&String::from_utf8_lossy(&self.utf8_remainder));
            self.utf8_remainder.clear();
        }
        let mut output = String::new();
        if !self.buffer.trim().is_empty() {
            let block = std::mem::take(&mut self.buffer);
            self.handle_block(&block, &mut output);
        }
        if let Some(event) = self.pending_event.take() {
            output.push_str(&event);
            output.push_str("\n\n");
        }
        output.into_bytes()
    }

    fn handle_block(&mut self, block: &str, output: &mut String) {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut lines = trimmed.lines();
        let first = lines.next().unwrap_or_default().trim_end_matches('\r');
        if lines.next().is_none()
            && let Some(outer_data) = first.strip_prefix("data:")
        {
            let inner = outer_data.trim_start();
            if inner.starts_with("event:") {
                if let Some(previous) = self.pending_event.replace(inner.to_string()) {
                    output.push_str(&previous);
                    output.push_str("\n\n");
                }
                return;
            }
            if inner.starts_with("data:") {
                if let Some(event) = self.pending_event.take() {
                    output.push_str(&event);
                    output.push('\n');
                }
                self.observe_data(inner.trim_start_matches("data:").trim_start());
                output.push_str(inner);
                output.push_str("\n\n");
                return;
            }
        }

        if let Some(event) = self.pending_event.take() {
            output.push_str(&event);
            output.push('\n');
        }
        for line in trimmed.lines() {
            if let Some(data) = line.trim_end_matches('\r').strip_prefix("data:") {
                self.observe_data(data.trim_start());
            }
        }
        output.push_str(trimmed);
        output.push_str("\n\n");
    }

    fn observe_data(&self, data: &str) {
        let Some(context) = self.session_context.as_ref() else {
            return;
        };
        let Ok(payload) = serde_json::from_str::<Value>(data) else {
            return;
        };
        if payload.get("type").and_then(Value::as_str) != Some("response.completed") {
            return;
        }
        record_joycode_completed_response(context, &payload);
    }
}

fn prepare_joycode_response_session_request(
    relay_id: &str,
    body: &mut Value,
) -> JoycodePreparedResponseRequest {
    // JoyCode 原生 Responses provider 默认持久化响应，并使用 response.id
    // 续接下一轮。该行为只在 JoyCode Responses 分支启用。
    body["store"] = Value::Bool(true);

    let Some(conversation_id) = stable_conversation_id_from_responses_request(body) else {
        return JoycodePreparedResponseRequest::default();
    };
    let Some(original_input) = body.get("input").cloned() else {
        return JoycodePreparedResponseRequest::default();
    };
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let key = JoycodeResponseSessionKey {
        relay_id: relay_id.to_string(),
        model,
        conversation_id,
    };
    let context = JoycodeResponseSessionContext {
        key: key.clone(),
        original_input: original_input.clone(),
    };

    let caller_supplied_previous = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|value| !value.trim().is_empty());
    if caller_supplied_previous {
        return JoycodePreparedResponseRequest {
            context: Some(context),
            fallback_body: None,
        };
    }

    let previous = JOYCODE_RESPONSE_SESSIONS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()
        .and_then(|mut sessions| {
            prune_joycode_response_sessions(&mut sessions);
            sessions.get(&key).cloned()
        });
    let Some(previous) = previous else {
        return JoycodePreparedResponseRequest {
            context: Some(context),
            fallback_body: None,
        };
    };
    let Some(incremental_input) = joycode_incremental_input(
        &original_input,
        &previous.request_input,
        &previous.response_output,
    ) else {
        clear_joycode_response_session(&key);
        return JoycodePreparedResponseRequest {
            context: Some(context),
            fallback_body: None,
        };
    };

    let fallback_body = body.clone();
    body["previous_response_id"] = Value::String(previous.response_id);
    body["input"] = incremental_input;
    let _ = crate::diagnostic_log::append_diagnostic_log(
        "protocol_proxy.joycode_response_chain",
        json!({
            "relayId": relay_id,
            "model": body.get("model"),
            "continued": true,
            "inputItems": body.get("input").and_then(Value::as_array).map(Vec::len),
        }),
    );
    JoycodePreparedResponseRequest {
        context: Some(context),
        fallback_body: Some(fallback_body),
    }
}

fn stable_conversation_id_from_responses_request(body: &Value) -> Option<String> {
    for key in ["conversation", "conversation_id", "prompt_cache_key"] {
        if let Some(value) = body.get(key).and_then(Value::as_str) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    let metadata = body.get("client_metadata").or_else(|| body.get("metadata"));
    for key in ["thread_id", "session_id", "conversation_id"] {
        if let Some(value) = metadata
            .and_then(|metadata| metadata.get(key))
            .and_then(Value::as_str)
        {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn joycode_chat_cache_key_is_supported(relay_id: &str, model: &str) -> bool {
    JOYCODE_CHAT_CACHE_KEY_UNSUPPORTED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .map(|unsupported| !unsupported.contains(&(relay_id.to_string(), model.to_string())))
        .unwrap_or(true)
}

fn mark_joycode_chat_cache_key_unsupported(relay_id: &str, model: &str) {
    if let Ok(mut unsupported) = JOYCODE_CHAT_CACHE_KEY_UNSUPPORTED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
    {
        unsupported.insert((relay_id.to_string(), model.to_string()));
    }
}

fn joycode_incremental_input(
    current_input: &Value,
    previous_input: &Value,
    previous_output: &[Value],
) -> Option<Value> {
    let current = current_input.as_array()?;
    let previous = previous_input.as_array()?;
    if previous_output.is_empty()
        || current.len() <= previous.len() + previous_output.len()
        || current.get(..previous.len())? != previous.as_slice()
    {
        return None;
    }
    let replayed_output = current.get(previous.len()..previous.len() + previous_output.len())?;
    if !replayed_output
        .iter()
        .zip(previous_output)
        .all(|(input_item, output_item)| joycode_response_items_match(input_item, output_item))
    {
        return None;
    }
    let delta = current[previous.len() + previous_output.len()..].to_vec();
    (!delta.is_empty()).then_some(Value::Array(delta))
}

fn joycode_response_items_match(input_item: &Value, output_item: &Value) -> bool {
    let input_type = input_item.get("type").and_then(Value::as_str);
    let output_type = output_item.get("type").and_then(Value::as_str);
    let input_id = input_item.get("id").and_then(Value::as_str);
    let output_id = output_item.get("id").and_then(Value::as_str);
    if input_type == output_type
        && input_id.is_some()
        && output_id.is_some()
        && input_id == output_id
    {
        return true;
    }
    input_item == output_item
}

fn record_joycode_completed_response(context: &JoycodeResponseSessionContext, payload: &Value) {
    let response = payload.get("response").unwrap_or(payload);
    let Some(response_id) = response
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
    else {
        return;
    };
    let Some(response_output) = response.get("output").and_then(Value::as_array) else {
        return;
    };
    if response_output.is_empty() {
        return;
    }
    if let Ok(mut sessions) = JOYCODE_RESPONSE_SESSIONS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
    {
        prune_joycode_response_sessions(&mut sessions);
        if sessions.len() >= JOYCODE_RESPONSE_SESSION_LIMIT
            && !sessions.contains_key(&context.key)
            && let Some(oldest_key) = sessions
                .iter()
                .min_by_key(|(_, session)| session.updated_at)
                .map(|(key, _)| key.clone())
        {
            sessions.remove(&oldest_key);
        }
        sessions.insert(
            context.key.clone(),
            JoycodeResponseSession {
                response_id: response_id.to_string(),
                request_input: context.original_input.clone(),
                response_output: response_output.clone(),
                updated_at: Instant::now(),
            },
        );
    }
    let usage = response.get("usage");
    let _ = crate::diagnostic_log::append_diagnostic_log(
        "protocol_proxy.joycode_response_completed",
        json!({
            "model": response.get("model"),
            "inputTokens": usage.and_then(|usage| usage.get("input_tokens")),
            "cachedTokens": usage
                .and_then(|usage| usage.get("input_tokens_details"))
                .and_then(|details| details.get("cached_tokens")),
            "outputItems": response_output.len(),
        }),
    );
}

pub(crate) fn record_joycode_non_stream_response(
    context: Option<&JoycodeResponseSessionContext>,
    body: &[u8],
) {
    let Some(context) = context else {
        return;
    };
    let Ok(response) = serde_json::from_slice::<Value>(body) else {
        return;
    };
    if response.get("status").and_then(Value::as_str) == Some("completed") {
        record_joycode_completed_response(context, &response);
    }
}

fn prune_joycode_response_sessions(
    sessions: &mut HashMap<JoycodeResponseSessionKey, JoycodeResponseSession>,
) {
    sessions.retain(|_, session| session.updated_at.elapsed() <= JOYCODE_RESPONSE_SESSION_TTL);
}

fn clear_joycode_response_session(key: &JoycodeResponseSessionKey) {
    if let Some(sessions) = JOYCODE_RESPONSE_SESSIONS.get()
        && let Ok(mut sessions) = sessions.lock()
    {
        sessions.remove(key);
    }
}

#[cfg(test)]
mod joycode_response_session_tests {
    use super::*;

    fn response_output() -> Value {
        json!({
            "type": "message",
            "id": "msg_test",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hello"}]
        })
    }

    #[test]
    fn response_chain_sends_only_verified_incremental_input() {
        let conversation_id = uuid::Uuid::new_v4().to_string();
        let first_input = json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "first"}]
        }]);
        let mut first = json!({
            "model": "GPT-5.6 Sol",
            "prompt_cache_key": conversation_id,
            "store": false,
            "input": first_input
        });
        let prepared = prepare_joycode_response_session_request("relay-test", &mut first);
        assert_eq!(first["store"], true);
        assert!(first.get("previous_response_id").is_none());

        let context = prepared.context.expect("session context");
        let completed = json!({
            "type": "response.completed",
            "response": {
                "id": "resp_test",
                "status": "completed",
                "output": [response_output()]
            }
        });
        let wrapped_sse = format!(
            "data: event: response.completed\n\ndata: data: {}\n\n",
            completed
        );
        let mut normalizer =
            JoycodeResponsesSseNormalizer::with_session_context(Some(context.clone()));
        let normalized = normalizer.push_bytes(wrapped_sse.as_bytes());
        assert!(
            String::from_utf8(normalized)
                .expect("normalized SSE")
                .contains("event: response.completed")
        );

        let replayed_output = json!({
            "type": "message",
            "id": "msg_test",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello"}]
        });
        let next_input = json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "second"}]
        });
        let mut second = json!({
            "model": "GPT-5.6 Sol",
            "prompt_cache_key": conversation_id,
            "store": false,
            "input": [first_input[0].clone(), replayed_output, next_input.clone()]
        });
        let prepared = prepare_joycode_response_session_request("relay-test", &mut second);

        assert_eq!(second["store"], true);
        assert_eq!(second["previous_response_id"], "resp_test");
        assert_eq!(second["input"], json!([next_input]));
        assert!(prepared.fallback_body.is_some());
        clear_joycode_response_session(&context.key);
    }

    #[test]
    fn response_chain_falls_back_when_history_prefix_changed() {
        let conversation_id = uuid::Uuid::new_v4().to_string();
        let original_input = json!([{"type": "message", "role": "user", "content": "old"}]);
        let mut first = json!({
            "model": "GPT-5.6 Sol",
            "client_metadata": {"thread_id": conversation_id},
            "input": original_input
        });
        let context = prepare_joycode_response_session_request("relay-test", &mut first)
            .context
            .expect("session context");
        record_joycode_completed_response(
            &context,
            &json!({
                "type": "response.completed",
                "response": {"id": "resp_old", "output": [response_output()]}
            }),
        );

        let changed_input = json!([{"type": "message", "role": "user", "content": "edited"}]);
        let mut changed = json!({
            "model": "GPT-5.6 Sol",
            "client_metadata": {"thread_id": conversation_id},
            "input": changed_input.clone()
        });
        let prepared = prepare_joycode_response_session_request("relay-test", &mut changed);

        assert!(changed.get("previous_response_id").is_none());
        assert_eq!(changed["input"], changed_input);
        assert!(prepared.fallback_body.is_none());
        clear_joycode_response_session(&context.key);
    }
}

#[derive(Debug, Clone)]
struct ModelRouteSelection {
    relay: crate::settings::RelayProfile,
    source_relay_id: String,
    source_model: String,
    upstream_model: String,
}

impl UpstreamProxyResponse {
    pub fn status(&self) -> String {
        http_status_line(self.status_code)
    }

    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status_code)
    }

    pub async fn bytes(&mut self) -> anyhow::Result<Vec<u8>> {
        if let Some(body) = &self.custom_body {
            Ok(body.clone())
        } else if let Some(resp) = self.response.take() {
            let body_bytes = resp.bytes().await?.to_vec();
            self.custom_body = Some(body_bytes.clone());
            Ok(body_bytes)
        } else {
            Ok(Vec::new())
        }
    }
}

pub fn upstream_header_timeout() -> Duration {
    UPSTREAM_HEADER_TIMEOUT
}

pub fn upstream_stream_header_timeout() -> Duration {
    UPSTREAM_STREAM_HEADER_TIMEOUT
}

pub fn upstream_http_client() -> anyhow::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
        .user_agent("CodexPlusPlus/ProtocolProxy")
        .build()
        .context("failed to build upstream HTTP client")
}

pub async fn send_upstream_request(
    request: reqwest::RequestBuilder,
) -> anyhow::Result<reqwest::Response> {
    send_upstream_request_with_header_timeout(request, UPSTREAM_HEADER_TIMEOUT).await
}

pub async fn send_upstream_request_for_responses(
    request: reqwest::RequestBuilder,
    is_stream: bool,
) -> anyhow::Result<reqwest::Response> {
    let timeout = response_header_timeout(is_stream);
    send_upstream_request_with_header_timeout(request, timeout).await
}

pub async fn send_upstream_request_with_header_timeout(
    request: reqwest::RequestBuilder,
    timeout: Duration,
) -> anyhow::Result<reqwest::Response> {
    tokio::time::timeout(timeout, request.send())
        .await
        .with_context(|| format!("上游请求超过 {} 秒未返回响应头", timeout.as_secs()))?
        .context("上游请求失败")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatStreamInlineThinkMode {
    Detecting,
    Reasoning,
    Text,
}

pub struct ChatCompletionStreamAdapter {
    buffer: String,
    utf8_remainder: Vec<u8>,
    mode: ChatStreamInlineThinkMode,
    think_buffer: String,
    last_id: String,
    last_model: String,
    last_created: u64,
}

impl Default for ChatCompletionStreamAdapter {
    fn default() -> Self {
        Self {
            buffer: String::new(),
            utf8_remainder: Vec::new(),
            mode: ChatStreamInlineThinkMode::Detecting,
            think_buffer: String::new(),
            last_id: "chatcmpl-synthetic".to_string(),
            last_model: "synthetic".to_string(),
            last_created: 0,
        }
    }
}

impl ChatCompletionStreamAdapter {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        append_utf8_safe(&mut self.buffer, &mut self.utf8_remainder, bytes);

        let mut output = String::new();
        while let Some(block) = take_sse_block(&mut self.buffer) {
            if block.trim().is_empty() {
                continue;
            }
            self.handle_block(&block, &mut output);
        }
        output.into_bytes()
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if !self.utf8_remainder.is_empty() {
            self.buffer
                .push_str(&String::from_utf8_lossy(&self.utf8_remainder));
            self.utf8_remainder.clear();
        }

        let mut output = String::new();
        if !self.buffer.trim().is_empty() {
            let block = std::mem::take(&mut self.buffer);
            self.handle_block(&block, &mut output);
        }

        if !self.think_buffer.is_empty() {
            let flushed = std::mem::take(&mut self.think_buffer);
            match self.mode {
                ChatStreamInlineThinkMode::Detecting | ChatStreamInlineThinkMode::Reasoning => {
                    let clean = strip_leading_think_open_tag(&flushed).unwrap_or(flushed);
                    if !clean.is_empty() {
                        if let Some(json_block) =
                            self.create_synthetic_delta_block("reasoning_content", &clean)
                        {
                            output.push_str(&json_block);
                        }
                    }
                }
                ChatStreamInlineThinkMode::Text => {
                    if let Some(json_block) = self.create_synthetic_delta_block("content", &flushed)
                    {
                        output.push_str(&json_block);
                    }
                }
            }
        }

        output.into_bytes()
    }

    fn handle_block(&mut self, block: &str, output: &mut String) {
        let mut event_name: Option<String> = None;
        let mut data_parts = Vec::new();
        for line in block.lines() {
            if let Some(event) = strip_sse_field(line, "event") {
                event_name = Some(event.trim().to_string());
            }
            if let Some(data) = strip_sse_field(line, "data") {
                data_parts.push(data.to_string());
            }
        }

        if data_parts.is_empty() {
            output.push_str(block);
            output.push_str("\n\n");
            return;
        }

        let data = data_parts.join("\n");
        let trimmed_data = data.trim();
        if trimmed_data == "[DONE]" {
            if let Some(event) = &event_name {
                output.push_str(&format!("event: {event}\n"));
            }
            output.push_str("data: [DONE]\n\n");
            return;
        }

        let mut chunk: Value = match serde_json::from_str(&data) {
            Ok(v) => v,
            Err(_) => {
                output.push_str(block);
                output.push_str("\n\n");
                return;
            }
        };

        if let Some(id) = chunk.get("id").and_then(Value::as_str) {
            self.last_id = id.to_string();
        }
        if let Some(model) = chunk.get("model").and_then(Value::as_str) {
            self.last_model = model.to_string();
        }
        if let Some(created) = chunk.get("created").and_then(Value::as_u64) {
            self.last_created = created;
        }

        if let Some(choices) = chunk.get_mut("choices").and_then(Value::as_array_mut) {
            if let Some(choice) = choices.first_mut() {
                if let Some(delta) = choice.get_mut("delta") {
                    let has_reasoning_content = delta.get("reasoning_content").is_some();

                    if has_reasoning_content {
                        // Already has reasoning_content, pass through
                    } else if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        let content_str = content.to_string();
                        if !content_str.is_empty() {
                            let (reasoning_delta, content_delta) =
                                self.process_content_delta(&content_str);

                            if !reasoning_delta.is_empty() && !content_delta.is_empty() {
                                delta["reasoning_content"] = Value::String(reasoning_delta);
                                delta.as_object_mut().unwrap().remove("content");
                                self.write_chunk(output, event_name.as_deref(), &chunk);

                                let mut second_chunk = chunk.clone();
                                if let Some(second_choice) = second_chunk
                                    .get_mut("choices")
                                    .and_then(Value::as_array_mut)
                                    .and_then(|arr| arr.first_mut())
                                {
                                    if let Some(second_delta) = second_choice.get_mut("delta") {
                                        second_delta
                                            .as_object_mut()
                                            .unwrap()
                                            .remove("reasoning_content");
                                        second_delta["content"] = Value::String(content_delta);
                                    }
                                }
                                self.write_chunk(output, event_name.as_deref(), &second_chunk);
                                return;
                            } else if !reasoning_delta.is_empty() {
                                delta["reasoning_content"] = Value::String(reasoning_delta);
                                delta.as_object_mut().unwrap().remove("content");
                            } else if !content_delta.is_empty() {
                                delta["content"] = Value::String(content_delta);
                            } else {
                                delta.as_object_mut().unwrap().remove("content");
                            }
                        }
                    }
                }
            }
        }

        self.write_chunk(output, event_name.as_deref(), &chunk);
    }

    fn write_chunk(&self, output: &mut String, event_name: Option<&str>, chunk: &Value) {
        if let Some(event) = event_name {
            output.push_str(&format!("event: {event}\n"));
        }
        output.push_str("data: ");
        output.push_str(&serde_json::to_string(chunk).unwrap_or_default());
        output.push_str("\n\n");
    }

    fn process_content_delta(&mut self, content: &str) -> (String, String) {
        let mut reasoning_delta = String::new();
        let mut content_delta = String::new();

        match self.mode {
            ChatStreamInlineThinkMode::Text => {
                content_delta = content.to_string();
            }
            ChatStreamInlineThinkMode::Detecting => {
                self.think_buffer.push_str(content);
                match leading_think_prefix_decision(&self.think_buffer) {
                    ThinkPrefixDecision::NeedMore => {}
                    ThinkPrefixDecision::Text => {
                        self.mode = ChatStreamInlineThinkMode::Text;
                        content_delta = std::mem::take(&mut self.think_buffer);
                    }
                    ThinkPrefixDecision::Reasoning => {
                        self.mode = ChatStreamInlineThinkMode::Reasoning;
                        if let Some(stripped) = strip_leading_think_open_tag(&self.think_buffer) {
                            self.think_buffer = stripped;
                        }
                        let (r, c) = self.process_reasoning_buffer();
                        reasoning_delta = r;
                        content_delta = c;
                    }
                }
            }
            ChatStreamInlineThinkMode::Reasoning => {
                self.think_buffer.push_str(content);
                let (r, c) = self.process_reasoning_buffer();
                reasoning_delta = r;
                content_delta = c;
            }
        }

        (reasoning_delta, content_delta)
    }

    fn process_reasoning_buffer(&mut self) -> (String, String) {
        let mut reasoning_delta = String::new();
        let mut content_delta = String::new();

        if self.think_buffer.contains(THINK_CLOSE_TAG) {
            if let Some(index) = self.think_buffer.find(THINK_CLOSE_TAG) {
                let reasoning = self.think_buffer[..index].to_string();
                let answer = self.think_buffer[index + THINK_CLOSE_TAG.len()..].to_string();

                reasoning_delta = reasoning;
                content_delta = strip_think_answer_separator(&answer).to_string();

                self.think_buffer.clear();
                self.mode = ChatStreamInlineThinkMode::Text;
            }
        } else {
            let send_len = find_safe_split_index(&self.think_buffer, 8);
            if send_len > 0 {
                reasoning_delta = self.think_buffer[..send_len].to_string();
                self.think_buffer.drain(..send_len);
            }
        }

        (reasoning_delta, content_delta)
    }

    fn create_synthetic_delta_block(&self, field: &str, value: &str) -> Option<String> {
        let chunk = json!({
            "id": self.last_id,
            "object": "chat.completion.chunk",
            "created": self.last_created,
            "model": self.last_model,
            "choices": [{
                "index": 0,
                "delta": {
                    field: value
                }
            }]
        });
        Some(format!(
            "data: {}\n\n",
            serde_json::to_string(&chunk).unwrap_or_default()
        ))
    }
}

pub struct ChatSseToResponsesConverter {
    buffer: String,
    utf8_remainder: Vec<u8>,
    state: ChatSseState,
    failed: bool,
}

impl Default for ChatSseToResponsesConverter {
    fn default() -> Self {
        Self {
            buffer: String::new(),
            utf8_remainder: Vec::new(),
            state: ChatSseState::default(),
            failed: false,
        }
    }
}

impl ChatSseToResponsesConverter {
    pub fn with_request(original_request: &Value) -> Self {
        Self {
            state: ChatSseState::with_request(original_request),
            ..Self::default()
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        append_utf8_safe(&mut self.buffer, &mut self.utf8_remainder, bytes);

        let starts_with_brace = self.buffer.trim_start().starts_with('{');
        if starts_with_brace {
            if let Ok(value) = serde_json::from_str::<Value>(self.buffer.trim_start()) {
                let trimmed_buf_str = self.buffer.trim_start().to_string();
                self.buffer.clear();
                if let Some(login_url) = value
                    .get("data")
                    .and_then(|d| d.get("loginUrl"))
                    .and_then(Value::as_str)
                {
                    return self.fail(
                        format!("Joycode 认证已失效，请访问 {} 并重新登录。", login_url),
                        Some("unauthorized".to_string()),
                    );
                }
                if let Some(code) = value.get("code").and_then(Value::as_i64) {
                    if code == 401 {
                        return self.fail(
                            "Joycode 认证已失效，请重新登录。".to_string(),
                            Some("unauthorized".to_string()),
                        );
                    }
                }
                let msg = value
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        value
                            .get("msg")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| trimmed_buf_str)
                    });
                return self.fail(msg, Some("upstream_error".to_string()));
            }
            return Vec::new();
        }

        let mut output = String::new();
        while let Some(block) = take_sse_block(&mut self.buffer) {
            if block.trim().is_empty() {
                continue;
            }
            self.handle_block(&block, &mut output);
            if self.failed {
                break;
            }
        }
        output.into_bytes()
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if !self.utf8_remainder.is_empty() {
            self.buffer
                .push_str(&String::from_utf8_lossy(&self.utf8_remainder));
            self.utf8_remainder.clear();
        }

        let mut output = String::new();
        if !self.failed {
            self.state.finalize_into(&mut output);
        }
        output.into_bytes()
    }

    pub fn fail(&mut self, message: String, error_type: Option<String>) -> Vec<u8> {
        let mut output = String::new();
        self.state.failed_into(&mut output, message, error_type);
        self.failed = true;
        output.into_bytes()
    }

    fn handle_block(&mut self, block: &str, output: &mut String) {
        let mut event_name: Option<String> = None;
        let mut data_parts = Vec::new();
        for line in block.lines() {
            if let Some(event) = strip_sse_field(line, "event") {
                event_name = Some(event.trim().to_string());
            }
            if let Some(data) = strip_sse_field(line, "data") {
                data_parts.push(data.to_string());
            }
        }

        if data_parts.is_empty() {
            return;
        }
        let data = data_parts.join("\n");
        if data.trim() == "[DONE]" {
            self.state.finalize_into(output);
            return;
        }

        let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
            return;
        };
        if event_name.as_deref() == Some("error") || chunk.get("error").is_some() {
            let (message, error_type) = extract_chat_sse_error(&chunk);
            self.state.failed_into(output, message, error_type);
            self.failed = true;
            return;
        }
        self.state.handle_chat_chunk_into(&chunk, output);
    }
}

pub fn is_responses_proxy_path(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    matches!(
        path,
        "/responses"
            | "/v1/responses"
            | "/v1/v1/responses"
            | "/codex/v1/responses"
            | "/responses/compact"
            | "/v1/responses/compact"
            | "/v1/v1/responses/compact"
            | "/codex/v1/responses/compact"
    )
}

pub fn is_responses_compact_proxy_path(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    matches!(
        path,
        "/responses/compact"
            | "/v1/responses/compact"
            | "/v1/v1/responses/compact"
            | "/codex/v1/responses/compact"
    )
}

pub fn is_chat_completions_proxy_path(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    matches!(
        path,
        "/chat/completions"
            | "/v1/chat/completions"
            | "/v1/v1/chat/completions"
            | "/codex/v1/chat/completions"
    )
}

pub fn is_models_proxy_path(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    matches!(
        path,
        "/models" | "/v1/models" | "/v1/v1/models" | "/codex/v1/models"
    )
}

pub fn is_audio_transcriptions_proxy_path(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    matches!(
        path,
        "/audio/transcriptions"
            | "/v1/audio/transcriptions"
            | "/v1/v1/audio/transcriptions"
            | "/codex/v1/audio/transcriptions"
    )
}

pub async fn open_responses_proxy_request(
    body: &str,
    original_user_agent: Option<&str>,
) -> anyhow::Result<UpstreamProxyResponse> {
    open_responses_proxy_request_for_path(body, original_user_agent, "/responses").await
}

pub async fn open_responses_proxy_request_for_path(
    body: &str,
    original_user_agent: Option<&str>,
    request_path: &str,
) -> anyhow::Result<UpstreamProxyResponse> {
    let settings = SettingsStore::default().load().unwrap_or_default();
    open_responses_proxy_request_with_settings_and_user_agent(
        body,
        settings,
        original_user_agent,
        request_path,
    )
    .await
}

pub async fn open_responses_proxy_request_with_settings(
    body: &str,
    settings: crate::settings::BackendSettings,
) -> anyhow::Result<UpstreamProxyResponse> {
    open_responses_proxy_request_with_settings_and_user_agent(body, settings, None, "/responses")
        .await
}

pub async fn open_responses_proxy_request_with_settings_for_path(
    body: &str,
    settings: crate::settings::BackendSettings,
    request_path: &str,
) -> anyhow::Result<UpstreamProxyResponse> {
    open_responses_proxy_request_with_settings_and_user_agent(body, settings, None, request_path)
        .await
}

async fn open_responses_proxy_request_with_settings_and_user_agent(
    body: &str,
    settings: crate::settings::BackendSettings,
    original_user_agent: Option<&str>,
    request_path: &str,
) -> anyhow::Result<UpstreamProxyResponse> {
    let mut request_json: Value = serde_json::from_str(body)?;
    let is_stream = request_json
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let source_model = request_json
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let model_route = select_model_route(&settings, &source_model)?;
    if let Some(route) = &model_route
        && route.upstream_model != source_model
    {
        request_json["model"] = Value::String(route.upstream_model.clone());
    }
    let context = RotationContext {
        conversation_id: conversation_id_from_responses_request(&request_json),
    };
    let (relay, relays) = if let Some(route) = &model_route {
        (route.relay.clone(), vec![route.relay.clone()])
    } else {
        let relay = crate::relay_rotation::select_relay_for_request(&settings, context)?;
        let mut relays = vec![relay.clone()];
        relays.extend(crate::relay_rotation::fallback_relays_after(
            &settings, &relay.id,
        )?);
        (relay, relays)
    };
    debug_assert_eq!(
        relays.first().map(|item| item.id.as_str()),
        Some(relay.id.as_str())
    );
    let relay_count = relays.len();
    for (attempt, relay) in relays.into_iter().enumerate() {
        validate_upstream(&relay)?;
        let resolved_api_key = crate::relay_config::relay_profile_api_key(&relay);
        let (endpoint, mut upstream_body, wire_api) =
            upstream_request_parts_for_path(&relay, request_json.clone(), request_path).await?;
        let joycode_prepared = if wire_api == UpstreamWireApi::JoycodeResponses {
            prepare_joycode_response_session_request(&relay.id, &mut upstream_body)
        } else {
            JoycodePreparedResponseRequest::default()
        };
        let joycode_chat_cache_fallback_body = if relay.protocol == RelayProtocol::Joycode
            && wire_api == UpstreamWireApi::ChatCompletions
            && upstream_body.get("prompt_cache_key").is_some()
        {
            let mut fallback_body = upstream_body.clone();
            if let Some(fallback_body) = fallback_body.as_object_mut() {
                fallback_body.remove("prompt_cache_key");
            }
            Some(fallback_body)
        } else {
            None
        };
        let joycode_session_context = joycode_prepared.context.clone();
        let has_more_candidates = attempt + 1 < relay_count;
        let header_timeout = response_header_timeout(is_stream);
        let _ = crate::diagnostic_log::append_diagnostic_log(
            "protocol_proxy.upstream_request",
            json!({
                "relayId": relay.id,
                "relayName": relay.name,
                "endpoint": endpoint,
                "wireApi": wire_api,
                "stream": is_stream,
                "attempt": attempt + 1,
                "candidateCount": relay_count,
                "headerTimeoutSeconds": header_timeout.as_secs(),
                "modelRoute": model_route.as_ref().map(|route| json!({
                    "sourceRelayId": route.source_relay_id,
                    "sourceModel": route.source_model,
                    "targetRelayId": route.relay.id,
                    "upstreamModel": route.upstream_model
                }))
            }),
        );
        let mut upstream = match send_upstream_request_for_responses(
            upstream_request_builder(
                crate::http_client::proxied_client(&effective_user_agent(
                    &relay.user_agent,
                    original_user_agent,
                ))?,
                &endpoint,
                resolved_api_key.trim(),
                relay.protocol,
                &relay,
                is_stream,
                &upstream_body,
            ),
            is_stream,
        )
        .await
        {
            Ok(upstream) => upstream,
            Err(error) => {
                let _ = crate::diagnostic_log::append_diagnostic_log(
                    "protocol_proxy.upstream_request_failed",
                    json!({
                        "relayId": relay.id,
                        "relayName": relay.name,
                        "endpoint": endpoint,
                        "wireApi": wire_api,
                        "stream": is_stream,
                        "attempt": attempt + 1,
                        "candidateCount": relay_count,
                        "headerTimeoutSeconds": header_timeout.as_secs(),
                        "willFailover": has_more_candidates,
                        "error": error.to_string()
                    }),
                );
                crate::relay_rotation::record_relay_request_failure(&settings);
                if has_more_candidates {
                    continue;
                }
                return Err(error).with_context(|| {
                    format!(
                        "供应商「{}」请求上游失败，endpoint: {}",
                        relay.name, endpoint
                    )
                });
            }
        };
        if upstream.status().as_u16() == 400
            && let Some(fallback_body) = joycode_prepared.fallback_body.as_ref()
        {
            if let Some(context) = joycode_session_context.as_ref() {
                clear_joycode_response_session(&context.key);
            }
            let _ = upstream.bytes().await;
            let _ = crate::diagnostic_log::append_diagnostic_log(
                "protocol_proxy.joycode_response_chain_fallback",
                json!({
                    "relayId": relay.id,
                    "model": upstream_body.get("model"),
                    "statusCode": 400,
                }),
            );
            upstream_body = fallback_body.clone();
            upstream = match send_upstream_request_for_responses(
                upstream_request_builder(
                    crate::http_client::proxied_client(&effective_user_agent(
                        &relay.user_agent,
                        original_user_agent,
                    ))?,
                    &endpoint,
                    resolved_api_key.trim(),
                    relay.protocol,
                    &relay,
                    is_stream,
                    &upstream_body,
                ),
                is_stream,
            )
            .await
            {
                Ok(upstream) => upstream,
                Err(error) => {
                    crate::relay_rotation::record_relay_request_failure(&settings);
                    if has_more_candidates {
                        continue;
                    }
                    return Err(error).with_context(|| {
                        format!(
                            "供应商「{}」JoyCode 会话回退请求失败，endpoint: {}",
                            relay.name, endpoint
                        )
                    });
                }
            };
        }
        if upstream.status().as_u16() == 400
            && let Some(fallback_body) = joycode_chat_cache_fallback_body.as_ref()
        {
            let _ = upstream.bytes().await;
            let _ = crate::diagnostic_log::append_diagnostic_log(
                "protocol_proxy.joycode_chat_cache_key_fallback",
                json!({
                    "relayId": relay.id,
                    "model": upstream_body.get("model"),
                    "statusCode": 400,
                }),
            );
            upstream_body = fallback_body.clone();
            upstream = match send_upstream_request_for_responses(
                upstream_request_builder(
                    crate::http_client::proxied_client(&effective_user_agent(
                        &relay.user_agent,
                        original_user_agent,
                    ))?,
                    &endpoint,
                    resolved_api_key.trim(),
                    relay.protocol,
                    &relay,
                    is_stream,
                    &upstream_body,
                ),
                is_stream,
            )
            .await
            {
                Ok(upstream) => upstream,
                Err(error) => {
                    crate::relay_rotation::record_relay_request_failure(&settings);
                    if has_more_candidates {
                        continue;
                    }
                    return Err(error).with_context(|| {
                        format!(
                            "供应商「{}」JoyCode Chat 缓存键回退请求失败，endpoint: {}",
                            relay.name, endpoint
                        )
                    });
                }
            };
            if upstream.status().is_success()
                && let Some(model) = upstream_body.get("model").and_then(Value::as_str)
            {
                mark_joycode_chat_cache_key_unsupported(&relay.id, model);
            }
        }
        let status_code = upstream.status().as_u16();
        let _ = crate::diagnostic_log::append_diagnostic_log(
            "protocol_proxy.upstream_response",
            json!({
                "relayId": relay.id,
                "relayName": relay.name,
                "endpoint": endpoint,
                "wireApi": wire_api,
                "stream": is_stream,
                "statusCode": status_code,
                "attempt": attempt + 1,
                "candidateCount": relay_count,
                "headerTimeoutSeconds": header_timeout.as_secs(),
                "willFailover": has_more_candidates && !(200..300).contains(&status_code)
            }),
        );
        crate::relay_rotation::record_relay_request_event(
            &settings,
            if (200..300).contains(&status_code) {
                RotationEvent::Success
            } else {
                RotationEvent::Failure
            },
        );
        let content_type = upstream
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        if (200..300).contains(&status_code) || !has_more_candidates {
            // 对临时性错误（502/503/429/504）进行指数退避重试
            if !has_more_candidates && is_transient_upstream_error(status_code) {
                // 消费掉 response body 用于日志，然后重试
                let error_body_bytes = upstream.bytes().await.unwrap_or_default();
                let error_body_preview =
                    String::from_utf8_lossy(&error_body_bytes[..error_body_bytes.len().min(512)])
                        .to_string();
                let mut last_status = status_code;
                for retry in 1..=TRANSIENT_ERROR_MAX_RETRIES {
                    let backoff = Duration::from_secs(
                        TRANSIENT_ERROR_BACKOFF_BASE_SECS * (1u64 << (retry - 1)),
                    );
                    let _ = crate::diagnostic_log::append_diagnostic_log(
                        "protocol_proxy.transient_error_retry",
                        json!({
                            "relayId": relay.id,
                            "relayName": relay.name,
                            "endpoint": endpoint,
                            "wireApi": wire_api,
                            "statusCode": last_status,
                            "errorBodyPreview": error_body_preview,
                            "retry": retry,
                            "maxRetries": TRANSIENT_ERROR_MAX_RETRIES,
                            "backoffSeconds": backoff.as_secs()
                        }),
                    );
                    tokio::time::sleep(backoff).await;
                    // 重新构建请求（upstream_body 和 endpoint 在此作用域内可用）
                    let retry_result = send_upstream_request_for_responses(
                        upstream_request_builder(
                            crate::http_client::proxied_client(&effective_user_agent(
                                &relay.user_agent,
                                original_user_agent,
                            ))?,
                            &endpoint,
                            resolved_api_key.trim(),
                            relay.protocol,
                            &relay,
                            is_stream,
                            &upstream_body,
                        ),
                        is_stream,
                    )
                    .await;
                    match retry_result {
                        Ok(retry_upstream) => {
                            let retry_status = retry_upstream.status().as_u16();
                            let _ = crate::diagnostic_log::append_diagnostic_log(
                                "protocol_proxy.transient_error_retry_result",
                                json!({
                                    "relayId": relay.id,
                                    "endpoint": endpoint,
                                    "retry": retry,
                                    "statusCode": retry_status,
                                    "recovered": (200..300).contains(&retry_status)
                                }),
                            );
                            if (200..300).contains(&retry_status) {
                                let retry_ct = retry_upstream
                                    .headers()
                                    .get(reqwest::header::CONTENT_TYPE)
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("")
                                    .to_string();
                                return Ok(UpstreamProxyResponse {
                                    status_code: retry_status,
                                    is_stream: is_stream || retry_ct.contains("text/event-stream"),
                                    content_type: retry_ct,
                                    wire_api,
                                    response: Some(retry_upstream),
                                    custom_body: None,
                                    joycode_session_context: joycode_session_context.clone(),
                                });
                            }
                            // 更新 last_status 以继续重试
                            last_status = retry_status;
                            if !is_transient_upstream_error(retry_status) {
                                // 非临时错误，停止重试，返回此错误
                                let final_ct = retry_upstream
                                    .headers()
                                    .get(reqwest::header::CONTENT_TYPE)
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("")
                                    .to_string();
                                return Ok(UpstreamProxyResponse {
                                    status_code: retry_status,
                                    is_stream: is_stream || final_ct.contains("text/event-stream"),
                                    content_type: final_ct,
                                    wire_api,
                                    response: Some(retry_upstream),
                                    custom_body: None,
                                    joycode_session_context: joycode_session_context.clone(),
                                });
                            }
                            // 还是临时错误，消费body后继续
                            let _ = retry_upstream.bytes().await;
                        }
                        Err(_) => {
                            // 网络错误，继续重试
                        }
                    }
                }
                // 所有重试都失败了，用原始的 error body 构造响应
                return Ok(UpstreamProxyResponse {
                    status_code: last_status,
                    is_stream: false,
                    content_type: "application/json".to_string(),
                    wire_api,
                    response: None,
                    custom_body: Some(error_body_bytes.to_vec()),
                    joycode_session_context: joycode_session_context.clone(),
                });
            }
            return Ok(UpstreamProxyResponse {
                status_code,
                is_stream: is_stream || content_type.contains("text/event-stream"),
                content_type,
                wire_api,
                response: Some(upstream),
                custom_body: None,
                joycode_session_context,
            });
        }
        let _ = crate::diagnostic_log::append_diagnostic_log(
            "protocol_proxy.upstream_failover",
            json!({
                "relayId": relay.id,
                "relayName": relay.name,
                "endpoint": endpoint,
                "wireApi": wire_api,
                "stream": is_stream,
                "statusCode": status_code,
                "attempt": attempt + 1,
                "candidateCount": relay_count,
                "headerTimeoutSeconds": header_timeout.as_secs()
            }),
        );
    }
    anyhow::bail!("未找到可用的聚合供应商成员")
}

fn select_model_route(
    settings: &crate::settings::BackendSettings,
    model: &str,
) -> anyhow::Result<Option<ModelRouteSelection>> {
    if model.is_empty() || settings.active_aggregate_relay_profile().is_some() {
        return Ok(None);
    }

    let source = settings.active_relay_profile();
    let Some(route) = source
        .model_routes
        .iter()
        .find(|route| route.model.trim() == model)
    else {
        return Ok(None);
    };
    let target_relay_id = route.target_relay_id.trim();
    if target_relay_id == source.id {
        anyhow::bail!("模型路由不能指向当前供应商自身：{model}");
    }
    let target = settings
        .relay_profiles
        .iter()
        .find(|profile| profile.id == target_relay_id)
        .cloned()
        .with_context(|| format!("模型路由目标供应商不存在：{target_relay_id}"))?;
    if target.relay_mode == crate::settings::RelayMode::Aggregate {
        anyhow::bail!("模型路由目标不能是聚合供应商：{}", target.name);
    }
    if target.protocol != RelayProtocol::Responses {
        anyhow::bail!("模型路由目标必须使用 Responses API：{}", target.name);
    }

    let upstream_model = if route.target_model.trim().is_empty() {
        model.to_string()
    } else {
        route.target_model.trim().to_string()
    };
    Ok(Some(ModelRouteSelection {
        relay: target,
        source_relay_id: source.id,
        source_model: model.to_string(),
        upstream_model,
    }))
}

pub async fn open_models_proxy_request(
    original_user_agent: Option<&str>,
) -> anyhow::Result<UpstreamProxyResponse> {
    let settings = SettingsStore::default().load().unwrap_or_default();
    open_models_proxy_request_with_settings(settings, original_user_agent).await
}

pub async fn open_models_proxy_request_with_settings(
    settings: crate::settings::BackendSettings,
    original_user_agent: Option<&str>,
) -> anyhow::Result<UpstreamProxyResponse> {
    let relay = crate::relay_rotation::select_relay_for_probe(&settings)?;
    validate_upstream(&relay)?;

    let resolved_base_url = crate::relay_config::relay_profile_base_url(&relay);
    let resolved_api_key = crate::relay_config::relay_profile_api_key(&relay);

    if relay.protocol == RelayProtocol::Joycode {
        let base = if resolved_base_url.trim().is_empty() {
            "http://joycode-api-saas.jd.com"
        } else {
            resolved_base_url.trim()
        };
        let endpoint = if base.starts_with("https://") {
            sign_joycode_gateway_url(base, "joycode_modelList")
        } else {
            format!(
                "{}/api/saas/models/v2/modelList",
                base.trim_end_matches('/')
            )
        };
        let _ = crate::diagnostic_log::append_diagnostic_log(
            "protocol_proxy.models_request",
            json!({
                "relayId": relay.id,
                "relayName": relay.name,
                "endpoint": endpoint,
                "wireApi": UpstreamWireApi::ChatCompletions
            }),
        );
        let client = crate::http_client::proxied_client(&effective_user_agent(
            &relay.user_agent,
            original_user_agent,
        ))?;
        let credentials = get_latest_joycode_credentials(resolved_api_key.trim());
        let upstream = client
            .post(&endpoint)
            .header("ptKey", &credentials.pt_key)
            .header("loginType", &credentials.login_type)
            .header("x-ms-client-request-id", uuid::Uuid::new_v4().to_string())
            .header("client", "JoyCodeIDE")
            .header("clientVersion", JOYCODE_CLIENT_VERSION)
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/json; charset=UTF-8",
            )
            .json(&serde_json::json!({
                "client": "JoyCodeIDE",
                "clientVersion": JOYCODE_CLIENT_VERSION
            }))
            .send()
            .await?;

        let status_code = upstream.status().as_u16();
        let mut custom_body = None;
        if (200..300).contains(&status_code) {
            if let Ok(res_json) = upstream.json::<Value>().await {
                let models = res_json.get("data").and_then(Value::as_array);
                let mut openai_models = Vec::new();
                if let Some(models) = models {
                    for m in models {
                        let model_id = m
                            .get("chatApiModel")
                            .and_then(Value::as_str)
                            .or_else(|| m.get("label").and_then(Value::as_str))
                            .filter(|s| !s.trim().is_empty());
                        if let Some(model_id) = model_id {
                            register_joycode_model_metadata(m);
                            let max_tokens = m
                                .get("maxTotalTokens")
                                .and_then(Value::as_u64)
                                .or_else(|| m.get("respMaxTokens").and_then(Value::as_u64));
                            let mut model_obj = serde_json::json!({
                                "id": model_id,
                                "object": "model",
                                "created": 1719736000,
                                "owned_by": "jd"
                            });
                            if let Some(max_tokens) = max_tokens {
                                model_obj["max_context_length"] = json!(max_tokens);
                            }
                            openai_models.push(model_obj);
                        }
                    }
                }
                let result_json = serde_json::json!({
                    "object": "list",
                    "data": openai_models
                });
                custom_body = Some(serde_json::to_vec(&result_json)?);
            }
        } else {
            let error_body = upstream.text().await.unwrap_or_default();
            let _ = crate::diagnostic_log::append_diagnostic_log(
                "protocol_proxy.models_request.error",
                json!({
                    "relayId": relay.id,
                    "statusCode": status_code,
                    "errorBody": error_body,
                }),
            );
        }

        return Ok(UpstreamProxyResponse {
            status_code,
            is_stream: false,
            content_type: "application/json; charset=utf-8".to_string(),
            wire_api: UpstreamWireApi::ChatCompletions,
            response: None,
            custom_body,
            joycode_session_context: None,
        });
    }

    let endpoint = models_url(&resolved_base_url);
    let _ = crate::diagnostic_log::append_diagnostic_log(
        "protocol_proxy.models_request",
        json!({
            "relayId": relay.id,
            "relayName": relay.name,
            "endpoint": endpoint,
            "wireApi": UpstreamWireApi::Responses
        }),
    );
    let request = crate::http_client::proxied_client(&effective_user_agent(
        &relay.user_agent,
        original_user_agent,
    ))?
    .get(endpoint);
    let upstream = send_upstream_request(with_relay_auth(request, &relay)).await?;
    let status_code = upstream.status().as_u16();
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("application/json; charset=utf-8")
        .to_string();

    Ok(UpstreamProxyResponse {
        status_code,
        is_stream: false,
        content_type,
        wire_api: UpstreamWireApi::Responses,
        response: Some(upstream),
        custom_body: None,
        joycode_session_context: None,
    })
}

pub async fn open_audio_transcriptions_proxy_request(
    body: &[u8],
    content_type: &str,
    original_user_agent: Option<&str>,
) -> anyhow::Result<UpstreamProxyResponse> {
    let settings = SettingsStore::default().load().unwrap_or_default();
    let relay = crate::relay_rotation::select_relay_for_probe(&settings)?;
    validate_upstream(&relay)?;
    let content_type = content_type.trim();
    if content_type.is_empty() {
        anyhow::bail!("Audio transcriptions 请求缺少 Content-Type");
    }

    let endpoint = audio_transcriptions_url(&relay.base_url);
    let _ = crate::diagnostic_log::append_diagnostic_log(
        "protocol_proxy.audio_transcriptions_request",
        json!({
            "relayId": relay.id,
            "relayName": relay.name,
            "endpoint": endpoint,
            "wireApi": UpstreamWireApi::AudioTranscriptions,
            "bodyBytes": body.len()
        }),
    );
    let request = crate::http_client::proxied_client(&effective_user_agent(
        &relay.user_agent,
        original_user_agent,
    ))?
    .post(endpoint)
    .header(reqwest::header::CONTENT_TYPE, content_type)
    .body(body.to_vec());
    let upstream = send_upstream_request(with_relay_auth(request, &relay)).await?;
    let status_code = upstream.status().as_u16();
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("application/json; charset=utf-8")
        .to_string();

    Ok(UpstreamProxyResponse {
        status_code,
        is_stream: false,
        content_type,
        wire_api: UpstreamWireApi::AudioTranscriptions,
        response: Some(upstream),
        custom_body: None,
        joycode_session_context: None,
    })
}

fn response_header_timeout(is_stream: bool) -> Duration {
    if is_stream {
        UPSTREAM_STREAM_HEADER_TIMEOUT
    } else {
        UPSTREAM_HEADER_TIMEOUT
    }
}

pub async fn open_chat_completions_proxy_request(
    body: &str,
    original_user_agent: Option<&str>,
) -> anyhow::Result<UpstreamProxyResponse> {
    let settings = SettingsStore::default().load().unwrap_or_default();
    let relay = settings.active_relay_profile();
    let resolved_base_url = crate::relay_config::relay_profile_base_url(&relay);
    let resolved_api_key = crate::relay_config::relay_profile_api_key(&relay);

    if relay.protocol != RelayProtocol::ChatCompletions && relay.protocol != RelayProtocol::Joycode
    {
        anyhow::bail!("当前中转未启用 Chat Completions 协议代理");
    }
    if relay.protocol != RelayProtocol::Joycode && resolved_base_url.trim().is_empty() {
        anyhow::bail!("Chat Completions 上游 Base URL 不能为空");
    }
    if resolved_api_key.trim().is_empty() && !relay.uses_no_auth() {
        anyhow::bail!("Chat Completions 上游 Key 不能为空");
    }

    let mut request_json: Value = serde_json::from_str(body)?;
    if relay.protocol == RelayProtocol::Joycode {
        let req_model = request_json
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("");
        if req_model.is_empty() || req_model == "joycode" || req_model == "custom" {
            request_json["model"] = Value::String(if relay.model.trim().is_empty() {
                "Kimi-K2.6".to_string()
            } else {
                relay.model.trim().to_string()
            });
        }
    }

    let is_stream = request_json
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut request_builder = crate::http_client::proxied_client(&effective_user_agent(
        &relay.user_agent,
        original_user_agent,
    ))?
    .post(chat_completions_url_for_relay(&relay));

    if relay.protocol == RelayProtocol::Joycode {
        let credentials = get_latest_joycode_credentials(resolved_api_key.trim());
        request_builder = request_builder
            .header("ptKey", &credentials.pt_key)
            .header("loginType", &credentials.login_type)
            .header("x-ms-client-request-id", uuid::Uuid::new_v4().to_string())
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/json; charset=UTF-8",
            );
    } else {
        request_builder = with_relay_auth(
            request_builder.header(reqwest::header::CONTENT_TYPE, "application/json"),
            &relay,
        );
    }

    let upstream = request_builder.json(&request_json).send().await?;
    let status_code = upstream.status().as_u16();
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();

    Ok(UpstreamProxyResponse {
        status_code,
        is_stream: is_stream || content_type.contains("text/event-stream"),
        content_type,
        wire_api: UpstreamWireApi::ChatCompletions,
        response: Some(upstream),
        custom_body: None,
        joycode_session_context: None,
    })
}

/// 判断 HTTP 状态码是否为临时性错误（值得重试）
fn is_transient_upstream_error(status_code: u16) -> bool {
    matches!(status_code, 429 | 502 | 503 | 504)
}

pub fn upstream_request_parts(
    relay: &crate::settings::RelayProfile,
    request_json: Value,
) -> anyhow::Result<(String, Value, UpstreamWireApi)> {
    let resolved_base_url = crate::relay_config::relay_profile_base_url(relay);
    match relay.protocol {
        RelayProtocol::Responses => Ok((
            responses_url(&resolved_base_url),
            request_json,
            UpstreamWireApi::Responses,
        )),
        RelayProtocol::ChatCompletions => Ok((
            chat_completions_url(&resolved_base_url),
            responses_to_chat_completions(request_json)?,
            UpstreamWireApi::ChatCompletions,
        )),
        RelayProtocol::Joycode => {
            init_model_lists_from_profile(relay);
            let base = if resolved_base_url.trim().is_empty() {
                "http://joycode-api-saas.jd.com"
            } else {
                resolved_base_url.trim()
            };

            let req_model = request_json
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();

            let model_name =
                if req_model.is_empty() || req_model == "joycode" || req_model == "custom" {
                    if relay.model.trim().is_empty() {
                        "Kimi-K2.6".to_string()
                    } else {
                        relay.model.trim().to_string()
                    }
                } else {
                    req_model
                };

            let final_model = if model_name.ends_with("-hq") {
                model_name.clone()
            } else {
                let hq_version = format!("{model_name}-hq");
                if is_joycode_model_registered(&hq_version) {
                    hq_version
                } else {
                    model_name.clone()
                }
            };
            let adapter = if is_joycode_responses_model(&final_model) {
                "openai-response"
            } else if is_anthropic_model(&final_model) {
                "anthropic"
            } else {
                "openai"
            };
            let stable_cache_key = stable_conversation_id_from_responses_request(&request_json);

            let _ = crate::diagnostic_log::append_diagnostic_log(
                "protocol_proxy.joycode_request_model",
                json!({
                    "raw_model": request_json.get("model"),
                    "model_name": model_name,
                    "final_model": final_model,
                    "adapter": adapter,
                    "relay_model": relay.model,
                    "relay_test_model": relay.test_model,
                }),
            );

            if adapter == "openai-response" {
                let mut passthrough_body = request_json;
                passthrough_body["model"] = Value::String(final_model);
                passthrough_body["client"] = Value::String("JoyCodeIDE".to_string());
                passthrough_body["clientVersion"] =
                    Value::String(JOYCODE_CLIENT_VERSION.to_string());
                passthrough_body["store"] = Value::Bool(true);
                let endpoint = if base.starts_with("https://") {
                    sign_joycode_gateway_url(base, "responses_completions")
                } else {
                    format!(
                        "{}/api/saas/openai/v1/responses",
                        base.trim_end_matches('/')
                    )
                };
                Ok((
                    endpoint,
                    passthrough_body,
                    UpstreamWireApi::JoycodeResponses,
                ))
            } else {
                let mut req_body = responses_to_chat_completions(request_json)?;
                req_body["model"] = Value::String(final_model.clone());

                if adapter == "anthropic" {
                    let mut anthropic_req = openai_to_anthropic_request(req_body);
                    anthropic_req["client"] = Value::String("JoyCodeIDE".to_string());
                    anthropic_req["clientVersion"] =
                        Value::String(JOYCODE_CLIENT_VERSION.to_string());
                    let endpoint = if base.starts_with("https://") {
                        sign_joycode_gateway_url(base, "anthropic_completions")
                    } else {
                        format!(
                            "{}/api/saas/anthropic/v1/messages",
                            base.trim_end_matches('/')
                        )
                    };
                    Ok((endpoint, anthropic_req, UpstreamWireApi::JoycodeAnthropic))
                } else {
                    if let Some(cache_key) = stable_cache_key
                        && joycode_chat_cache_key_is_supported(&relay.id, &final_model)
                    {
                        req_body["prompt_cache_key"] = Value::String(cache_key);
                    }
                    req_body["client"] = Value::String("JoyCodeIDE".to_string());
                    req_body["clientVersion"] = Value::String(JOYCODE_CLIENT_VERSION.to_string());
                    let endpoint = if base.starts_with("https://") {
                        sign_joycode_gateway_url(base, "chat_completions")
                    } else {
                        format!(
                            "{}/api/saas/openai/v2/chat/completions",
                            base.trim_end_matches('/')
                        )
                    };
                    Ok((endpoint, req_body, UpstreamWireApi::ChatCompletions))
                }
            }
        }
    }
}

async fn upstream_request_parts_for_path(
    relay: &crate::settings::RelayProfile,
    request_json: Value,
    request_path: &str,
) -> anyhow::Result<(String, Value, UpstreamWireApi)> {
    if relay.protocol == RelayProtocol::Joycode {
        return upstream_request_parts(relay, request_json);
    }
    let compact = is_responses_compact_proxy_path(request_path);
    if compact && relay.protocol == RelayProtocol::ChatCompletions {
        anyhow::bail!("Chat Completions 协议暂不支持 Responses compact 请求");
    }
    let mut body = match relay.protocol {
        RelayProtocol::Responses => request_json,
        RelayProtocol::ChatCompletions => responses_to_chat_completions(request_json)?,
        RelayProtocol::Joycode => unreachable!("JoyCode requests return before generic routing"),
    };
    if relay.protocol == RelayProtocol::Responses {
        normalize_responses_custom_tool_call_ids(&mut body);
    }

    // Image handling (per-model): send-as-is / strip / VLM analysis
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !model.is_empty() {
        use crate::vision::ImageHandling;
        match crate::vision::image_handling_mode(&model, &relay.model_vlm) {
            ImageHandling::SendAsIs => { /* 不做任何处理 */ }
            ImageHandling::Strip => {
                for key in &["messages", "input"] {
                    if let Some(arr) = body.get_mut(key).and_then(Value::as_array_mut) {
                        crate::vision::strip_images_only(arr);
                    }
                }
            }
            ImageHandling::Vlm => {
                if !relay.vlm_api_key.is_empty()
                    && !relay.vlm_model.is_empty()
                    && !relay.vlm_base_url.is_empty()
                {
                    let vlm_config = crate::vision::VlmConfig {
                        api_key: relay.vlm_api_key.clone(),
                        model: relay.vlm_model.clone(),
                        base_url: relay.vlm_base_url.clone(),
                    };

                    for key in &["messages", "input"] {
                        if let Some(arr) = body.get_mut(key).and_then(Value::as_array_mut) {
                            crate::vision::strip_image_blocks(
                                arr,
                                &vlm_config,
                                &relay.model_windows,
                                &relay.context_window,
                                &model,
                                relay.protocol == crate::settings::RelayProtocol::Responses,
                            )
                            .await;
                        }
                    }
                }
            }
        }
    }

    if guard_inline_image_data_urls(&mut body) {
        let _ = crate::diagnostic_log::append_diagnostic_log(
            "inline_image_data_url_leak",
            json!({ "model": model, "protocol": format!("{:?}", relay.protocol) }),
        );
        debug_assert!(false, "base64 图片泄漏进文本字段，检查协议转换路径");
    }

    let wire_api = match relay.protocol {
        RelayProtocol::Responses => UpstreamWireApi::Responses,
        RelayProtocol::ChatCompletions => UpstreamWireApi::ChatCompletions,
        RelayProtocol::Joycode => unreachable!("JoyCode requests return before generic routing"),
    };
    Ok((
        match relay.protocol {
            RelayProtocol::Responses if compact => responses_compact_url(&relay.base_url),
            RelayProtocol::Responses => responses_url(&relay.base_url),
            RelayProtocol::ChatCompletions => chat_completions_url(&relay.base_url),
            RelayProtocol::Joycode => {
                unreachable!("JoyCode requests return before generic routing")
            }
        },
        body,
        wire_api,
    ))
}

fn upstream_request_builder(
    client: reqwest::Client,
    endpoint: &str,
    api_key: &str,
    protocol: RelayProtocol,
    relay: &crate::settings::RelayProfile,
    is_stream: bool,
    upstream_body: &Value,
) -> reqwest::RequestBuilder {
    let mut builder = client.post(endpoint);
    if protocol == RelayProtocol::Joycode {
        let credentials = get_latest_joycode_credentials(api_key);
        builder = builder
            .header("ptKey", &credentials.pt_key)
            .header("loginType", &credentials.login_type)
            .header("x-ms-client-request-id", uuid::Uuid::new_v4().to_string())
            .header("client", "JoyCodeIDE")
            .header("clientVersion", JOYCODE_CLIENT_VERSION)
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/json; charset=UTF-8",
            );
    } else {
        builder = with_relay_auth(
            builder.header(reqwest::header::CONTENT_TYPE, "application/json"),
            relay,
        );
    }
    if is_stream && protocol != RelayProtocol::Joycode {
        builder = builder
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .header(reqwest::header::CACHE_CONTROL, "no-cache");
    }
    builder.json(upstream_body)
}

fn validate_upstream(relay: &crate::settings::RelayProfile) -> anyhow::Result<()> {
    let resolved_base_url = crate::relay_config::relay_profile_base_url(relay);
    let resolved_api_key = crate::relay_config::relay_profile_api_key(relay);
    if relay.protocol != RelayProtocol::Joycode && resolved_base_url.trim().is_empty() {
        anyhow::bail!("上游 Base URL 不能为空");
    }
    if resolved_api_key.trim().is_empty() && !relay.uses_no_auth() {
        anyhow::bail!("上游 Key 不能为空");
    }
    Ok(())
}

fn with_relay_auth(
    request: reqwest::RequestBuilder,
    relay: &crate::settings::RelayProfile,
) -> reqwest::RequestBuilder {
    if relay.uses_no_auth() {
        request
    } else {
        request.bearer_auth(relay.api_key.trim())
    }
}

fn conversation_id_from_responses_request(body: &Value) -> Option<String> {
    if let Some(conversation_id) = stable_conversation_id_from_responses_request(body) {
        return Some(conversation_id);
    }
    if let Some(value) = body.get("previous_response_id").and_then(Value::as_str) {
        let value = value.trim();
        if !value.is_empty() {
            return Some(value.to_string());
        }
    }
    None
}

fn effective_user_agent(configured_user_agent: &str, original_user_agent: Option<&str>) -> String {
    let configured_user_agent = configured_user_agent.trim();
    if !configured_user_agent.is_empty() {
        return configured_user_agent.to_string();
    }
    original_user_agent
        .map(str::trim)
        .filter(|user_agent| !user_agent.is_empty())
        .unwrap_or("")
        .to_string()
}

pub async fn handle_responses_proxy_request(body: &str) -> anyhow::Result<ProxyHttpResponse> {
    let request_json: Value = serde_json::from_str(body)?;
    let mut upstream = open_responses_proxy_request(body, None).await?;
    let status_code = upstream.status_code;
    let upstream_content_type = upstream.content_type.clone();
    let is_stream = upstream.is_stream;
    let wire_api = upstream.wire_api;
    let joycode_session_context = upstream.joycode_session_context.clone();
    let upstream_body = upstream.bytes().await?;

    if !(200..300).contains(&status_code) {
        let error =
            responses_error_from_upstream(status_code, &upstream_content_type, &upstream_body);
        return Ok(ProxyHttpResponse {
            status: http_status_line(status_code),
            content_type: "application/json; charset=utf-8".to_string(),
            body: serde_json::to_vec(&error)?,
        });
    }

    if wire_api == UpstreamWireApi::Responses {
        return Ok(ProxyHttpResponse {
            status: "200 OK".to_string(),
            content_type: if upstream_content_type.is_empty() {
                "application/json; charset=utf-8".to_string()
            } else {
                upstream_content_type
            },
            body: upstream_body.to_vec(),
        });
    }

    if wire_api == UpstreamWireApi::JoycodeResponses {
        let body = if is_stream {
            let mut normalizer =
                JoycodeResponsesSseNormalizer::with_session_context(joycode_session_context);
            let mut normalized = normalizer.push_bytes(&upstream_body);
            normalized.extend(normalizer.finish());
            normalized
        } else {
            record_joycode_non_stream_response(joycode_session_context.as_ref(), &upstream_body);
            upstream_body
        };
        return Ok(ProxyHttpResponse {
            status: "200 OK".to_string(),
            content_type: if is_stream {
                "text/event-stream; charset=utf-8".to_string()
            } else if upstream_content_type.is_empty() {
                "application/json; charset=utf-8".to_string()
            } else {
                upstream_content_type
            },
            body,
        });
    }

    if is_stream {
        let text = String::from_utf8_lossy(&upstream_body);
        let openai_text = if wire_api == UpstreamWireApi::JoycodeAnthropic {
            let mut translator = AnthropicToOpenAiSseTranslator::default();
            let openai_bytes = translator.push_bytes(text.as_bytes());
            String::from_utf8_lossy(&openai_bytes).into_owned()
        } else {
            text.into_owned()
        };
        return Ok(ProxyHttpResponse {
            status: "200 OK".to_string(),
            content_type: "text/event-stream; charset=utf-8".to_string(),
            body: chat_sse_to_responses_sse_with_request(&openai_text, &request_json).into_bytes(),
        });
    }

    let raw_json: Value = serde_json::from_slice(&upstream_body)?;
    let chat_json = if wire_api == UpstreamWireApi::JoycodeAnthropic {
        anthropic_to_openai_response(raw_json)
    } else {
        raw_json
    };
    let response_json = chat_completion_to_response_with_request(chat_json, &request_json)?;
    Ok(ProxyHttpResponse {
        status: "200 OK".to_string(),
        content_type: "application/json; charset=utf-8".to_string(),
        body: serde_json::to_vec(&response_json)?,
    })
}

pub fn chat_completions_url_for_relay(relay: &crate::settings::RelayProfile) -> String {
    let resolved_base_url = crate::relay_config::relay_profile_base_url(relay);
    if relay.protocol == RelayProtocol::Joycode {
        let base = if resolved_base_url.trim().is_empty() {
            "http://joycode-api-saas.jd.com"
        } else {
            resolved_base_url.trim()
        };
        if base.starts_with("https://") {
            sign_joycode_gateway_url(base, "chat_completions")
        } else {
            format!(
                "{}/api/saas/openai/v2/chat/completions",
                base.trim_end_matches('/')
            )
        }
    } else {
        chat_completions_url(&resolved_base_url)
    }
}

pub fn chat_completions_url(base_url: &str) -> String {
    let skip_version_prefix = base_url.trim().ends_with('#');
    let base = base_url.trim().trim_end_matches('#').trim_end_matches('/');
    if base.to_ascii_lowercase().ends_with("/chat/completions") {
        return base.to_string();
    }
    let origin_only = base
        .split_once("://")
        .map_or(!base.contains('/'), |(_, rest)| !rest.contains('/'));
    let mut url = if skip_version_prefix || has_version_suffix(base) || !origin_only {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    };
    while url.contains("/v1/v1") {
        url = url.replace("/v1/v1", "/v1");
    }
    url
}

pub fn responses_url(base_url: &str) -> String {
    let skip_version_prefix = base_url.trim().ends_with('#');
    let base = base_url.trim().trim_end_matches('#').trim_end_matches('/');
    if base.to_ascii_lowercase().ends_with("/responses") {
        return base.to_string();
    }
    let origin_only = base
        .split_once("://")
        .map_or(!base.contains('/'), |(_, rest)| !rest.contains('/'));
    let mut url = if skip_version_prefix || has_version_suffix(base) || !origin_only {
        format!("{base}/responses")
    } else {
        format!("{base}/v1/responses")
    };
    while url.contains("/v1/v1") {
        url = url.replace("/v1/v1", "/v1");
    }
    url
}

pub fn responses_compact_url(base_url: &str) -> String {
    let base = base_url.trim().trim_end_matches('#').trim_end_matches('/');
    if base.to_ascii_lowercase().ends_with("/responses/compact") {
        return base.to_string();
    }
    format!("{}/compact", responses_url(base_url).trim_end_matches('/'))
}

pub fn audio_transcriptions_url(base_url: &str) -> String {
    let skip_version_prefix = base_url.trim().ends_with('#');
    let base = base_url.trim().trim_end_matches('#').trim_end_matches('/');
    if base.to_ascii_lowercase().ends_with("/audio/transcriptions") {
        return base.to_string();
    }
    let origin_only = base
        .split_once("://")
        .map_or(!base.contains('/'), |(_, rest)| !rest.contains('/'));
    let mut url = if skip_version_prefix || has_version_suffix(base) || !origin_only {
        format!("{base}/audio/transcriptions")
    } else {
        format!("{base}/v1/audio/transcriptions")
    };
    while url.contains("/v1/v1") {
        url = url.replace("/v1/v1", "/v1");
    }
    url
}

pub fn models_url(base_url: &str) -> String {
    let skip_version_prefix = base_url.trim().ends_with('#');
    let mut base = base_url
        .trim()
        .trim_end_matches('#')
        .trim_end_matches('/')
        .to_string();
    if base.to_ascii_lowercase().ends_with("/chat/completions") {
        base.truncate(base.len() - "/chat/completions".len());
    }
    if base.to_ascii_lowercase().ends_with("/models") {
        return base;
    }
    let origin_only = base
        .split_once("://")
        .map_or(!base.contains('/'), |(_, rest)| !rest.contains('/'));
    let mut url = if skip_version_prefix || has_version_suffix(&base) || !origin_only {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };
    while url.contains("/v1/v1") {
        url = url.replace("/v1/v1", "/v1");
    }
    url
}

pub(crate) fn has_version_suffix(base_url: &str) -> bool {
    let segment = base_url.rsplit('/').next().unwrap_or(base_url);
    let Some(rest) = segment.strip_prefix('v') else {
        return false;
    };
    rest.chars().next().is_some_and(|ch| ch.is_ascii_digit())
}

pub fn chat_sse_to_responses_sse(input: &str) -> String {
    let mut converter = ChatSseToResponsesConverter::default();
    let mut output = converter.push_bytes(input.as_bytes());
    output.extend(converter.finish());
    String::from_utf8(output).unwrap_or_default()
}

pub fn chat_sse_to_responses_sse_with_request(input: &str, original_request: &Value) -> String {
    let mut converter = ChatSseToResponsesConverter::with_request(original_request);
    let mut output = converter.push_bytes(input.as_bytes());
    output.extend(converter.finish());
    String::from_utf8(output).unwrap_or_default()
}

pub fn response_id_from_chat_id(id: Option<&str>) -> String {
    let id = id.unwrap_or("compat");
    if id.starts_with("resp_") {
        id.to_string()
    } else {
        format!("resp_{id}")
    }
}

fn push_sse(output: &mut String, event: &str, data: Value) {
    output.push_str("event: ");
    output.push_str(event);
    output.push_str("\ndata: ");
    output.push_str(&serde_json::to_string(&data).unwrap_or_default());
    output.push_str("\n\n");
}

#[derive(Debug, Default)]
struct TextItemState {
    output_index: Option<u32>,
    item_id: String,
    text: String,
    added: bool,
    done: bool,
}

#[derive(Debug, Default)]
struct ReasoningItemState {
    output_index: Option<u32>,
    item_id: String,
    text: String,
    added: bool,
    done: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum InlineThinkMode {
    #[default]
    Detecting,
    Reasoning,
    Text,
}

#[derive(Debug, Default)]
struct InlineThinkState {
    mode: InlineThinkMode,
    buffer: String,
}

#[derive(Debug, Default)]
struct ToolCallState {
    output_index: Option<u32>,
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    added: bool,
    done: bool,
}

#[derive(Debug)]
struct ChatSseState {
    response_started: bool,
    completed: bool,
    response_id: String,
    model: String,
    created_at: u64,
    next_output_index: u32,
    text: TextItemState,
    reasoning: ReasoningItemState,
    inline_think: InlineThinkState,
    tools: BTreeMap<usize, ToolCallState>,
    output_items: Vec<(u32, Value)>,
    latest_usage: Option<Value>,
    finish_reason: Option<String>,
    tool_context: CodexToolContext,
    original_request: Option<Value>,
    conversation_id: String,
}

impl Default for ChatSseState {
    fn default() -> Self {
        Self {
            response_started: false,
            completed: false,
            response_id: "resp_compat".to_string(),
            model: String::new(),
            created_at: 0,
            next_output_index: 0,
            text: TextItemState::default(),
            reasoning: ReasoningItemState::default(),
            inline_think: InlineThinkState::default(),
            tools: BTreeMap::new(),
            output_items: Vec::new(),
            latest_usage: None,
            finish_reason: None,
            tool_context: CodexToolContext::default(),
            original_request: None,
            conversation_id: String::new(),
        }
    }
}

impl ChatSseState {
    fn with_request(original_request: &Value) -> Self {
        let model = original_request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let conversation_id =
            conversation_id_from_responses_request(original_request).unwrap_or_default();
        Self {
            tool_context: build_codex_tool_context(original_request.get("tools")),
            original_request: Some(original_request.clone()),
            model,
            conversation_id,
            ..Self::default()
        }
    }

    fn handle_chat_chunk_into(&mut self, chunk: &Value, output: &mut String) {
        if let Some(id) = chunk.get("id").and_then(Value::as_str) {
            self.response_id = response_id_from_chat_id(Some(id));
        }
        if let Some(model) = chunk.get("model").and_then(Value::as_str) {
            if !model.is_empty() {
                self.model = model.to_string();
            }
        }
        if let Some(created) = chunk.get("created").and_then(Value::as_u64) {
            self.created_at = created;
        }
        self.ensure_response_started_into(output);

        if let Some(usage) = chunk.get("usage").filter(|value| !value.is_null()) {
            self.latest_usage = Some(chat_usage_to_responses_usage(Some(usage)));
            if let (Some(prompt), Some(completion), Some(total)) = (
                usage.get("prompt_tokens").and_then(Value::as_u64),
                usage.get("completion_tokens").and_then(Value::as_u64),
                usage.get("total_tokens").and_then(Value::as_u64),
            ) {
                set_latest_usage(LatestUsageInfo {
                    model: self.model.clone(),
                    prompt_tokens: prompt as u32,
                    completion_tokens: completion as u32,
                    total_tokens: total as u32,
                    conversation_id: self.conversation_id.clone(),
                });
            }
        }

        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
        else {
            return;
        };

        if let Some(delta) = choice.get("delta") {
            if let Some(reasoning) = chat_delta_reasoning_text(delta) {
                self.push_reasoning_delta_into(&reasoning, output);
            }

            if let Some(content) = delta.get("content").and_then(Value::as_str) {
                if !content.is_empty() {
                    self.push_content_delta_into(content, output);
                }
            }

            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                self.flush_inline_think_at_boundary_into(output);
                self.finalize_reasoning_into(output);
                for tool_call in tool_calls {
                    self.push_tool_call_delta_into(tool_call, output);
                }
            }
        }

        if let Some(finish_reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(finish_reason.to_string());
        }
    }

    fn push_content_delta_into(&mut self, delta: &str, output: &mut String) {
        match self.inline_think.mode {
            InlineThinkMode::Text => {
                self.finalize_reasoning_into(output);
                self.push_text_delta_into(delta, output);
            }
            InlineThinkMode::Detecting => {
                self.inline_think.buffer.push_str(delta);
                match leading_think_prefix_decision(&self.inline_think.buffer) {
                    ThinkPrefixDecision::NeedMore => {}
                    ThinkPrefixDecision::Reasoning => {
                        self.inline_think.mode = InlineThinkMode::Reasoning;
                        if let Some(stripped) =
                            strip_leading_think_open_tag(&self.inline_think.buffer)
                        {
                            self.inline_think.buffer = stripped;
                        }
                        self.process_inline_reasoning_buffer_into(output);
                    }
                    ThinkPrefixDecision::Text => {
                        self.inline_think.mode = InlineThinkMode::Text;
                        let text = std::mem::take(&mut self.inline_think.buffer);
                        self.finalize_reasoning_into(output);
                        self.push_text_delta_into(&text, output);
                    }
                }
            }
            InlineThinkMode::Reasoning => {
                self.inline_think.buffer.push_str(delta);
                self.process_inline_reasoning_buffer_into(output);
            }
        }
    }

    fn process_inline_reasoning_buffer_into(&mut self, output: &mut String) {
        if self.inline_think.buffer.contains(THINK_CLOSE_TAG) {
            if let Some(index) = self.inline_think.buffer.find(THINK_CLOSE_TAG) {
                let reasoning = self.inline_think.buffer[..index].to_string();
                let answer = self.inline_think.buffer[index + THINK_CLOSE_TAG.len()..].to_string();

                if !reasoning.is_empty() {
                    self.push_reasoning_delta_into(&reasoning, output);
                }
                self.finalize_reasoning_into(output);

                let answer_clean = strip_think_answer_separator(&answer).to_string();
                if !answer_clean.is_empty() {
                    self.push_text_delta_into(&answer_clean, output);
                }

                self.inline_think.buffer.clear();
                self.inline_think.mode = InlineThinkMode::Text;
            }
        } else {
            let send_len = find_safe_split_index(&self.inline_think.buffer, 8);
            if send_len > 0 {
                let reasoning = self.inline_think.buffer[..send_len].to_string();
                if !reasoning.is_empty() {
                    self.push_reasoning_delta_into(&reasoning, output);
                }
                self.inline_think.buffer.drain(..send_len);
            }
        }
    }

    fn flush_inline_think_at_boundary_into(&mut self, output: &mut String) {
        match self.inline_think.mode {
            InlineThinkMode::Text => {}
            InlineThinkMode::Detecting => {
                self.inline_think.mode = InlineThinkMode::Text;
                let text = std::mem::take(&mut self.inline_think.buffer);
                if !text.is_empty() {
                    self.finalize_reasoning_into(output);
                    self.push_text_delta_into(&text, output);
                }
            }
            InlineThinkMode::Reasoning => {
                let buffered = std::mem::take(&mut self.inline_think.buffer);
                self.inline_think.mode = InlineThinkMode::Text;

                if buffered.contains(THINK_CLOSE_TAG) {
                    if let Some(index) = buffered.find(THINK_CLOSE_TAG) {
                        let reasoning = buffered[..index].to_string();
                        let answer = buffered[index + THINK_CLOSE_TAG.len()..].to_string();

                        if !reasoning.is_empty() {
                            self.push_reasoning_delta_into(&reasoning, output);
                        }
                        self.finalize_reasoning_into(output);

                        let answer_clean = strip_think_answer_separator(&answer).to_string();
                        if !answer_clean.is_empty() {
                            self.push_text_delta_into(&answer_clean, output);
                        }
                        return;
                    }
                }

                let reasoning = strip_leading_think_open_tag(&buffered).unwrap_or(buffered);
                if !reasoning.is_empty() {
                    self.push_reasoning_delta_into(&reasoning, output);
                    self.finalize_reasoning_into(output);
                }
            }
        }
    }

    fn ensure_response_started_into(&mut self, output: &mut String) {
        if self.response_started {
            return;
        }
        self.response_started = true;
        push_sse(
            output,
            "response.created",
            json!({
                "type": "response.created",
                "response": self.base_response("in_progress", Vec::new())
            }),
        );
        push_sse(
            output,
            "response.in_progress",
            json!({
                "type": "response.in_progress",
                "response": self.base_response("in_progress", Vec::new())
            }),
        );
    }

    fn push_reasoning_delta_into(&mut self, delta: &str, output: &mut String) {
        if !self.reasoning.added {
            let output_index = self.next_output_index();
            let item_id = format!("rs_{}", self.response_id);
            self.reasoning.output_index = Some(output_index);
            self.reasoning.item_id = item_id.clone();
            self.reasoning.added = true;

            push_sse(
                output,
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "reasoning_content": "",
                        "summary": []
                    }
                }),
            );
            push_sse(
                output,
                "response.reasoning_summary_part.added",
                json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": self.reasoning.item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" }
                }),
            );
        }

        self.reasoning.text.push_str(delta);
        let output_index = self.reasoning.output_index.unwrap_or(0);
        push_sse(
            output,
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": self.reasoning.item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": delta
            }),
        );
    }

    fn push_text_delta_into(&mut self, delta: &str, output: &mut String) {
        if !self.text.added {
            let output_index = self.next_output_index();
            let item_id = format!("{}_msg", self.response_id);
            self.text.output_index = Some(output_index);
            self.text.item_id = item_id.clone();
            self.text.added = true;
            push_sse(
                output,
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                }),
            );
            push_sse(
                output,
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": self.text.item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] }
                }),
            );
        }

        self.text.text.push_str(delta);
        let output_index = self.text.output_index.unwrap_or(0);
        push_sse(
            output,
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": self.text.item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta
            }),
        );
    }

    fn push_tool_call_delta_into(&mut self, tool_call: &Value, output: &mut String) {
        let chat_index = tool_call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        let id_delta = tool_call
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let function = tool_call.get("function").unwrap_or(&Value::Null);
        let name_delta = function
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        let args_delta = function
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let mut should_add = false;
        let mut output_index = None;
        let mut item_id = String::new();
        let mut pending_arguments = String::new();

        {
            let state = self.tools.entry(chat_index).or_default();
            if let Some(id) = id_delta {
                state.call_id = id;
            }
            if let Some(name) = name_delta {
                if !name.is_empty() {
                    state.name = name;
                }
            }
            if !args_delta.is_empty() {
                state.arguments.push_str(&args_delta);
            }

            // Custom tool output items must use the `ctc_` ID namespace. Some
            // Chat Completions providers send the call ID before the function
            // name, so wait for the name when the request includes custom tools
            // instead of emitting a provisional `function_call` with an `fc_`
            // ID that cannot later be replayed as a `custom_tool_call`.
            let waiting_for_custom_tool_name =
                self.tool_context.has_custom_tools && state.name.is_empty();
            if !state.added
                && (!state.call_id.is_empty() || !state.name.is_empty())
                && !waiting_for_custom_tool_name
            {
                should_add = true;
                pending_arguments = state.arguments.clone();
            } else if state.added {
                output_index = state.output_index;
                item_id = state.item_id.clone();
            }
        }

        if should_add {
            let assigned = self.next_output_index();
            let state = self.tools.get_mut(&chat_index).expect("tool state exists");
            state.added = true;
            if state.call_id.is_empty() {
                state.call_id = format!("call_{chat_index}");
            }
            if state.name.is_empty() {
                state.name = "unknown_tool".to_string();
            }
            state.output_index = Some(assigned);
            state.item_id = tool_call_item_id(&state.call_id, &state.name, &self.tool_context);
            let added_item = tool_call_added_item(state, assigned, &self.tool_context);
            push_sse(output, "response.output_item.added", added_item);
            if !pending_arguments.is_empty() {
                push_tool_call_delta_sse(
                    output,
                    state,
                    assigned,
                    &pending_arguments,
                    &self.tool_context,
                );
            }
        } else if !args_delta.is_empty() {
            if let Some(output_index) = output_index {
                let state = ToolCallState {
                    output_index: Some(output_index),
                    item_id,
                    name: self
                        .tools
                        .get(&chat_index)
                        .map(|state| state.name.clone())
                        .unwrap_or_default(),
                    call_id: self
                        .tools
                        .get(&chat_index)
                        .map(|state| state.call_id.clone())
                        .unwrap_or_default(),
                    ..ToolCallState::default()
                };
                push_tool_call_delta_sse(
                    output,
                    &state,
                    output_index,
                    &args_delta,
                    &self.tool_context,
                );
            }
        }
    }

    fn finalize_into(&mut self, output: &mut String) {
        if self.completed {
            return;
        }
        self.ensure_response_started_into(output);
        self.flush_inline_think_at_boundary_into(output);
        self.finalize_reasoning_into(output);
        self.finalize_text_into(output);
        self.finalize_tools_into(output);

        let status = response_status(self.finish_reason.as_deref());
        let mut response = self.base_response(status, self.completed_output_items());
        if status == "incomplete" {
            response["incomplete_details"] = json!({ "reason": "max_output_tokens" });
        }
        copy_response_request_fields(&mut response, self.original_request.as_ref());
        push_sse(
            output,
            "response.completed",
            json!({
                "type": "response.completed",
                "response": response
            }),
        );
        output.push_str("data: [DONE]\n\n");
        self.completed = true;
    }

    fn finalize_reasoning_into(&mut self, output: &mut String) {
        if !self.reasoning.added || self.reasoning.done {
            return;
        }
        let output_index = self.reasoning.output_index.unwrap_or(0);
        let item = json!({
            "id": self.reasoning.item_id,
            "type": "reasoning",
            "reasoning_content": self.reasoning.text,
            "summary": [{ "type": "summary_text", "text": self.reasoning.text }]
        });
        self.output_items.push((output_index, item.clone()));
        self.reasoning.done = true;
        push_sse(
            output,
            "response.reasoning_summary_text.done",
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": self.reasoning.item_id,
                "output_index": output_index,
                "summary_index": 0,
                "text": self.reasoning.text
            }),
        );
        push_sse(
            output,
            "response.reasoning_summary_part.done",
            json!({
                "type": "response.reasoning_summary_part.done",
                "item_id": self.reasoning.item_id,
                "output_index": output_index,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": self.reasoning.text }
            }),
        );
        push_sse(
            output,
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item
            }),
        );
    }

    fn finalize_text_into(&mut self, output: &mut String) {
        if !self.text.added || self.text.done {
            return;
        }
        let output_index = self.text.output_index.unwrap_or(0);
        let item = json!({
            "id": self.text.item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": self.text.text, "annotations": [] }]
        });
        self.output_items.push((output_index, item.clone()));
        self.text.done = true;
        push_sse(
            output,
            "response.output_text.done",
            json!({
                "type": "response.output_text.done",
                "item_id": self.text.item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": self.text.text
            }),
        );
        push_sse(
            output,
            "response.content_part.done",
            json!({
                "type": "response.content_part.done",
                "item_id": self.text.item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": { "type": "output_text", "text": self.text.text, "annotations": [] }
            }),
        );
        push_sse(
            output,
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item
            }),
        );
    }

    fn finalize_tools_into(&mut self, output: &mut String) {
        let keys: Vec<usize> = self.tools.keys().copied().collect();
        for key in keys {
            if self.tools.get(&key).map(|state| state.done).unwrap_or(true) {
                continue;
            }
            if self
                .tools
                .get(&key)
                .map(|state| !state.added && !state.done)
                .unwrap_or(false)
            {
                let assigned = self.next_output_index();
                let state = self.tools.get_mut(&key).expect("tool state exists");
                state.added = true;
                if state.call_id.is_empty() {
                    state.call_id = format!("call_{key}");
                }
                if state.name.is_empty() {
                    state.name = "unknown_tool".to_string();
                }
                state.output_index = Some(assigned);
                state.item_id = tool_call_item_id(&state.call_id, &state.name, &self.tool_context);
                let added_item = tool_call_added_item(state, assigned, &self.tool_context);
                push_sse(output, "response.output_item.added", added_item);
            }

            let state = self.tools.get_mut(&key).expect("tool state exists");
            let output_index = state.output_index.unwrap_or(0);
            let item = tool_call_done_item(state, &self.tool_context);
            state.done = true;
            self.output_items.push((output_index, item.clone()));
            push_tool_call_done_sse(output, state, output_index, &self.tool_context);
            push_sse(
                output,
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": item
                }),
            );
        }
    }

    fn failed_into(&mut self, output: &mut String, message: String, error_type: Option<String>) {
        self.completed = true;
        let mut error = json!({ "message": message });
        if let Some(error_type) = error_type.filter(|value| !value.is_empty()) {
            error["type"] = json!(error_type);
        }
        let mut response = self.base_response("failed", self.completed_output_items());
        response["error"] = error;
        push_sse(
            output,
            "response.failed",
            json!({
                "type": "response.failed",
                "response": response
            }),
        );
    }

    fn completed_output_items(&self) -> Vec<Value> {
        let mut output_items = self.output_items.clone();
        output_items.sort_by_key(|(output_index, _)| *output_index);
        output_items.into_iter().map(|(_, item)| item).collect()
    }

    fn base_response(&self, status: &str, output: Vec<Value>) -> Value {
        json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.model,
            "output": output,
            "usage": self.latest_usage.clone().unwrap_or_else(default_responses_usage)
        })
    }

    fn next_output_index(&mut self) -> u32 {
        let index = self.next_output_index;
        self.next_output_index += 1;
        index
    }
}

fn take_sse_block(buffer: &mut String) -> Option<String> {
    let lf = buffer.find("\n\n").map(|index| (index, 2));
    let crlf = buffer.find("\r\n\r\n").map(|index| (index, 4));
    let (index, delimiter_len) = match (lf, crlf) {
        (Some(left), Some(right)) => {
            if left.0 <= right.0 {
                left
            } else {
                right
            }
        }
        (Some(value), None) | (None, Some(value)) => value,
        (None, None) => return None,
    };
    let block = buffer[..index].to_string();
    buffer.drain(..index + delimiter_len);
    Some(block)
}

fn append_utf8_safe(buffer: &mut String, remainder: &mut Vec<u8>, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let mut combined = Vec::new();
    if !remainder.is_empty() {
        combined.extend_from_slice(remainder);
        remainder.clear();
    }
    combined.extend_from_slice(bytes);

    match std::str::from_utf8(&combined) {
        Ok(text) => buffer.push_str(text),
        Err(error) => {
            let valid = error.valid_up_to();
            if valid > 0 {
                buffer.push_str(std::str::from_utf8(&combined[..valid]).unwrap_or_default());
            }
            if error.error_len().is_none() {
                remainder.extend_from_slice(&combined[valid..]);
            } else {
                buffer.push_str(&String::from_utf8_lossy(&combined[valid..]));
            }
        }
    }
}

fn strip_sse_field<'a>(line: &'a str, field: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(field)?.strip_prefix(':')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

fn chat_delta_reasoning_text(delta: &Value) -> Option<String> {
    extract_reasoning_field_text(delta)
}

enum ThinkPrefixDecision {
    NeedMore,
    Reasoning,
    Text,
}

fn leading_think_prefix_decision(buffer: &str) -> ThinkPrefixDecision {
    let trimmed = buffer.trim_start();
    if trimmed.is_empty() {
        return ThinkPrefixDecision::NeedMore;
    }
    if trimmed.starts_with(THINK_OPEN_TAG) {
        return ThinkPrefixDecision::Reasoning;
    }
    if THINK_OPEN_TAG.starts_with(trimmed) {
        return ThinkPrefixDecision::NeedMore;
    }
    ThinkPrefixDecision::Text
}

fn find_safe_split_index(s: &str, min_keep_bytes: usize) -> usize {
    if s.len() <= min_keep_bytes {
        return 0;
    }
    let mut split = s.len() - min_keep_bytes;
    while split > 0 && !s.is_char_boundary(split) {
        split -= 1;
    }
    split
}

fn extract_chat_sse_error(value: &Value) -> (String, Option<String>) {
    let error = value.get("error").unwrap_or(value);
    let message = error
        .as_str()
        .map(ToString::to_string)
        .or_else(|| {
            error
                .get("message")
                .or_else(|| error.get("detail"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .unwrap_or_else(|| error.to_string());
    let error_type = error
        .get("type")
        .or_else(|| error.get("code"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    (message, error_type)
}

fn http_status_line(status: u16) -> String {
    match status {
        200 => "200 OK".to_string(),
        400 => "400 Bad Request".to_string(),
        401 => "401 Unauthorized".to_string(),
        403 => "403 Forbidden".to_string(),
        404 => "404 Not Found".to_string(),
        429 => "429 Too Many Requests".to_string(),
        500 => "500 Internal Server Error".to_string(),
        502 => "502 Bad Gateway".to_string(),
        503 => "503 Service Unavailable".to_string(),
        _ => format!("{status} Upstream"),
    }
}

pub fn responses_error_from_upstream(status_code: u16, content_type: &str, body: &[u8]) -> Value {
    let (message, error_type, code, param) = upstream_error_parts(status_code, content_type, body);
    let mut error = json!({
        "message": message,
        "type": error_type.unwrap_or_else(|| "upstream_error".to_string()),
    });
    if let Some(code) = code {
        error["code"] = json!(code);
    }
    if let Some(param) = param {
        error["param"] = json!(param);
    }
    json!({ "error": error })
}

fn upstream_error_parts(
    status_code: u16,
    content_type: &str,
    body: &[u8],
) -> (String, Option<String>, Option<String>, Option<String>) {
    if content_type.to_ascii_lowercase().contains("json") {
        if let Ok(value) = serde_json::from_slice::<Value>(body) {
            let error = value.get("error").unwrap_or(&value);
            let message = error
                .get("message")
                .or_else(|| error.get("detail"))
                .or_else(|| error.get("error"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| truncate_error_preview(&value.to_string()));
            let error_type = error
                .get("type")
                .or_else(|| error.get("error_type"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let code = error.get("code").and_then(|value| {
                value
                    .as_str()
                    .map(ToString::to_string)
                    .or_else(|| value.as_i64().map(|number| number.to_string()))
            });
            let param = error
                .get("param")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            return (message, error_type, code, param);
        }
    }

    let preview = truncate_error_preview(&String::from_utf8_lossy(body));
    let message = if preview.trim().is_empty() {
        format!("Upstream returned HTTP {status_code}")
    } else {
        preview
    };
    (message, None, Some(status_code.to_string()), None)
}

fn truncate_error_preview(input: &str) -> String {
    input.chars().take(ERROR_BODY_PREVIEW_LIMIT).collect()
}

fn normalize_responses_custom_tool_call_ids(body: &mut Value) {
    let Some(input) = body.get_mut("input") else {
        return;
    };
    match input {
        Value::Array(items) => {
            for item in items {
                normalize_custom_tool_call_item_id(item);
            }
        }
        Value::Object(_) => normalize_custom_tool_call_item_id(input),
        _ => {}
    }
}

fn normalize_custom_tool_call_item_id(item: &mut Value) {
    if item.get("type").and_then(Value::as_str) != Some("custom_tool_call") {
        return;
    }
    let Some(id) = item.get("id").and_then(Value::as_str) else {
        return;
    };
    if id.starts_with("ctc_") {
        return;
    }
    let suffix = id
        .strip_prefix("fc_")
        .or_else(|| id.strip_prefix("item_"))
        .unwrap_or(id);
    item["id"] = json!(format!("ctc_{suffix}"));
}

fn append_responses_input(input: &Value, messages: &mut Vec<Value>) {
    match input {
        Value::String(text) => messages.push(json!({ "role": "user", "content": text })),
        Value::Array(items) => {
            let mut pending_tool_calls = Vec::new();
            let mut pending_reasoning = Vec::new();
            let mut seen_tool_call_ids = BTreeSet::new();
            for item in items {
                append_responses_item(
                    item,
                    messages,
                    &mut pending_tool_calls,
                    &mut pending_reasoning,
                    &mut seen_tool_call_ids,
                );
            }
            flush_tool_calls(messages, &mut pending_tool_calls, &mut pending_reasoning);
            flush_reasoning(messages, &mut pending_reasoning);
        }
        Value::Object(_) => {
            let mut pending_tool_calls = Vec::new();
            let mut pending_reasoning = Vec::new();
            let mut seen_tool_call_ids = BTreeSet::new();
            append_responses_item(
                input,
                messages,
                &mut pending_tool_calls,
                &mut pending_reasoning,
                &mut seen_tool_call_ids,
            );
            flush_tool_calls(messages, &mut pending_tool_calls, &mut pending_reasoning);
            flush_reasoning(messages, &mut pending_reasoning);
        }
        _ => {}
    }
}

fn append_responses_item(
    item: &Value,
    messages: &mut Vec<Value>,
    pending_tool_calls: &mut Vec<Value>,
    pending_reasoning: &mut Vec<String>,
    seen_tool_call_ids: &mut BTreeSet<String>,
) {
    match item.get("type").and_then(Value::as_str) {
        Some("function_call") => {
            let name = responses_history_function_name(item);
            if name.is_empty() {
                return;
            }
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if call_id.is_empty() {
                return;
            }
            seen_tool_call_ids.insert(call_id.to_string());
            pending_tool_calls.push(json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": responses_arguments_to_chat(item.get("arguments").unwrap_or(&json!({})))
                }
            }));
        }
        Some("function_call_output") => {
            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            if call_id.is_empty() {
                return;
            }
            if !seen_tool_call_ids.contains(call_id) {
                flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
                flush_reasoning(messages, pending_reasoning);
                messages.push(orphan_tool_output_message(
                    call_id,
                    item.get("output").unwrap_or(&Value::Null),
                ));
                return;
            }
            flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_output_content(item.get("output").unwrap_or(&Value::Null))
            }));
        }
        Some("custom_tool_call") => {
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            let input = item
                .get("input")
                .or_else(|| item.get("arguments"))
                .unwrap_or(&Value::Null);
            let (name, arguments) = build_custom_tool_call_history(name, input);
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if call_id.is_empty() {
                return;
            }
            seen_tool_call_ids.insert(call_id.to_string());
            pending_tool_calls.push(json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments
                }
            }));
        }
        Some("custom_tool_call_output") => {
            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            if call_id.is_empty() {
                return;
            }
            if !seen_tool_call_ids.contains(call_id) {
                flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
                flush_reasoning(messages, pending_reasoning);
                messages.push(orphan_tool_output_message(
                    call_id,
                    item.get("output").unwrap_or(&Value::Null),
                ));
                return;
            }
            flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_output_content(item.get("output").unwrap_or(&Value::Null))
            }));
        }
        Some("tool_call") => {
            if let Some(tool_use) = item.get("tool_use") {
                let call_id = tool_use
                    .get("id")
                    .or_else(|| item.get("call_id"))
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if call_id.is_empty() {
                    return;
                }
                seen_tool_call_ids.insert(call_id.to_string());
                pending_tool_calls.push(json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_use.get("name").and_then(Value::as_str).unwrap_or(""),
                        "arguments": responses_arguments_to_chat(tool_use.get("input").unwrap_or(&json!({})))
                    }
                }));
            }
        }
        Some("tool_result") => {
            flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
            let content = item.get("content").unwrap_or(&Value::Null);
            let call_id = content
                .get("tool_use_id")
                .or_else(|| item.get("tool_call_id"))
                .or_else(|| item.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if call_id.is_empty() {
                return;
            }
            let output = content.get("content").unwrap_or(content);
            if !seen_tool_call_ids.contains(call_id) {
                flush_reasoning(messages, pending_reasoning);
                messages.push(orphan_tool_output_message(call_id, output));
                return;
            }
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_output_content(output)
            }));
        }
        Some("reasoning") => {
            if let Some(text) = responses_reasoning_text(item) {
                if !text.is_empty() {
                    pending_reasoning.push(text);
                }
            }
        }
        _ => {
            flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
            if let Some(content) = item.get("content") {
                let role = responses_role_to_chat_role(item.get("role").and_then(Value::as_str));
                if content.is_null() && role != "assistant" {
                    return;
                }
                let mut message = json!({
                    "role": role,
                    "content": responses_content_to_chat_content(role, content)
                });
                if role == "assistant" {
                    if !pending_reasoning.is_empty() && pending_tool_calls.is_empty() {
                        message["reasoning_content"] =
                            json!(std::mem::take(pending_reasoning).join("\n"));
                    }
                } else if !pending_reasoning.is_empty() {
                    flush_tool_calls(messages, pending_tool_calls, pending_reasoning);
                    flush_reasoning(messages, pending_reasoning);
                }
                messages.push(message);
            }
        }
    }
}

fn orphan_tool_output_message(call_id: &str, output: &Value) -> Value {
    // 这条已经是 user 消息，multi-part 图片可以直接内联，不必走 relocate。
    if let Value::Array(parts) = tool_output_content(output) {
        let mut content = vec![json!({
            "type": "text",
            "text": format!("Function call output ({call_id}):")
        })];
        content.extend(parts);
        return json!({ "role": "user", "content": content });
    }
    json!({
        "role": "user",
        "content": format!(
            "Function call output ({call_id}): {}",
            response_output_text(output)
        )
    })
}

/// Chat Completions 上游（DeepSeek thinking 模式尤其严格）要求带 `tool_calls` 的
/// assistant 消息后面必须紧跟每个 `tool_call_id` 对应的 `tool` 消息。中断/回滚过的
/// 一轮会话可能留下没有 output 的 `function_call`，直接转发会被上游 400
/// （insufficient tool messages following tool_calls message）。
///
/// 这里把没有配对 output 的 tool_call 从消息里摘掉，降级成文本保留在历史中，
/// 避免丢失「模型曾试图调用某工具」这一信息。
fn enforce_tool_call_pairing(messages: &mut [Value]) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].get("role").and_then(Value::as_str) != Some("assistant") {
            index += 1;
            continue;
        }
        let Some(tool_calls) = messages[index].get("tool_calls").and_then(Value::as_array) else {
            index += 1;
            continue;
        };
        if tool_calls.is_empty() {
            index += 1;
            continue;
        }

        // 收集紧跟其后的 tool 消息所应答的 id
        let mut answered = BTreeSet::new();
        let mut followers = 0;
        for message in messages[index + 1..]
            .iter()
            .take_while(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
        {
            followers += 1;
            if let Some(id) = message.get("tool_call_id").and_then(Value::as_str) {
                answered.insert(id.to_string());
            }
        }

        // 位于历史尾部的 tool_call 是「刚发起、output 还没回来」的正常形态，
        // 上游本就期待它；只有序列越过了它却没应答才是非法的。
        if index + 1 + followers >= messages.len() {
            index += 1;
            continue;
        }

        let (kept, orphaned): (Vec<Value>, Vec<Value>) =
            tool_calls.iter().cloned().partition(|tool_call| {
                tool_call
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| answered.contains(id))
            });
        if orphaned.is_empty() {
            index += 1;
            continue;
        }

        let notes = orphaned
            .iter()
            .map(|tool_call| {
                let name = tool_call
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let id = tool_call.get("id").and_then(Value::as_str).unwrap_or("");
                format!("Abandoned function call ({id}): {name}")
            })
            .collect::<Vec<_>>()
            .join("\n");

        if kept.is_empty() {
            if let Some(message) = messages[index].as_object_mut() {
                message.remove("tool_calls");
            }
        } else {
            messages[index]["tool_calls"] = json!(kept);
        }
        append_text_to_assistant_message(&mut messages[index], &notes);
        index += 1;
    }
}

/// `role:"tool"` 消息在多数 Chat Completions 上游（DeepSeek 在内）只接受字符串 content，
/// 塞 multi-part `image_url` 会被 400；而 `enforce_tool_call_pairing` 又要求 tool 消息
/// 紧跟在 assistant(tool_calls) 之后**连续**排列 —— 把图片消息插在两条 tool 消息中间，
/// 会让后面那条不再被计入 followers，对应的 tool_call 被误判成 orphaned 而摘掉。
///
/// 两个约束都要满足，所以这里的做法是：tool 消息本身降级成文本占位，图片一路收集到
/// 连续 tool 区结束，再作为一条 user 消息整体插在其后。
fn relocate_tool_output_images(messages: &mut Vec<Value>) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].get("role").and_then(Value::as_str) != Some("tool") {
            index += 1;
            continue;
        }
        let mut images = Vec::new();
        let mut end = index;
        while end < messages.len()
            && messages[end].get("role").and_then(Value::as_str) == Some("tool")
        {
            take_images_from_tool_message(&mut messages[end], &mut images);
            end += 1;
        }
        if !images.is_empty() {
            let mut content = vec![json!({
                "type": "text",
                "text": "Images returned by the tool call(s) above:"
            })];
            content.append(&mut images);
            messages.insert(end, json!({ "role": "user", "content": content }));
            end += 1;
        }
        index = end;
    }
}

/// 摘掉单条 tool 消息里的图片块，content 降级为纯文本。
/// 没有文本时补占位符 —— 空字符串 content 会被部分上游拒绝。
fn take_images_from_tool_message(message: &mut Value, images: &mut Vec<Value>) {
    let Some(parts) = message.get("content").and_then(Value::as_array) else {
        return;
    };

    let mut texts = Vec::new();
    let mut found = Vec::new();
    for part in parts {
        if is_image_part(part) {
            if let Some(image) = image_part_to_chat(part) {
                found.push(image);
            }
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str)
            && !text.is_empty()
        {
            texts.push(text.to_string());
        }
    }
    if found.is_empty() {
        return;
    }

    let placeholder = if found.len() == 1 {
        "[image]".to_string()
    } else {
        format!("[{} images]", found.len())
    };
    message["content"] = json!(if texts.is_empty() {
        placeholder
    } else {
        format!("{}\n{placeholder}", texts.join("\n"))
    });
    images.append(&mut found);
}

fn append_text_to_assistant_message(message: &mut Value, text: &str) {
    if text.is_empty() {
        return;
    }
    let existing = match message.get("content") {
        Some(Value::String(content)) => content.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    message["content"] = if existing.trim().is_empty() {
        json!(text)
    } else {
        json!(format!("{existing}\n{text}"))
    };
}

/// DeepSeek thinking 模式要求带 `tool_calls` 的 assistant 消息回传 `reasoning_content`，
/// 否则报 400（The `reasoning_content` in the thinking mode must be passed back to the API）。
/// 历史里没有 reasoning 项时（例如上游没回传 summary，或被裁剪掉了）补一个占位说明，
/// 只补 content 和 reasoning_content 同时为空的情况，不覆盖真实 reasoning。
fn ensure_tool_call_reasoning_content(messages: &mut [Value]) {
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let has_tool_calls = message
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|tool_calls| !tool_calls.is_empty());
        if !has_tool_calls {
            continue;
        }
        let has_content = message
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|content| !content.trim().is_empty());
        let has_reasoning = message
            .get("reasoning_content")
            .and_then(Value::as_str)
            .is_some_and(|reasoning| !reasoning.trim().is_empty());
        if has_content || has_reasoning {
            continue;
        }
        message["reasoning_content"] = json!("Calling the requested tool.");
    }
}

fn normalize_chat_messages(messages: &mut [Value]) {
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let has_content = match message.get("content") {
            Some(Value::Null) | None => false,
            Some(Value::String(_)) => true,
            Some(Value::Array(parts)) => !parts.is_empty(),
            Some(_) => true,
        };
        let has_tool_calls = message
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|tool_calls| !tool_calls.is_empty());
        if !has_content && !has_tool_calls {
            message["content"] = json!("");
        }
    }
}

fn collapse_system_messages_to_head(messages: Vec<Value>) -> Vec<Value> {
    let mut system_chunks = Vec::new();
    let mut rest = Vec::with_capacity(messages.len());

    for message in messages {
        if message.get("role").and_then(Value::as_str) == Some("system") {
            if let Some(text) = message.get("content").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    system_chunks.push(text.to_string());
                }
                continue;
            }
        }
        rest.push(message);
    }

    let mut output = Vec::with_capacity(rest.len() + usize::from(!system_chunks.is_empty()));
    if !system_chunks.is_empty() {
        output.push(json!({
            "role": "system",
            "content": system_chunks.join("\n\n")
        }));
    }
    output.extend(rest);
    output
}

fn responses_role_to_chat_role(role: Option<&str>) -> &'static str {
    match role {
        Some("developer") | Some("system") => "system",
        Some("assistant") => "assistant",
        Some("tool") => "tool",
        Some("latest_reminder") => "user",
        Some("user") | None => "user",
        Some(_) => "user",
    }
}

fn flush_tool_calls(
    messages: &mut Vec<Value>,
    pending_tool_calls: &mut Vec<Value>,
    pending_reasoning: &mut Vec<String>,
) {
    if pending_tool_calls.is_empty() {
        return;
    }

    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant") {
            merge_tool_calls_into_message(last, std::mem::take(pending_tool_calls));
            return;
        }
    }

    let mut message = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": std::mem::take(pending_tool_calls)
    });
    if !pending_reasoning.is_empty() {
        message["reasoning_content"] = json!(std::mem::take(pending_reasoning).join("\n"));
    }
    messages.push(message);
}

fn flush_reasoning(messages: &mut Vec<Value>, pending_reasoning: &mut Vec<String>) {
    if pending_reasoning.is_empty() {
        return;
    }
    let reasoning = std::mem::take(pending_reasoning).join("\n");
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant") {
            append_reasoning_to_assistant_message(last, &reasoning);
            return;
        }
    }
    messages.push(json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": reasoning
    }));
}

fn append_reasoning_to_assistant_message(message: &mut Value, reasoning: &str) {
    if reasoning.is_empty() {
        return;
    }
    let existing = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .unwrap_or("");
    message["reasoning_content"] = if existing.is_empty() {
        json!(reasoning)
    } else {
        json!(format!("{existing}\n{reasoning}"))
    };
    if message.get("content").is_none() || message.get("content") == Some(&Value::Null) {
        message["content"] = json!("");
    }
}

fn merge_tool_calls_into_message(message: &mut Value, incoming: Vec<Value>) {
    let Some(object) = message.as_object_mut() else {
        return;
    };
    let existing = object
        .entry("tool_calls".to_string())
        .or_insert_with(|| json!([]));
    let Some(existing_array) = existing.as_array_mut() else {
        *existing = json!(incoming);
        return;
    };
    for tool_call in incoming {
        let id = tool_call.get("id").and_then(Value::as_str).unwrap_or("");
        if !id.is_empty()
            && existing_array
                .iter()
                .any(|item| item.get("id").and_then(Value::as_str) == Some(id))
        {
            continue;
        }
        existing_array.push(tool_call);
    }
    if message.get("content").is_none() || message.get("content") == Some(&Value::Null) {
        message["content"] = json!("");
    }
}

fn responses_reasoning_text(item: &Value) -> Option<String> {
    extract_reasoning_summary_text(item).or_else(|| extract_reasoning_field_text(item))
}

fn is_image_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("input_image") | Some("image_url")
    )
}

/// 把 Responses 的 `input_image`（`image_url` 可能是裸字符串）与已经是 Chat 形态的
/// `image_url` 统一成 Chat Completions 的 `{"type":"image_url","image_url":{"url":…}}`。
///
/// 返回 `None` 表示这不是图片块、或 url 为空不值得转发。
fn image_part_to_chat(part: &Value) -> Option<Value> {
    if !is_image_part(part) {
        return None;
    }
    let raw = part.get("image_url")?;
    let image_url = if raw.is_object() {
        raw.clone()
    } else {
        json!({ "url": raw.as_str().unwrap_or_default() })
    };
    if image_url
        .get("url")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return None;
    }
    Some(json!({ "type": "image_url", "image_url": image_url }))
}

fn responses_content_to_chat_content(_role: &str, content: &Value) -> Value {
    if content.is_null() || content.is_string() {
        return content.clone();
    }

    let Some(parts) = content.as_array() else {
        return content.clone();
    };
    let mut chat_parts = Vec::new();
    let mut has_non_text_part = false;

    for part in parts {
        match part.get("type").and_then(Value::as_str).unwrap_or("") {
            "input_text" | "output_text" | "text" => {
                if let Some(value) = part.get("text").and_then(Value::as_str) {
                    if !value.is_empty() {
                        chat_parts.push(json!({ "type": "text", "text": value }));
                    }
                }
            }
            "refusal" => {
                if let Some(value) = part.get("refusal").and_then(Value::as_str) {
                    if !value.is_empty() {
                        chat_parts.push(json!({ "type": "text", "text": value }));
                    }
                }
            }
            "input_image" | "image_url" => {
                // 支持 image_url 格式
                if let Some(image_url) = part.get("image_url") {
                    let mut image_url = if image_url.is_object() {
                        image_url.clone()
                    } else {
                        json!({ "url": image_url.as_str().unwrap_or_default() })
                    };
                    if let Some(url_val) = image_url.get_mut("url") {
                        if let Some(url_str) = url_val.as_str() {
                            *url_val = Value::String(clean_and_convert_image_url(url_str));
                        }
                    }
                    chat_parts.push(json!({ "type": "image_url", "image_url": image_url }));
                    has_non_text_part = true;
                }
                // 支持 file_id 格式（保留 file_id 和 detail 字段）
                else if let Some(file_id) = part.get("file_id").and_then(Value::as_str) {
                    let mut image_part = json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("file_id://{}", file_id)
                        }
                    });
                    // 如果有 detail 字段，保留它
                    if let Some(detail) = part.get("detail") {
                        image_part["image_url"]["detail"] = detail.clone();
                    }
                    chat_parts.push(image_part);
                    has_non_text_part = true;
                }
            }
            _ => {}
        }
    }

    if !has_non_text_part {
        return Value::String(
            chat_parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }

    Value::Array(chat_parts)
}

fn responses_history_function_name(item: &Value) -> String {
    let name = item.get("name").and_then(Value::as_str).unwrap_or("");
    let namespace = item.get("namespace").and_then(Value::as_str).unwrap_or("");
    if name.is_empty() {
        String::new()
    } else if namespace.is_empty() {
        name.to_string()
    } else {
        flatten_namespace_tool_name(namespace, name)
    }
}

fn build_codex_tool_context(tools: Option<&Value>) -> CodexToolContext {
    let mut context = CodexToolContext::default();
    let Some(tools) = tools.and_then(Value::as_array) else {
        return context;
    };

    for tool in tools {
        if let Some(name) = tool.as_str().filter(|name| !name.is_empty()) {
            if let Some(action) = proxy_action_from_upstream_name(name) {
                context.custom_tools.insert(
                    name.to_string(),
                    CodexCustomToolSpec {
                        openai_name: "apply_patch".to_string(),
                        kind: CodexCustomToolKind::ApplyPatch,
                        proxy_action: Some(action),
                    },
                );
                context.has_custom_tools = true;
                continue;
            }
            context.custom_tools.insert(
                name.to_string(),
                CodexCustomToolSpec {
                    openai_name: name.to_string(),
                    kind: CodexCustomToolKind::Raw,
                    proxy_action: None,
                },
            );
            context.has_custom_tools = true;
            continue;
        }
        let tool_type = tool.get("type").and_then(Value::as_str).unwrap_or("");
        match tool_type {
            "custom" => {
                let Some(name) = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                else {
                    continue;
                };
                let kind = detect_codex_custom_tool_kind(tool, name);
                context.custom_tools.insert(
                    name.to_string(),
                    CodexCustomToolSpec {
                        openai_name: name.to_string(),
                        kind,
                        proxy_action: None,
                    },
                );
                if kind == CodexCustomToolKind::ApplyPatch {
                    for action in [
                        CodexPatchProxyAction::AddFile,
                        CodexPatchProxyAction::DeleteFile,
                        CodexPatchProxyAction::UpdateFile,
                        CodexPatchProxyAction::ReplaceFile,
                        CodexPatchProxyAction::Batch,
                    ] {
                        let proxy_name = format!("{name}_{}", action.suffix());
                        context.custom_tools.insert(
                            proxy_name,
                            CodexCustomToolSpec {
                                openai_name: name.to_string(),
                                kind: CodexCustomToolKind::ApplyPatch,
                                proxy_action: Some(action),
                            },
                        );
                    }
                }
                context.has_custom_tools = true;
            }
            "function" => {
                if let Some(name) = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                {
                    context.function_tools.insert(
                        name.to_string(),
                        CodexFunctionToolSpec {
                            name: name.to_string(),
                            namespace: String::new(),
                        },
                    );
                }
            }
            "namespace" => add_namespace_tools_to_context(&mut context, tool),
            "web_search" | "local_shell" | "computer_use" => {
                let name = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                    .unwrap_or(tool_type);
                context.custom_tools.insert(
                    name.to_string(),
                    CodexCustomToolSpec {
                        openai_name: name.to_string(),
                        kind: CodexCustomToolKind::BuiltIn,
                        proxy_action: None,
                    },
                );
                context.has_custom_tools = true;
            }
            _ => {}
        }
    }

    context
}

fn add_namespace_tools_to_context(context: &mut CodexToolContext, namespace_tool: &Value) {
    let namespace = namespace_tool
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(children) = namespace_tool.get("tools").and_then(Value::as_array) else {
        return;
    };
    for child in children {
        if child.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(name) = child
            .get("name")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
        else {
            continue;
        };
        let flat = flatten_namespace_tool_name(namespace, name);
        if namespace.is_empty() {
            context.function_tools.insert(
                flat,
                CodexFunctionToolSpec {
                    namespace: namespace.to_string(),
                    name: name.to_string(),
                },
            );
        } else if context
            .function_tools
            .get(&flat)
            .is_none_or(|spec| !spec.namespace.is_empty())
        {
            context.function_tools.insert(
                flat,
                CodexFunctionToolSpec {
                    namespace: namespace.to_string(),
                    name: name.to_string(),
                },
            );
            context.has_namespace_tools = true;
        }
    }
}

fn responses_tools_to_chat_tools(tools: &[Value], context: &CodexToolContext) -> Vec<Value> {
    let mut converted = Vec::new();
    for tool in tools {
        if let Some(name) = tool.as_str().filter(|name| !name.is_empty()) {
            converted.push(generic_custom_proxy_tool(name, ""));
            continue;
        }
        match tool.get("type").and_then(Value::as_str).unwrap_or("") {
            "function" => {
                if let Some(tool) = responses_function_tool_to_chat_tool(tool) {
                    converted.push(tool);
                }
            }
            "custom" | "web_search" | "local_shell" | "computer_use" => {
                let tool_type = tool.get("type").and_then(Value::as_str).unwrap_or("");
                let name = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                    .unwrap_or(tool_type);
                let description = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if detect_codex_custom_tool_kind(tool, name) == CodexCustomToolKind::ApplyPatch {
                    converted.extend(apply_patch_proxy_tools(name, description));
                } else {
                    converted.push(generic_custom_proxy_tool(name, description));
                }
            }
            "namespace" => converted.extend(namespace_tool_to_chat_tools(tool, context)),
            _ => {}
        }
    }
    converted
}

fn detect_codex_custom_tool_kind(tool: &Value, name: &str) -> CodexCustomToolKind {
    if name == "apply_patch" {
        return CodexCustomToolKind::ApplyPatch;
    }
    if let Some(definition) = tool.pointer("/format/definition").and_then(Value::as_str) {
        if definition.contains("begin_patch")
            && definition.contains("end_patch")
            && definition.contains("add_hunk")
        {
            return CodexCustomToolKind::ApplyPatch;
        }
    }
    if matches!(
        tool.get("type").and_then(Value::as_str),
        Some("web_search" | "local_shell" | "computer_use")
    ) {
        CodexCustomToolKind::BuiltIn
    } else {
        CodexCustomToolKind::Raw
    }
}

fn responses_function_tool_to_chat_tool(tool: &Value) -> Option<Value> {
    if tool.get("type").and_then(Value::as_str) != Some("function") {
        return None;
    }
    if tool.get("function").is_some() {
        let mut chat_tool = tool.clone();
        if let Some(strict) = tool.get("strict").cloned() {
            if let Some(function) = chat_tool.get_mut("function").and_then(Value::as_object_mut) {
                function.entry("strict".to_string()).or_insert(strict);
            }
            if let Some(object) = chat_tool.as_object_mut() {
                object.remove("strict");
            }
        }
        if let Some(function) = chat_tool.get_mut("function").and_then(Value::as_object_mut) {
            let normalized =
                normalize_chat_tool_parameters(function.get("parameters").unwrap_or(&json!({})));
            function.insert("parameters".to_string(), normalized);
        }
        return Some(chat_tool);
    }
    let mut function = json!({
        "name": tool.get("name").and_then(Value::as_str).unwrap_or(""),
        "description": tool.get("description").cloned().unwrap_or(Value::Null),
        "parameters": normalize_chat_tool_parameters(tool.get("parameters").unwrap_or(&json!({})))
    });
    if let Some(strict) = tool.get("strict") {
        function["strict"] = strict.clone();
    }
    Some(json!({
        "type": "function",
        "function": function
    }))
}

fn namespace_tool_to_chat_tools(namespace_tool: &Value, context: &CodexToolContext) -> Vec<Value> {
    let namespace = namespace_tool
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let namespace_description = namespace_tool
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(children) = namespace_tool.get("tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut converted = Vec::new();
    for child in children {
        if child.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(name) = child
            .get("name")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
        else {
            continue;
        };
        let flat = flatten_namespace_tool_name(namespace, name);
        if namespace != ""
            && context
                .function_tools
                .get(&flat)
                .is_some_and(|spec| spec.namespace.is_empty())
        {
            continue;
        }
        let description = combine_namespace_description(
            namespace_description,
            child
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or(""),
        );
        let mut function = json!({
            "name": flat,
            "parameters": normalize_chat_tool_parameters(child.get("parameters").unwrap_or(&json!({})))
        });
        if !description.is_empty() {
            function["description"] = json!(description);
        }
        converted.push(json!({
            "type": "function",
            "function": function
        }));
    }
    converted
}

fn normalize_chat_tool_parameters(parameters: &Value) -> Value {
    let mut normalized = if parameters.is_object() {
        parameters.clone()
    } else {
        json!({})
    };
    if normalized.get("type").is_none() {
        normalized["type"] = json!("object");
    }
    if normalized.get("properties").is_none() {
        normalized["properties"] = json!({});
    }
    if normalized.get("required").is_none() {
        normalized["required"] = json!([]);
    }
    normalized
}

fn generic_custom_proxy_tool(name: &str, description: &str) -> Value {
    let description = if description.trim().is_empty() {
        format!("FREEFORM custom tool: {name}. Put only the tool input text here.")
    } else {
        format!(
            "{}\n\nThis is a FREEFORM tool. Do not wrap the input in JSON or markdown.",
            description.trim()
        )
    };
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Raw freeform input for this custom tool."
                    }
                },
                "required": ["input"]
            }
        }
    })
}

fn apply_patch_proxy_tools(name: &str, description: &str) -> Vec<Value> {
    vec![
        function_tool(
            &format!("{name}_add_file"),
            &patch_proxy_description(
                description,
                "add_file",
                "Create one new file by providing a target path and full file content.",
            ),
            apply_patch_add_file_schema(),
        ),
        function_tool(
            &format!("{name}_delete_file"),
            &patch_proxy_description(
                description,
                "delete_file",
                "Delete one file by providing a target path.",
            ),
            apply_patch_delete_file_schema(),
        ),
        function_tool(
            &format!("{name}_update_file"),
            &patch_proxy_description(
                description,
                "update_file",
                "Edit one existing file with structured hunks.",
            ),
            apply_patch_update_file_schema(),
        ),
        function_tool(
            &format!("{name}_replace_file"),
            &patch_proxy_description(
                description,
                "replace_file",
                "Replace one existing file by providing a target path and full new file content.",
            ),
            apply_patch_replace_file_schema(),
        ),
        function_tool(
            &format!("{name}_batch"),
            &patch_proxy_description(
                description,
                "batch",
                "Edit files by providing structured JSON patch operations.",
            ),
            apply_patch_batch_schema(),
        ),
    ]
}

fn function_tool(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters
        }
    })
}

fn patch_proxy_description(description: &str, action: &str, default_description: &str) -> String {
    if description.trim().is_empty() {
        default_description.to_string()
    } else {
        format!("{} (proxy action: {action})", description.trim())
    }
}

fn apply_patch_add_file_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string", "description": "Target file path." },
            "content": { "type": "string", "description": "Full file content without patch '+' prefixes." }
        },
        "required": ["path", "content"]
    })
}

fn apply_patch_delete_file_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string", "description": "Target file path." }
        },
        "required": ["path"]
    })
}

fn apply_patch_update_file_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string", "description": "Target file path." },
            "move_to": { "type": "string", "description": "Optional destination path for move operations." },
            "hunks": apply_patch_hunks_schema()
        },
        "required": ["path", "hunks"]
    })
}

fn apply_patch_replace_file_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string", "description": "Target file path." },
            "content": { "type": "string", "description": "Full replacement content." }
        },
        "required": ["path", "content"]
    })
}

fn apply_patch_batch_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "operations": {
                "type": "array",
                "description": "Ordered list of file patch operations.",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "type": { "type": "string", "enum": ["add_file", "delete_file", "update_file", "replace_file"] },
                        "path": { "type": "string" },
                        "move_to": { "type": "string", "description": "Optional destination path for move operations (update_file only)." },
                        "content": { "type": "string", "description": "Full file content for add_file / replace_file." },
                        "hunks": apply_patch_hunks_schema()
                    },
                    "required": ["type", "path"]
                }
            }
        },
        "required": ["operations"]
    })
}

fn apply_patch_hunks_schema() -> Value {
    json!({
        "type": "array",
        "description": "Structured update hunks (required when type=update_file).",
        "items": {
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "context": { "type": "string", "description": "Optional @@ context header text." },
                "lines": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "op": { "type": "string", "enum": ["context", "add", "remove"] },
                            "text": { "type": "string" }
                        },
                        "required": ["op", "text"]
                    }
                }
            },
            "required": ["lines"]
        }
    })
}

fn proxy_action_from_upstream_name(name: &str) -> Option<CodexPatchProxyAction> {
    if name.ends_with("_add_file") {
        Some(CodexPatchProxyAction::AddFile)
    } else if name.ends_with("_delete_file") {
        Some(CodexPatchProxyAction::DeleteFile)
    } else if name.ends_with("_update_file") {
        Some(CodexPatchProxyAction::UpdateFile)
    } else if name.ends_with("_replace_file") {
        Some(CodexPatchProxyAction::ReplaceFile)
    } else if name.ends_with("_batch") {
        Some(CodexPatchProxyAction::Batch)
    } else {
        None
    }
}

fn combine_namespace_description(namespace_description: &str, child_description: &str) -> String {
    let namespace_description = namespace_description.trim();
    let child_description = child_description.trim();
    match (
        namespace_description.is_empty(),
        child_description.is_empty(),
    ) {
        (true, true) => String::new(),
        (true, false) => child_description.to_string(),
        (false, true) => namespace_description.to_string(),
        (false, false) => format!("{namespace_description}\n\n{child_description}"),
    }
}

fn flatten_namespace_tool_name(namespace: &str, name: &str) -> String {
    if namespace.is_empty() {
        return name.to_string();
    }
    if name.is_empty() {
        return namespace.to_string();
    }
    if namespace.ends_with("__") || name.starts_with("__") {
        format!("{namespace}{name}")
    } else {
        format!("{namespace}__{name}")
    }
}

fn responses_tool_choice_to_chat(tool_choice: &Value, context: &CodexToolContext) -> Option<Value> {
    match tool_choice {
        Value::Object(object) if object.get("type").and_then(Value::as_str) == Some("function") => {
            if let Some(namespace) = object.get("namespace").and_then(Value::as_str) {
                let name = object.get("name").and_then(Value::as_str).unwrap_or("");
                return Some(json!({
                    "type": "function",
                    "function": {
                        "name": flatten_namespace_tool_name(namespace, name)
                    }
                }));
            }
            if let Some(function) = object.get("function").and_then(Value::as_object) {
                if let Some(namespace) = function.get("namespace").and_then(Value::as_str) {
                    let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                    return Some(json!({
                        "type": "function",
                        "function": {
                            "name": flatten_namespace_tool_name(namespace, name)
                        }
                    }));
                }
            }
            Some(json!({
                "type": "function",
                "function": {
                    "name": object.get("name").and_then(Value::as_str).unwrap_or("")
                }
            }))
        }
        Value::Object(object) if object.get("type").and_then(Value::as_str) == Some("custom") => {
            let name = object.get("name").and_then(Value::as_str)?;
            let spec = context.custom_tools.get(name)?;
            let upstream_name = if spec.kind == CodexCustomToolKind::ApplyPatch {
                format!("{}_batch", spec.openai_name)
            } else {
                spec.openai_name.clone()
            };
            Some(json!({
                "type": "function",
                "function": { "name": upstream_name }
            }))
        }
        other => Some(other.clone()),
    }
}

fn chat_reasoning_to_response_output_item(message: &Value, response_id: &str) -> Option<Value> {
    let reasoning = chat_reasoning_text(message)?;
    if reasoning.is_empty() {
        return None;
    }
    Some(json!({
        "id": format!("rs_{response_id}"),
        "type": "reasoning",
        "reasoning_content": reasoning,
        "summary": [{ "type": "summary_text", "text": reasoning }]
    }))
}

fn chat_reasoning_text(message: &Value) -> Option<String> {
    if let Some(reasoning) = extract_reasoning_field_text(message) {
        return Some(reasoning);
    }

    if let Some(content) = message.get("content").and_then(Value::as_str) {
        if let Some((reasoning, _answer)) = split_leading_think_block(content) {
            if !reasoning.is_empty() {
                return Some(reasoning);
            }
        }
    }

    None
}

fn chat_message_to_response_output_item(message: &Value, response_id: &str) -> Option<Value> {
    let mut content = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str) {
        let text = split_leading_think_block(text)
            .map(|(_reasoning, answer)| answer)
            .unwrap_or_else(|| text.to_string());
        if !text.is_empty() {
            content.push(json!({ "type": "output_text", "text": text, "annotations": [] }));
        }
    } else if let Some(parts) = message.get("content").and_then(Value::as_array) {
        for part in parts {
            match part.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" | "output_text" => {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            content.push(
                                json!({ "type": "output_text", "text": text, "annotations": [] }),
                            );
                        }
                    }
                }
                "refusal" => {
                    if let Some(refusal) = part.get("refusal").and_then(Value::as_str) {
                        if !refusal.is_empty() {
                            content.push(json!({ "type": "refusal", "refusal": refusal }));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(refusal) = message.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            content.push(json!({ "type": "refusal", "refusal": refusal }));
        }
    }

    if content.is_empty() {
        return None;
    }

    Some(json!({
        "id": format!("{response_id}_msg"),
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": content
    }))
}

fn chat_tool_calls_to_response_output_items(
    message: &Value,
    tool_context: &CodexToolContext,
) -> Vec<Value> {
    let mut output = Vec::new();
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, tool_call) in tool_calls.iter().enumerate() {
            output.push(chat_tool_call_to_response_item(
                tool_call,
                index,
                tool_context,
            ));
        }
    } else if let Some(function_call) = message.get("function_call") {
        output.push(chat_legacy_function_call_to_response_item(
            function_call,
            tool_context,
        ));
    }
    output
}

fn chat_tool_call_to_response_item(
    tool_call: &Value,
    index: usize,
    tool_context: &CodexToolContext,
) -> Value {
    let call_id = tool_call
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("call_{index}"));
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    let name = function.get("name").and_then(Value::as_str).unwrap_or("");
    let arguments = responses_arguments_to_chat(function.get("arguments").unwrap_or(&json!({})));
    response_tool_call_item(&call_id, name, &arguments, tool_context)
}

fn chat_legacy_function_call_to_response_item(
    function_call: &Value,
    tool_context: &CodexToolContext,
) -> Value {
    let call_id = function_call
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("call_0");
    let name = function_call
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let arguments =
        responses_arguments_to_chat(function_call.get("arguments").unwrap_or(&json!({})));
    response_tool_call_item(call_id, name, &arguments, tool_context)
}

fn tool_call_added_item(
    state: &ToolCallState,
    output_index: u32,
    tool_context: &CodexToolContext,
) -> Value {
    if tool_context.is_custom_tool_proxy(&state.name) {
        return json!({
            "type": "response.output_item.added",
            "output_index": output_index,
            "item": {
                "id": tool_call_item_id(&state.call_id, &state.name, tool_context),
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": state.call_id,
                "name": tool_context.original_custom_tool_name(&state.name),
                "input": ""
            }
        });
    }
    let (display_name, namespace) = tool_context.openai_name_for_function_tool(&state.name);
    let mut item = json!({
        "type": "response.output_item.added",
        "output_index": output_index,
        "item": {
            "id": state.item_id,
            "type": "function_call",
            "status": "in_progress",
            "call_id": state.call_id,
            "name": display_name,
            "arguments": ""
        }
    });
    if !namespace.is_empty() {
        item["item"]["namespace"] = json!(namespace);
    }
    item
}

fn push_tool_call_delta_sse(
    output: &mut String,
    state: &ToolCallState,
    output_index: u32,
    delta: &str,
    tool_context: &CodexToolContext,
) {
    if tool_context.is_custom_tool_proxy(&state.name) {
        let _ = delta;
    } else {
        push_sse(
            output,
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": state.item_id,
                "output_index": output_index,
                "delta": delta
            }),
        );
    }
}

fn push_tool_call_done_sse(
    output: &mut String,
    state: &ToolCallState,
    output_index: u32,
    tool_context: &CodexToolContext,
) {
    if tool_context.is_custom_tool_proxy(&state.name) {
        push_sse(
            output,
            "response.custom_tool_call_input.delta",
            json!({
                "type": "response.custom_tool_call_input.delta",
                "item_id": tool_call_item_id(&state.call_id, &state.name, tool_context),
                "call_id": state.call_id,
                "output_index": output_index,
                "delta": reconstruct_custom_tool_call_input_with_context(
                    tool_context,
                    &state.name,
                    &state.arguments
                )
            }),
        );
        return;
    }
    push_sse(
        output,
        "response.function_call_arguments.done",
        json!({
            "type": "response.function_call_arguments.done",
            "item_id": state.item_id,
            "output_index": output_index,
            "arguments": state.arguments
        }),
    );
}

fn tool_call_done_item(state: &ToolCallState, tool_context: &CodexToolContext) -> Value {
    response_tool_call_item(&state.call_id, &state.name, &state.arguments, tool_context)
}

fn response_tool_call_item(
    call_id: &str,
    name: &str,
    arguments: &str,
    tool_context: &CodexToolContext,
) -> Value {
    if tool_context.is_custom_tool_proxy(name) {
        return json!({
            "id": tool_call_item_id(call_id, name, tool_context),
            "type": "custom_tool_call",
            "status": "completed",
            "call_id": call_id,
            "name": tool_context.original_custom_tool_name(name),
            "input": reconstruct_custom_tool_call_input_with_context(tool_context, name, arguments)
        });
    }
    let (display_name, namespace) = tool_context.openai_name_for_function_tool(name);
    let mut item = json!({
        "id": format!("fc_{call_id}"),
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": display_name,
        "arguments": arguments
    });
    if !namespace.is_empty() {
        item["namespace"] = json!(namespace);
    }
    item
}

fn tool_call_item_id(call_id: &str, name: &str, tool_context: &CodexToolContext) -> String {
    let prefix = if tool_context.is_custom_tool_proxy(name) {
        "ctc_"
    } else {
        "fc_"
    };
    format!("{prefix}{call_id}")
}

fn split_leading_think_block(text: &str) -> Option<(String, String)> {
    let leading_ws_len = text.len() - text.trim_start().len();
    let after_ws = &text[leading_ws_len..];
    if !after_ws.starts_with(THINK_OPEN_TAG) {
        return None;
    }
    let body_start = leading_ws_len + THINK_OPEN_TAG.len();
    let close_relative = text[body_start..].find(THINK_CLOSE_TAG)?;
    let close_start = body_start + close_relative;
    let answer_start = close_start + THINK_CLOSE_TAG.len();
    Some((
        text[body_start..close_start].trim().to_string(),
        strip_think_answer_separator(&text[answer_start..]).to_string(),
    ))
}

fn strip_leading_think_open_tag(text: &str) -> Option<String> {
    let leading_ws_len = text.len() - text.trim_start().len();
    let after_ws = &text[leading_ws_len..];
    after_ws
        .strip_prefix(THINK_OPEN_TAG)
        .map(|value| value.trim().to_string())
}

fn strip_think_answer_separator(text: &str) -> &str {
    text.trim_start_matches(['\r', '\n', '\t', ' '])
}

fn extract_reasoning_field_text(value: &Value) -> Option<String> {
    for key in ["reasoning_content", "reasoning"] {
        if let Some(text) = value.get(key).and_then(Value::as_str) {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }

    if let Some(reasoning) = value.get("reasoning") {
        for key in ["content", "text", "summary"] {
            if let Some(text) = reasoning.get(key).and_then(Value::as_str) {
                if !text.is_empty() {
                    return Some(text.to_string());
                }
            }
        }
    }

    value
        .get("reasoning_details")
        .and_then(extract_reasoning_details_text)
}

fn extract_reasoning_details_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => (!text.is_empty()).then(|| text.to_string()),
        Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(extract_reasoning_detail_part_text)
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            (!text.is_empty()).then_some(text)
        }
        Value::Object(_) => extract_reasoning_detail_part_text(value),
        _ => None,
    }
}

fn extract_reasoning_detail_part_text(value: &Value) -> Option<String> {
    for key in ["text", "content", "summary"] {
        if let Some(text) = value.get(key).and_then(Value::as_str) {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }

    if let Some(parts) = value.get("parts").and_then(Value::as_array) {
        let text = parts
            .iter()
            .filter_map(extract_reasoning_detail_part_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        return (!text.is_empty()).then_some(text);
    }

    None
}

fn extract_reasoning_summary_text(value: &Value) -> Option<String> {
    for key in ["reasoning_content", "content", "text"] {
        if let Some(text) = value.get(key).and_then(Value::as_str) {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }

    let summary = value.get("summary")?;
    if let Some(text) = summary.as_str() {
        return (!text.is_empty()).then(|| text.to_string());
    }

    let parts = summary.as_array()?;
    let text = parts
        .iter()
        .filter_map(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .or_else(|| part.get("content").and_then(Value::as_str))
                .or_else(|| part.as_str())
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");

    (!text.is_empty()).then_some(text)
}

fn default_responses_usage() -> Value {
    // Codex 把 output_tokens_details.reasoning_tokens 当必填解析,
    // 兜底 usage 也必须带齐该结构。
    json!({
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "output_tokens_details": { "reasoning_tokens": 0 }
    })
}

fn chat_usage_to_responses_usage(usage: Option<&Value>) -> Value {
    let Some(usage) = usage.filter(|value| value.is_object() && !value.is_null()) else {
        return default_responses_usage();
    };
    let mut input_tokens = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .or_else(|| usage.get("promptTokenCount"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut input_tokens_include_cache = usage.get("prompt_tokens").is_some();
    let output_tokens = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .or_else(|| usage.get("candidatesTokenCount"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut cached_tokens = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
        .or_else(|| usage.get("cachedContentTokenCount"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation = usage
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_5m = usage
        .get("cache_creation_5m_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation_1h = usage
        .get("cache_creation_1h_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let has_claude_cache_fields = usage.get("cache_read_input_tokens").is_some()
        || usage.get("cache_creation_input_tokens").is_some()
        || usage.get("cache_creation_5m_input_tokens").is_some()
        || usage.get("cache_creation_1h_input_tokens").is_some();
    let has_cache_details = cached_tokens > 0
        || usage
            .pointer("/prompt_tokens_details/cached_tokens")
            .is_some()
        || usage
            .pointer("/input_tokens_details/cached_tokens")
            .is_some();

    if let Some(value) = usage.get("input_tokens").and_then(Value::as_u64) {
        input_tokens = value;
        input_tokens_include_cache = false;
    }
    if let Some(cache_read) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
        cached_tokens = cache_read;
    }
    if let Some(prompt_tokens) = usage.get("promptTokenCount").and_then(Value::as_u64) {
        cached_tokens = usage
            .get("cachedContentTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        input_tokens = prompt_tokens.saturating_sub(cached_tokens);
        input_tokens_include_cache = false;
    }

    let usage_input_tokens = if input_tokens_include_cache {
        input_tokens.saturating_sub(
            cached_tokens
                + effective_cache_creation_tokens(
                    cache_creation,
                    cache_creation_5m,
                    cache_creation_1h,
                ),
        )
    } else {
        input_tokens
    };
    let should_recalculate_total = usage.get("total_tokens").is_none()
        || cached_tokens > 0
        || effective_cache_creation_tokens(cache_creation, cache_creation_5m, cache_creation_1h)
            > 0
        || usage.get("promptTokenCount").is_some();
    let total_tokens = if should_recalculate_total {
        usage_input_tokens
            + output_tokens
            + cached_tokens
            + effective_cache_creation_tokens(cache_creation, cache_creation_5m, cache_creation_1h)
    } else {
        usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(usage_input_tokens + output_tokens)
    };
    let mut result = json!({
        "input_tokens": usage_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens
    });

    if !has_claude_cache_fields && has_cache_details && cached_tokens > 0 {
        result["input_tokens_details"] = json!({ "cached_tokens": cached_tokens });
    }
    if let Some(details) = usage.get("completion_tokens_details") {
        // Codex parses output_tokens_details.reasoning_tokens as a required field;
        // upstreams (e.g. Kimi) omit the key when a response had no reasoning,
        // which makes the Responses client fail with "missing field
        // `reasoning_tokens`" and abort the whole turn. Default it to 0.
        let mut details = details.clone();
        if details.is_object() && details.get("reasoning_tokens").is_none() {
            details["reasoning_tokens"] = json!(0);
        }
        result["output_tokens_details"] = details;
    } else {
        // 上游连 completion_tokens_details 都没给时同样补全, 避免
        // Codex 解析 response.completed 时缺字段断流。
        result["output_tokens_details"] = json!({ "reasoning_tokens": 0 });
    }
    if let Some(cache_read) = usage.get("cache_read_input_tokens") {
        result["cache_read_input_tokens"] = cache_read.clone();
    }
    if let Some(cache_creation) = usage.get("cache_creation_input_tokens") {
        result["cache_creation_input_tokens"] = cache_creation.clone();
    }
    if let Some(cache_creation) = usage.get("cache_creation_5m_input_tokens") {
        result["cache_creation_5m_input_tokens"] = cache_creation.clone();
    }
    if let Some(cache_creation) = usage.get("cache_creation_1h_input_tokens") {
        result["cache_creation_1h_input_tokens"] = cache_creation.clone();
    }
    let cache_ttl = match (cache_creation_5m > 0, cache_creation_1h > 0) {
        (true, true) => Some("mixed"),
        (true, false) => Some("5m"),
        (false, true) => Some("1h"),
        (false, false) => None,
    };
    if let Some(cache_ttl) = cache_ttl {
        result["cache_ttl"] = json!(cache_ttl);
    }
    result
}

fn effective_cache_creation_tokens(
    cache_creation: u64,
    cache_creation_5m: u64,
    cache_creation_1h: u64,
) -> u64 {
    if cache_creation > 0 {
        cache_creation
    } else {
        cache_creation_5m + cache_creation_1h
    }
}

fn response_status(finish_reason: Option<&str>) -> &'static str {
    match finish_reason {
        Some("length") => "incomplete",
        _ => "completed",
    }
}

fn response_output_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => canonical_json_string(other),
    }
}

const IMAGE_DATA_URL_PREFIX: &str = "data:image/";

/// 若 `text` 含 base64 图片 data URL，返回替换成占位符后的文本；否则 `None`。
fn redact_image_data_urls(text: &str) -> Option<String> {
    if !text.contains(IMAGE_DATA_URL_PREFIX) {
        return None;
    }
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find(IMAGE_DATA_URL_PREFIX) {
        out.push_str(&rest[..start]);
        out.push_str("[image omitted]");
        let tail = &rest[start..];
        // data URL 由 base64 字母表加少量分隔符组成，遇到其它字符即结束。
        let end = tail
            .find(|c: char| {
                !(c.is_ascii_alphanumeric()
                    || matches!(c, '+' | '/' | '=' | ':' | ';' | ',' | '.' | '-' | '_'))
            })
            .unwrap_or(tail.len());
        rest = &tail[end..];
    }
    out.push_str(rest);
    Some(out)
}

/// base64 图片一旦落进文本字段就是灾难：上游会把它当普通文本 tokenize，而 base64
/// 高熵、几乎没有可复用的 BPE merge（约 1.36 字符/token），一张 2MB 的图能膨胀到
/// 约 200 万 token 并直接撑爆上下文窗口。图片的唯一合法归宿是 `image_url` 子树。
///
/// 这是最后一道兜底：出站前扫一遍 body，把漏进文本字段的 data URL 换成占位符。
/// 命中即说明某条协议转换路径有 bug，记诊断日志便于定位。
fn guard_inline_image_data_urls(value: &mut Value) -> bool {
    match value {
        Value::Object(map) => {
            let mut hit = false;
            for (key, child) in map.iter_mut() {
                // image_url 子树是图片的合法归宿，跳过。
                if key == "image_url" {
                    continue;
                }
                hit |= guard_inline_image_data_urls(child);
            }
            hit
        }
        Value::Array(items) => {
            let mut hit = false;
            for item in items {
                hit |= guard_inline_image_data_urls(item);
            }
            hit
        }
        Value::String(text) => match redact_image_data_urls(text) {
            Some(cleaned) => {
                *text = cleaned;
                true
            }
            None => false,
        },
        _ => false,
    }
}

/// tool 输出可能带图 —— `view_image` 的结果就是
/// `function_call_output.output[] = [{"type":"input_image","image_url":"data:image/png;base64,…"}]`。
///
/// 直接走 `response_output_text` 会把整个数组 JSON 序列化成字符串，于是 base64 被当作
/// 普通文本送进上游 tokenizer。base64 是 BPE 最不擅长的输入（高熵、无可复用 merge，
/// 约 1.36 字符/token），一张 2MB 的 PNG 因此膨胀到约 200 万 token 并撑爆上下文窗口；
/// 同一张图走 `image_url` 只需几百 token，因为供应商在 tokenize 之前就把 base64 解码回
/// 像素、按尺寸切 patch 计数。
///
/// 所以这里在**有图时**保留结构化的 `image_url` part，交给
/// `relocate_tool_output_images` 在满足 tool 配对约束的前提下搬到后续 user 消息。
/// 无图时原样返回 `response_output_text` 的结果，保持既有行为不变。
fn tool_output_content(output: &Value) -> Value {
    let Some(parts) = output.as_array() else {
        return json!(response_output_text(output));
    };
    if !parts.iter().any(is_image_part) {
        return json!(response_output_text(output));
    }

    let mut chat_parts = Vec::new();
    for part in parts {
        if is_image_part(part) {
            if let Some(image) = image_part_to_chat(part) {
                chat_parts.push(image);
            }
            continue;
        }
        let text = match part.get("type").and_then(Value::as_str) {
            Some("input_text") | Some("output_text") | Some("text") => part
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            // 非文本非图片的块（结构化工具结果等）保留原有的 JSON 表示，
            // 免得静默丢信息。
            _ => canonical_json_string(part),
        };
        if !text.is_empty() {
            chat_parts.push(json!({ "type": "text", "text": text }));
        }
    }
    Value::Array(chat_parts)
}

fn build_custom_tool_call_history(name: &str, input: &Value) -> (String, String) {
    let input = response_output_text(input);
    if name == "apply_patch" || input.starts_with("*** Begin Patch") {
        let operations = parse_apply_patch_operations(&input);
        if operations.len() == 1 {
            let action = operations[0]
                .get("type")
                .and_then(Value::as_str)
                .and_then(single_apply_patch_action)
                .unwrap_or(CodexPatchProxyAction::Batch);
            return (
                format!("{name}_{}", action.suffix()),
                build_apply_patch_operation_arguments(&operations[0], action),
            );
        }
        return (
            format!("{name}_batch"),
            json!({ "operations": operations, "raw_patch": input }).to_string(),
        );
    }
    (name.to_string(), json!({ "input": input }).to_string())
}

fn reconstruct_custom_tool_call_input_with_context(
    tool_context: &CodexToolContext,
    upstream_name: &str,
    arguments: &str,
) -> String {
    if let Some(spec) = tool_context.custom_tools.get(upstream_name) {
        if spec.kind == CodexCustomToolKind::ApplyPatch {
            return reconstruct_apply_patch_input(spec.proxy_action, arguments);
        }
    }
    reconstruct_custom_tool_call_input(arguments)
}

fn reconstruct_custom_tool_call_input(arguments: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    value
        .get("input")
        .map(response_output_text)
        .unwrap_or_else(|| arguments.to_string())
}

fn reconstruct_apply_patch_input(action: Option<CodexPatchProxyAction>, arguments: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    if let Some(raw_patch) = value
        .get("raw_patch")
        .or_else(|| value.get("patch"))
        .or_else(|| value.get("input"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        return raw_patch.to_string();
    }

    let operations = match action.unwrap_or(CodexPatchProxyAction::Batch) {
        CodexPatchProxyAction::AddFile => vec![json!({
            "type": "add_file",
            "path": value.get("path").and_then(Value::as_str).unwrap_or(""),
            "content": value.get("content").and_then(Value::as_str).unwrap_or("")
        })],
        CodexPatchProxyAction::DeleteFile => vec![json!({
            "type": "delete_file",
            "path": value.get("path").and_then(Value::as_str).unwrap_or("")
        })],
        CodexPatchProxyAction::UpdateFile => vec![json!({
            "type": "update_file",
            "path": value.get("path").and_then(Value::as_str).unwrap_or(""),
            "move_to": value.get("move_to").and_then(Value::as_str).unwrap_or(""),
            "hunks": value.get("hunks").cloned().unwrap_or_else(|| json!([]))
        })],
        CodexPatchProxyAction::ReplaceFile => vec![json!({
            "type": "replace_file",
            "path": value.get("path").and_then(Value::as_str).unwrap_or(""),
            "content": value.get("content").and_then(Value::as_str).unwrap_or("")
        })],
        CodexPatchProxyAction::Batch => value
            .get("operations")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    };

    build_apply_patch_text(&operations)
}

fn build_apply_patch_text(operations: &[Value]) -> String {
    let mut text = String::from("*** Begin Patch");
    for operation in operations {
        let op_type = operation.get("type").and_then(Value::as_str).unwrap_or("");
        let path = operation.get("path").and_then(Value::as_str).unwrap_or("");
        match op_type {
            "add_file" => {
                text.push_str(&format!("\n*** Add File: {path}"));
                for line in operation
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .lines()
                {
                    text.push_str("\n+");
                    text.push_str(line);
                }
            }
            "delete_file" => {
                text.push_str(&format!("\n*** Delete File: {path}"));
            }
            "update_file" => {
                text.push_str(&format!("\n*** Update File: {path}"));
                if let Some(move_to) = operation.get("move_to").and_then(Value::as_str) {
                    if !move_to.is_empty() {
                        text.push_str(&format!("\n*** Move to: {move_to}"));
                    }
                }
                if let Some(hunks) = operation.get("hunks").and_then(Value::as_array) {
                    for hunk in hunks {
                        let context = hunk.get("context").and_then(Value::as_str).unwrap_or("");
                        if context.is_empty() {
                            text.push_str("\n@@");
                        } else {
                            text.push_str(&format!("\n@@ {context}"));
                        }
                        if let Some(lines) = hunk.get("lines").and_then(Value::as_array) {
                            for line in lines {
                                text.push('\n');
                                text.push_str(line_op_prefix(
                                    line.get("op").and_then(Value::as_str).unwrap_or("context"),
                                ));
                                text.push_str(
                                    line.get("text").and_then(Value::as_str).unwrap_or(""),
                                );
                            }
                        }
                    }
                }
            }
            "replace_file" => {
                text.push_str(&format!("\n*** Delete File: {path}"));
                text.push_str(&format!("\n*** Add File: {path}"));
                for line in operation
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .lines()
                {
                    text.push_str("\n+");
                    text.push_str(line);
                }
            }
            _ => {}
        }
    }
    text.push_str("\n*** End Patch");
    text
}

fn line_op_prefix(op: &str) -> &'static str {
    match op {
        "add" => "+",
        "remove" | "delete" => "-",
        _ => " ",
    }
}

fn parse_apply_patch_operations(input: &str) -> Vec<Value> {
    let mut operations = Vec::new();
    let mut current: Option<serde_json::Map<String, Value>> = None;
    let mut content_lines: Vec<String> = Vec::new();
    let mut hunks: Vec<Value> = Vec::new();
    let mut current_hunk: Option<serde_json::Map<String, Value>> = None;
    let mut hunk_lines: Vec<Value> = Vec::new();

    let flush_hunk = |current_hunk: &mut Option<serde_json::Map<String, Value>>,
                      hunk_lines: &mut Vec<Value>,
                      hunks: &mut Vec<Value>| {
        if let Some(mut hunk) = current_hunk.take() {
            hunk.insert("lines".to_string(), json!(std::mem::take(hunk_lines)));
            hunks.push(Value::Object(hunk));
        }
    };
    let flush_operation = |current: &mut Option<serde_json::Map<String, Value>>,
                           content_lines: &mut Vec<String>,
                           hunks: &mut Vec<Value>,
                           operations: &mut Vec<Value>| {
        if let Some(mut operation) = current.take() {
            match operation.get("type").and_then(Value::as_str).unwrap_or("") {
                "add_file" | "replace_file" => {
                    operation.insert("content".to_string(), json!(content_lines.join("\n")));
                }
                "update_file" => {
                    operation.insert("hunks".to_string(), json!(std::mem::take(hunks)));
                }
                _ => {}
            }
            content_lines.clear();
            operations.push(Value::Object(operation));
        }
    };

    for raw_line in input.lines() {
        if raw_line == "*** Begin Patch" || raw_line == "*** End Patch" {
            continue;
        }
        if let Some(path) = raw_line.strip_prefix("*** Add File: ") {
            flush_hunk(&mut current_hunk, &mut hunk_lines, &mut hunks);
            flush_operation(
                &mut current,
                &mut content_lines,
                &mut hunks,
                &mut operations,
            );
            current = Some(serde_json::Map::from_iter([
                ("type".to_string(), json!("add_file")),
                ("path".to_string(), json!(path)),
            ]));
            continue;
        }
        if let Some(path) = raw_line.strip_prefix("*** Delete File: ") {
            flush_hunk(&mut current_hunk, &mut hunk_lines, &mut hunks);
            flush_operation(
                &mut current,
                &mut content_lines,
                &mut hunks,
                &mut operations,
            );
            current = Some(serde_json::Map::from_iter([
                ("type".to_string(), json!("delete_file")),
                ("path".to_string(), json!(path)),
            ]));
            continue;
        }
        if let Some(path) = raw_line.strip_prefix("*** Update File: ") {
            flush_hunk(&mut current_hunk, &mut hunk_lines, &mut hunks);
            flush_operation(
                &mut current,
                &mut content_lines,
                &mut hunks,
                &mut operations,
            );
            current = Some(serde_json::Map::from_iter([
                ("type".to_string(), json!("update_file")),
                ("path".to_string(), json!(path)),
            ]));
            continue;
        }
        if let Some(path) = raw_line.strip_prefix("*** Move to: ") {
            if let Some(operation) = current.as_mut() {
                operation.insert("move_to".to_string(), json!(path));
            }
            continue;
        }
        if raw_line.starts_with("@@") {
            flush_hunk(&mut current_hunk, &mut hunk_lines, &mut hunks);
            let context = raw_line.strip_prefix("@@").unwrap_or("").trim().to_string();
            current_hunk = Some(serde_json::Map::from_iter([(
                "context".to_string(),
                json!(context),
            )]));
            continue;
        }
        if let Some(operation) = current.as_ref() {
            match operation.get("type").and_then(Value::as_str).unwrap_or("") {
                "add_file" | "replace_file" => {
                    if let Some(line) = raw_line.strip_prefix('+') {
                        content_lines.push(line.to_string());
                    }
                }
                "update_file" => {
                    let (op, text) = match raw_line.chars().next() {
                        Some('+') => ("add", &raw_line[1..]),
                        Some('-') => ("remove", &raw_line[1..]),
                        Some(' ') => ("context", &raw_line[1..]),
                        _ => ("context", raw_line),
                    };
                    hunk_lines.push(json!({ "op": op, "text": text }));
                }
                _ => {}
            }
        }
    }

    flush_hunk(&mut current_hunk, &mut hunk_lines, &mut hunks);
    flush_operation(
        &mut current,
        &mut content_lines,
        &mut hunks,
        &mut operations,
    );
    operations
}

fn single_apply_patch_action(op_type: &str) -> Option<CodexPatchProxyAction> {
    match op_type {
        "add_file" => Some(CodexPatchProxyAction::AddFile),
        "delete_file" => Some(CodexPatchProxyAction::DeleteFile),
        "update_file" => Some(CodexPatchProxyAction::UpdateFile),
        "replace_file" => Some(CodexPatchProxyAction::ReplaceFile),
        _ => None,
    }
}

fn build_apply_patch_operation_arguments(
    operation: &Value,
    action: CodexPatchProxyAction,
) -> String {
    match action {
        CodexPatchProxyAction::AddFile | CodexPatchProxyAction::ReplaceFile => json!({
            "content": operation.get("content").and_then(Value::as_str).unwrap_or(""),
            "path": operation.get("path").and_then(Value::as_str).unwrap_or("")
        })
        .to_string(),
        CodexPatchProxyAction::DeleteFile => json!({
            "path": operation.get("path").and_then(Value::as_str).unwrap_or("")
        })
        .to_string(),
        CodexPatchProxyAction::UpdateFile => {
            let mut args = json!({
                "hunks": operation.get("hunks").cloned().unwrap_or_else(|| json!([])),
                "path": operation.get("path").and_then(Value::as_str).unwrap_or("")
            });
            if let Some(move_to) = operation.get("move_to").and_then(Value::as_str) {
                if !move_to.is_empty() {
                    args["move_to"] = json!(move_to);
                }
            }
            args.to_string()
        }
        CodexPatchProxyAction::Batch => json!({ "operations": [operation.clone()] }).to_string(),
    }
}

fn copy_response_request_fields(response: &mut Value, original_request: Option<&Value>) {
    let Some(original_request) = original_request else {
        return;
    };
    for key in [
        "instructions",
        "input",
        "max_output_tokens",
        "parallel_tool_calls",
        "previous_response_id",
        "reasoning",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
        "metadata",
    ] {
        if let Some(value) = original_request.get(key) {
            response[key] = value.clone();
        }
    }
}

fn responses_arguments_to_chat(value: &Value) -> String {
    match value {
        Value::String(text) => normalize_chat_tool_arguments_string(text),
        Value::Object(_) => canonical_json_string(value),
        Value::Null => "{}".to_string(),
        other => canonical_json_string(&json!({ "input": other })),
    }
}

fn normalize_chat_tool_arguments_string(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(_)) => trimmed.to_string(),
        Ok(value) => canonical_json_string(&json!({ "input": value })),
        Err(_) => canonical_json_string(&json!({ "input": text })),
    }
}

fn instruction_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.as_str())
            })
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        other => other.as_str().unwrap_or_default().to_string(),
    }
}

fn canonical_json_string(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => serde_json::to_string(value).unwrap_or_default(),
        Value::Array(values) => {
            let parts = values.iter().map(canonical_json_string).collect::<Vec<_>>();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut entries = map.iter().collect::<Vec<_>>();
            entries.sort_by_key(|(key, _)| *key);
            let parts = entries
                .into_iter()
                .map(|(key, value)| {
                    let key = serde_json::to_string(key).unwrap_or_default();
                    format!("{key}:{}", canonical_json_string(value))
                })
                .collect::<Vec<_>>();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn apply_chat_reasoning_options(result: &mut Value, body: &Value, model: &str) {
    let Some(reasoning_enabled) = reasoning_requested(body) else {
        return;
    };
    let style = infer_chat_reasoning_style(model);

    match style {
        ChatReasoningStyle::Thinking => {
            result["thinking"] = json!({
                "type": if reasoning_enabled { "enabled" } else { "disabled" }
            });
        }
        ChatReasoningStyle::EnableThinking => {
            result["enable_thinking"] = json!(reasoning_enabled);
        }
        ChatReasoningStyle::ReasoningSplit => {
            result["reasoning_split"] = json!(reasoning_enabled);
        }
        _ => {}
    }

    if !reasoning_enabled {
        if style == ChatReasoningStyle::OpenRouter {
            result["reasoning"] = json!({ "effort": "none" });
        }
        return;
    }

    let Some(effort) = body.pointer("/reasoning/effort").and_then(Value::as_str) else {
        return;
    };
    let Some(mapped) = map_chat_reasoning_effort(effort, style) else {
        return;
    };

    match style {
        ChatReasoningStyle::OpenRouter => {
            result["reasoning"] = json!({ "effort": mapped });
        }
        ChatReasoningStyle::DeepSeek
        | ChatReasoningStyle::LowHigh
        | ChatReasoningStyle::Default
            if supports_reasoning_effort(model) =>
        {
            result["reasoning_effort"] = json!(mapped);
        }
        // Kimi For Coding (K3 / K2.7 Code): 官方接受 reasoning_effort 三档
        // low/high/max (默认 high), 且服务端会把 medium→high、xhigh→max。
        // 仅限 for-coding 模型 ID, 避免给 glm/mimo/kimi-k2 等其它
        // Thinking 方言上游误发该字段。
        ChatReasoningStyle::Thinking if is_kimi_coding_model(model) => {
            result["reasoning_effort"] = json!(mapped);
        }
        _ => {}
    }
}

fn reasoning_requested(body: &Value) -> Option<bool> {
    if let Some(effort) = body.pointer("/reasoning/effort").and_then(Value::as_str) {
        return Some(!matches!(
            effort.trim().to_ascii_lowercase().as_str(),
            "none" | "off" | "disabled"
        ));
    }

    body.get("reasoning").map(|value| !value.is_null())
}

fn infer_chat_reasoning_style(model: &str) -> ChatReasoningStyle {
    let model = model.to_ascii_lowercase();
    if model.contains("openrouter") || model.starts_with("openrouter/") {
        return ChatReasoningStyle::OpenRouter;
    }
    if model.contains("deepseek") {
        return ChatReasoningStyle::DeepSeek;
    }
    if model.contains("qwen") || model.contains("dashscope") || model.contains("bailian") {
        return ChatReasoningStyle::EnableThinking;
    }
    if model.contains("kimi")
        || model.contains("moonshot")
        || model.starts_with("k3")
        || model.contains("glm")
        || model.contains("zhipu")
        || model.contains("z.ai")
        || model.contains("mimo")
    {
        return ChatReasoningStyle::Thinking;
    }
    if model.contains("minimax") {
        return ChatReasoningStyle::ReasoningSplit;
    }
    if model.contains("siliconflow") {
        return ChatReasoningStyle::EnableThinking;
    }
    if model.contains("stepfun") || model.contains("step-3.5-flash-2603") {
        return ChatReasoningStyle::LowHigh;
    }
    ChatReasoningStyle::Default
}

fn map_chat_reasoning_effort(effort: &str, style: ChatReasoningStyle) -> Option<&'static str> {
    let effort = effort.trim().to_ascii_lowercase();
    if matches!(effort.as_str(), "none" | "off" | "disabled") {
        return None;
    }

    match style {
        ChatReasoningStyle::DeepSeek => match effort.as_str() {
            "max" | "xhigh" => Some("max"),
            _ => Some("high"),
        },
        ChatReasoningStyle::LowHigh => match effort.as_str() {
            "minimal" | "low" => Some("low"),
            _ => Some("high"),
        },
        ChatReasoningStyle::OpenRouter => match effort.as_str() {
            "max" | "xhigh" => Some("xhigh"),
            "high" => Some("high"),
            "medium" => Some("medium"),
            "low" => Some("low"),
            "minimal" => Some("minimal"),
            _ => None,
        },
        // Kimi For Coding 官方映射: minimal/low→low, medium/high→high,
        // xhigh/max→max。注意不能直接透传 "minimal", 服务端不认会 400。
        ChatReasoningStyle::Thinking => match effort.as_str() {
            "minimal" | "low" => Some("low"),
            "medium" | "high" => Some("high"),
            "xhigh" | "max" => Some("max"),
            _ => None,
        },
        _ => match effort.as_str() {
            "minimal" => Some("minimal"),
            "low" => Some("low"),
            "medium" => Some("medium"),
            "high" => Some("high"),
            "xhigh" => Some("xhigh"),
            "max" => Some("max"),
            _ => None,
        },
    }
}

/// Kimi For Coding 专属模型 ID(k3 / k3-256k / kimi-for-coding[-highspeed])。
/// 只有这些上游接受 `reasoning_effort` 三档; kimi-k2-thinking 等旧模型
/// 仍只发 thinking 开关。
fn is_kimi_coding_model(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    model.starts_with("k3") || model.contains("for-coding")
}

fn supports_reasoning_effort(model: &str) -> bool {
    is_openai_o_series(model)
        || model
            .to_lowercase()
            .strip_prefix("gpt-")
            .and_then(|rest| rest.chars().next())
            .is_some_and(|ch| ch.is_ascii_digit() && ch >= '5')
        || infer_chat_reasoning_style(model) == ChatReasoningStyle::DeepSeek
        || infer_chat_reasoning_style(model) == ChatReasoningStyle::LowHigh
}

fn is_openai_o_series(model: &str) -> bool {
    model.len() > 1
        && model.starts_with('o')
        && model
            .as_bytes()
            .get(1)
            .is_some_and(|byte| byte.is_ascii_digit())
}

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::OnceLock;

static ANTHROPIC_MODELS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
static JOYCODE_MODEL_IDS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
static JOYCODE_RESPONSES_MODELS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

pub fn register_joycode_model(model_id: String) {
    let mutex = JOYCODE_MODEL_IDS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(mut guard) = mutex.lock() {
        guard.insert(model_id);
    }
}

pub fn register_joycode_model_metadata(model: &Value) -> Option<String> {
    let model_id = model
        .get("chatApiModel")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model_id| !model_id.is_empty())?
        .to_string();
    register_joycode_model(model_id.clone());

    let adapter = model
        .get("extJson")
        .and_then(|ext| ext.get("adapterType"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            model
                .get("ext")
                .and_then(Value::as_str)
                .and_then(|ext| serde_json::from_str::<Value>(ext).ok())
                .and_then(|ext| {
                    ext.get("adapterType")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
        });
    match adapter.as_deref() {
        Some("anthropic") => register_anthropic_model(model_id.clone()),
        Some("openai-response") => register_joycode_responses_model(model_id.clone()),
        _ => {}
    }
    Some(model_id)
}

pub fn is_joycode_model_registered(model_id: &str) -> bool {
    let mutex = JOYCODE_MODEL_IDS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(guard) = mutex.lock() {
        guard.contains(model_id)
    } else {
        false
    }
}

pub fn init_model_lists_from_profile(profile: &crate::settings::RelayProfile) {
    let list_str = &profile.model_list;
    let model = &profile.model;

    let mut models = Vec::new();
    for part in list_str.split(['\r', '\n', ',']) {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            models.push(trimmed.to_string());
        }
    }
    let trimmed_model = model.trim();
    if !trimmed_model.is_empty() {
        models.push(trimmed_model.to_string());
    }

    for model in models {
        register_joycode_model(model.clone());
        if model.to_ascii_lowercase().contains("claude") {
            register_anthropic_model(model.clone());
        }
        if model.to_ascii_lowercase().ends_with("-sol") {
            register_joycode_responses_model(model);
        }
    }
}

pub fn register_joycode_responses_model(model_id: String) {
    let mutex = JOYCODE_RESPONSES_MODELS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(mut guard) = mutex.lock() {
        guard.insert(model_id.to_ascii_lowercase());
    }
}

pub fn is_joycode_responses_model(model_id: &str) -> bool {
    let normalized = model_id.trim().to_ascii_lowercase();
    let mutex = JOYCODE_RESPONSES_MODELS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(guard) = mutex.lock()
        && guard.contains(&normalized)
    {
        return true;
    }
    normalized == "gpt-5.6" || normalized == "gpt-5.6 sol" || normalized.ends_with("-sol")
}

pub fn register_anthropic_model(model_id: String) {
    let mutex = ANTHROPIC_MODELS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(mut guard) = mutex.lock() {
        guard.insert(model_id);
    }
}

pub fn is_anthropic_model(model_id: &str) -> bool {
    let mutex = ANTHROPIC_MODELS.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(guard) = mutex.lock() {
        if guard.contains(model_id) {
            return true;
        }
    }
    model_id.to_lowercase().contains("claude")
}

pub fn is_joycode_model(model_id: &str, profile: &crate::settings::RelayProfile) -> bool {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_lowercase();

    if is_joycode_model_registered(trimmed) || is_joycode_model_registered(&format!("{trimmed}-hq"))
    {
        return true;
    }

    let profile_model = profile.model.trim();
    if !profile_model.is_empty()
        && (profile_model.eq_ignore_ascii_case(trimmed)
            || format!("{profile_model}-hq").eq_ignore_ascii_case(trimmed))
    {
        return true;
    }

    for part in profile.model_list.split(['\r', '\n', ',']) {
        let p = part.trim();
        if !p.is_empty()
            && (p.eq_ignore_ascii_case(trimmed) || format!("{p}-hq").eq_ignore_ascii_case(trimmed))
        {
            return true;
        }
    }

    if lower.contains("kimi")
        || lower.contains("claude")
        || lower.contains("-sol")
        || lower.contains("-hq")
        || lower == "joycode"
        || lower == "custom"
        || lower.starts_with("gpt-5")
    {
        return true;
    }

    false
}

pub fn clean_and_convert_image_url(url_str: &str) -> String {
    let url_str = url_str.trim();
    if let Some(stripped) = url_str.strip_prefix("data:") {
        if let Some((media_type, rest)) = stripped.split_once(";base64,") {
            let cleaned_data: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
            return format!("data:{};base64,{}", media_type, cleaned_data);
        }
    }
    url_str.to_string()
}

pub fn openai_to_anthropic_request(body: Value) -> Value {
    let mut anthropic_body = serde_json::json!({});

    if let Some(model) = body.get("model") {
        anthropic_body["model"] = model.clone();
    }

    let mut system_text = String::new();
    let mut messages: Vec<Value> = Vec::new();
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs {
            let role = match msg.get("role").and_then(Value::as_str) {
                Some(r) => r,
                None => continue,
            };

            if role == "system" {
                if let Some(content) = msg.get("content").and_then(Value::as_str) {
                    if !system_text.is_empty() {
                        system_text.push_str("\n");
                    }
                    system_text.push_str(content);
                }
            } else if role == "assistant" {
                // Convert assistant messages: handle tool_calls -> tool_use content blocks
                let mut content_blocks: Vec<Value> = Vec::new();

                // Preserve text content
                if let Some(content) = msg.get("content") {
                    if let Some(text) = content.as_str() {
                        if !text.is_empty() {
                            content_blocks.push(json!({"type": "text", "text": text}));
                        }
                    } else if let Some(arr) = content.as_array() {
                        for item in arr {
                            if let Some(item_type) = item.get("type").and_then(Value::as_str) {
                                if item_type == "text" {
                                    content_blocks.push(item.clone());
                                }
                            }
                        }
                    }
                }

                // Convert tool_calls to Anthropic tool_use blocks
                if let Some(tool_calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tool_calls {
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if let Some(func) = tc.get("function") {
                            let name = func
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let input: Value = func
                                .get("arguments")
                                .and_then(Value::as_str)
                                .and_then(|s| serde_json::from_str(s).ok())
                                .unwrap_or_else(|| json!({}));
                            content_blocks.push(json!({
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": input
                            }));
                        }
                    }
                }

                if !content_blocks.is_empty() {
                    messages.push(json!({
                        "role": "assistant",
                        "content": content_blocks
                    }));
                } else {
                    messages.push(json!({"role": "assistant", "content": ""}));
                }
            } else if role == "tool" {
                // Convert role:"tool" -> role:"user" with tool_result content block
                let tool_call_id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let content_str = msg
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tool_result_block = json!({
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": content_str
                });

                // Merge consecutive tool results into a single user message
                let should_merge = messages
                    .last()
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
                    .map(|r| r == "user")
                    .unwrap_or(false)
                    && messages
                        .last()
                        .and_then(|m| m.get("content"))
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .and_then(|item| item.get("type"))
                        .and_then(Value::as_str)
                        .map(|t| t == "tool_result")
                        .unwrap_or(false);

                if should_merge {
                    if let Some(last_msg) = messages.last_mut() {
                        if let Some(arr) = last_msg.get_mut("content").and_then(Value::as_array_mut)
                        {
                            arr.push(tool_result_block);
                        }
                    }
                } else {
                    messages.push(json!({
                        "role": "user",
                        "content": [tool_result_block]
                    }));
                }
            } else if role == "user" {
                // User messages: convert image_url format
                let mut new_msg = msg.clone();
                if let Some(content) = msg.get("content") {
                    if let Some(arr) = content.as_array() {
                        let mut new_arr = Vec::new();
                        for item in arr {
                            if let Some(item_type) = item.get("type").and_then(Value::as_str) {
                                if item_type == "image_url" {
                                    if let Some(image_url_obj) = item.get("image_url") {
                                        if let Some(url_str) =
                                            image_url_obj.get("url").and_then(Value::as_str)
                                        {
                                            let cleaned_url = clean_and_convert_image_url(url_str);
                                            if let Some(stripped) =
                                                cleaned_url.strip_prefix("data:")
                                            {
                                                if let Some((media_type, rest)) =
                                                    stripped.split_once(";base64,")
                                                {
                                                    new_arr.push(serde_json::json!({
                                                        "type": "image",
                                                        "source": {
                                                            "type": "base64",
                                                            "media_type": media_type,
                                                            "data": rest
                                                        }
                                                    }));
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                } else if item_type == "text" {
                                    new_arr.push(item.clone());
                                    continue;
                                }
                            }
                            new_arr.push(item.clone());
                        }
                        new_msg["content"] = Value::Array(new_arr);
                    } else if let Some(content_str) = content.as_str() {
                        new_msg["content"] = Value::String(content_str.to_string());
                    }
                }
                // Remove OpenAI-specific fields that Anthropic doesn't recognize
                if let Some(obj) = new_msg.as_object_mut() {
                    obj.remove("name");
                }
                messages.push(new_msg);
            } else {
                messages.push(msg.clone());
            }
        }
    }
    if !system_text.is_empty() {
        anthropic_body["system"] = json!([{
            "type": "text",
            "text": system_text,
            "cache_control": {"type": "ephemeral"}
        }]);
    }
    apply_joycode_anthropic_cache_breakpoints(&mut messages);
    anthropic_body["messages"] = Value::Array(messages);

    // Convert tools: OpenAI function format -> Anthropic tool format
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let mut anthropic_tools: Vec<Value> = Vec::new();
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) == Some("function") {
                if let Some(func) = tool.get("function") {
                    let name = func.get("name").cloned().unwrap_or(json!(""));
                    let description = func.get("description").cloned().unwrap_or(json!(""));
                    let input_schema = func
                        .get("parameters")
                        .cloned()
                        .unwrap_or(json!({"type": "object", "properties": {}}));
                    anthropic_tools.push(json!({
                        "name": name,
                        "description": description,
                        "input_schema": input_schema
                    }));
                }
            }
        }
        if !anthropic_tools.is_empty() {
            anthropic_body["tools"] = Value::Array(anthropic_tools);
        }
    }

    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(4000);
    anthropic_body["max_tokens"] = Value::Number(serde_json::Number::from(max_tokens));

    for key in ["temperature", "top_p", "stream"] {
        if let Some(val) = body.get(key) {
            anthropic_body[key] = val.clone();
        }
    }

    let model_lower = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_lowercase();
    if model_lower.contains("claude-3-7") || model_lower.contains("claude-3.7") {
        anthropic_body["thinking"] = serde_json::json!({
            "type": "disabled"
        });
    }

    anthropic_body
}

fn apply_joycode_anthropic_cache_breakpoints(messages: &mut [Value]) {
    let cache_start = messages.len().saturating_sub(2);
    for message in &mut messages[cache_start..] {
        let Some(content) = message.get_mut("content") else {
            continue;
        };
        match content {
            Value::String(text) => {
                *content = json!([{
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral"}
                }]);
            }
            Value::Array(blocks) => {
                if let Some(last_block) = blocks.last_mut()
                    && let Some(last_block) = last_block.as_object_mut()
                {
                    last_block.insert("cache_control".to_string(), json!({"type": "ephemeral"}));
                }
            }
            _ => {}
        }
    }
}

fn anthropic_usage_to_openai_usage(usage: Option<&Value>) -> Value {
    let usage = usage.unwrap_or(&Value::Null);
    let input_tokens = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .get("cache_read_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation = usage
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt_tokens = input_tokens + cache_read + cache_creation;
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation
    })
}

pub fn anthropic_to_openai_response(body: Value) -> Value {
    if let Some(error) = body.get("error") {
        return serde_json::json!({
            "error": {
                "message": error.get("message").and_then(Value::as_str).unwrap_or("Unknown Anthropic error"),
                "type": error.get("type").and_then(Value::as_str).unwrap_or("anthropic_error"),
                "code": error.get("code").and_then(Value::as_str)
            }
        });
    }

    let id = body.get("id").and_then(Value::as_str).unwrap_or("");
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");

    let mut text_content = String::new();
    if let Some(content_array) = body.get("content").and_then(Value::as_array) {
        for block in content_array {
            if block.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    text_content.push_str(text);
                }
            }
        }
    }

    let usage = anthropic_usage_to_openai_usage(body.get("usage"));

    serde_json::json!({
        "id": id,
        "object": "chat.completion",
        "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text_content
                },
                "finish_reason": "stop"
            }
        ],
        "usage": usage
    })
}

pub struct AnthropicToOpenAiSseTranslator {
    buffer: String,
    tool_blocks: std::collections::HashMap<u32, (String, String)>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_input_tokens: u64,
    cache_creation_input_tokens: u64,
}

impl Default for AnthropicToOpenAiSseTranslator {
    fn default() -> Self {
        Self {
            buffer: String::new(),
            tool_blocks: std::collections::HashMap::new(),
            input_tokens: 0,
            output_tokens: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
        }
    }
}

impl AnthropicToOpenAiSseTranslator {
    fn update_usage(&mut self, usage: &Value) {
        if let Some(value) = usage.get("input_tokens").and_then(Value::as_u64) {
            self.input_tokens = value;
        }
        if let Some(value) = usage.get("output_tokens").and_then(Value::as_u64) {
            self.output_tokens = value;
        }
        if let Some(value) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
            self.cache_read_input_tokens = value;
        }
        if let Some(value) = usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
        {
            self.cache_creation_input_tokens = value;
        }
    }

    fn openai_usage(&self) -> Value {
        anthropic_usage_to_openai_usage(Some(&json!({
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens
        })))
    }

    fn usage_chunk(&self) -> Value {
        json!({
            "id": "chatcmpl-anthropic",
            "object": "chat.completion.chunk",
            "created": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_secs())
                .unwrap_or(0),
            "model": "claude",
            "choices": [],
            "usage": self.openai_usage()
        })
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.buffer.push_str(&String::from_utf8_lossy(bytes));
        let mut output = String::new();

        while let Some(block) = take_sse_block(&mut self.buffer) {
            if block.trim().is_empty() {
                continue;
            }

            for line in block.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }

                let mut rest = if let Some(stripped) = line.strip_prefix("data:") {
                    stripped.trim()
                } else {
                    line
                };

                let mut is_json_data = false;
                if let Some(stripped) = rest.strip_prefix("data:") {
                    rest = stripped.trim();
                    is_json_data = true;
                }

                if rest == "[DONE]" {
                    output.push_str("data: [DONE]\n\n");
                    continue;
                }

                if is_json_data {
                    let Ok(anthropic_val) = serde_json::from_str::<Value>(rest) else {
                        continue;
                    };

                    if let Some(event_type) = anthropic_val.get("type").and_then(Value::as_str) {
                        match event_type {
                            "message_start" => {
                                if let Some(usage) = anthropic_val
                                    .get("message")
                                    .and_then(|message| message.get("usage"))
                                {
                                    self.update_usage(usage);
                                    output.push_str(&format!("data: {}\n\n", self.usage_chunk()));
                                }
                            }
                            "content_block_start" => {
                                if let Some(index) =
                                    anthropic_val.get("index").and_then(Value::as_u64)
                                {
                                    if let Some(content_block) = anthropic_val.get("content_block")
                                    {
                                        if content_block.get("type").and_then(Value::as_str)
                                            == Some("tool_use")
                                        {
                                            let id = content_block
                                                .get("id")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_string();
                                            let name = content_block
                                                .get("name")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_string();
                                            self.tool_blocks
                                                .insert(index as u32, (id.clone(), name.clone()));

                                            let openai_chunk = serde_json::json!({
                                                "id": "chatcmpl-anthropic",
                                                "object": "chat.completion.chunk",
                                                "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                                                "model": "claude",
                                                "choices": [
                                                    {
                                                        "index": 0,
                                                        "delta": {
                                                            "tool_calls": [
                                                                {
                                                                    "index": index as u32,
                                                                    "id": id,
                                                                    "type": "function",
                                                                    "function": {
                                                                        "name": name,
                                                                        "arguments": ""
                                                                    }
                                                                }
                                                            ]
                                                        }
                                                    }
                                                ]
                                            });
                                            output.push_str(&format!(
                                                "data: {}\n\n",
                                                openai_chunk.to_string()
                                            ));
                                        }
                                    }
                                }
                            }
                            "content_block_delta" => {
                                let delta_type = anthropic_val
                                    .get("delta")
                                    .and_then(|d| d.get("type"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if delta_type == "thinking_delta" {
                                    // Anthropic thinking block → OpenAI reasoning_content
                                    if let Some(thinking) = anthropic_val
                                        .get("delta")
                                        .and_then(|d| d.get("thinking"))
                                        .and_then(Value::as_str)
                                    {
                                        let openai_chunk = serde_json::json!({
                                            "id": "chatcmpl-anthropic",
                                            "object": "chat.completion.chunk",
                                            "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                                            "model": "claude",
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "reasoning_content": thinking
                                                    }
                                                }
                                            ]
                                        });
                                        output.push_str(&format!(
                                            "data: {}\n\n",
                                            openai_chunk.to_string()
                                        ));
                                    }
                                } else if delta_type == "text_delta" || delta_type == "text" {
                                    if let Some(text) = anthropic_val
                                        .get("delta")
                                        .and_then(|d| d.get("text"))
                                        .and_then(Value::as_str)
                                    {
                                        // Anthropic text block → OpenAI content
                                        let openai_chunk = serde_json::json!({
                                            "id": "chatcmpl-anthropic",
                                            "object": "chat.completion.chunk",
                                            "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                                            "model": "claude",
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "content": text
                                                    }
                                                }
                                            ]
                                        });
                                        output.push_str(&format!(
                                            "data: {}\n\n",
                                            openai_chunk.to_string()
                                        ));
                                    }
                                } else if delta_type == "input_json_delta" {
                                    if let Some(partial_json) = anthropic_val
                                        .get("delta")
                                        .and_then(|d| d.get("partial_json"))
                                        .and_then(Value::as_str)
                                    {
                                        if let Some(index) =
                                            anthropic_val.get("index").and_then(Value::as_u64)
                                        {
                                            let openai_chunk = serde_json::json!({
                                                "id": "chatcmpl-anthropic",
                                                "object": "chat.completion.chunk",
                                                "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                                                "model": "claude",
                                                "choices": [
                                                    {
                                                        "index": 0,
                                                        "delta": {
                                                            "tool_calls": [
                                                                {
                                                                    "index": index as u32,
                                                                    "function": {
                                                                        "arguments": partial_json
                                                                    }
                                                                }
                                                            ]
                                                        }
                                                    }
                                                ]
                                            });
                                            output.push_str(&format!(
                                                "data: {}\n\n",
                                                openai_chunk.to_string()
                                            ));
                                        }
                                    }
                                }
                            }
                            "message_delta" => {
                                if let Some(usage) = anthropic_val.get("usage") {
                                    self.update_usage(usage);
                                }
                                let stop_reason = anthropic_val
                                    .get("delta")
                                    .and_then(|d| d.get("stop_reason"))
                                    .and_then(Value::as_str);
                                let finish_reason = if stop_reason == Some("tool_use") {
                                    "tool_calls"
                                } else {
                                    "stop"
                                };
                                let openai_chunk = serde_json::json!({
                                    "id": "chatcmpl-anthropic",
                                    "object": "chat.completion.chunk",
                                    "created": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                                    "model": "claude",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": finish_reason
                                        }
                                    ],
                                    "usage": self.openai_usage()
                                });
                                output.push_str(&format!("data: {}\n\n", openai_chunk.to_string()));
                            }
                            "message_stop" => {
                                output.push_str("data: [DONE]\n\n");
                            }
                            "error" => {
                                let error_msg = anthropic_val
                                    .get("error")
                                    .and_then(|e| e.get("message"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("Unknown Anthropic error");
                                let openai_error = serde_json::json!({
                                    "error": {
                                        "message": error_msg,
                                        "type": "anthropic_error"
                                    }
                                });
                                output.push_str(&format!("data: {}\n\n", openai_error.to_string()));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        output.into_bytes()
    }
}

pub struct LatestUsageInfo {
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub conversation_id: String,
}

static LATEST_USAGE: std::sync::OnceLock<std::sync::Mutex<Option<LatestUsageInfo>>> =
    std::sync::OnceLock::new();

pub fn set_latest_usage(info: LatestUsageInfo) {
    let mutex = LATEST_USAGE.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = mutex.lock() {
        *guard = Some(info);
    }
}

pub fn get_model_context_limit(model: &str) -> u32 {
    let model_lower = model.to_lowercase();
    if model_lower.contains("sonnet")
        || model_lower.contains("haiku")
        || model_lower.contains("opus")
        || model_lower.contains("claude-3")
    {
        200_000
    } else if model_lower.contains("deepseek") {
        64_000
    } else if model_lower.contains("gemini") {
        1_000_000
    } else {
        128_000
    }
}

pub fn get_latest_usage_json() -> serde_json::Value {
    let mutex = LATEST_USAGE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = mutex.lock() {
        if let Some(info) = &*guard {
            serde_json::json!({
                "status": "ok",
                "model": info.model,
                "prompt_tokens": info.prompt_tokens,
                "completion_tokens": info.completion_tokens,
                "total_tokens": info.total_tokens,
                "context_limit": get_model_context_limit(&info.model),
                "conversation_id": info.conversation_id,
            })
        } else {
            serde_json::json!({
                "status": "none"
            })
        }
    } else {
        serde_json::json!({
            "status": "error",
            "message": "failed to lock latest usage mutex"
        })
    }
}

fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut block_key = [0u8; 64];
    if key.len() > 64 {
        let hash = Sha256::digest(key);
        block_key[..32].copy_from_slice(&hash);
    } else {
        block_key[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block_key[i];
        opad[i] ^= block_key[i];
    }

    let mut inner_hasher = Sha256::new();
    inner_hasher.update(&ipad);
    inner_hasher.update(message);
    let inner_hash = inner_hasher.finalize();

    let mut outer_hasher = Sha256::new();
    outer_hasher.update(&opad);
    outer_hasher.update(&inner_hash);

    let result = outer_hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&result);
    out
}

pub fn sign_joycode_gateway_url(base_url: &str, function_id: &str) -> String {
    let base_url = base_url.trim().trim_end_matches('/');
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let string_to_sign = format!("joycode_ide&{}&{}", function_id, t);
    let key = b"0691a3f0b37b4a85aeb63ad0fc7db3ed";
    let sign_bytes = hmac_sha256(key, string_to_sign.as_bytes());

    let mut sign = String::with_capacity(64);
    for byte in sign_bytes {
        sign.push_str(&format!("{:02x}", byte));
    }

    format!(
        "{}/api?appid=joycode_ide&functionId={}&t={}&sign={}",
        base_url, function_id, t, sign
    )
}

struct KeyCandidate {
    key: String,
    timestamp: String,
    login_type: Option<String>,
    source_priority: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoycodeCredentials {
    pub pt_key: String,
    pub login_type: String,
}

const JOYCODE_EDITOR_STATE_KEY: &str = "JoyCode.joycoder-editor";
const JOYCODE_EDITOR_LOGIN_INFO_PATH_KEY: &str = "JoyCode.joycoder-editor/jdhLoginInfo";
const JOYCODE_LEGACY_STATE_KEY: &str = "JoyCoder.joycoder-fe";

fn parse_ptkey_timestamp(key: &str) -> Option<String> {
    let parts: Vec<&str> = key.split('.').collect();
    if parts.len() >= 3 {
        let last_part = parts[2];
        if let Some(idx) = last_part.find("202") {
            let time_str = &last_part[idx..];
            if time_str.len() >= 14 {
                return Some(time_str[0..14].to_string());
            }
        }
    }
    None
}

fn get_ptkey_from_jetbrains_xml(path: &std::path::Path) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    let marker = "name=\"userToken\" value=\"";
    if let Some(idx) = content.find(marker) {
        let val_start = idx + marker.len();
        if let Some(val_end) = content[val_start..].find('"') {
            let full_val = &content[val_start..val_start + val_end];
            if let Some(eq_idx) = full_val.find('=') {
                let key = full_val[eq_idx + 1..].trim().to_string();
                if !key.is_empty() {
                    return Some(key);
                }
            }
        }
    }
    None
}

fn get_jetbrains_options_xml_paths() -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    if let Some(home) = directories::BaseDirs::new().map(|dirs| dirs.home_dir().to_path_buf()) {
        let jetbrains_dir = home.join("Library/Application Support/JetBrains");
        if jetbrains_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(jetbrains_dir) {
                for entry in entries.flatten() {
                    let options_dir = entry.path().join("options");
                    if options_dir.exists() {
                        if let Ok(xml_entries) = std::fs::read_dir(options_dir) {
                            for xml_entry in xml_entries.flatten() {
                                let filename = xml_entry.file_name().to_string_lossy().to_string();
                                if filename.contains("JoyCoderSettings")
                                    && filename.ends_with(".xml")
                                {
                                    paths.push(xml_entry.path());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(appdata) = std::env::var_os("APPDATA").map(std::path::PathBuf::from) {
        let jetbrains_dir = appdata.join("JetBrains");
        if jetbrains_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(jetbrains_dir) {
                for entry in entries.flatten() {
                    let options_dir = entry.path().join("options");
                    if options_dir.exists() {
                        if let Ok(xml_entries) = std::fs::read_dir(options_dir) {
                            for xml_entry in xml_entries.flatten() {
                                let filename = xml_entry.file_name().to_string_lossy().to_string();
                                if filename.contains("JoyCoderSettings")
                                    && filename.ends_with(".xml")
                                {
                                    paths.push(xml_entry.path());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    paths
}

pub fn get_logintype_for_ptkey(ptkey: &str) -> &'static str {
    if ptkey.starts_with("BJ.") {
        "ERP"
    } else {
        "N_PIN_PC"
    }
}

fn parse_joycode_login_info(value: &Value) -> Option<(String, Option<String>)> {
    match value {
        Value::Object(object) => {
            let pt_key = object
                .get("pt_key")
                .or_else(|| object.get("ptKey"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|key| !key.is_empty());
            if let Some(pt_key) = pt_key {
                let login_type = object
                    .get("loginType")
                    .or_else(|| object.get("login_type"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|login_type| !login_type.is_empty())
                    .map(str::to_string);
                return Some((pt_key.to_string(), login_type));
            }

            object
                .get("jdhLoginInfo")
                .and_then(parse_joycode_login_info)
        }
        Value::String(raw) => serde_json::from_str::<Value>(raw)
            .ok()
            .and_then(|parsed| parse_joycode_login_info(&parsed))
            .or_else(|| {
                let pt_key = raw.trim();
                (!pt_key.is_empty()).then(|| (pt_key.to_string(), None))
            }),
        _ => None,
    }
}

fn get_joycode_credentials_from_vscdb(path: &std::path::Path) -> Vec<KeyCandidate> {
    let Ok(conn) = rusqlite::Connection::open_with_flags(
        path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return Vec::new();
    };

    let mut candidates = Vec::new();
    for (storage_key, source_priority) in [
        (JOYCODE_EDITOR_STATE_KEY, 40),
        (JOYCODE_EDITOR_LOGIN_INFO_PATH_KEY, 30),
        (JOYCODE_LEGACY_STATE_KEY, 20),
    ] {
        let Ok(mut stmt) = conn.prepare("SELECT value FROM ItemTable WHERE key = ?1") else {
            continue;
        };
        let Ok(mut rows) = stmt.query([storage_key]) else {
            continue;
        };
        let Ok(Some(row)) = rows.next() else {
            continue;
        };
        let Ok(value_str) = row.get::<_, String>(0) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<Value>(&value_str) else {
            continue;
        };
        let Some((key, login_type)) = parse_joycode_login_info(&parsed) else {
            continue;
        };
        let timestamp = parse_ptkey_timestamp(&key).unwrap_or_else(|| "00000000000000".to_string());
        candidates.push(KeyCandidate {
            key,
            timestamp,
            login_type,
            source_priority,
        });
    }
    candidates
}

fn add_key_candidate(
    candidates: &mut Vec<KeyCandidate>,
    key: String,
    login_type: Option<String>,
    source_priority: u8,
) {
    let trimmed = key.trim().to_string();
    if trimmed.is_empty() {
        return;
    }
    let timestamp = parse_ptkey_timestamp(&trimmed).unwrap_or_else(|| "00000000000000".to_string());
    candidates.push(KeyCandidate {
        key: trimmed,
        timestamp,
        login_type,
        source_priority,
    });
}

fn resolve_joycode_credentials(
    mut candidates: Vec<KeyCandidate>,
    fallback: &str,
) -> JoycodeCredentials {
    candidates.sort_by(|a, b| {
        b.source_priority
            .cmp(&a.source_priority)
            .then_with(|| b.timestamp.cmp(&a.timestamp))
    });
    if let Some(newest) = candidates.first() {
        JoycodeCredentials {
            pt_key: newest.key.clone(),
            login_type: newest
                .login_type
                .clone()
                .unwrap_or_else(|| get_logintype_for_ptkey(&newest.key).to_string()),
        }
    } else {
        JoycodeCredentials {
            pt_key: fallback.to_string(),
            login_type: get_logintype_for_ptkey(fallback).to_string(),
        }
    }
}

pub fn get_latest_joycode_credentials(fallback: &str) -> JoycodeCredentials {
    use std::path::PathBuf;

    let mut candidates: Vec<KeyCandidate> = Vec::new();

    // 1. Check JetBrains XML paths
    for xml_path in get_jetbrains_options_xml_paths() {
        if let Some(key) = get_ptkey_from_jetbrains_xml(&xml_path) {
            add_key_candidate(&mut candidates, key, None, 10);
        }
    }

    // 2. Check VS Code state.vscdb paths
    let mut vscdb_paths = Vec::new();
    if let Some(home) = directories::BaseDirs::new().map(|dirs| dirs.home_dir().to_path_buf()) {
        vscdb_paths
            .push(home.join("Library/Application Support/Code/User/globalStorage/state.vscdb"));
        vscdb_paths
            .push(home.join("Library/Application Support/JoyCode/User/globalStorage/state.vscdb"));
    }
    if let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from) {
        vscdb_paths.push(appdata.join("Code/User/globalStorage/state.vscdb"));
        vscdb_paths.push(appdata.join("JoyCode/User/globalStorage/state.vscdb"));
    }

    for db_path in vscdb_paths {
        if db_path.exists() {
            candidates.extend(get_joycode_credentials_from_vscdb(&db_path));
        }
    }

    // Also parse fallback key
    add_key_candidate(&mut candidates, fallback.to_string(), None, 0);

    resolve_joycode_credentials(candidates, fallback)
}

pub fn get_latest_ptkey(fallback: &str) -> String {
    get_latest_joycode_credentials(fallback).pt_key
}

#[cfg(test)]
mod joycode_credentials_tests {
    use super::*;

    #[test]
    fn parses_latest_editor_phone_login_credentials() {
        let value = json!({
            "pt_key": "PIN.token.20260818123456",
            "loginType": "PIN_JD_CLOUD"
        });

        assert_eq!(
            parse_joycode_login_info(&value),
            Some((
                "PIN.token.20260818123456".to_string(),
                Some("PIN_JD_CLOUD".to_string())
            ))
        );
    }

    #[test]
    fn reads_latest_editor_state_with_login_type_and_prefers_it_over_legacy() {
        let temp = tempfile::tempdir().unwrap();
        let db_path = temp.path().join("state.vscdb");
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute(
            "CREATE TABLE ItemTable (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO ItemTable (key, value) VALUES (?1, ?2)",
            (
                JOYCODE_EDITOR_STATE_KEY,
                r#"{"jdhLoginInfo":{"pt_key":"PIN.phone-token","ptKey":"PIN.phone-token","loginType":"PIN_JD_CLOUD"}}"#,
            ),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO ItemTable (key, value) VALUES (?1, ?2)",
            (
                JOYCODE_LEGACY_STATE_KEY,
                r#"{"jdhLoginInfo":{"ptKey":"BJ.token.20260818123456"}}"#,
            ),
        )
        .unwrap();
        drop(conn);

        let candidates = get_joycode_credentials_from_vscdb(&db_path);
        assert_eq!(candidates.len(), 2);
        let credentials = resolve_joycode_credentials(candidates, "fallback-token");
        assert_eq!(credentials.pt_key, "PIN.phone-token");
        assert_eq!(credentials.login_type, "PIN_JD_CLOUD");
    }

    #[test]
    fn keeps_legacy_nested_storage_compatible() {
        let value = json!({
            "jdhLoginInfo": {
                "ptKey": "BJ.token.20260818123456"
            }
        });

        assert_eq!(
            parse_joycode_login_info(&value),
            Some(("BJ.token.20260818123456".to_string(), None))
        );
        assert_eq!(get_logintype_for_ptkey("BJ.token"), "ERP");
        assert_eq!(get_logintype_for_ptkey("PIN.token"), "N_PIN_PC");
    }
}
