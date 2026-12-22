//! Azure `OpenAI` Responses incremental UTF-8-safe SSE streaming parser, non-streaming
//! JSON fallback parser, and RFC-0001 B4 native `(call_id, item_id)` correlation
//! enforcement (Scenario 2).

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, ConnectionEpoch, ContentBlock, ContentDigest, Continuation, ExecutionOwner,
    LogicalCallId, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderItemId, ProviderTurnResult, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, TokenUsage, ToolCallSpec, TurnId,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{AzureError, MalformedCorrelationKind, scrub_error_label, scrub_error_message},
};

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s and ephemeral
/// [`Continuation`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
    pub continuation_ttl_ms: Option<u64>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Structured durable payload hashed to derive [`ReplayAttachment::payload_ref`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureReplayPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub correlations: Vec<AzureCallCorrelation>,
}

/// Determine whether an HTTP response should be parsed as Server-Sent Events (SSE)
/// versus non-streaming JSON fallback.
pub fn is_sse_response(headers: &BTreeMap<String, String>, body: &[u8]) -> bool {
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            let lower = value.to_ascii_lowercase();
            if lower.contains("text/event-stream") {
                return true;
            }
            if lower.contains("application/json") {
                return false;
            }
        }
    }
    let rest = body.trim_ascii_start();
    !rest.starts_with(b"{")
        && (rest.starts_with(b"event:") || rest.starts_with(b"data:") || rest.starts_with(b":"))
}

#[derive(Debug, Clone)]
enum OutputItemState {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        signature: Option<String>,
    },
    FunctionCall(PendingFunctionCall),
    ProviderCall {
        logical_call_id: LogicalCallId,
        provider_item_id: Option<String>,
        tool_name: String,
        arguments_json: Value,
    },
}

#[derive(Debug, Clone)]
struct PendingFunctionCall {
    logical_call_id: LogicalCallId,
    raw_call_id: Option<String>,
    raw_item_id: Option<String>,
    tool_name: String,
    arguments_buf: String,
    final_arguments: Option<String>,
}

#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent stream progress flags, not states of one machine"
)]
struct StreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    status: Option<String>,
    incomplete_reason: Option<String>,
    usage: Option<TokenUsage>,
    items: BTreeMap<usize, OutputItemState>,
    item_id_to_index: HashMap<String, usize>,
    refusal_buf: String,
    had_refusal: bool,
    refusal_emitted: bool,
    seen_any_event: bool,
}

impl StreamAccumulator {
    fn next_free_index(&self) -> usize {
        self.items.keys().next_back().map_or(0, |last| last + 1)
    }

    fn resolve_index(&self, output_index: Option<usize>, item_id: Option<&str>) -> Option<usize> {
        if let Some(idx) = output_index {
            return Some(idx);
        }
        item_id.and_then(|id| self.item_id_to_index.get(id).copied())
    }
}

/// Incremental, byte-buffered SSE parser for Azure `OpenAI` Responses streams.
///
/// Buffers raw network bytes up to ASCII newline (`\n`) boundaries before decoding UTF-8,
/// guaranteeing that multi-byte UTF-8 characters (CJK, emoji, accented glyphs) split
/// arbitrarily across TCP or HTTP chunk boundaries decode 100% losslessly.
#[derive(Debug, Default)]
pub struct AzureSseParser {
    pending_line_bytes: Vec<u8>,
    current_event: Option<String>,
    current_data_lines: Vec<String>,
    acc: StreamAccumulator,
    done: bool,
}

impl AzureSseParser {
    /// Create a fresh incremental SSE parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed an arbitrary raw byte chunk from the network stream into the parser.
    ///
    /// Returns `Ok(true)` once `[DONE]` has been observed.
    pub async fn push_chunk(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<bool, AzureError> {
        if self.done || chunk.is_empty() {
            return Ok(self.done);
        }

        self.pending_line_bytes.extend_from_slice(chunk);

        let mut cursor = 0usize;
        while let Some(pending) = self.pending_line_bytes.get(cursor..) {
            let Some(rel_nl) = pending.iter().position(|&byte| byte == b'\n') else {
                break;
            };
            let nl_idx = cursor + rel_nl;
            let (mut line_bytes, _) = pending.split_at(rel_nl);
            if let Some(stripped) = line_bytes.strip_suffix(b"\r") {
                line_bytes = stripped;
            }
            let line = std::str::from_utf8(line_bytes)
                .map_err(|err| {
                    AzureError::MalformedResponse(format!("SSE line is not valid UTF-8: {err}"))
                })?
                .to_owned();
            cursor = nl_idx + 1;

            if self.process_line(&line, ctx, id_alloc, event_tx).await? {
                self.done = true;
                break;
            }
        }

        if cursor > 0 {
            self.pending_line_bytes.drain(..cursor);
        }
        Ok(self.done)
    }

    /// Flush any remaining buffered line/frame and finalize the turn (enforcing B4 validation
    /// across the complete host-owned call batch before emitting `ToolCallProposed` / `Completed`).
    pub async fn finish(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        if !self.done && !self.pending_line_bytes.is_empty() {
            let mut tail = std::mem::take(&mut self.pending_line_bytes);
            if tail.ends_with(b"\r") {
                tail.pop();
            }
            let line = std::str::from_utf8(&tail).map_err(|err| {
                AzureError::MalformedResponse(format!(
                    "trailing SSE line is not valid UTF-8: {err}"
                ))
            })?;
            let _ = self.process_line(line, ctx, id_alloc, event_tx).await?;
        }

        if !self.done && (!self.current_data_lines.is_empty() || self.current_event.is_some()) {
            let _ = process_sse_frame(
                self.current_event.take(),
                std::mem::take(&mut self.current_data_lines),
                &mut self.acc,
                ctx,
                id_alloc,
                event_tx,
            )
            .await?;
        }

        if !self.acc.seen_any_event {
            return Err(AzureError::MalformedResponse(
                "Azure OpenAI Responses SSE stream contained zero response events".to_owned(),
            ));
        }

        finalize_turn(self.acc, ctx, event_tx).await
    }

    async fn process_line(
        &mut self,
        line: &str,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<bool, AzureError> {
        if line.is_empty() {
            if !self.current_data_lines.is_empty() || self.current_event.is_some() {
                return process_sse_frame(
                    self.current_event.take(),
                    std::mem::take(&mut self.current_data_lines),
                    &mut self.acc,
                    ctx,
                    id_alloc,
                    event_tx,
                )
                .await;
            }
            return Ok(false);
        }

        if line.starts_with(':') {
            return Ok(false);
        }

        // Handle bare CR-separated lines if a non-standard server uses CR without LF.
        if line.contains('\r') {
            for subline in line.split('\r') {
                if Box::pin(self.process_line(subline, ctx, id_alloc, event_tx)).await? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        if let Some(rest) = line.strip_prefix("event:") {
            self.current_event = Some(rest.strip_prefix(' ').unwrap_or(rest).trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.current_data_lines
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        }
        Ok(false)
    }
}

/// Parse an Azure `OpenAI` Responses Server-Sent Events (`text/event-stream`) stream from
/// an arbitrary sequence of byte chunks (safely reassembling split UTF-8 codepoints).
pub async fn parse_responses_chunks<I, B>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AzureError>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let mut parser = AzureSseParser::new();
    for chunk in chunks {
        if parser
            .push_chunk(chunk.as_ref(), ctx, id_alloc, event_tx)
            .await?
        {
            break;
        }
    }
    parser.finish(ctx, id_alloc, event_tx).await
}

/// Parse a complete Azure `OpenAI` Responses Server-Sent Events (`text/event-stream`) payload,
/// emitting canonical [`ProviderEvent`]s onto `event_tx` and enforcing RFC-0001 B4
/// native `(call_id, item_id)` correlation invariants before emitting any `ToolCallProposed`
/// or `Completed`.
pub async fn parse_responses_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AzureError> {
    parse_responses_chunks([sse_bytes], ctx, id_alloc, event_tx).await
}

fn parse_output_index(payload: &Value) -> Result<Option<usize>, AzureError> {
    payload
        .get("output_index")
        .and_then(Value::as_u64)
        .map(|raw| {
            usize::try_from(raw).map_err(|_| {
                AzureError::MalformedResponse(format!("output_index {raw} is out of range"))
            })
        })
        .transpose()
}

async fn process_sse_frame(
    sse_event_name: Option<String>,
    data_lines: Vec<String>,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, AzureError> {
    if data_lines.is_empty() {
        return Ok(false);
    }
    let raw_data = data_lines.join("\n");
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed)
        .map_err(|err| AzureError::MalformedResponse(format!("invalid SSE JSON frame: {err}")))?;
    acc.seen_any_event = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or(sse_event_name)
        .unwrap_or_default();

    match event_type.as_str() {
        "response.created" | "response.in_progress" => {
            if let Some(id) = payload
                .pointer("/response/id")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
            {
                acc.response_id = Some(id.to_owned());
            }
            ensure_acknowledged(acc, ctx, event_tx).await?;
        }

        "response.output_text.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = parse_output_index(&payload)?.unwrap_or(0);
            if let Some(item_id) = payload.get("item_id").and_then(Value::as_str) {
                acc.item_id_to_index
                    .entry(item_id.to_owned())
                    .or_insert(output_index);
            }
            match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Text { text } = occ.get_mut() {
                        text.push_str(delta);
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Text {
                        text: delta.to_owned(),
                    });
                }
            }
            if !delta.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::TextDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.output_text.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let output_index = parse_output_index(&payload)?.unwrap_or(0);
                match acc.items.entry(output_index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        if let OutputItemState::Text { text } = occ.get_mut() {
                            if text.is_empty() && !full_text.is_empty() {
                                full_text.clone_into(text);
                            }
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        vac.insert(OutputItemState::Text {
                            text: full_text.to_owned(),
                        });
                    }
                }
            }
        }

        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            if !delta.is_empty() {
                let output_index =
                    parse_output_index(&payload)?.unwrap_or_else(|| acc.next_free_index());
                match acc.items.entry(output_index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        if let OutputItemState::Reasoning { text, .. } = occ.get_mut() {
                            text.push_str(delta);
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        vac.insert(OutputItemState::Reasoning {
                            text: delta.to_owned(),
                            signature: None,
                        });
                    }
                }
                send_event(
                    event_tx,
                    ProviderEvent::ReasoningDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.reasoning_summary_text.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let output_index =
                    parse_output_index(&payload)?.unwrap_or_else(|| acc.next_free_index());
                match acc.items.entry(output_index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        if let OutputItemState::Reasoning { text, .. } = occ.get_mut() {
                            if text.is_empty() && !full_text.is_empty() {
                                full_text.clone_into(text);
                            }
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        vac.insert(OutputItemState::Reasoning {
                            text: full_text.to_owned(),
                            signature: None,
                        });
                    }
                }
            }
        }

        "response.refusal.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                acc.refusal_buf.push_str(delta);
                acc.had_refusal = true;
            }
        }

        "response.refusal.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let msg = payload
                .get("refusal")
                .and_then(Value::as_str)
                .map_or_else(|| std::mem::take(&mut acc.refusal_buf), ToOwned::to_owned);
            acc.had_refusal = true;
            acc.refusal_emitted = true;
            send_event(
                event_tx,
                ProviderEvent::RefusalDiagnostic {
                    message: msg,
                    provider_code: None,
                },
            )
            .await?;
        }

        "response.output_item.added" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index =
                parse_output_index(&payload)?.unwrap_or_else(|| acc.next_free_index());
            if let Some(item) = payload.get("item") {
                ingest_output_item(acc, output_index, item, id_alloc, false)?;
            }
        }

        "response.function_call_arguments.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = parse_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);

            if let Some(idx) = acc.resolve_index(output_index, item_id) {
                if let Some(OutputItemState::FunctionCall(fc)) = acc.items.get_mut(&idx) {
                    fc.arguments_buf.push_str(delta);
                    let logical_id = fc.logical_call_id;
                    if !delta.is_empty() {
                        send_event(
                            event_tx,
                            ProviderEvent::ToolCallArgumentsDelta {
                                logical_call_id: logical_id,
                                delta_json: delta.to_owned(),
                            },
                        )
                        .await?;
                    }
                }
            }
        }

        "response.function_call_arguments.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index = parse_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);
            let done_args = payload.get("arguments").and_then(Value::as_str);
            let done_name = payload.get("name").and_then(Value::as_str);

            if let Some(idx) = acc.resolve_index(output_index, item_id) {
                if let Some(OutputItemState::FunctionCall(fc)) = acc.items.get_mut(&idx) {
                    if let Some(args) = done_args {
                        fc.final_arguments = Some(args.to_owned());
                    }
                    if let Some(name) = done_name {
                        if fc.tool_name.is_empty() {
                            name.clone_into(&mut fc.tool_name);
                        }
                    }
                }
            }
        }

        "response.output_item.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index =
                parse_output_index(&payload)?.unwrap_or_else(|| acc.next_free_index());
            if let Some(item) = payload.get("item") {
                ingest_output_item(acc, output_index, item, id_alloc, true)?;
            }
        }

        "response.completed" | "response.incomplete" => {
            let response = payload.get("response").unwrap_or(&payload);
            ingest_response_object(acc, response, ctx, id_alloc, event_tx, false).await?;
        }

        "response.failed" => {
            let err_obj = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = extract_error_fields(err_obj, "Azure OpenAI response failed");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }

        "error" => {
            let err_obj = payload.get("error").unwrap_or(&payload);
            let (code, message) = extract_error_fields(Some(err_obj), "Azure OpenAI SSE error");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }

        _ => {}
    }

    Ok(false)
}

/// Parse a non-streaming Azure `OpenAI` Responses JSON body (`application/json`), emitting
/// canonical [`ProviderEvent`]s and applying identical B4 correlation enforcement.
pub async fn parse_responses_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AzureError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|err| {
        AzureError::MalformedResponse(format!("invalid JSON response body: {err}"))
    })?;

    if !payload.is_object() {
        return Err(AzureError::MalformedResponse(
            "expected top-level JSON object for Azure OpenAI Responses body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) && payload.get("output").is_none()
    {
        let (code, message) = extract_error_fields(payload.get("error"), "Azure OpenAI API error");
        return Err(AzureError::ProviderResponseFailed { code, message });
    }

    let mut acc = StreamAccumulator {
        seen_any_event: true,
        ..StreamAccumulator::default()
    };

    ingest_response_object(&mut acc, &payload, ctx, id_alloc, event_tx, true).await?;
    finalize_turn(acc, ctx, event_tx).await
}

async fn ingest_response_object(
    acc: &mut StreamAccumulator,
    response: &Value,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    emit_text_deltas: bool,
) -> Result<(), AzureError> {
    if let Some(id) = response
        .get("id")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;

    if let Some(status) = response.get("status").and_then(Value::as_str) {
        acc.status = Some(status.to_owned());
        if status == "failed" {
            let (code, message) =
                extract_error_fields(response.get("error"), "Azure OpenAI response status failed");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }
    }

    if let Some(reason) = response
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
    {
        acc.incomplete_reason = Some(reason.to_owned());
    }

    if let Some(usage) = response.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(output_arr) = response.get("output").and_then(Value::as_array) {
        let preexisting_indices: HashSet<usize> = acc.items.keys().copied().collect();
        let mut claimed_indices: HashSet<usize> = HashSet::new();

        for (idx, item) in output_arr.iter().enumerate() {
            if item.get("type").and_then(Value::as_str) == Some("message") {
                if let Some(content_arr) = item.get("content").and_then(Value::as_array) {
                    for part in content_arr {
                        if part.get("type").and_then(Value::as_str) == Some("refusal") {
                            let refusal_msg = part
                                .get("refusal")
                                .or_else(|| part.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("model refused request")
                                .to_owned();
                            acc.had_refusal = true;
                            if !acc.refusal_emitted {
                                acc.refusal_emitted = true;
                                send_event(
                                    event_tx,
                                    ProviderEvent::RefusalDiagnostic {
                                        message: refusal_msg,
                                        provider_code: None,
                                    },
                                )
                                .await?;
                            }
                        }
                    }
                }
            }

            let item_id_opt = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty());
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            let call_id_opt = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty());

            let target_idx = if let Some(existing_idx) = item_id_opt
                .and_then(|id| acc.item_id_to_index.get(id).copied())
                .filter(|existing_idx| !claimed_indices.contains(existing_idx))
            {
                existing_idx
            } else if let Some(matched_idx) = match_streamed_item_without_item_id(
                acc,
                idx,
                item_type,
                call_id_opt,
                &preexisting_indices,
                &claimed_indices,
            ) {
                matched_idx
            } else if !acc.items.contains_key(&idx) {
                idx
            } else {
                let same_kind = match (acc.items.get(&idx), item_type) {
                    (Some(OutputItemState::Text { .. }), "message")
                    | (Some(OutputItemState::FunctionCall(_)), "function_call")
                    | (Some(OutputItemState::Reasoning { .. }), "reasoning") => true,
                    (Some(OutputItemState::ProviderCall { tool_name, .. }), _) => {
                        tool_name == item_type
                    }
                    _ => false,
                };
                if same_kind && item_id_opt.is_none() && !claimed_indices.contains(&idx) {
                    idx
                } else {
                    acc.next_free_index()
                }
            };

            claimed_indices.insert(target_idx);
            let existed_before = acc.items.contains_key(&target_idx);
            ingest_output_item(acc, target_idx, item, id_alloc, true)?;

            if emit_text_deltas && !existed_before {
                if let Some(OutputItemState::Text { text }) = acc.items.get(&target_idx) {
                    if !text.is_empty() {
                        send_event(
                            event_tx,
                            ProviderEvent::TextDelta {
                                delta: text.clone(),
                            },
                        )
                        .await?;
                    }
                }
            }
        }
    }

    Ok(())
}

fn ingest_output_item(
    acc: &mut StreamAccumulator,
    output_index: usize,
    item: &Value,
    id_alloc: &LogicalCallIdAllocator,
    is_final: bool,
) -> Result<(), AzureError> {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    let raw_item_id = item
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    if let Some(ref id_str) = raw_item_id {
        if !id_str.is_empty() {
            acc.item_id_to_index.insert(id_str.clone(), output_index);
        }
    }

    match item_type {
        "function_call" => {
            let raw_call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let tool_name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let raw_args = item.get("arguments").and_then(Value::as_str);

            if let Some(OutputItemState::FunctionCall(existing)) = acc.items.get_mut(&output_index)
            {
                let existing_call_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty());
                let incoming_call_id = raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty());
                match (existing_call_id, incoming_call_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        return Err(malformed_correlation(
                            MalformedCorrelationKind::ConflictingCallId,
                            vec![existing.logical_call_id],
                            Some(inc),
                            &format!(
                                "output_index {output_index} ({}) supplied conflicting native call_id `{inc}` (previously `{ex}`); batch rejected before execution",
                                existing.logical_call_id
                            ),
                        ));
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                if existing
                    .raw_item_id
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    if let Some(iid) = raw_item_id {
                        existing.raw_item_id = Some(iid);
                    }
                }
                if existing.tool_name.is_empty() && !tool_name.is_empty() {
                    existing.tool_name = tool_name;
                }
                if is_final {
                    if let Some(args) = raw_args {
                        existing.final_arguments = Some(args.to_owned());
                    }
                } else if let Some(args) = raw_args {
                    if existing.arguments_buf.is_empty() && !args.is_empty() {
                        args.clone_into(&mut existing.arguments_buf);
                    }
                }
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.items.insert(
                    output_index,
                    OutputItemState::FunctionCall(PendingFunctionCall {
                        logical_call_id,
                        raw_call_id,
                        raw_item_id,
                        tool_name,
                        arguments_buf: if is_final {
                            String::new()
                        } else {
                            raw_args.unwrap_or("").to_owned()
                        },
                        final_arguments: if is_final {
                            raw_args.map(ToOwned::to_owned)
                        } else {
                            None
                        },
                    }),
                );
            }
        }

        "message" => {
            let mut extracted_text = String::new();
            if let Some(content_arr) = item.get("content").and_then(Value::as_array) {
                for part in content_arr {
                    if matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("output_text" | "text")
                    ) {
                        if let Some(part_text) = part.get("text").and_then(Value::as_str) {
                            extracted_text.push_str(part_text);
                        }
                    }
                }
            }
            match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Text { text } = occ.get_mut() {
                        if text.is_empty() && !extracted_text.is_empty() {
                            *text = extracted_text;
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Text {
                        text: extracted_text,
                    });
                }
            }
        }

        "reasoning" => {
            let mut reasoning_text = String::new();
            if let Some(summary_arr) = item.get("summary").and_then(Value::as_array) {
                for part in summary_arr {
                    if let Some(part_text) = part.get("text").and_then(Value::as_str) {
                        if !reasoning_text.is_empty() {
                            reasoning_text.push('\n');
                        }
                        reasoning_text.push_str(part_text);
                    }
                }
            }
            let signature = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);

            match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Reasoning {
                        text,
                        signature: existing_sig,
                    } = occ.get_mut()
                    {
                        if text.is_empty() && !reasoning_text.is_empty() {
                            *text = reasoning_text;
                        }
                        if existing_sig.is_none() {
                            *existing_sig = signature;
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Reasoning {
                        text: reasoning_text,
                        signature,
                    });
                }
            }
        }

        "web_search_call"
        | "file_search_call"
        | "code_interpreter_call"
        | "computer_call"
        | "image_generation_call" => {
            match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    // The same item again, now with its id or its final fields.
                    if let OutputItemState::ProviderCall {
                        provider_item_id,
                        tool_name,
                        arguments_json,
                        ..
                    } = occ.get_mut()
                    {
                        if tool_name == item_type {
                            if provider_item_id
                                .as_deref()
                                .map(str::trim)
                                .is_none_or(str::is_empty)
                            {
                                *provider_item_id = raw_item_id;
                            }
                            *arguments_json = item.clone();
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    let logical_call_id = id_alloc.allocate()?;
                    vac.insert(OutputItemState::ProviderCall {
                        logical_call_id,
                        provider_item_id: raw_item_id,
                        tool_name: item_type.to_owned(),
                        arguments_json: item.clone(),
                    });
                }
            }
        }

        _ => {}
    }

    Ok(())
}

/// Build a correlation error. The ids and tool names in it come from the response body,
/// so they are scrubbed and size limited like any other upstream text.
fn malformed_correlation(
    kind: MalformedCorrelationKind,
    logical_call_ids: Vec<LogicalCallId>,
    native_call_id: Option<&str>,
    detail: &str,
) -> AzureError {
    AzureError::MalformedNativeCorrelation {
        kind,
        logical_call_ids,
        native_call_id: native_call_id.map(scrub_error_label),
        detail: scrub_error_message(detail),
    }
}

async fn finalize_turn(
    mut acc: StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AzureError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // A refused or filtered turn never proposes tool calls and returns no content,
    // replay attachments or continuation.
    let is_content_filter = acc.incomplete_reason.as_deref() == Some("content_filter")
        || acc.status.as_deref() == Some("content_filter");

    if is_content_filter || acc.had_refusal {
        if !acc.refusal_emitted {
            acc.refusal_emitted = true;
            let buffered = std::mem::take(&mut acc.refusal_buf);
            let (provider_code, message) = if is_content_filter {
                let msg = if buffered.trim().is_empty() {
                    "Azure OpenAI Responses turn isolated due to content_filter".to_owned()
                } else {
                    buffered
                };
                (Some("content_filter".to_owned()), msg)
            } else {
                let msg = if buffered.trim().is_empty() {
                    "Azure OpenAI Responses turn ended with refusal".to_owned()
                } else {
                    buffered
                };
                (Some("refusal".to_owned()), msg)
            };
            send_event(
                event_tx,
                ProviderEvent::RefusalDiagnostic {
                    message,
                    provider_code,
                },
            )
            .await?;
        }

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let finish_reason = if is_content_filter {
            ProviderFinishReason::ContentFilter
        } else {
            ProviderFinishReason::Refusal
        };

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // RFC-0001 B4 / Scenario 2: Validate native `call_id` correlation across the ENTIRE
    // host-owned batch BEFORE emitting ANY `ToolCallProposed` or `Completed` event.
    validate_host_call_batch(&acc.items)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut has_host_tool_calls = false;

    for (_output_index, item_state) in acc.items {
        match item_state {
            OutputItemState::Text { text } => {
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
            }
            OutputItemState::Reasoning { text, signature } => {
                if !text.is_empty() || signature.is_some() {
                    assistant_content.push(ContentBlock::Reasoning { text, signature });
                }
            }
            OutputItemState::FunctionCall(fc) => {
                let native_call_id_str = fc
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| {
                        malformed_correlation(
                            MalformedCorrelationKind::MissingOrEmptyCallId,
                            vec![fc.logical_call_id],
                            None,
                            &format!(
                                "host function call `{}` ({}) missing native call_id",
                                fc.tool_name, fc.logical_call_id
                            ),
                        )
                    })?;
                let provider_call_id = ProviderCallId::new(native_call_id_str).map_err(|err| {
                    malformed_correlation(
                        MalformedCorrelationKind::MissingOrEmptyCallId,
                        vec![fc.logical_call_id],
                        Some(native_call_id_str),
                        &format!("invalid native call_id: {err}"),
                    )
                })?;

                let provider_item_id = match fc
                    .raw_item_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                {
                    Some(raw) => Some(ProviderItemId::new(raw)?),
                    None => None,
                };

                let raw_args = fc
                    .final_arguments
                    .as_deref()
                    .unwrap_or(fc.arguments_buf.as_str())
                    .trim();
                let arguments_json: Value = if raw_args.is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(raw_args).map_err(|err| {
                        AzureError::MalformedResponse(format!(
                            "invalid JSON arguments for tool `{}` ({}): {err}",
                            scrub_error_label(&fc.tool_name),
                            fc.logical_call_id
                        ))
                    })?
                };

                if fc.tool_name.trim().is_empty() {
                    return Err(AzureError::MalformedResponse(format!(
                        "function call ({}) missing tool name",
                        fc.logical_call_id
                    )));
                }

                let spec = ToolCallSpec {
                    logical_call_id: fc.logical_call_id,
                    provider_call_id: Some(provider_call_id),
                    provider_item_id,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: fc.tool_name,
                    arguments_json,
                };
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
            OutputItemState::ProviderCall {
                logical_call_id,
                provider_item_id,
                tool_name,
                arguments_json,
            } => {
                let item_id = match provider_item_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                {
                    Some(raw) => Some(ProviderItemId::new(raw)?),
                    None => None,
                };
                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id: None,
                    provider_item_id: item_id,
                    execution_owner: ExecutionOwner::Provider,
                    tool_name,
                    arguments_json,
                };
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
        }
    }

    for spec in &tool_calls {
        send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments =
        build_replay_attachments(ctx, acc.response_id.as_deref(), &tool_calls)?;
    for att in &replay_attachments {
        send_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    let continuation = acc.response_id.as_ref().map(|resp_id| Continuation {
        connection_epoch: ctx.connection_epoch,
        remote_conversation_id: None,
        previous_response_id: Some(resp_id.clone()),
        acknowledged_input: ctx.covered_entries.clone(),
        projection_digest: ctx.base_projection_digest.clone(),
        expires_at_unix_ms: ctx
            .continuation_ttl_ms
            .map(|ttl| ctx.now_unix_ms.saturating_add(ttl)),
    });
    if let Some(ref cont) = continuation {
        send_event(event_tx, ProviderEvent::ContinuationUpdated(cont.clone())).await?;
    }

    let finish_reason = determine_finish_reason(
        has_host_tool_calls,
        acc.status.as_deref(),
        acc.incomplete_reason.as_deref(),
        acc.had_refusal,
    );

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation,
    };

    send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

fn validate_host_call_batch(items: &BTreeMap<usize, OutputItemState>) -> Result<(), AzureError> {
    let mut call_ids_order: Vec<String> = Vec::new();
    let mut logical_ids_by_native: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for item in items.values() {
        let OutputItemState::FunctionCall(fc) = item else {
            continue;
        };

        let trimmed_opt = fc
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty());

        let Some(native_id) = trimmed_opt else {
            return Err(malformed_correlation(
                MalformedCorrelationKind::MissingOrEmptyCallId,
                vec![fc.logical_call_id],
                None,
                &format!(
                    "host-owned function_call `{}` assigned {} has missing or empty native call_id; batch rejected before execution",
                    fc.tool_name, fc.logical_call_id
                ),
            ));
        };

        if let Err(err) = ProviderCallId::new(native_id) {
            return Err(malformed_correlation(
                MalformedCorrelationKind::MissingOrEmptyCallId,
                vec![fc.logical_call_id],
                Some(native_id),
                &format!(
                    "host-owned function_call `{}` assigned {} has invalid native call_id: {err}",
                    fc.tool_name, fc.logical_call_id
                ),
            ));
        }

        let entry = logical_ids_by_native
            .entry(native_id.to_owned())
            .or_insert_with(|| {
                call_ids_order.push(native_id.to_owned());
                Vec::new()
            });
        entry.push(fc.logical_call_id);
    }

    for native_id in call_ids_order {
        if let Some(logical_ids) = logical_ids_by_native.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(malformed_correlation(
                    MalformedCorrelationKind::DuplicateCallId,
                    logical_ids.clone(),
                    Some(&native_id),
                    &format!(
                        "duplicate native call_id `{native_id}` across {} host-owned function calls ({:?}); batch rejected before execution",
                        logical_ids.len(),
                        logical_ids
                    ),
                ));
            }
        }
    }

    Ok(())
}

/// Build deterministic durable [`ReplayAttachment`]s (`AppendDelta` and, when tool calls
/// are present, `CorrelationMetadata`) carrying the full [`ReplayCompatibilityKey`].
pub fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    tool_calls: &[ToolCallSpec],
) -> Result<Vec<ReplayAttachment>, AzureError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let correlations: Vec<AzureCallCorrelation> = tool_calls
        .iter()
        .map(|tc| AzureCallCorrelation {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: tc.provider_item_id.clone(),
            execution_owner: tc.execution_owner,
            tool_name: tc.tool_name.clone(),
        })
        .collect();

    let mut attachments = Vec::new();

    if response_id.is_some() {
        let delta_payload = AzureReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations: Vec::new(),
        };
        let bytes =
            serde_json::to_vec(&delta_payload).map_err(|err| AzureError::Json(err.to_string()))?;
        let digest = ContentDigest::sha256_of(&bytes);
        let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;

        attachments.push(ReplayAttachment {
            owner: owner.clone(),
            format_version: format_version.clone(),
            scope: format!("turn:{}:append_delta", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::AppendDelta,
        });
    }

    if !correlations.is_empty() {
        let corr_payload = AzureReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations,
        };
        let bytes =
            serde_json::to_vec(&corr_payload).map_err(|err| AzureError::Json(err.to_string()))?;
        let digest = ContentDigest::sha256_of(&bytes);
        let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;

        attachments.push(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:correlation_metadata", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::CorrelationMetadata,
        });
    }

    Ok(attachments)
}

fn match_streamed_item_without_item_id(
    acc: &StreamAccumulator,
    idx: usize,
    item_type: &str,
    call_id_opt: Option<&str>,
    preexisting_indices: &HashSet<usize>,
    claimed_indices: &HashSet<usize>,
) -> Option<usize> {
    // Match `function_call` items streamed without an `item.id` by `(kind, call_id)`
    // against unclaimed preexisting streamed items so `response.completed` supplying
    // `id: Some("fc_...")` merges cleanly instead of duplicating into a false `DuplicateCallId`.
    if item_type == "function_call" {
        if let Some(call_id) = call_id_opt {
            let matches_fc = |candidate_idx: usize| -> bool {
                preexisting_indices.contains(&candidate_idx)
                    && !claimed_indices.contains(&candidate_idx)
                    && matches!(
                        acc.items.get(&candidate_idx),
                        Some(OutputItemState::FunctionCall(fc))
                            if fc.raw_item_id.as_deref().map(str::trim).is_none_or(str::is_empty)
                                && fc.raw_call_id.as_deref().map(str::trim) == Some(call_id)
                    )
            };
            if matches_fc(idx) {
                return Some(idx);
            }
            for &candidate_idx in acc.items.keys() {
                if matches_fc(candidate_idx) {
                    return Some(candidate_idx);
                }
            }
        }
        return None;
    }

    // For streamed `message` / `reasoning` / hosted-tool items created without an `item_id`, merge
    // at `idx` when `idx` is an unclaimed preexisting item of the same kind that had
    // no `item_id` recorded during streaming.
    if preexisting_indices.contains(&idx)
        && !claimed_indices.contains(&idx)
        && !acc.item_id_to_index.values().any(|&value| value == idx)
    {
        let same_kind = match (acc.items.get(&idx), item_type) {
            (Some(OutputItemState::Text { .. }), "message")
            | (Some(OutputItemState::Reasoning { .. }), "reasoning") => true,
            (Some(OutputItemState::ProviderCall { tool_name, .. }), _) => tool_name == item_type,
            _ => false,
        };
        if same_kind {
            return Some(idx);
        }
    }

    None
}

fn determine_finish_reason(
    has_host_tool_calls: bool,
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    had_refusal: bool,
) -> ProviderFinishReason {
    if incomplete_reason == Some("content_filter") || status == Some("content_filter") {
        return ProviderFinishReason::ContentFilter;
    }
    if had_refusal {
        return ProviderFinishReason::Refusal;
    }
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    if let Some(st) = status {
        match st {
            "incomplete" => return ProviderFinishReason::Length,
            "cancelled" => return ProviderFinishReason::Cancelled,
            "failed" => return ProviderFinishReason::Error,
            _ => {}
        }
    }
    ProviderFinishReason::Stop
}

fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let input_tokens = val.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = val
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_input_tokens = val
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = val
        .pointer("/output_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    })
}

fn extract_error_fields(err_val: Option<&Value>, default_msg: &str) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    let code = val
        .get("code")
        .and_then(Value::as_str)
        .map(scrub_error_label);
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), scrub_error_message);
    (code, message)
}

async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), AzureError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AzureError::StreamReceiverClosed)
}
