//! Entry points for SSE and JSON responses, and the events of a stream.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{ResponseBody, SseDecoder, SseUtf8Error};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    finish::{finalize_turn, malformed_correlation},
    output_items::{
        OutputItemKind, OutputItemTarget, StreamAccumulator, StreamedTextKind, ingest_output_item,
        ingest_response_object, item_kind, parse_call_item_id, parse_item_id_for_kind,
        parse_non_call_item_id,
    },
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::{ReplayPayloadStore, frame_item},
};

/// Read a successful response, as a stream when it is one, and store its replay payloads in
/// `replay_store`. Events are sent as the chunks arrive.
pub(crate) async fn parse_response(
    mut body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    replay_store: &dyn ReplayPayloadStore,
) -> Result<ProviderTurnResult, AzureError> {
    if !body.is_sse().await? {
        let json_bytes = body.read_to_end().await?;
        let acc = read_response_body(&json_bytes, ctx, id_alloc, event_tx).await?;
        return finalize_turn(acc, ctx, event_tx, Some(replay_store)).await;
    }

    let mut parser = AzureSseParser::new();
    while let Some(chunk) = body.next_chunk().await? {
        if parser.push_chunk(&chunk, ctx, id_alloc, event_tx).await? {
            break;
        }
    }
    parser
        .finish_and_store(ctx, id_alloc, event_tx, Some(replay_store))
        .await
}

/// Incremental, byte-buffered SSE parser for Azure `OpenAI` Responses streams.
///
/// Buffers raw network bytes up to the end of each line before decoding UTF-8,
/// guaranteeing that multi-byte UTF-8 characters (CJK, emoji, accented glyphs) split
/// arbitrarily across TCP or HTTP chunk boundaries decode 100% losslessly.
#[derive(Debug, Default)]
pub struct AzureSseParser {
    decoder: SseDecoder,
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
    /// Returns `Ok(true)` once the response is complete or `[DONE]` has been observed.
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

        self.decoder.push(chunk);
        while let Some(frame) = self.decoder.next_frame().map_err(sse_utf8_error)? {
            if process_sse_frame(
                frame.event.as_deref(),
                &frame.data,
                &mut self.acc,
                ctx,
                id_alloc,
                event_tx,
            )
            .await?
            {
                self.done = true;
                break;
            }
        }
        Ok(self.done)
    }

    /// Flush any remaining buffered line/frame and finalize the turn (enforcing B4 validation
    /// across the complete host-owned call batch before emitting `ToolCallProposed` / `Completed`).
    ///
    /// The payloads of the replay attachments are not stored.
    pub async fn finish(
        self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        self.finish_and_store(ctx, id_alloc, event_tx, None).await
    }

    async fn finish_and_store(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
        replay_store: Option<&dyn ReplayPayloadStore>,
    ) -> Result<ProviderTurnResult, AzureError> {
        if !self.done {
            if let Some(frame) = self.decoder.finish().map_err(sse_utf8_error)? {
                self.done = process_sse_frame(
                    frame.event.as_deref(),
                    &frame.data,
                    &mut self.acc,
                    ctx,
                    id_alloc,
                    event_tx,
                )
                .await?;
            }
        }

        if !self.acc.seen_any_event {
            return Err(AzureError::MalformedResponse(
                "Azure OpenAI Responses SSE stream contained zero response events".to_owned(),
            ));
        }
        if !self.done {
            return Err(AzureError::MalformedResponse(
                "Azure OpenAI Responses SSE stream ended before `response.completed`, so the reply is incomplete"
                    .to_owned(),
            ));
        }

        finalize_turn(self.acc, ctx, event_tx, replay_store).await
    }
}

fn sse_utf8_error(error: SseUtf8Error) -> AzureError {
    let prefix = if error.in_last_line { "trailing " } else { "" };
    AzureError::MalformedResponse(format!(
        "{prefix}SSE line is not valid UTF-8: {}",
        error.line_error
    ))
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

/// Apply one frame. Returns `true` when the response is complete.
async fn process_sse_frame(
    sse_event_name: Option<&str>,
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, AzureError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.lacks_final_response = true;
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed)
        .map_err(|err| AzureError::MalformedResponse(format!("invalid SSE JSON frame: {err}")))?;
    acc.seen_any_event = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .or(sse_event_name)
        .unwrap_or_default();

    match event_type {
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
            let output_index = parse_output_index(&payload)?;
            let item_id = parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
            acc.push_streamed_delta(
                StreamedTextKind::Text,
                output_index,
                item_id.as_ref(),
                delta,
            )?;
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
                let output_index = parse_output_index(&payload)?;
                let item_id =
                    parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
                acc.finish_streamed_text(
                    StreamedTextKind::Text,
                    output_index,
                    item_id.as_ref(),
                    full_text,
                )?;
            }
        }

        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            if !delta.is_empty() {
                let output_index = parse_output_index(&payload)?;
                let item_id =
                    parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
                acc.push_streamed_delta(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    delta,
                )?;
                send_event(
                    event_tx,
                    ProviderEvent::ReasoningDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let output_index = parse_output_index(&payload)?;
                let item_id =
                    parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
                acc.finish_streamed_text(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    full_text,
                )?;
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
            if let Some(item) = payload.get("item") {
                if let Some(kind) = item_kind(item) {
                    let output_index = parse_output_index(&payload)?;
                    let item_id =
                        parse_item_id_for_kind(item.get("id").and_then(Value::as_str), kind)?;
                    let call_id = (kind == OutputItemKind::FunctionCall)
                        .then(|| item.get("call_id").and_then(Value::as_str))
                        .flatten();
                    let target_key =
                        acc.resolve_item_key(kind, output_index, item_id.as_ref(), call_id)?;
                    ingest_output_item(
                        acc,
                        OutputItemTarget {
                            slot_key: target_key,
                            event_output_index: output_index,
                            kind,
                            item_id: item_id.as_ref(),
                            is_final: false,
                        },
                        item,
                        id_alloc,
                    )?;
                }
            }
        }

        "response.function_call_arguments.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = parse_output_index(&payload)?;
            let item_id = parse_call_item_id(payload.get("item_id").and_then(Value::as_str))?;

            let (key, call) = acc.pending_call(output_index, item_id.as_ref(), id_alloc)?;
            if call.final_arguments.is_some()
                && output_index.is_some_and(|idx| idx != key.output_index)
                && !delta.is_empty()
            {
                return Err(malformed_correlation(
                    MalformedCorrelationKind::DuplicateCallId,
                    vec![call.logical_call_id],
                    call.raw_call_id.as_deref(),
                    &format!(
                        "repeated function call `{}` ({}) streamed arguments at output_index {} after final arguments were already recorded at output_index {}; batch rejected before execution",
                        call.tool_name,
                        call.logical_call_id,
                        output_index.unwrap_or(key.output_index),
                        key.output_index
                    ),
                ));
            }
            call.arguments_buf.push_str(delta);
            let logical_call_id = call.logical_call_id;
            if !delta.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.function_call_arguments.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index = parse_output_index(&payload)?;
            let item_id = parse_call_item_id(payload.get("item_id").and_then(Value::as_str))?;
            let done_args = payload
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());
            let done_name = payload.get("name").and_then(Value::as_str);

            let (key, call) = acc.pending_call(output_index, item_id.as_ref(), id_alloc)?;
            call.check_repeated_call_conflict(key, output_index, done_args, done_name)?;
            if let Some(args) = done_args {
                call.final_arguments = Some(args.to_owned());
            }
            if let Some(name) = done_name {
                if call.tool_name.is_empty() {
                    name.clone_into(&mut call.tool_name);
                }
            }
        }

        "response.output_item.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(item) = payload.get("item") {
                if let Some(kind) = item_kind(item) {
                    let output_index = parse_output_index(&payload)?;
                    let item_id =
                        parse_item_id_for_kind(item.get("id").and_then(Value::as_str), kind)?;
                    let call_id = (kind == OutputItemKind::FunctionCall)
                        .then(|| item.get("call_id").and_then(Value::as_str))
                        .flatten();
                    let target_key =
                        acc.resolve_item_key(kind, output_index, item_id.as_ref(), call_id)?;
                    ingest_output_item(
                        acc,
                        OutputItemTarget {
                            slot_key: target_key,
                            event_output_index: output_index,
                            kind,
                            item_id: item_id.as_ref(),
                            is_final: true,
                        },
                        item,
                        id_alloc,
                    )?;
                    if kind == OutputItemKind::Reasoning {
                        if let Some(item_json) = frame_item(trimmed) {
                            acc.keep_signed_item(target_key, item_json);
                        }
                    }
                }
            }
        }

        "response.completed" | "response.incomplete" => {
            let response = payload.get("response").unwrap_or(&payload);
            ingest_response_object(acc, response, trimmed, ctx, id_alloc, event_tx, false).await?;
            if event_type == "response.incomplete" {
                acc.status.get_or_insert_with(|| "incomplete".to_owned());
            }
            return Ok(true);
        }

        "response.failed" => {
            let err_obj = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = ERROR_FORMAT.read_error(err_obj, "Azure OpenAI response failed");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }

        "error" => {
            let err_obj = payload.get("error").unwrap_or(&payload);
            let (code, message) = ERROR_FORMAT.read_error(Some(err_obj), "Azure OpenAI SSE error");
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
    let acc = read_response_body(json_bytes, ctx, id_alloc, event_tx).await?;
    finalize_turn(acc, ctx, event_tx, None).await
}

async fn read_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<StreamAccumulator, AzureError> {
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
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "Azure OpenAI API error");
        return Err(AzureError::ProviderResponseFailed { code, message });
    }

    let mut acc = StreamAccumulator {
        seen_any_event: true,
        ..StreamAccumulator::default()
    };

    let json = std::str::from_utf8(json_bytes).unwrap_or_default();
    ingest_response_object(&mut acc, &payload, json, ctx, id_alloc, event_tx, true).await?;
    Ok(acc)
}

pub(super) async fn ensure_acknowledged(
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

pub(super) async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AzureError::StreamReceiverClosed)
}
