//! Entry points for SSE and JSON responses, and the events of a stream.

use std::{
    future::{Future, poll_fn},
    pin::pin,
    task::Poll,
};

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{ResponseBody, SseDecoder, SseUtf8Error, retry::EventGate};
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

/// Race `future` against downstream [`ProviderEvent`] receiver closure, aborting immediately
/// with [`AzureError::StreamReceiverClosed`] if the caller drops the receiver.
pub(crate) async fn race_receiver_closed<T>(
    future: impl Future<Output = T>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<T, AzureError> {
    if event_tx.is_closed() {
        return Err(AzureError::StreamReceiverClosed);
    }
    let mut pinned_future = pin!(future);
    let mut closed_future = pin!(event_tx.closed());
    poll_fn(|context| {
        if closed_future.as_mut().poll(context).is_ready() {
            return Poll::Ready(Err(AzureError::StreamReceiverClosed));
        }
        if let Poll::Ready(output) = pinned_future.as_mut().poll(context) {
            return Poll::Ready(Ok(output));
        }
        Poll::Pending
    })
    .await
}

/// Read a successful response routed through a shared pre-delta [`EventGate`] so the first
/// `RequestAcknowledged` arrives immediately while retries never duplicate acknowledgements
/// or terminal events (`R9`, `R13`, `CS-85`).
pub(crate) async fn parse_response_gated(
    mut body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    gate: &mut EventGate<'_>,
    replay_store: &dyn ReplayPayloadStore,
) -> Result<ProviderTurnResult, AzureError> {
    if gate.is_receiver_closed() {
        return Err(AzureError::StreamReceiverClosed);
    }
    if !race_receiver_closed(body.is_sse(), event_tx).await?? {
        let json_bytes = race_receiver_closed(body.read_to_end(), event_tx).await??;
        let acc = read_response_body(&json_bytes, ctx, id_alloc, gate).await?;
        return finalize_turn(acc, ctx, gate, Some(replay_store)).await;
    }

    let mut parser = AzureSseParser::new();
    while let Some(chunk) = race_receiver_closed(body.next_chunk(), event_tx).await?? {
        if parser
            .push_chunk_into_gate(&chunk, ctx, id_alloc, gate)
            .await?
        {
            break;
        }
    }
    parser
        .finish_into_gate(ctx, id_alloc, gate, Some(replay_store))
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
        let mut gate = EventGate::passthrough(event_tx);
        self.push_chunk_into_gate(chunk, ctx, id_alloc, &mut gate)
            .await
    }

    async fn push_chunk_into_gate(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventGate<'_>,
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
                sink,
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
        let mut gate = EventGate::passthrough(event_tx);
        self.finish_into_gate(ctx, id_alloc, &mut gate, None).await
    }

    async fn finish_into_gate(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventGate<'_>,
        replay_store: Option<&dyn ReplayPayloadStore>,
    ) -> Result<ProviderTurnResult, AzureError> {
        if sink.is_receiver_closed() {
            return Err(AzureError::StreamReceiverClosed);
        }
        if !self.done {
            if let Some(frame) = self.decoder.finish().map_err(sse_utf8_error)? {
                self.done = process_sse_frame(
                    frame.event.as_deref(),
                    &frame.data,
                    &mut self.acc,
                    ctx,
                    id_alloc,
                    sink,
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

        finalize_turn(self.acc, ctx, sink, replay_store).await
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
    sink: &mut EventGate<'_>,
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
            ensure_acknowledged(acc, ctx, sink).await?;
        }

        "response.output_text.delta" => {
            ensure_acknowledged(acc, ctx, sink).await?;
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
                    sink,
                    ProviderEvent::TextDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.output_text.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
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
            ensure_acknowledged(acc, ctx, sink).await?;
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
                    sink,
                    ProviderEvent::ReasoningDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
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
            ensure_acknowledged(acc, ctx, sink).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                acc.refusal_buf.push_str(delta);
                acc.had_refusal = true;
            }
        }

        "response.refusal.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            let msg = payload
                .get("refusal")
                .and_then(Value::as_str)
                .map_or_else(|| std::mem::take(&mut acc.refusal_buf), ToOwned::to_owned);
            acc.had_refusal = true;
            acc.refusal_emitted = true;
            send_event(
                sink,
                ProviderEvent::RefusalDiagnostic {
                    message: msg,
                    provider_code: None,
                },
            )
            .await?;
        }

        "response.output_item.added" => {
            ensure_acknowledged(acc, ctx, sink).await?;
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
            ensure_acknowledged(acc, ctx, sink).await?;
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
                    sink,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.function_call_arguments.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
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
            ensure_acknowledged(acc, ctx, sink).await?;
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
            ingest_response_object(acc, response, trimmed, ctx, id_alloc, sink, false).await?;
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
    let mut gate = EventGate::passthrough(event_tx);
    let acc = read_response_body(json_bytes, ctx, id_alloc, &mut gate).await?;
    finalize_turn(acc, ctx, &mut gate, None).await
}

async fn read_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventGate<'_>,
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
    ingest_response_object(&mut acc, &payload, json, ctx, id_alloc, sink, true).await?;
    Ok(acc)
}

pub(super) async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    sink: &mut EventGate<'_>,
) -> Result<(), AzureError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            sink,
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
    sink: &mut EventGate<'_>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    sink.send(event).await.map_err(AzureError::from)
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ProviderFinishReason, TokenUsage};

    use super::*;

    #[tokio::test]
    async fn pre_delta_event_gate_fails_closed_when_receiver_is_closed() {
        let (event_tx, event_rx) = mpsc::channel(4);
        drop(event_rx);

        let mut gate = EventGate::pre_delta(&event_tx);
        let ack_err = send_event(
            &mut gate,
            ProviderEvent::RequestAcknowledged {
                response_id: Some("resp_closed".to_owned()),
                acknowledged_at_unix_ms: 1_700_800_000_000,
            },
        )
        .await
        .unwrap_err();
        assert_eq!(ack_err, AzureError::StreamReceiverClosed);

        let usage_err = send_event(&mut gate, ProviderEvent::UsageUpdate(TokenUsage::default()))
            .await
            .unwrap_err();
        assert_eq!(usage_err, AzureError::StreamReceiverClosed);

        let completed_err = send_event(
            &mut gate,
            ProviderEvent::Completed(ProviderTurnResult {
                response_id: Some("resp_closed".to_owned()),
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Stop,
                usage: TokenUsage::default(),
                replay_attachments: Vec::new(),
                continuation: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(completed_err, AzureError::StreamReceiverClosed);
    }
}
