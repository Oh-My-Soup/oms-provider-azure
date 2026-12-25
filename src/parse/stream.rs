//! Entry points for SSE and JSON responses, and the events of a stream.

use oms_contracts::{ProviderEvent, ProviderItemId, ProviderTurnResult};
use oms_provider_support::{
    ResponseBody, SseDecoder, SseUtf8Error, StreamHealChunk, retry::EventGate,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    accumulator::{
        OutputItemKind, OutputItemState, OutputItemTarget, OutputSlotKey, StreamAccumulator,
        StreamedTextKind, item_kind, parse_call_item_id, parse_item_id_for_kind,
        parse_non_call_item_id,
    },
    finish::{finalize_turn, malformed_correlation},
    gate::{ensure_acknowledged, race_receiver_closed, send_event},
    output_items::{
        ResponseObjectInput, extract_message_refusal, ingest_output_item, ingest_response_object,
        response_is_terminal_isolated_or_failed,
    },
    stream_guards::{ActiveStreamGuards, AzureStreamGuards},
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::{ReplayPayloadStore, frame_item},
};

/// Read a successful response routed through a shared pre-delta [`EventGate`] so the first
/// `RequestAcknowledged` arrives immediately while retries never duplicate acknowledgements
/// or terminal events (`R9`, `R13`, `CS-85`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal parser entry point threading body, context, continuation flag, allocator, event sink, gate, replay store, and guards"
)]
pub(crate) async fn parse_response_gated(
    mut body: ResponseBody,
    ctx: &ParseContext,
    allow_continuation: bool,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    gate: &mut EventGate<'_>,
    replay_store: &dyn ReplayPayloadStore,
    guards: &AzureStreamGuards,
) -> Result<ProviderTurnResult, AzureError> {
    if gate.is_receiver_closed() {
        return Err(AzureError::StreamReceiverClosed);
    }
    if !race_receiver_closed(body.is_sse(), event_tx).await?? {
        let json_bytes = race_receiver_closed(body.read_to_end(), event_tx).await??;
        let mut active_guards = ActiveStreamGuards::new(guards);
        let acc = read_response_body(&json_bytes, ctx, id_alloc, gate, &mut active_guards).await?;
        if !acc.is_isolated_or_aborted() {
            active_guards.flush_detector()?;
        }
        return finalize_turn(
            acc,
            ctx,
            allow_continuation,
            gate,
            Some(replay_store),
            &active_guards,
        )
        .await;
    }

    let mut parser = AzureSseParser::with_stream_guards(guards);
    while let Some(chunk) = race_receiver_closed(body.next_chunk(), event_tx).await?? {
        if parser
            .push_chunk_into_gate(&chunk, ctx, id_alloc, gate)
            .await?
        {
            break;
        }
    }
    parser
        .finish_into_gate(ctx, allow_continuation, id_alloc, gate, Some(replay_store))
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
    guards: ActiveStreamGuards,
    done: bool,
}

impl AzureSseParser {
    /// Create a fresh incremental SSE parser with pass-through defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a fresh incremental SSE parser armed with [`AzureStreamGuards`]
    /// (`ThinkingLoopDetector` and/or `StreamMarkupHealer`).
    pub fn with_stream_guards(guards: &AzureStreamGuards) -> Self {
        Self {
            decoder: SseDecoder::default(),
            acc: StreamAccumulator::default(),
            guards: ActiveStreamGuards::new(guards),
            done: false,
        }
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
                &mut self.guards,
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
        self.finish_into_gate(ctx, true, id_alloc, &mut gate, None)
            .await
    }

    async fn finish_into_gate(
        mut self,
        ctx: &ParseContext,
        allow_continuation: bool,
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
                    &mut self.guards,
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

        if !self.acc.is_isolated_or_aborted() {
            if let Some((active_idx, tail)) = self.guards.flush_active_healer()? {
                apply_healed_chunk(active_idx, None, tail, &mut self.acc, sink).await?;
            }
            self.guards.flush_detector()?;
        }

        finalize_turn(
            self.acc,
            ctx,
            allow_continuation,
            sink,
            replay_store,
            &self.guards,
        )
        .await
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
    parse_responses_chunks_with_guards(
        chunks,
        ctx,
        id_alloc,
        event_tx,
        &AzureStreamGuards::disabled(),
    )
    .await
}

/// Parse an Azure `OpenAI` Responses SSE chunk sequence armed with [`AzureStreamGuards`].
pub async fn parse_responses_chunks_with_guards<I, B>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    guards: &AzureStreamGuards,
) -> Result<ProviderTurnResult, AzureError>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let mut parser = AzureSseParser::with_stream_guards(guards);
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

/// Parse a complete Azure `OpenAI` Responses SSE payload armed with [`AzureStreamGuards`].
pub async fn parse_responses_stream_with_guards(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    guards: &AzureStreamGuards,
) -> Result<ProviderTurnResult, AzureError> {
    parse_responses_chunks_with_guards([sse_bytes], ctx, id_alloc, event_tx, guards).await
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

async fn apply_healed_chunk(
    key: OutputSlotKey,
    item_id: Option<&ProviderItemId>,
    chunk: StreamHealChunk,
    acc: &mut StreamAccumulator,
    sink: &mut EventGate<'_>,
) -> Result<(), AzureError> {
    if !chunk.thinking_delta.is_empty() {
        acc.push_healed_reasoning(key, &chunk.thinking_delta);
        send_event(
            sink,
            ProviderEvent::ReasoningDelta {
                delta: chunk.thinking_delta,
            },
        )
        .await?;
    }
    if chunk.text_delta.is_empty() {
        let _ = acc.push_healed_text_delta(key, item_id, "");
    } else if acc.push_healed_text_delta(key, item_id, &chunk.text_delta) {
        send_event(
            sink,
            ProviderEvent::TextDelta {
                delta: chunk.text_delta,
            },
        )
        .await?;
    }
    Ok(())
}

/// Apply one frame. Returns `true` when the response is complete.
async fn process_sse_frame(
    sse_event_name: Option<&str>,
    data: &str,
    acc: &mut StreamAccumulator,
    guards: &mut ActiveStreamGuards,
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
            if payload.pointer("/response/store").and_then(Value::as_bool) == Some(false) {
                acc.is_unstored = true;
            }
            ensure_acknowledged(acc, ctx, sink).await?;
        }

        "response.output_text.delta" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = parse_output_index(&payload)?;
            let item_id = parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
            if guards.has_healer() {
                if !delta.is_empty() || output_index.is_some() || item_id.is_some() {
                    let key = acc.resolve_item_key(
                        OutputItemKind::Text,
                        output_index,
                        item_id.as_ref(),
                        None,
                    )?;
                    if delta.is_empty() {
                        let _ = acc.push_healed_text_delta(key, item_id.as_ref(), "");
                    } else {
                        let (switched_tail, chunk) = guards.on_text_delta(key, delta)?;
                        if let Some((prev_key, tail)) = switched_tail {
                            apply_healed_chunk(prev_key, None, tail, acc, sink).await?;
                        }
                        apply_healed_chunk(key, item_id.as_ref(), chunk, acc, sink).await?;
                    }
                }
            } else {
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
        }

        "response.output_text.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let output_index = parse_output_index(&payload)?;
            let item_id = parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
            if guards.has_healer() {
                let key = acc.resolve_item_key(
                    OutputItemKind::Text,
                    output_index,
                    item_id.as_ref(),
                    None,
                )?;
                if guards.was_text_item_healed(key) {
                    if let Some(tail) = guards.flush_healer_for_item(key)? {
                        apply_healed_chunk(key, item_id.as_ref(), tail, acc, sink).await?;
                    } else {
                        acc.record_item_id(item_id.as_ref(), key);
                    }
                } else if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                    if full_text.is_empty() {
                        acc.record_id_on_existing_stream_item(
                            StreamedTextKind::Text,
                            output_index,
                            item_id.as_ref(),
                        );
                    } else {
                        let needs_text = match acc.items.get(&key) {
                            None => true,
                            Some(OutputItemState::Text { text, .. }) => text.is_empty(),
                            Some(_) => false,
                        };
                        if needs_text {
                            let healed = guards.heal_complete_text(key, full_text)?;
                            acc.push_healed_reasoning(key, &healed.thinking_delta);
                            let _ = acc.push_healed_text_delta(
                                key,
                                item_id.as_ref(),
                                &healed.text_delta,
                            );
                        } else {
                            acc.record_item_id(item_id.as_ref(), key);
                        }
                    }
                }
            } else if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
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
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            if !delta.is_empty() {
                let output_index = parse_output_index(&payload)?;
                let item_id =
                    parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
                let key = acc.resolve_item_key(
                    OutputItemKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    None,
                )?;
                acc.push_streamed_delta(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    delta,
                )?;
                guards.on_native_reasoning_delta(key, delta)?;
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
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let output_index = parse_output_index(&payload)?;
                let item_id =
                    parse_non_call_item_id(payload.get("item_id").and_then(Value::as_str));
                let key = acc.resolve_item_key(
                    OutputItemKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    None,
                )?;
                acc.finish_streamed_text(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id.as_ref(),
                    full_text,
                )?;
                if !full_text.is_empty() && !guards.was_reasoning_item_streamed(key) {
                    guards.on_native_reasoning_delta(key, full_text)?;
                }
            }
        }

        "response.refusal.delta" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            acc.had_refusal = true;
            guards.discard_active_healer();
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                acc.refusal_buf.push_str(delta);
            }
        }

        "response.refusal.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            let msg = payload
                .get("refusal")
                .and_then(Value::as_str)
                .map_or_else(|| std::mem::take(&mut acc.refusal_buf), ToOwned::to_owned);
            acc.had_refusal = true;
            guards.discard_active_healer();
            if !acc.refusal_emitted {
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
        }

        "response.output_item.added" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            if let Some(item) = payload.get("item") {
                if let Some(refusal) = extract_message_refusal(item) {
                    acc.record_refusal_text(refusal.text.as_deref());
                    guards.discard_active_healer();
                    return Ok(false);
                }
                if acc.is_isolated_or_aborted() {
                    return Ok(false);
                }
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
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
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
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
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
                if let Some(refusal) = extract_message_refusal(item) {
                    acc.record_refusal_text(refusal.text.as_deref());
                    guards.discard_active_healer();
                    if !acc.refusal_emitted {
                        let refusal_msg = refusal
                            .text
                            .or_else(|| {
                                (!acc.refusal_buf.trim().is_empty())
                                    .then(|| std::mem::take(&mut acc.refusal_buf))
                            })
                            .unwrap_or_else(|| "model refused request".to_owned());
                        acc.refusal_emitted = true;
                        send_event(
                            sink,
                            ProviderEvent::RefusalDiagnostic {
                                message: refusal_msg,
                                provider_code: None,
                            },
                        )
                        .await?;
                    }
                    return Ok(false);
                }
                if acc.is_isolated_or_aborted() {
                    guards.discard_active_healer();
                    return Ok(false);
                }

                if let Some(kind) = item_kind(item) {
                    let output_index = parse_output_index(&payload)?;
                    let item_id =
                        parse_item_id_for_kind(item.get("id").and_then(Value::as_str), kind)?;
                    let call_id = (kind == OutputItemKind::FunctionCall)
                        .then(|| item.get("call_id").and_then(Value::as_str))
                        .flatten();
                    let target_key =
                        acc.resolve_item_key(kind, output_index, item_id.as_ref(), call_id)?;
                    if kind == OutputItemKind::Text
                        && guards.has_healer()
                        && guards.was_text_item_healed(target_key)
                    {
                        guards
                            .flush_healed_item_into_sink(acc, target_key, item_id.as_ref(), sink)
                            .await?;
                        acc.close_healed_text_item(target_key, item_id.as_ref());
                    } else {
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
                        guards
                            .finalize_ingested_item(acc, kind, target_key, false, sink)
                            .await?;
                        if kind == OutputItemKind::Reasoning {
                            if let Some(item_json) = frame_item(trimmed) {
                                acc.keep_signed_item(target_key, item_json);
                            }
                        }
                    }
                }
            }
        }

        // `response.cancelled` is not listed for foreground (non-background) streams in the
        // Foundry or OpenAI references; handled defensively so proxies or future API extensions
        // emitting it still suppress tool calls and continuations.
        "response.completed" | "response.incomplete" | "response.cancelled" => {
            let response = payload.get("response").unwrap_or(&payload);
            let suppress_healer_flush = acc.is_isolated_or_aborted()
                || event_type == "response.cancelled"
                || response_is_terminal_isolated_or_failed(response);
            if suppress_healer_flush {
                guards.discard_active_healer();
            } else if let Some((active_idx, tail)) = guards.flush_active_healer()? {
                apply_healed_chunk(active_idx, None, tail, acc, sink).await?;
            }
            let forced_status = match event_type {
                "response.incomplete" => Some("incomplete"),
                "response.cancelled" => Some("cancelled"),
                _ => None,
            };
            ingest_response_object(
                acc,
                ResponseObjectInput {
                    response,
                    json: trimmed,
                    emit_text_deltas: false,
                    forced_status,
                },
                ctx,
                id_alloc,
                sink,
                guards,
            )
            .await?;
            return Ok(true);
        }

        "response.failed" => {
            guards.discard_active_healer();
            let err_obj = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = ERROR_FORMAT.read_error(err_obj, "Azure OpenAI response failed");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }

        "error" => {
            guards.discard_active_healer();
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
    parse_responses_body_with_guards(
        json_bytes,
        ctx,
        id_alloc,
        event_tx,
        &AzureStreamGuards::disabled(),
    )
    .await
}

/// Parse a non-streaming Azure `OpenAI` Responses JSON body armed with [`AzureStreamGuards`].
pub async fn parse_responses_body_with_guards(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    guards: &AzureStreamGuards,
) -> Result<ProviderTurnResult, AzureError> {
    let mut gate = EventGate::passthrough(event_tx);
    let mut active_guards = ActiveStreamGuards::new(guards);
    let acc = read_response_body(json_bytes, ctx, id_alloc, &mut gate, &mut active_guards).await?;
    if !acc.is_isolated_or_aborted() {
        active_guards.flush_detector()?;
    }
    finalize_turn(acc, ctx, true, &mut gate, None, &active_guards).await
}

async fn read_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventGate<'_>,
    guards: &mut ActiveStreamGuards,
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
    ingest_response_object(
        &mut acc,
        ResponseObjectInput {
            response: &payload,
            json,
            emit_text_deltas: true,
            forced_status: None,
        },
        ctx,
        id_alloc,
        sink,
        guards,
    )
    .await?;
    Ok(acc)
}
