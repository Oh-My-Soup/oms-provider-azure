//! Entry points for SSE and JSON responses, and the events of a stream.

use std::{
    future::{Future, poll_fn},
    pin::pin,
    task::Poll,
};

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{ResponseBody, SseDecoder, SseUtf8Error, StreamHealChunk};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    finish::finalize_turn,
    output_items::{
        OutputItemState, ResponseObjectInput, StreamAccumulator, StreamedTextKind,
        ingest_output_item, ingest_response_object, reasoning_item,
    },
    stream_guards::{ActiveStreamGuards, AzureStreamGuards},
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT},
    replay::{ReplayPayloadStore, frame_item},
};

/// Completed gated response awaiting retry/empty-completion commit before flushing terminal events.
pub(crate) struct GatedTurnOutput {
    pub(crate) result: ProviderTurnResult,
    pub(crate) deferred_events: Vec<ProviderEvent>,
    pub(crate) emitted_any_delta: bool,
}

/// Failed gated response carrying whether any observable assistant delta was already forwarded.
pub(crate) struct GatedTurnError {
    pub(crate) error: AzureError,
    pub(crate) emitted_any_delta: bool,
}

/// Pre-delta event gate tracking live assistant deltas while buffering `RequestAcknowledged`
/// and terminal turn events until either a delta streams or the retry loop commits the attempt.
pub(super) struct PreDeltaEventGate<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    pending_ack: Option<ProviderEvent>,
    deferred_terminal: Vec<ProviderEvent>,
    emitted_any_delta: bool,
}

impl<'a> PreDeltaEventGate<'a> {
    const fn new(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            pending_ack: None,
            deferred_terminal: Vec::new(),
            emitted_any_delta: false,
        }
    }

    async fn send(&mut self, event: ProviderEvent) -> Result<(), AzureError> {
        if self.event_tx.is_closed() {
            return Err(AzureError::StreamReceiverClosed);
        }
        match event {
            ProviderEvent::RequestAcknowledged { .. } => {
                if self.emitted_any_delta {
                    send_direct(self.event_tx, event).await?;
                } else {
                    self.pending_ack = Some(event);
                }
            }
            ProviderEvent::TextDelta { .. }
            | ProviderEvent::ReasoningDelta { .. }
            | ProviderEvent::ToolCallArgumentsDelta { .. }
            | ProviderEvent::RefusalDiagnostic { .. } => {
                if let Some(ack) = self.pending_ack.take() {
                    send_direct(self.event_tx, ack).await?;
                }
                send_direct(self.event_tx, event).await?;
                self.emitted_any_delta = true;
            }
            ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::UsageUpdate(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
            | ProviderEvent::Completed(_) => {
                if let Some(ack) = self.pending_ack.take() {
                    self.deferred_terminal.push(ack);
                }
                self.deferred_terminal.push(event);
            }
        }
        Ok(())
    }

    fn into_parts(mut self) -> (bool, Vec<ProviderEvent>) {
        if let Some(ack) = self.pending_ack.take() {
            self.deferred_terminal.insert(0, ack);
        }
        (self.emitted_any_delta, self.deferred_terminal)
    }
}

/// Sink routing emitted [`ProviderEvent`]s either directly to `mpsc::Sender` or through
/// [`PreDeltaEventGate`].
pub(super) enum EventSink<'a, 'b> {
    Direct(&'a mpsc::Sender<ProviderEvent>),
    Gated(&'a mut PreDeltaEventGate<'b>),
}

impl EventSink<'_, '_> {
    const fn event_tx(&self) -> &mpsc::Sender<ProviderEvent> {
        match self {
            Self::Direct(tx) => tx,
            Self::Gated(gate) => gate.event_tx,
        }
    }

    fn is_closed(&self) -> bool {
        self.event_tx().is_closed()
    }

    async fn send(&mut self, event: ProviderEvent) -> Result<(), AzureError> {
        match self {
            Self::Direct(tx) => send_direct(tx, event).await,
            Self::Gated(gate) => gate.send(event).await,
        }
    }
}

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

/// Read a successful response with pre-delta event gating so benign empty completions can be
/// retried cleanly without emitting duplicate acknowledgement or terminal events (`R9`, `R13`).
pub(crate) async fn parse_response_gated(
    body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    replay_store: &dyn ReplayPayloadStore,
    guards: &AzureStreamGuards,
) -> Result<GatedTurnOutput, GatedTurnError> {
    let mut gate = PreDeltaEventGate::new(event_tx);
    let outcome = {
        let mut sink = EventSink::Gated(&mut gate);
        parse_response_into_sink(body, ctx, id_alloc, &mut sink, replay_store, guards).await
    };
    let (emitted_any_delta, deferred_events) = gate.into_parts();
    match outcome {
        Ok(result) => Ok(GatedTurnOutput {
            result,
            deferred_events,
            emitted_any_delta,
        }),
        Err(error) => Err(GatedTurnError {
            error,
            emitted_any_delta,
        }),
    }
}

async fn parse_response_into_sink(
    mut body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventSink<'_, '_>,
    replay_store: &dyn ReplayPayloadStore,
    guards: &AzureStreamGuards,
) -> Result<ProviderTurnResult, AzureError> {
    if sink.is_closed() {
        return Err(AzureError::StreamReceiverClosed);
    }
    if !race_receiver_closed(body.is_sse(), sink.event_tx()).await?? {
        let json_bytes = race_receiver_closed(body.read_to_end(), sink.event_tx()).await??;
        let mut active_guards = ActiveStreamGuards::new(guards);
        let acc = read_response_body(&json_bytes, ctx, id_alloc, sink, &mut active_guards).await?;
        active_guards.flush_detector()?;
        return finalize_turn(acc, ctx, sink, Some(replay_store), &active_guards).await;
    }

    let mut parser = AzureSseParser::with_stream_guards(guards);
    while let Some(chunk) = race_receiver_closed(body.next_chunk(), sink.event_tx()).await?? {
        if parser
            .push_chunk_into_sink(&chunk, ctx, id_alloc, sink)
            .await?
        {
            break;
        }
    }
    parser
        .finish_into_sink(ctx, id_alloc, sink, Some(replay_store))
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
    /// Create a fresh incremental SSE parser with Wave 1 pass-through defaults.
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
        let mut sink = EventSink::Direct(event_tx);
        self.push_chunk_into_sink(chunk, ctx, id_alloc, &mut sink)
            .await
    }

    async fn push_chunk_into_sink(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventSink<'_, '_>,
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
        let mut sink = EventSink::Direct(event_tx);
        self.finish_into_sink(ctx, id_alloc, &mut sink, None).await
    }

    async fn finish_into_sink(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventSink<'_, '_>,
        replay_store: Option<&dyn ReplayPayloadStore>,
    ) -> Result<ProviderTurnResult, AzureError> {
        if sink.is_closed() {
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

        if let Some((active_idx, tail)) = self.guards.flush_active_healer()? {
            apply_healed_chunk(active_idx, None, tail, &mut self.acc, sink).await?;
        }
        self.guards.flush_detector()?;

        finalize_turn(self.acc, ctx, sink, replay_store, &self.guards).await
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
    output_index: usize,
    item_id: Option<&str>,
    chunk: StreamHealChunk,
    acc: &mut StreamAccumulator,
    sink: &mut EventSink<'_, '_>,
) -> Result<(), AzureError> {
    if !chunk.thinking_delta.is_empty() {
        acc.push_healed_reasoning(output_index, &chunk.thinking_delta);
        send_event(
            sink,
            ProviderEvent::ReasoningDelta {
                delta: chunk.thinking_delta,
            },
        )
        .await?;
    }
    if chunk.text_delta.is_empty() {
        let _ = acc.push_healed_text_delta(output_index, item_id, "");
    } else if acc.push_healed_text_delta(output_index, item_id, &chunk.text_delta) {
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
    sink: &mut EventSink<'_, '_>,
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
            let item_id = payload.get("item_id").and_then(Value::as_str);
            if guards.has_healer() {
                let has_item_id = item_id.is_some_and(|id| !id.trim().is_empty());
                if !delta.is_empty() || output_index.is_some() || has_item_id {
                    let idx = acc.resolve_streamed_item_index(
                        StreamedTextKind::Text,
                        output_index,
                        item_id,
                    )?;
                    let is_text_slot = match acc.items.get(&idx) {
                        None | Some(OutputItemState::Text { .. }) => true,
                        Some(_) => false,
                    };
                    if is_text_slot {
                        if delta.is_empty() {
                            let _ = acc.push_healed_text_delta(idx, item_id, "");
                        } else {
                            let (switched_tail, chunk) = guards.on_text_delta(idx, delta)?;
                            if let Some((prev_idx, tail)) = switched_tail {
                                apply_healed_chunk(prev_idx, None, tail, acc, sink).await?;
                            }
                            apply_healed_chunk(idx, item_id, chunk, acc, sink).await?;
                        }
                    }
                }
            } else if acc.push_text_delta(output_index, item_id, delta)? && !delta.is_empty() {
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
            let output_index = parse_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);
            if guards.has_healer() {
                let idx =
                    acc.resolve_streamed_item_index(StreamedTextKind::Text, output_index, item_id)?;
                if guards.was_text_item_healed(idx) {
                    if let Some(tail) = guards.flush_healer_for_item(idx)? {
                        apply_healed_chunk(idx, item_id, tail, acc, sink).await?;
                    }
                } else if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                    let needs_text = match acc.items.get(&idx) {
                        None => true,
                        Some(OutputItemState::Text { text }) => text.is_empty(),
                        Some(_) => false,
                    };
                    if !full_text.is_empty() && needs_text {
                        let healed = guards.heal_complete_text(idx, full_text)?;
                        acc.push_healed_reasoning(idx, &healed.thinking_delta);
                        let _ = acc.push_healed_text_delta(idx, item_id, &healed.text_delta);
                    }
                }
            } else if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                acc.finish_text(output_index, item_id, full_text)?;
            }
        }

        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            if !delta.is_empty() {
                let output_index = parse_output_index(&payload)?;
                let item_id = payload.get("item_id").and_then(Value::as_str);
                let idx = acc.resolve_streamed_item_index(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id,
                )?;
                if acc.push_reasoning_delta(output_index, item_id, delta)? {
                    guards.on_native_reasoning_delta(idx, delta)?;
                    send_event(
                        sink,
                        ProviderEvent::ReasoningDelta {
                            delta: delta.to_owned(),
                        },
                    )
                    .await?;
                }
            }
        }

        "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let output_index = parse_output_index(&payload)?;
                let item_id = payload.get("item_id").and_then(Value::as_str);
                let idx = acc.resolve_streamed_item_index(
                    StreamedTextKind::Reasoning,
                    output_index,
                    item_id,
                )?;
                acc.finish_reasoning(output_index, item_id, full_text)?;
                if !full_text.is_empty() && !guards.was_reasoning_item_streamed(idx) {
                    guards.on_native_reasoning_delta(idx, full_text)?;
                }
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
            let item_id = payload.pointer("/item/id").and_then(Value::as_str);
            let output_index = acc.resolve_index(parse_output_index(&payload)?, item_id)?;
            if let Some(item) = payload.get("item") {
                ingest_output_item(acc, output_index, item, id_alloc, false)?;
            }
        }

        "response.function_call_arguments.delta" => {
            ensure_acknowledged(acc, ctx, sink).await?;
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = parse_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);

            let call = acc.pending_call(output_index, item_id, id_alloc)?;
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
            let item_id = payload.get("item_id").and_then(Value::as_str);
            let done_args = payload
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());
            let done_name = payload.get("name").and_then(Value::as_str);

            let call = acc.pending_call(output_index, item_id, id_alloc)?;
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
                let item_id = item.get("id").and_then(Value::as_str);
                let item_type = item.get("type").and_then(Value::as_str);
                let explicit_index = parse_output_index(&payload)?;
                let output_index = match item_type {
                    Some("message") => acc.resolve_streamed_item_index(
                        StreamedTextKind::Text,
                        explicit_index,
                        item_id,
                    )?,
                    Some("reasoning") => acc.resolve_streamed_item_index(
                        StreamedTextKind::Reasoning,
                        explicit_index,
                        item_id,
                    )?,
                    _ => acc.resolve_index(explicit_index, item_id)?,
                };
                if item_type == Some("message")
                    && guards.has_healer()
                    && guards.was_text_item_healed(output_index)
                {
                    guards
                        .flush_healed_item_into_sink(acc, output_index, item_id, sink)
                        .await?;
                    acc.close_healed_text_item(output_index, item_id);
                } else {
                    ingest_output_item(acc, output_index, item, id_alloc, true)?;
                    if let Some(kind) = item_type {
                        guards
                            .finalize_ingested_item(acc, kind, output_index, false, sink)
                            .await?;
                    }
                }
                if let Some(item_json) = reasoning_item(item).and_then(|_| frame_item(trimmed)) {
                    acc.keep_signed_item(output_index, item_json);
                }
            }
        }

        "response.completed" | "response.incomplete" | "response.cancelled" => {
            if let Some((active_idx, tail)) = guards.flush_active_healer()? {
                apply_healed_chunk(active_idx, None, tail, acc, sink).await?;
            }
            let response = payload.get("response").unwrap_or(&payload);
            ingest_response_object(
                acc,
                ResponseObjectInput {
                    response,
                    json: trimmed,
                    emit_text_deltas: false,
                },
                ctx,
                id_alloc,
                sink,
                guards,
            )
            .await?;
            if event_type == "response.incomplete" {
                acc.status.get_or_insert_with(|| "incomplete".to_owned());
            } else if event_type == "response.cancelled" {
                acc.status = Some("cancelled".to_owned());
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
    let mut sink = EventSink::Direct(event_tx);
    let mut active_guards = ActiveStreamGuards::new(guards);
    let acc = read_response_body(json_bytes, ctx, id_alloc, &mut sink, &mut active_guards).await?;
    active_guards.flush_detector()?;
    finalize_turn(acc, ctx, &mut sink, None, &active_guards).await
}

async fn read_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventSink<'_, '_>,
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

    let mut acc = StreamAccumulator::default();
    acc.seen_any_event = true;

    let json = std::str::from_utf8(json_bytes).unwrap_or_default();
    ingest_response_object(
        &mut acc,
        ResponseObjectInput {
            response: &payload,
            json,
            emit_text_deltas: true,
        },
        ctx,
        id_alloc,
        sink,
        guards,
    )
    .await?;
    Ok(acc)
}

pub(super) async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    sink: &mut EventSink<'_, '_>,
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
    sink: &mut EventSink<'_, '_>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    sink.send(event).await
}

async fn send_direct(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AzureError::StreamReceiverClosed)
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ProviderFinishReason, TokenUsage};

    use super::*;

    #[tokio::test]
    async fn pre_delta_event_gate_fails_closed_when_receiver_is_closed() {
        let (event_tx, event_rx) = mpsc::channel(4);
        drop(event_rx);

        let mut gate = PreDeltaEventGate::new(&event_tx);
        let ack_err = gate
            .send(ProviderEvent::RequestAcknowledged {
                response_id: Some("resp_closed".to_owned()),
                acknowledged_at_unix_ms: 1_700_800_000_000,
            })
            .await
            .unwrap_err();
        assert_eq!(ack_err, AzureError::StreamReceiverClosed);

        let usage_err = gate
            .send(ProviderEvent::UsageUpdate(TokenUsage::default()))
            .await
            .unwrap_err();
        assert_eq!(usage_err, AzureError::StreamReceiverClosed);

        let completed_err = gate
            .send(ProviderEvent::Completed(ProviderTurnResult {
                response_id: Some("resp_closed".to_owned()),
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Stop,
                usage: TokenUsage::default(),
                replay_attachments: Vec::new(),
                continuation: None,
            }))
            .await
            .unwrap_err();
        assert_eq!(completed_err, AzureError::StreamReceiverClosed);
    }
}
