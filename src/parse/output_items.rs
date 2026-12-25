//! Output item ingestion for Azure `OpenAI` Responses stream events and complete response
//! objects, including pre-emission refusal/content-filter/cancellation isolation.

use std::collections::{HashSet, btree_map::Entry};

use oms_contracts::{ProviderCallId, ProviderEvent, ProviderItemId, TokenUsage};
use oms_provider_support::retry::EventGate;
use serde_json::Value;

use super::{
    ParseContext,
    accumulator::{
        OutputItemKind, OutputItemState, OutputItemTarget, OutputSlotKey, PendingFunctionCall,
        StreamAccumulator, item_kind, parse_item_id_for_kind,
    },
    finish::{IsolationKind, ResponseEnd, classify_response_end, malformed_correlation},
    gate::{ensure_acknowledged, send_event},
    stream_guards::ActiveStreamGuards,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::response_output_items,
};

/// Refusal content extracted from a `message` item containing at least one `{"type": "refusal"}`
/// part.
pub(super) struct MessageRefusal {
    /// First non-empty refusal message text, if supplied by the server.
    pub(super) text: Option<String>,
}

/// Inspect a `message` item for any `{"type": "refusal"}` content parts.
///
/// Returns `None` when the item contains no refusal parts, or `Some(MessageRefusal)` when at
/// least one refusal part is present.
pub(super) fn extract_message_refusal(item: &Value) -> Option<MessageRefusal> {
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return None;
    }
    let content_arr = item.get("content").and_then(Value::as_array)?;
    let mut found = false;
    let mut text: Option<String> = None;
    for part in content_arr {
        if part.get("type").and_then(Value::as_str) == Some("refusal") {
            found = true;
            if text.is_none() {
                text = part
                    .get("refusal")
                    .or_else(|| part.get("text"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|val| !val.is_empty())
                    .map(ToOwned::to_owned);
            }
        }
    }
    found.then_some(MessageRefusal { text })
}

/// Returns `true` when a terminal `response` object indicates failure, refusal, content-filter
/// isolation, or cancellation/unexpected status — meaning held-back stream healer buffers must be
/// discarded rather than flushed before ingesting the terminal frame.
pub(super) fn response_is_terminal_isolated_or_failed(response: &Value) -> bool {
    let status = response
        .get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty());
    let incomplete_reason = response
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty());

    if matches!(
        classify_response_end(status, incomplete_reason, false),
        ResponseEnd::Isolated(IsolationKind::ContentFilter)
            | ResponseEnd::Cancelled
            | ResponseEnd::UnexpectedStatus(_)
            | ResponseEnd::UnexpectedReason(_)
    ) {
        return true;
    }

    response
        .get("output")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| extract_message_refusal(item).is_some())
        })
}

/// Inputs for reading a complete response JSON object (either non-streaming body or terminal SSE frame).
pub(super) struct ResponseObjectInput<'a> {
    pub(super) response: &'a Value,
    pub(super) json: &'a str,
    pub(super) emit_text_deltas: bool,
    pub(super) forced_status: Option<&'a str>,
}

/// Read a complete response. `input.json` is its text, or the text of the stream frame that has it.
pub(super) async fn ingest_response_object(
    acc: &mut StreamAccumulator,
    input: ResponseObjectInput<'_>,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventGate<'_>,
    guards: &mut ActiveStreamGuards,
) -> Result<(), AzureError> {
    let ResponseObjectInput {
        response,
        json,
        emit_text_deltas,
        forced_status,
    } = input;
    if let Some(id) = response
        .get("id")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_acknowledged(acc, ctx, sink).await?;

    if let Some(status) = response
        .get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        acc.status = Some(status.to_owned());
        if status == "failed" {
            let (code, message) = ERROR_FORMAT
                .read_error(response.get("error"), "Azure OpenAI response status failed");
            return Err(AzureError::ProviderResponseFailed { code, message });
        }
    }
    if let Some(forced) = forced_status {
        if forced == "cancelled" {
            acc.status = Some("cancelled".to_owned());
        } else {
            acc.status.get_or_insert_with(|| forced.to_owned());
        }
    }

    if let Some(reason) = response
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        acc.incomplete_reason = Some(reason.to_owned());
    }

    if let Some(usage) = response.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }
    if response.get("store").and_then(Value::as_bool) == Some(false) {
        acc.is_unstored = true;
    }

    let output_arr = response.get("output").and_then(Value::as_array);

    // Pre-scan all output items for refusal parts BEFORE emitting any `TextDelta` /
    // `ReasoningDelta` or running `ThinkingLoopDetector`.
    if let Some(items) = output_arr {
        for item in items {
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
                    let provider_code =
                        acc.is_content_filter().then(|| "content_filter".to_owned());
                    send_event(
                        sink,
                        ProviderEvent::RefusalDiagnostic {
                            message: refusal_msg,
                            provider_code,
                        },
                    )
                    .await?;
                }
            }
        }
    }

    // Refused and content-filtered turns must never emit `TextDelta`/`ReasoningDelta`, trip
    // `ThinkingLoopDetected`, or retain tool calls or assistant content.
    if acc.is_refused_or_filtered() {
        guards.discard_active_healer();
        return Ok(());
    }

    let is_aborted = acc.is_aborted();
    if is_aborted {
        guards.discard_active_healer();
    }

    if let Some(output_arr) = output_arr {
        let item_texts = if !is_aborted
            && output_arr
                .iter()
                .any(|item| item_kind(item) == Some(OutputItemKind::Reasoning))
        {
            response_output_items(json)
        } else {
            Vec::new()
        };
        let preexisting_keys: HashSet<OutputSlotKey> = acc.items.keys().copied().collect();
        let mut parsed_items: Vec<Option<(OutputItemKind<'_>, Option<ProviderItemId>)>> =
            Vec::with_capacity(output_arr.len());
        for item in output_arr {
            if let Some(kind) = item_kind(item) {
                if is_aborted && !matches!(kind, OutputItemKind::Text | OutputItemKind::Reasoning) {
                    parsed_items.push(None);
                } else {
                    let item_id =
                        parse_item_id_for_kind(item.get("id").and_then(Value::as_str), kind)?;
                    parsed_items.push(Some((kind, item_id)));
                }
            } else {
                // Unsupported item types are skipped without validating their wire ID.
                parsed_items.push(None);
            }
        }
        // Streamed items that an item of this response names by its ID.
        let known_keys: HashSet<OutputSlotKey> = parsed_items
            .iter()
            .filter_map(|entry| {
                let (kind, item_id) = entry.as_ref()?;
                let id = item_id.as_ref()?;
                let known_key = acc.item_id_to_index.get(id).copied()?;
                acc.items
                    .get(&known_key)
                    .is_none_or(|state| state.matches_kind(*kind))
                    .then_some(known_key)
            })
            .collect();
        let mut claimed_keys: HashSet<OutputSlotKey> = HashSet::new();

        for (idx, (item, parsed)) in output_arr.iter().zip(&parsed_items).enumerate() {
            let Some((kind, item_id_opt)) = parsed else {
                continue;
            };

            // Invalid call_ids remain in `raw_call_id` and are rejected with scrubbed B4
            // diagnostics during `validate_host_call_batch`.
            let call_id_opt = (*kind == OutputItemKind::FunctionCall)
                .then(|| {
                    item.get("call_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|text| !text.is_empty())
                        .and_then(|raw| ProviderCallId::new(raw).ok())
                })
                .flatten();

            let target_key = if let Some(existing_key) = item_id_opt
                .as_ref()
                .and_then(|id| acc.item_id_to_index.get(id).copied())
                .filter(|existing_key| {
                    !claimed_keys.contains(existing_key)
                        && acc
                            .items
                            .get(existing_key)
                            .is_none_or(|state| state.matches_kind(*kind))
                }) {
                existing_key
            } else if let Some(matched_key) =
                match_streamed_item(acc, idx, *kind, call_id_opt.as_ref(), |streamed_key| {
                    preexisting_keys.contains(&streamed_key)
                        && !claimed_keys.contains(&streamed_key)
                        && !known_keys.contains(&streamed_key)
                })
            {
                matched_key
            } else if !acc.items.contains_key(&OutputSlotKey::primary(idx)) {
                OutputSlotKey::primary(idx)
            } else {
                acc.next_collision_key(idx)?
            };

            let existed_before = acc.items.contains_key(&target_key);
            let target = OutputItemTarget {
                slot_key: target_key,
                event_output_index: Some(idx),
                kind: *kind,
                item_id: item_id_opt.as_ref(),
                is_final: true,
            };

            if is_aborted {
                // Aborted/cancelled responses must not emit `TextDelta`/`ReasoningDelta` or run
                // `ThinkingLoopDetector`/`StreamMarkupHealer`, while preserving any partial text
                // already collected.
                ingest_output_item(acc, target, item, id_alloc)?;
                claimed_keys.insert(target_key);
                continue;
            }

            if *kind == OutputItemKind::Text
                && guards.has_healer()
                && guards.was_text_item_healed(target_key)
            {
                guards
                    .flush_healed_item_into_sink(acc, target_key, item_id_opt.as_ref(), sink)
                    .await?;
                acc.close_healed_text_item(target_key, item_id_opt.as_ref());
            } else {
                ingest_output_item(acc, target, item, id_alloc)?;
                if *kind == OutputItemKind::Reasoning {
                    if let Some(item_json) = item_texts.get(idx) {
                        acc.keep_signed_item(target_key, item_json);
                    }
                }
                guards
                    .finalize_ingested_item(
                        acc,
                        *kind,
                        target_key,
                        emit_text_deltas && !existed_before,
                        sink,
                    )
                    .await?;
            }
            claimed_keys.insert(target_key);

            if emit_text_deltas && !existed_before {
                if let Some(OutputItemState::Text { text, .. }) = acc.items.get(&target_key) {
                    if !text.is_empty() {
                        send_event(
                            sink,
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

pub(super) fn ingest_output_item(
    acc: &mut StreamAccumulator,
    target: OutputItemTarget<'_>,
    item: &Value,
    id_alloc: &LogicalCallIdAllocator,
) -> Result<(), AzureError> {
    let OutputItemTarget {
        slot_key: target_key,
        event_output_index,
        kind,
        item_id,
        is_final,
    } = target;
    if let Some(existing) = acc.items.get(&target_key) {
        if !existing.matches_kind(kind) {
            return Err(AzureError::MalformedResponse(format!(
                "output item {target_key} changed kind unexpectedly during ingestion"
            )));
        }
    }

    match kind {
        OutputItemKind::FunctionCall => {
            let raw_call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let tool_name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            // Empty arguments never replace the ones that arrived.
            let raw_args = item
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());

            if let Some(OutputItemState::FunctionCall(existing)) = acc.items.get_mut(&target_key) {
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
                                "output_index {target_key} ({}) supplied conflicting native call_id `{inc}` (previously `{ex}`); batch rejected before execution",
                                existing.logical_call_id
                            ),
                        ));
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                existing.check_repeated_call_conflict(
                    target_key,
                    event_output_index,
                    raw_args,
                    (!tool_name.is_empty()).then_some(tool_name.as_str()),
                )?;
                if existing.provider_item_id.is_none() {
                    existing.provider_item_id = item_id.cloned();
                }
                if existing.tool_name.is_empty() && !tool_name.is_empty() {
                    existing.tool_name = tool_name;
                }
                if is_final {
                    if let Some(args) = raw_args {
                        existing.final_arguments = Some(args.to_owned());
                    }
                } else if let Some(args) = raw_args {
                    if existing.arguments_buf.is_empty() {
                        args.clone_into(&mut existing.arguments_buf);
                    }
                }
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.items.insert(
                    target_key,
                    OutputItemState::FunctionCall(PendingFunctionCall {
                        logical_call_id,
                        raw_call_id,
                        provider_item_id: item_id.cloned(),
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

        OutputItemKind::Text => {
            if let Some(refusal) = extract_message_refusal(item) {
                acc.record_refusal_text(refusal.text.as_deref());
                return Ok(());
            }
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
            match acc.items.entry(target_key) {
                Entry::Occupied(mut occ) => {
                    if let OutputItemState::Text { text, closed, .. } = occ.get_mut() {
                        if text.is_empty() && !extracted_text.is_empty() {
                            *text = extracted_text;
                        }
                        if is_final {
                            *closed = true;
                        }
                    }
                }
                Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Text {
                        text: extracted_text,
                        has_id: item_id.is_some(),
                        closed: is_final,
                    });
                }
            }
        }

        OutputItemKind::Reasoning => {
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

            match acc.items.entry(target_key) {
                Entry::Occupied(mut occ) => {
                    if let OutputItemState::Reasoning {
                        text,
                        signature: existing_sig,
                        closed,
                        ..
                    } = occ.get_mut()
                    {
                        if text.is_empty() && !reasoning_text.is_empty() {
                            *text = reasoning_text;
                        }
                        if existing_sig.is_none() {
                            *existing_sig = signature;
                        }
                        if is_final {
                            *closed = true;
                        }
                    }
                }
                Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Reasoning {
                        text: reasoning_text,
                        signature,
                        signed_item: None,
                        has_id: item_id.is_some(),
                        closed: is_final,
                    });
                }
            }
        }

        OutputItemKind::ProviderCall(item_type) => match acc.items.entry(target_key) {
            Entry::Occupied(mut occ) => {
                // The same item again, now with its id or its final fields.
                if let OutputItemState::ProviderCall {
                    provider_item_id,
                    tool_name,
                    arguments_json,
                    ..
                } = occ.get_mut()
                {
                    if tool_name == item_type {
                        if provider_item_id.is_none() {
                            *provider_item_id = item_id.cloned();
                        }
                        *arguments_json = item.clone();
                    }
                }
            }
            Entry::Vacant(vac) => {
                let logical_call_id = id_alloc.allocate()?;
                vac.insert(OutputItemState::ProviderCall {
                    logical_call_id,
                    provider_item_id: item_id.cloned(),
                    tool_name: item_type.to_owned(),
                    arguments_json: item.clone(),
                });
            }
        },
    }

    acc.record_item_id(item_id, target_key);
    Ok(())
}

/// Find the streamed item that an item of the complete response repeats, when its ID is not known.
///
/// Events can lack the item ID, and some servers give each item a new ID in the complete response.
/// A call is found by its `call_id`, and any other item by its primary `output_index` or an
/// unmatched earlier collision slot of the same kind.
fn match_streamed_item(
    acc: &StreamAccumulator,
    idx: usize,
    kind: OutputItemKind<'_>,
    call_id: Option<&ProviderCallId>,
    is_unmatched: impl Fn(OutputSlotKey) -> bool,
) -> Option<OutputSlotKey> {
    if kind == OutputItemKind::FunctionCall {
        if let Some(call_id) = call_id {
            let has_call_id = |item: &OutputItemState| {
                matches!(item, OutputItemState::FunctionCall(fc)
                    if fc.raw_call_id.as_deref().map(str::trim) == Some(call_id.as_str()))
            };
            let same_call = acc
                .items
                .iter()
                .find(|&(&streamed_key, item)| is_unmatched(streamed_key) && has_call_id(item));
            if let Some((&streamed_key, _)) = same_call {
                return Some(streamed_key);
            }
        }
    }

    let primary = OutputSlotKey::primary(idx);
    if acc
        .items
        .get(&primary)
        .is_some_and(|item| item.matches_kind(kind))
        && is_unmatched(primary)
    {
        return Some(primary);
    }

    acc.items.iter().find_map(|(&streamed_key, item)| {
        (streamed_key.output_index <= idx
            && streamed_key.collision_slot > 0
            && is_unmatched(streamed_key)
            && item.matches_kind(kind))
        .then_some(streamed_key)
    })
}

pub(super) fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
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
