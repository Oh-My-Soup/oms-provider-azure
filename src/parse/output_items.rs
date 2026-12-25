//! Output item ingestion for Azure `OpenAI` Responses stream events and complete response
//! objects, including pre-emission refusal/content-filter/cancellation isolation.

use std::collections::HashSet;

use oms_contracts::{ProviderEvent, TokenUsage};
use serde_json::Value;

use super::{
    ParseContext,
    accumulator::{OutputItemState, PendingFunctionCall, StreamAccumulator, non_empty_id},
    finish::{aborted_responses_finish_reason, malformed_correlation},
    gate::{EventSink, ensure_acknowledged, send_event},
    stream_guards::ActiveStreamGuards,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::response_output_items,
};

/// The item itself when it is a reasoning item.
pub(super) fn reasoning_item(item: &Value) -> Option<&Value> {
    (item.get("type").and_then(Value::as_str) == Some("reasoning")).then_some(item)
}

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
/// isolation, or cancellation/abort — meaning held-back stream healer buffers must be discarded
/// rather than flushed before ingesting the terminal frame.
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

    if matches!(status, Some("failed" | "content_filter"))
        || incomplete_reason == Some("content_filter")
        || aborted_responses_finish_reason(status, incomplete_reason).is_some()
    {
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
    sink: &mut EventSink<'_, '_>,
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
        let item_texts =
            if !is_aborted && output_arr.iter().any(|item| reasoning_item(item).is_some()) {
                response_output_items(json)
            } else {
                Vec::new()
            };
        let preexisting_indices: HashSet<usize> = acc.items.keys().copied().collect();
        // Streamed items that an item of this response names by its ID.
        let known_indices: HashSet<usize> = output_arr
            .iter()
            .filter_map(|item| item.get("id").and_then(Value::as_str))
            .filter_map(|id| acc.item_id_to_index.get(id.trim()).copied())
            .collect();
        let mut claimed_indices: HashSet<usize> = HashSet::new();

        for (idx, item) in output_arr.iter().enumerate() {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if is_aborted && !matches!(item_type, "message" | "reasoning") {
                continue;
            }

            let item_id_opt = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty());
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
            } else if let Some(matched_idx) =
                match_streamed_item(acc, idx, item_type, call_id_opt, |streamed_idx| {
                    preexisting_indices.contains(&streamed_idx)
                        && !claimed_indices.contains(&streamed_idx)
                        && !known_indices.contains(&streamed_idx)
                })
            {
                matched_idx
            } else if !acc.items.contains_key(&idx) {
                idx
            } else {
                acc.next_free_index()?
            };

            claimed_indices.insert(target_idx);
            let existed_before = acc.items.contains_key(&target_idx);

            if is_aborted {
                // Aborted/cancelled responses must not emit `TextDelta`/`ReasoningDelta` or run
                // `ThinkingLoopDetector`/`StreamMarkupHealer`, while preserving any partial text
                // already collected.
                ingest_output_item(acc, target_idx, item, id_alloc, true)?;
                continue;
            }

            if item_type == "message"
                && guards.has_healer()
                && guards.was_text_item_healed(target_idx)
            {
                guards
                    .flush_healed_item_into_sink(acc, target_idx, item_id_opt, sink)
                    .await?;
                acc.close_healed_text_item(target_idx, item_id_opt);
            } else {
                ingest_output_item(acc, target_idx, item, id_alloc, true)?;
                if let Some(item_json) = item_texts.get(idx) {
                    acc.keep_signed_item(target_idx, item_json);
                }
                guards
                    .finalize_ingested_item(
                        acc,
                        item_type,
                        target_idx,
                        emit_text_deltas && !existed_before,
                        sink,
                    )
                    .await?;
            }

            if emit_text_deltas && !existed_before {
                if let Some(OutputItemState::Text { text }) = acc.items.get(&target_idx) {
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

    match item_type {
        "function_call" => {
            acc.set_item_id(raw_item_id.as_deref(), output_index);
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
                    if existing.arguments_buf.is_empty() {
                        args.clone_into(&mut existing.arguments_buf);
                    }
                }
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.open_text.mark_closed(output_index);
                acc.open_reasoning.mark_closed(output_index);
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
            let has_id = non_empty_id(raw_item_id.as_deref()).is_some();
            let matched = match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Text { text } = occ.get_mut() {
                        if text.is_empty() && !extracted_text.is_empty() {
                            *text = extracted_text;
                        }
                        if is_final {
                            acc.open_text.mark_closed(output_index);
                        }
                        true
                    } else {
                        false
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Text {
                        text: extracted_text,
                    });
                    if !is_final {
                        acc.open_text.open_new(output_index, has_id);
                    }
                    true
                }
            };
            if matched {
                acc.set_item_id(raw_item_id.as_deref(), output_index);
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

            let has_id = non_empty_id(raw_item_id.as_deref()).is_some();
            let matched = match acc.items.entry(output_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Reasoning {
                        text,
                        signature: existing_sig,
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
                            acc.open_reasoning.mark_closed(output_index);
                        }
                        true
                    } else {
                        false
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Reasoning {
                        text: reasoning_text,
                        signature,
                        signed_item: None,
                    });
                    if !is_final {
                        acc.open_reasoning.open_new(output_index, has_id);
                    }
                    true
                }
            };
            if matched {
                acc.set_item_id(raw_item_id.as_deref(), output_index);
            }
        }

        "web_search_call"
        | "file_search_call"
        | "code_interpreter_call"
        | "computer_call"
        | "image_generation_call" => {
            let matched = match acc.items.entry(output_index) {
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
                                provider_item_id.clone_from(&raw_item_id);
                            }
                            *arguments_json = item.clone();
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    let logical_call_id = id_alloc.allocate()?;
                    vac.insert(OutputItemState::ProviderCall {
                        logical_call_id,
                        provider_item_id: raw_item_id.clone(),
                        tool_name: item_type.to_owned(),
                        arguments_json: item.clone(),
                    });
                    true
                }
            };
            if matched {
                acc.set_item_id(raw_item_id.as_deref(), output_index);
            }
        }

        _ => {}
    }

    Ok(())
}

/// Find the streamed item that an item of the complete response repeats, when its ID is not known.
///
/// Events can lack the item ID, and some servers give each item a new ID in the complete response.
/// A call is found by its `call_id`, and any other item by its position, which is the
/// `output_index` of its events.
fn match_streamed_item(
    acc: &StreamAccumulator,
    idx: usize,
    item_type: &str,
    call_id: Option<&str>,
    is_unmatched: impl Fn(usize) -> bool,
) -> Option<usize> {
    if item_type == "function_call" && call_id.is_some() {
        let has_call_id = |item: &OutputItemState| {
            matches!(item, OutputItemState::FunctionCall(fc)
                if fc.raw_call_id.as_deref().map(str::trim) == call_id)
        };
        let same_call = acc
            .items
            .iter()
            .find(|&(&streamed_idx, item)| is_unmatched(streamed_idx) && has_call_id(item));
        if let Some((&streamed_idx, _)) = same_call {
            return Some(streamed_idx);
        }
    }

    let is_same_kind = match acc.items.get(&idx)? {
        OutputItemState::Text { .. } => item_type == "message",
        OutputItemState::Reasoning { .. } => item_type == "reasoning",
        OutputItemState::FunctionCall(_) => item_type == "function_call",
        OutputItemState::ProviderCall { tool_name, .. } => tool_name == item_type,
    };
    (is_same_kind && is_unmatched(idx)).then_some(idx)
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
