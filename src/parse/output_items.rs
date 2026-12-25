//! Output items of a response: the state collected from stream events and from the complete
//! response object.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use oms_contracts::{LogicalCallId, ProviderEvent, TokenUsage};
use serde_json::Value;

use super::{
    ParseContext,
    finish::malformed_correlation,
    stream::{EventSink, ensure_acknowledged, send_event},
    stream_guards::ActiveStreamGuards,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{AzureError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::{encrypted_content, response_output_items},
};

#[derive(Debug, Clone)]
pub(super) enum OutputItemState {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        signature: Option<String>,
        /// Exact JSON text of the complete item, when it has encrypted content.
        signed_item: Option<String>,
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
pub(super) struct PendingFunctionCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) raw_item_id: Option<String>,
    pub(super) tool_name: String,
    pub(super) arguments_buf: String,
    pub(super) final_arguments: Option<String>,
}

impl PendingFunctionCall {
    /// JSON text of the arguments: the complete ones, or else the parts that arrived.
    pub(super) fn arguments(&self) -> &str {
        self.final_arguments
            .as_deref()
            .unwrap_or(&self.arguments_buf)
            .trim()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamedTextKind {
    Text,
    Reasoning,
}

#[derive(Debug, Default)]
struct OpenItems {
    /// Indices of open items of one kind.
    all: BTreeSet<usize>,
    /// Subset of `all` that do not have an `item_id` yet.
    without_id: BTreeSet<usize>,
}

impl OpenItems {
    fn open_new(&mut self, index: usize, has_id: bool) {
        self.all.insert(index);
        if !has_id {
            self.without_id.insert(index);
        }
    }

    fn mark_identified(&mut self, index: usize) {
        self.without_id.remove(&index);
    }

    fn mark_closed(&mut self, index: usize) {
        self.all.remove(&index);
        self.without_id.remove(&index);
    }

    fn last_open(&self) -> Option<usize> {
        self.all.last().copied()
    }

    fn last_open_without_id(&self) -> Option<usize> {
        self.without_id.last().copied()
    }
}

fn non_empty_id(item_id: Option<&str>) -> Option<&str> {
    item_id.map(str::trim).filter(|id| !id.is_empty())
}

#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent stream progress flags, not states of one machine"
)]
pub(super) struct StreamAccumulator {
    pub(super) acknowledged: bool,
    pub(super) response_id: Option<String>,
    pub(super) status: Option<String>,
    pub(super) incomplete_reason: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) items: BTreeMap<usize, OutputItemState>,
    pub(super) healed_reasoning_for_text: BTreeMap<usize, String>,
    pub(super) item_id_to_index: HashMap<String, usize>,
    open_text: OpenItems,
    open_reasoning: OpenItems,
    pub(super) refusal_buf: String,
    pub(super) had_refusal: bool,
    pub(super) refusal_emitted: bool,
    pub(super) seen_any_event: bool,
    /// The stream ended with `[DONE]`, without an event that has the complete response.
    pub(super) lacks_final_response: bool,
    /// The server did not store the response, so no request can continue it.
    pub(super) is_unstored: bool,
}

impl StreamAccumulator {
    pub(super) fn next_free_index(&self) -> Result<usize, AzureError> {
        self.items.keys().next_back().map_or(Ok(0), |last| {
            last.checked_add(1).ok_or_else(|| {
                AzureError::MalformedResponse(format!("no item index is left after {last}"))
            })
        })
    }

    /// Index of the item that an event names, or the next free one for an unknown item.
    pub(super) fn resolve_index(
        &self,
        output_index: Option<usize>,
        item_id: Option<&str>,
    ) -> Result<usize, AzureError> {
        output_index
            .or_else(|| {
                let id = non_empty_id(item_id)?;
                self.item_id_to_index.get(id).copied()
            })
            .map_or_else(|| self.next_free_index(), Ok)
    }

    /// Index of the text or reasoning item that a streamed event belongs to.
    ///
    /// Resolves explicit `output_index` first, then known `item_id`, then the latest open item of
    /// the same kind (without an ID when an unknown `item_id` is supplied, or any open item when
    /// neither `output_index` nor `item_id` is supplied), allocating a free index only when no
    /// matching item exists.
    pub(super) fn resolve_streamed_item_index(
        &self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&str>,
    ) -> Result<usize, AzureError> {
        if let Some(idx) = output_index {
            return Ok(idx);
        }
        let open = match kind {
            StreamedTextKind::Text => &self.open_text,
            StreamedTextKind::Reasoning => &self.open_reasoning,
        };
        if let Some(id) = non_empty_id(item_id) {
            if let Some(&idx) = self.item_id_to_index.get(id) {
                return Ok(idx);
            }
            if let Some(idx) = open.last_open_without_id() {
                return Ok(idx);
            }
            return self.next_free_index();
        }
        open.last_open().map_or_else(|| self.next_free_index(), Ok)
    }

    fn bind_item_id(&mut self, item_id: Option<&str>, index: usize) {
        if let Some(id) = non_empty_id(item_id) {
            let mapped = *self.item_id_to_index.entry(id.to_owned()).or_insert(index);
            if mapped == index {
                self.open_text.mark_identified(index);
                self.open_reasoning.mark_identified(index);
            }
        }
    }

    fn set_item_id(&mut self, item_id: Option<&str>, index: usize) {
        if let Some(id) = non_empty_id(item_id) {
            self.item_id_to_index.insert(id.to_owned(), index);
            self.open_text.mark_identified(index);
            self.open_reasoning.mark_identified(index);
        }
    }

    /// Record reasoning text extracted by [`oms_provider_support::StreamMarkupHealer`] from a
    /// streamed text item at `text_output_index`.
    pub(super) fn push_healed_reasoning(&mut self, text_output_index: usize, delta: &str) {
        if !delta.is_empty() {
            self.healed_reasoning_for_text
                .entry(text_output_index)
                .or_default()
                .push_str(delta);
        }
    }

    /// Ensure `output_index` holds a text item, append healed visible text `delta`, and bind any
    /// `item_id`. Returns `true` when `output_index` is a text item.
    pub(super) fn push_healed_text_delta(
        &mut self,
        output_index: usize,
        item_id: Option<&str>,
        delta: &str,
    ) -> bool {
        let item_id = non_empty_id(item_id);
        let matched = match self.items.entry(output_index) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text } = occ.get_mut() {
                    text.push_str(delta);
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: delta.to_owned(),
                });
                self.open_text.open_new(output_index, item_id.is_some());
                true
            }
        };
        if matched {
            self.bind_item_id(item_id, output_index);
        }
        matched
    }

    /// Close a text item whose content was already streamed through [`oms_provider_support::StreamMarkupHealer`]
    /// without overwriting its healed text with raw unhealed text from `done`/`completed`.
    pub(super) fn close_healed_text_item(&mut self, output_index: usize, item_id: Option<&str>) {
        if matches!(
            self.items.get(&output_index),
            Some(OutputItemState::Text { .. })
        ) {
            self.open_text.mark_closed(output_index);
            self.set_item_id(item_id, output_index);
        }
    }

    /// Append streamed assistant text to the matching text item, creating one when needed.
    /// Returns `true` when the text was applied to a text item.
    pub(super) fn push_text_delta(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        delta: &str,
    ) -> Result<bool, AzureError> {
        let item_id = non_empty_id(item_id);
        if delta.is_empty() && output_index.is_none() && item_id.is_none() {
            return Ok(false);
        }
        let idx =
            self.resolve_streamed_item_index(StreamedTextKind::Text, output_index, item_id)?;
        let matched = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text } = occ.get_mut() {
                    text.push_str(delta);
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: delta.to_owned(),
                });
                self.open_text.open_new(idx, item_id.is_some());
                true
            }
        };
        if matched {
            self.bind_item_id(item_id, idx);
        }
        Ok(matched)
    }

    /// Fill in final assistant text when deltas were absent or empty.
    pub(super) fn finish_text(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        full_text: &str,
    ) -> Result<(), AzureError> {
        let item_id = non_empty_id(item_id);
        if full_text.is_empty() {
            if let Some(idx) = output_index {
                if matches!(self.items.get(&idx), Some(OutputItemState::Text { .. })) {
                    self.bind_item_id(item_id, idx);
                }
            }
            return Ok(());
        }
        let idx =
            self.resolve_streamed_item_index(StreamedTextKind::Text, output_index, item_id)?;
        let matched = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text } = occ.get_mut() {
                    if text.is_empty() {
                        full_text.clone_into(text);
                    }
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: full_text.to_owned(),
                });
                self.open_text.open_new(idx, item_id.is_some());
                true
            }
        };
        if matched {
            self.bind_item_id(item_id, idx);
        }
        Ok(())
    }

    /// Append streamed reasoning text to the matching reasoning item, creating one when needed.
    /// Returns `true` when the text was applied to a reasoning item.
    pub(super) fn push_reasoning_delta(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        delta: &str,
    ) -> Result<bool, AzureError> {
        let item_id = non_empty_id(item_id);
        let idx =
            self.resolve_streamed_item_index(StreamedTextKind::Reasoning, output_index, item_id)?;
        let matched = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Reasoning { text, .. } = occ.get_mut() {
                    text.push_str(delta);
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Reasoning {
                    text: delta.to_owned(),
                    signature: None,
                    signed_item: None,
                });
                self.open_reasoning.open_new(idx, item_id.is_some());
                true
            }
        };
        if matched {
            self.bind_item_id(item_id, idx);
        }
        Ok(matched)
    }

    /// Fill in final reasoning text when deltas were absent or empty.
    pub(super) fn finish_reasoning(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        full_text: &str,
    ) -> Result<(), AzureError> {
        let item_id = non_empty_id(item_id);
        if full_text.is_empty() {
            if let Some(idx) = output_index {
                if matches!(
                    self.items.get(&idx),
                    Some(OutputItemState::Reasoning { .. })
                ) {
                    self.bind_item_id(item_id, idx);
                }
            }
            return Ok(());
        }
        let idx =
            self.resolve_streamed_item_index(StreamedTextKind::Reasoning, output_index, item_id)?;
        let matched = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Reasoning { text, .. } = occ.get_mut() {
                    if text.is_empty() {
                        full_text.clone_into(text);
                    }
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Reasoning {
                    text: full_text.to_owned(),
                    signature: None,
                    signed_item: None,
                });
                self.open_reasoning.open_new(idx, item_id.is_some());
                true
            }
        };
        if matched {
            self.bind_item_id(item_id, idx);
        }
        Ok(())
    }

    /// The call that an argument event names. Its arguments can arrive before the event that
    /// announces it, so an unknown call is created here.
    pub(super) fn pending_call(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        id_alloc: &LogicalCallIdAllocator,
    ) -> Result<&mut PendingFunctionCall, AzureError> {
        let idx = self.resolve_index(output_index, item_id)?;
        let item = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let logical_call_id = id_alloc.allocate()?;
                if let Some(id) = non_empty_id(item_id) {
                    self.item_id_to_index.insert(id.to_owned(), idx);
                }
                vac.insert(OutputItemState::FunctionCall(PendingFunctionCall {
                    logical_call_id,
                    raw_call_id: None,
                    raw_item_id: item_id.map(ToOwned::to_owned),
                    tool_name: String::new(),
                    arguments_buf: String::new(),
                    final_arguments: None,
                }))
            }
        };
        let OutputItemState::FunctionCall(call) = item else {
            return Err(AzureError::MalformedResponse(format!(
                "function call arguments arrived for output item {idx}, which is not a function call"
            )));
        };
        Ok(call)
    }

    /// Keep the exact text of a complete reasoning item with encrypted content.
    ///
    /// Its content replaces the one from an earlier event, which can be incomplete.
    pub(super) fn keep_signed_item(&mut self, output_index: usize, item_json: &str) {
        if let Some(OutputItemState::Reasoning {
            signature,
            signed_item,
            ..
        }) = self.items.get_mut(&output_index)
        {
            if let Some(content) = encrypted_content(item_json) {
                *signature = Some(content);
                *signed_item = Some(item_json.to_owned());
            }
        }
    }
}

/// The item itself when it is a reasoning item.
pub(super) fn reasoning_item(item: &Value) -> Option<&Value> {
    (item.get("type").and_then(Value::as_str) == Some("reasoning")).then_some(item)
}

/// Inputs for reading a complete response JSON object (either non-streaming body or terminal SSE frame).
pub(super) struct ResponseObjectInput<'a> {
    pub(super) response: &'a Value,
    pub(super) json: &'a str,
    pub(super) emit_text_deltas: bool,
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
    acc.is_unstored = response.get("store").and_then(Value::as_bool) == Some(false);

    if let Some(output_arr) = response.get("output").and_then(Value::as_array) {
        let item_texts = if output_arr.iter().any(|item| reasoning_item(item).is_some()) {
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
                                    sink,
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
