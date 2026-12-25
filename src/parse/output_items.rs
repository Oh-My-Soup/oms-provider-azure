//! Output items of a response: the state collected from stream events and from the complete
//! response object.

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{LogicalCallId, ProviderEvent, ProviderItemId, TokenUsage};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    finish::malformed_correlation,
    stream::{ensure_acknowledged, send_event},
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
        has_id: bool,
        closed: bool,
    },
    Reasoning {
        text: String,
        signature: Option<String>,
        /// Exact JSON text of the complete item, when it has encrypted content.
        signed_item: Option<String>,
        has_id: bool,
        closed: bool,
    },
    FunctionCall(PendingFunctionCall),
    ProviderCall {
        logical_call_id: LogicalCallId,
        provider_item_id: Option<ProviderItemId>,
        tool_name: String,
        arguments_json: Value,
    },
}

impl OutputItemState {
    fn matches_kind(&self, kind: StreamedTextKind) -> bool {
        matches!(
            (self, kind),
            (Self::Text { .. }, StreamedTextKind::Text)
                | (Self::Reasoning { .. }, StreamedTextKind::Reasoning)
        )
    }

    fn matches_type(&self, item_type: &str) -> bool {
        match self {
            Self::Text { .. } => item_type == "message",
            Self::Reasoning { .. } => item_type == "reasoning",
            Self::FunctionCall(_) => item_type == "function_call",
            Self::ProviderCall { tool_name, .. } => tool_name == item_type,
        }
    }
}

fn is_supported_output_item_type(item_type: &str) -> bool {
    matches!(
        item_type,
        "function_call"
            | "message"
            | "reasoning"
            | "web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "computer_call"
            | "image_generation_call"
    )
}

#[derive(Debug, Clone)]
pub(super) struct PendingFunctionCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) provider_item_id: Option<ProviderItemId>,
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

/// Normalize and validate an optional raw provider item ID once at the wire boundary.
pub(super) fn parse_item_id(raw: Option<&str>) -> Result<Option<ProviderItemId>, AzureError> {
    raw.map(str::trim)
        .filter(|id| !id.is_empty())
        .map(ProviderItemId::new)
        .transpose()
        .map_err(AzureError::from)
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
    pub(super) item_id_to_index: HashMap<ProviderItemId, usize>,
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

    fn last_open_index(&self, kind: StreamedTextKind, require_without_id: bool) -> Option<usize> {
        self.items.iter().rev().find_map(|(&idx, state)| {
            let (matches, has_id, closed) = match state {
                OutputItemState::Text { has_id, closed, .. } => {
                    (kind == StreamedTextKind::Text, *has_id, *closed)
                }
                OutputItemState::Reasoning { has_id, closed, .. } => {
                    (kind == StreamedTextKind::Reasoning, *has_id, *closed)
                }
                OutputItemState::FunctionCall(_) | OutputItemState::ProviderCall { .. } => {
                    return None;
                }
            };
            (matches && !closed && (!require_without_id || !has_id)).then_some(idx)
        })
    }

    /// Index of the item that an event names, or the next free one for an unknown item.
    pub(super) fn resolve_index(
        &self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
    ) -> Result<usize, AzureError> {
        output_index
            .or_else(|| item_id.and_then(|id| self.item_id_to_index.get(id).copied()))
            .map_or_else(|| self.next_free_index(), Ok)
    }

    /// Index of the text or reasoning item that a streamed event belongs to.
    ///
    /// Honors a matching explicit `output_index`, otherwise resolves by `item_id`, falls back
    /// to the latest open item of the same kind (without an ID when an unknown `item_id` is
    /// supplied, or any open item when `item_id` is absent), and allocates a fresh index when
    /// no matching item exists or when the explicit `output_index` belongs to another kind.
    pub(super) fn resolve_stream_index(
        &self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
    ) -> Result<usize, AzureError> {
        let matches_at = |idx: usize| {
            self.items
                .get(&idx)
                .is_none_or(|state| state.matches_kind(kind))
        };

        if let Some(idx) = output_index {
            if matches_at(idx) {
                return Ok(idx);
            }
        }
        if let Some(id) = item_id {
            if let Some(&idx) = self.item_id_to_index.get(id) {
                if matches_at(idx) {
                    return Ok(idx);
                }
            }
            if let Some(idx) = self.last_open_index(kind, true) {
                return Ok(idx);
            }
            return self.next_free_index();
        }
        self.last_open_index(kind, false)
            .map_or_else(|| self.next_free_index(), Ok)
    }

    /// Resolve the storage index for an ingested output item without overwriting or silently
    /// discarding an item when an explicit index is already occupied by a different kind.
    fn resolve_ingest_index(
        &self,
        output_index: usize,
        item_id: Option<&ProviderItemId>,
        item_type: &str,
    ) -> Result<usize, AzureError> {
        let matches_at = |idx: usize| {
            self.items
                .get(&idx)
                .is_none_or(|state| state.matches_type(item_type))
        };
        if matches_at(output_index) {
            return Ok(output_index);
        }
        if let Some(id) = item_id {
            if let Some(&known_idx) = self.item_id_to_index.get(id) {
                if matches_at(known_idx) {
                    return Ok(known_idx);
                }
            }
        }
        self.next_free_index()
    }

    fn record_item_id(&mut self, item_id: Option<&ProviderItemId>, index: usize) {
        if let Some(id) = item_id {
            self.item_id_to_index.insert(id.clone(), index);
            if let Some(
                OutputItemState::Text { has_id, .. } | OutputItemState::Reasoning { has_id, .. },
            ) = self.items.get_mut(&index)
            {
                *has_id = true;
            }
        }
    }

    fn streamed_text_mut(
        &mut self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
    ) -> Result<&mut String, AzureError> {
        let idx = self.resolve_stream_index(kind, output_index, item_id)?;
        self.items.entry(idx).or_insert_with(|| match kind {
            StreamedTextKind::Text => OutputItemState::Text {
                text: String::new(),
                has_id: item_id.is_some(),
                closed: false,
            },
            StreamedTextKind::Reasoning => OutputItemState::Reasoning {
                text: String::new(),
                signature: None,
                signed_item: None,
                has_id: item_id.is_some(),
                closed: false,
            },
        });
        self.record_item_id(item_id, idx);
        match self.items.get_mut(&idx) {
            Some(OutputItemState::Text { text, .. }) if kind == StreamedTextKind::Text => Ok(text),
            Some(OutputItemState::Reasoning { text, .. })
                if kind == StreamedTextKind::Reasoning =>
            {
                Ok(text)
            }
            _ => Err(AzureError::MalformedResponse(format!(
                "output item {idx} changed kind unexpectedly during streamed update"
            ))),
        }
    }

    fn record_id_on_existing_stream_item(
        &mut self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
    ) {
        let Some(id) = item_id else {
            return;
        };
        if let Some(idx) = output_index {
            if self
                .items
                .get(&idx)
                .is_some_and(|state| state.matches_kind(kind))
            {
                self.record_item_id(Some(id), idx);
                return;
            }
        }
        if let Some(&idx) = self.item_id_to_index.get(id) {
            if self
                .items
                .get(&idx)
                .is_some_and(|state| state.matches_kind(kind))
            {
                self.record_item_id(Some(id), idx);
            }
        }
    }

    /// Append streamed assistant text to the matching text item, creating one when needed.
    pub(super) fn push_text_delta(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        delta: &str,
    ) -> Result<(), AzureError> {
        if delta.is_empty() && output_index.is_none() && item_id.is_none() {
            return Ok(());
        }
        self.streamed_text_mut(StreamedTextKind::Text, output_index, item_id)?
            .push_str(delta);
        Ok(())
    }

    /// Fill in final assistant text when deltas were absent or empty.
    pub(super) fn finish_text(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        full_text: &str,
    ) -> Result<(), AzureError> {
        if full_text.is_empty() {
            self.record_id_on_existing_stream_item(StreamedTextKind::Text, output_index, item_id);
            return Ok(());
        }
        let text = self.streamed_text_mut(StreamedTextKind::Text, output_index, item_id)?;
        if text.is_empty() {
            full_text.clone_into(text);
        }
        Ok(())
    }

    /// Append streamed reasoning text to the matching reasoning item, creating one when needed.
    pub(super) fn push_reasoning_delta(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        delta: &str,
    ) -> Result<(), AzureError> {
        if delta.is_empty() && output_index.is_none() && item_id.is_none() {
            return Ok(());
        }
        self.streamed_text_mut(StreamedTextKind::Reasoning, output_index, item_id)?
            .push_str(delta);
        Ok(())
    }

    /// Fill in final reasoning text when deltas were absent or empty.
    pub(super) fn finish_reasoning(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        full_text: &str,
    ) -> Result<(), AzureError> {
        if full_text.is_empty() {
            self.record_id_on_existing_stream_item(
                StreamedTextKind::Reasoning,
                output_index,
                item_id,
            );
            return Ok(());
        }
        let text = self.streamed_text_mut(StreamedTextKind::Reasoning, output_index, item_id)?;
        if text.is_empty() {
            full_text.clone_into(text);
        }
        Ok(())
    }

    /// The call that an argument event names. Its arguments can arrive before the event that
    /// announces it, so an unknown call is created here.
    pub(super) fn pending_call(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        id_alloc: &LogicalCallIdAllocator,
    ) -> Result<&mut PendingFunctionCall, AzureError> {
        let idx = self.resolve_index(output_index, item_id)?;
        let item = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let logical_call_id = id_alloc.allocate()?;
                if let Some(id) = item_id {
                    self.item_id_to_index.insert(id.clone(), idx);
                }
                vac.insert(OutputItemState::FunctionCall(PendingFunctionCall {
                    logical_call_id,
                    raw_call_id: None,
                    provider_item_id: item_id.cloned(),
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

/// Read a complete response. `json` is its text, or the text of the stream frame that has it.
pub(super) async fn ingest_response_object(
    acc: &mut StreamAccumulator,
    response: &Value,
    json: &str,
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
        let mut parsed_item_ids: Vec<Option<ProviderItemId>> = Vec::with_capacity(output_arr.len());
        for item in output_arr {
            parsed_item_ids.push(parse_item_id(item.get("id").and_then(Value::as_str))?);
        }
        // Streamed items that an item of this response names by its ID.
        let known_indices: HashSet<usize> = output_arr
            .iter()
            .zip(&parsed_item_ids)
            .filter_map(|(item, item_id)| {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                let id = item_id.as_ref()?;
                let known_idx = acc.item_id_to_index.get(id).copied()?;
                acc.items
                    .get(&known_idx)
                    .is_none_or(|state| state.matches_type(item_type))
                    .then_some(known_idx)
            })
            .collect();
        let mut claimed_indices: HashSet<usize> = HashSet::new();

        for (idx, (item, item_id_opt)) in output_arr.iter().zip(&parsed_item_ids).enumerate() {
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

            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            let call_id_opt = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty());

            let target_idx = if let Some(existing_idx) = item_id_opt
                .as_ref()
                .and_then(|id| acc.item_id_to_index.get(id).copied())
                .filter(|existing_idx| {
                    !claimed_indices.contains(existing_idx)
                        && acc
                            .items
                            .get(existing_idx)
                            .is_none_or(|state| state.matches_type(item_type))
                }) {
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

            let existed_before = acc.items.contains_key(&target_idx);
            if let Some(stored_idx) =
                ingest_output_item(acc, target_idx, item_id_opt.as_ref(), item, id_alloc, true)?
            {
                claimed_indices.insert(stored_idx);
                if let Some(item_json) = item_texts.get(idx) {
                    acc.keep_signed_item(stored_idx, item_json);
                }

                if emit_text_deltas && (!existed_before || stored_idx != target_idx) {
                    if let Some(OutputItemState::Text { text, .. }) = acc.items.get(&stored_idx) {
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
    }

    Ok(())
}

pub(super) fn ingest_output_item(
    acc: &mut StreamAccumulator,
    output_index: usize,
    item_id: Option<&ProviderItemId>,
    item: &Value,
    id_alloc: &LogicalCallIdAllocator,
    is_final: bool,
) -> Result<Option<usize>, AzureError> {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    if !is_supported_output_item_type(item_type) {
        return Ok(None);
    }

    let target_index = acc.resolve_ingest_index(output_index, item_id, item_type)?;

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
            // Empty arguments never replace the ones that arrived.
            let raw_args = item
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());

            if let Some(OutputItemState::FunctionCall(existing)) = acc.items.get_mut(&target_index)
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
                                "output_index {target_index} ({}) supplied conflicting native call_id `{inc}` (previously `{ex}`); batch rejected before execution",
                                existing.logical_call_id
                            ),
                        ));
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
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
                    target_index,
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
            match acc.items.entry(target_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Text { text, closed, .. } = occ.get_mut() {
                        if text.is_empty() && !extracted_text.is_empty() {
                            *text = extracted_text;
                        }
                        if is_final {
                            *closed = true;
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Text {
                        text: extracted_text,
                        has_id: item_id.is_some(),
                        closed: is_final,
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

            match acc.items.entry(target_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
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
                std::collections::btree_map::Entry::Vacant(vac) => {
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

        "web_search_call"
        | "file_search_call"
        | "code_interpreter_call"
        | "computer_call"
        | "image_generation_call" => match acc.items.entry(target_index) {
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
                        if provider_item_id.is_none() {
                            *provider_item_id = item_id.cloned();
                        }
                        *arguments_json = item.clone();
                    }
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                let logical_call_id = id_alloc.allocate()?;
                vac.insert(OutputItemState::ProviderCall {
                    logical_call_id,
                    provider_item_id: item_id.cloned(),
                    tool_name: item_type.to_owned(),
                    arguments_json: item.clone(),
                });
            }
        },

        _ => return Ok(None),
    }

    acc.record_item_id(item_id, target_index);
    Ok(Some(target_index))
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

    let is_same_kind = acc.items.get(&idx)?.matches_type(item_type);
    (is_same_kind && is_unmatched(idx)).then_some(idx)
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
