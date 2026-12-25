//! Output items of a response: the state collected from stream events and from the complete
//! response object.

use std::collections::{BTreeMap, HashMap, HashSet, btree_map::Entry};

use oms_contracts::{LogicalCallId, ProviderCallId, ProviderEvent, ProviderItemId, TokenUsage};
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

/// Deterministic storage key for an output item.
///
/// Server events identify items by `output_index`. When a colliding item of a different kind
/// arrives at an already-occupied `output_index`, it receives `(output_index, collision_slot)`
/// with the next free `collision_slot` so it never steals a subsequent server `output_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct OutputSlotKey {
    pub(super) output_index: usize,
    pub(super) collision_slot: usize,
}

impl OutputSlotKey {
    pub(super) const fn primary(output_index: usize) -> Self {
        Self {
            output_index,
            collision_slot: 0,
        }
    }
}

impl std::fmt::Display for OutputSlotKey {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.collision_slot == 0 {
            write!(fmt, "{}", self.output_index)
        } else {
            write!(fmt, "{}.{}", self.output_index, self.collision_slot)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputItemKind<'a> {
    Text,
    Reasoning,
    FunctionCall,
    ProviderCall(&'a str),
}

impl<'a> OutputItemKind<'a> {
    pub(super) fn from_wire_type(item_type: &'a str) -> Option<Self> {
        match item_type {
            "message" => Some(Self::Text),
            "reasoning" => Some(Self::Reasoning),
            "function_call" => Some(Self::FunctionCall),
            "web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "computer_call"
            | "image_generation_call" => Some(Self::ProviderCall(item_type)),
            _ => None,
        }
    }

    pub(super) const fn is_call(self) -> bool {
        matches!(self, Self::FunctionCall | Self::ProviderCall(_))
    }

    const fn streamed_text_kind(self) -> Option<StreamedTextKind> {
        match self {
            Self::Text => Some(StreamedTextKind::Text),
            Self::Reasoning => Some(StreamedTextKind::Reasoning),
            Self::FunctionCall | Self::ProviderCall(_) => None,
        }
    }
}

/// Supported item kind extracted from a wire output item object.
pub(super) fn item_kind(item: &Value) -> Option<OutputItemKind<'_>> {
    item.get("type")
        .and_then(Value::as_str)
        .and_then(OutputItemKind::from_wire_type)
}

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
    fn matches_kind(&self, kind: OutputItemKind<'_>) -> bool {
        match (self, kind) {
            (Self::Text { .. }, OutputItemKind::Text)
            | (Self::Reasoning { .. }, OutputItemKind::Reasoning)
            | (Self::FunctionCall(_), OutputItemKind::FunctionCall) => true,
            (Self::ProviderCall { tool_name, .. }, OutputItemKind::ProviderCall(expected)) => {
                tool_name == expected
            }
            _ => false,
        }
    }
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

impl StreamedTextKind {
    const fn into_item_kind(self) -> OutputItemKind<'static> {
        match self {
            Self::Text => OutputItemKind::Text,
            Self::Reasoning => OutputItemKind::Reasoning,
        }
    }
}

/// Normalize and strictly validate a raw provider item ID for host or hosted tool calls,
/// whose [`ProviderItemId`] is persisted in `ToolCallSpec` and correlation replay metadata.
pub(super) fn parse_call_item_id(raw: Option<&str>) -> Result<Option<ProviderItemId>, AzureError> {
    raw.map(str::trim)
        .filter(|id| !id.is_empty())
        .map(ProviderItemId::new)
        .transpose()
        .map_err(AzureError::from)
}

/// Normalize an optional provider item ID for non-call items (messages and reasoning).
///
/// For non-call items the ID is only a transient stream-correlation hint and is never
/// persisted into tool-call correlation metadata; an ID that exceeds `ProviderItemId`'s
/// 256-byte contract limit is treated as absent rather than failing the whole turn.
pub(super) fn parse_non_call_item_id(raw: Option<&str>) -> Option<ProviderItemId> {
    raw.map(str::trim)
        .filter(|id| !id.is_empty())
        .and_then(|id| ProviderItemId::new(id).ok())
}

/// Parse an item ID strictly for tool calls, or fall back to `None` when a non-call item's ID
/// exceeds the contract bound.
pub(super) fn parse_item_id_for_kind(
    raw: Option<&str>,
    kind: OutputItemKind<'_>,
) -> Result<Option<ProviderItemId>, AzureError> {
    if kind.is_call() {
        parse_call_item_id(raw)
    } else {
        Ok(parse_non_call_item_id(raw))
    }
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
    pub(super) items: BTreeMap<OutputSlotKey, OutputItemState>,
    pub(super) item_id_to_index: HashMap<ProviderItemId, OutputSlotKey>,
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
    pub(super) fn next_free_key(&self) -> Result<OutputSlotKey, AzureError> {
        self.items
            .keys()
            .next_back()
            .map_or(Ok(OutputSlotKey::primary(0)), |last| {
                last.output_index
                    .checked_add(1)
                    .map(OutputSlotKey::primary)
                    .ok_or_else(|| {
                        AzureError::MalformedResponse(format!(
                            "no item index is left after {}",
                            last.output_index
                        ))
                    })
            })
    }

    fn slot_range(output_index: usize) -> std::ops::RangeInclusive<OutputSlotKey> {
        OutputSlotKey::primary(output_index)..=OutputSlotKey {
            output_index,
            collision_slot: usize::MAX,
        }
    }

    fn matching_slot_at(
        &self,
        output_index: usize,
        kind: OutputItemKind<'_>,
    ) -> Option<OutputSlotKey> {
        self.items
            .range(Self::slot_range(output_index))
            .rev()
            .find_map(|(&key, state)| state.matches_kind(kind).then_some(key))
    }

    fn next_collision_key(&self, output_index: usize) -> Result<OutputSlotKey, AzureError> {
        match self.items.range(Self::slot_range(output_index)).next_back() {
            None => Ok(OutputSlotKey::primary(output_index)),
            Some((last, _)) => last
                .collision_slot
                .checked_add(1)
                .map(|collision_slot| OutputSlotKey {
                    output_index,
                    collision_slot,
                })
                .ok_or_else(|| {
                    AzureError::MalformedResponse(format!(
                        "no collision slot is left at output_index {output_index}"
                    ))
                }),
        }
    }

    fn last_open_key(
        &self,
        kind: StreamedTextKind,
        require_without_id: bool,
    ) -> Option<OutputSlotKey> {
        self.items.iter().rev().find_map(|(&key, state)| {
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
            (matches && !closed && (!require_without_id || !has_id)).then_some(key)
        })
    }

    /// Resolve the deterministic [`OutputSlotKey`] for any streamed event or ingested item.
    ///
    /// Lookup order:
    /// 1. Known `item_id` in `item_id_to_index` (when the existing slot matches `kind`), checked
    ///    before using an explicit `output_index` so deltas that omitted `output_index` merge
    ///    with a later `output_item.done` carrying one.
    /// 2. Explicit `output_index`: reuse a matching slot at `(output_index, *)` if present,
    ///    otherwise allocate `(output_index, 0)` when free or the next collision slot
    ///    `(output_index, n)` so colliding items never steal a subsequent server `output_index`.
    /// 3. Missing `output_index`: for text/reasoning items, reuse the latest open item of the
    ///    same kind (requiring no ID when an unknown `item_id` is supplied, or any open item
    ///    when `item_id` is absent); otherwise allocate the next free primary index.
    pub(super) fn resolve_item_key(
        &self,
        kind: OutputItemKind<'_>,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
    ) -> Result<OutputSlotKey, AzureError> {
        if let Some(id) = item_id {
            if let Some(&key) = self.item_id_to_index.get(id) {
                if self
                    .items
                    .get(&key)
                    .is_none_or(|state| state.matches_kind(kind))
                {
                    return Ok(key);
                }
            }
        }

        if let Some(idx) = output_index {
            if let Some(key) = self.matching_slot_at(idx, kind) {
                return Ok(key);
            }
            return self.next_collision_key(idx);
        }

        if let Some(text_kind) = kind.streamed_text_kind() {
            if let Some(key) = self.last_open_key(text_kind, item_id.is_some()) {
                return Ok(key);
            }
        }

        self.next_free_key()
    }

    fn record_item_id(&mut self, item_id: Option<&ProviderItemId>, key: OutputSlotKey) {
        if let Some(id) = item_id {
            self.item_id_to_index.insert(id.clone(), key);
            if let Some(
                OutputItemState::Text { has_id, .. } | OutputItemState::Reasoning { has_id, .. },
            ) = self.items.get_mut(&key)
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
        let key = self.resolve_item_key(kind.into_item_kind(), output_index, item_id)?;
        self.items.entry(key).or_insert_with(|| match kind {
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
        self.record_item_id(item_id, key);
        match self.items.get_mut(&key) {
            Some(OutputItemState::Text { text, .. }) if kind == StreamedTextKind::Text => Ok(text),
            Some(OutputItemState::Reasoning { text, .. })
                if kind == StreamedTextKind::Reasoning =>
            {
                Ok(text)
            }
            _ => Err(AzureError::MalformedResponse(format!(
                "output item {key} changed kind unexpectedly during streamed update"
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
        let item_kind = kind.into_item_kind();
        if let Some(&key) = self.item_id_to_index.get(id) {
            if self
                .items
                .get(&key)
                .is_some_and(|state| state.matches_kind(item_kind))
            {
                self.record_item_id(Some(id), key);
                return;
            }
        }
        if let Some(key) = output_index.and_then(|idx| self.matching_slot_at(idx, item_kind)) {
            self.record_item_id(Some(id), key);
        }
    }

    /// Append streamed text or reasoning to the matching item, creating one when needed.
    pub(super) fn push_streamed_delta(
        &mut self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        delta: &str,
    ) -> Result<(), AzureError> {
        if delta.is_empty() && output_index.is_none() && item_id.is_none() {
            return Ok(());
        }
        self.streamed_text_mut(kind, output_index, item_id)?
            .push_str(delta);
        Ok(())
    }

    /// Fill in final text or reasoning when streamed deltas were absent or empty.
    pub(super) fn finish_streamed_text(
        &mut self,
        kind: StreamedTextKind,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        full_text: &str,
    ) -> Result<(), AzureError> {
        if full_text.is_empty() {
            self.record_id_on_existing_stream_item(kind, output_index, item_id);
            return Ok(());
        }
        let text = self.streamed_text_mut(kind, output_index, item_id)?;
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
        let key = self.resolve_item_key(OutputItemKind::FunctionCall, output_index, item_id)?;
        if let Entry::Vacant(vac) = self.items.entry(key) {
            let logical_call_id = id_alloc.allocate()?;
            vac.insert(OutputItemState::FunctionCall(PendingFunctionCall {
                logical_call_id,
                raw_call_id: None,
                provider_item_id: item_id.cloned(),
                tool_name: String::new(),
                arguments_buf: String::new(),
                final_arguments: None,
            }));
        }
        self.record_item_id(item_id, key);
        let Some(OutputItemState::FunctionCall(call)) = self.items.get_mut(&key) else {
            return Err(AzureError::MalformedResponse(format!(
                "function call arguments arrived for output item {key}, which is not a function call"
            )));
        };
        if call.provider_item_id.is_none() {
            call.provider_item_id = item_id.cloned();
        }
        Ok(call)
    }

    /// Keep the exact text of a complete reasoning item with encrypted content.
    ///
    /// Its content replaces the one from an earlier event, which can be incomplete.
    pub(super) fn keep_signed_item(&mut self, key: OutputSlotKey, item_json: &str) {
        if let Some(OutputItemState::Reasoning {
            signature,
            signed_item,
            ..
        }) = self.items.get_mut(&key)
        {
            if let Some(content) = encrypted_content(item_json) {
                *signature = Some(content);
                *signed_item = Some(item_json.to_owned());
            }
        }
    }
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

    if let Some(status) = response.get("status").and_then(Value::as_str) {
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
    {
        acc.incomplete_reason = Some(reason.to_owned());
    }

    if let Some(usage) = response.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }
    acc.is_unstored = response.get("store").and_then(Value::as_bool) == Some(false);

    if let Some(output_arr) = response.get("output").and_then(Value::as_array) {
        let item_texts = if output_arr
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
                let item_id = parse_item_id_for_kind(item.get("id").and_then(Value::as_str), kind)?;
                parsed_items.push(Some((kind, item_id)));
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

            if *kind == OutputItemKind::Text {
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
            ingest_output_item(
                acc,
                target_key,
                *kind,
                item_id_opt.as_ref(),
                item,
                id_alloc,
                true,
            )?;
            claimed_keys.insert(target_key);
            if *kind == OutputItemKind::Reasoning {
                if let Some(item_json) = item_texts.get(idx) {
                    acc.keep_signed_item(target_key, item_json);
                }
            }

            if emit_text_deltas && !existed_before {
                if let Some(OutputItemState::Text { text, .. }) = acc.items.get(&target_key) {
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

pub(super) fn ingest_output_item(
    acc: &mut StreamAccumulator,
    target_key: OutputSlotKey,
    kind: OutputItemKind<'_>,
    item_id: Option<&ProviderItemId>,
    item: &Value,
    id_alloc: &LogicalCallIdAllocator,
    is_final: bool,
) -> Result<(), AzureError> {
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
