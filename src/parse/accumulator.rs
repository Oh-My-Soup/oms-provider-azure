//! Streaming response item accumulator tracking incremental text, reasoning, tool calls,
//! refusal diagnostics, and terminal status metadata across SSE frames and JSON bodies.

use std::collections::{BTreeMap, HashMap, btree_map::Entry};

use oms_contracts::{ProviderCallId, ProviderItemId, TokenUsage};

use super::finish::is_cancelled_or_unexpected_status;
pub(super) use super::slot::{
    OutputItemKind, OutputItemState, OutputItemTarget, OutputSlotKey, PendingFunctionCall,
    StreamedTextKind, item_kind, parse_call_item_id, parse_item_id_for_kind,
    parse_non_call_item_id,
};
use crate::{config::LogicalCallIdAllocator, error::AzureError, replay::encrypted_content};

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
    pub(super) healed_reasoning_for_text: BTreeMap<OutputSlotKey, String>,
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
    pub(super) fn is_content_filter(&self) -> bool {
        self.incomplete_reason.as_deref() == Some("content_filter")
            || self.status.as_deref() == Some("content_filter")
    }

    pub(super) fn is_refused_or_filtered(&self) -> bool {
        self.had_refusal || self.is_content_filter()
    }

    pub(super) fn is_aborted(&self) -> bool {
        is_cancelled_or_unexpected_status(self.status.as_deref(), self.incomplete_reason.as_deref())
    }

    pub(super) fn is_isolated_or_aborted(&self) -> bool {
        self.is_refused_or_filtered() || self.is_aborted()
    }

    pub(super) fn record_refusal_text(&mut self, text: Option<&str>) {
        self.had_refusal = true;
        if self.refusal_buf.trim().is_empty() {
            if let Some(msg) = text.map(str::trim).filter(|val| !val.is_empty()) {
                msg.clone_into(&mut self.refusal_buf);
            }
        }
    }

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
        item_id: Option<&ProviderItemId>,
        call_id: Option<&ProviderCallId>,
    ) -> Option<OutputSlotKey> {
        if kind == OutputItemKind::FunctionCall {
            let incoming_cid = call_id;
            if let Some(cid) = incoming_cid {
                if let Some(key) = self
                    .items
                    .range(Self::slot_range(output_index))
                    .rev()
                    .find_map(|(&key, state)| match state {
                        OutputItemState::FunctionCall(fc)
                            if fc.raw_call_id.as_deref().map(str::trim) == Some(cid.as_str()) =>
                        {
                            Some(key)
                        }
                        _ => None,
                    })
                {
                    return Some(key);
                }
            }
            return self
                .items
                .range(Self::slot_range(output_index))
                .rev()
                .find_map(|(&key, state)| {
                    let OutputItemState::FunctionCall(fc) = state else {
                        return None;
                    };
                    let existing_cid = fc
                        .raw_call_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|text| !text.is_empty());
                    let distinct_call = item_id.is_some_and(|inc_id| {
                        fc.provider_item_id
                            .as_ref()
                            .is_some_and(|ex_id| ex_id != inc_id)
                    }) && incoming_cid.is_some_and(|inc_cid| {
                        existing_cid.is_some_and(|ex_cid| ex_cid != inc_cid.as_str())
                    });
                    (!distinct_call).then_some(key)
                });
        }
        self.items
            .range(Self::slot_range(output_index))
            .rev()
            .find_map(|(&key, state)| state.matches_kind(kind).then_some(key))
    }

    pub(super) fn next_collision_key(
        &self,
        output_index: usize,
    ) -> Result<OutputSlotKey, AzureError> {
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
    /// 2. Explicit `output_index`: reuse a matching slot at `(output_index, *)` if present
    ///    (for `FunctionCall`, allocating a new collision slot when both `item_id` and `call_id`
    ///    differ from existing calls at that index), otherwise allocate `(output_index, 0)` when
    ///    free or the next collision slot `(output_index, n)` so colliding items never steal a
    ///    subsequent server `output_index`.
    /// 3. Missing `output_index`: for text/reasoning items, reuse the latest open item of the
    ///    same kind (requiring no ID when an unknown `item_id` is supplied, or any open item
    ///    when `item_id` is absent); otherwise allocate the next free primary index.
    pub(super) fn resolve_item_key(
        &self,
        kind: OutputItemKind<'_>,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        call_id: Option<&ProviderCallId>,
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
            if let Some(key) = self.matching_slot_at(idx, kind, item_id, call_id) {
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

    pub(super) fn record_item_id(&mut self, item_id: Option<&ProviderItemId>, key: OutputSlotKey) {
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
        let key = self.resolve_item_key(kind.into_item_kind(), output_index, item_id, None)?;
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

    pub(super) fn record_id_on_existing_stream_item(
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
        if let Some(key) =
            output_index.and_then(|idx| self.matching_slot_at(idx, item_kind, Some(id), None))
        {
            self.record_item_id(Some(id), key);
        }
    }

    /// Record reasoning text extracted by [`oms_provider_support::StreamMarkupHealer`] from a
    /// streamed text item at `text_key`.
    pub(super) fn push_healed_reasoning(&mut self, text_key: OutputSlotKey, delta: &str) {
        if !delta.is_empty() {
            self.healed_reasoning_for_text
                .entry(text_key)
                .or_default()
                .push_str(delta);
        }
    }

    /// Ensure `key` holds a text item, append healed visible text `delta`, and record any
    /// `item_id`. Returns `true` when `key` is a text item.
    pub(super) fn push_healed_text_delta(
        &mut self,
        key: OutputSlotKey,
        item_id: Option<&ProviderItemId>,
        delta: &str,
    ) -> bool {
        let matched = match self.items.entry(key) {
            Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text, .. } = occ.get_mut() {
                    text.push_str(delta);
                    true
                } else {
                    false
                }
            }
            Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: delta.to_owned(),
                    has_id: item_id.is_some(),
                    closed: false,
                });
                true
            }
        };
        if matched {
            self.record_item_id(item_id, key);
        }
        matched
    }

    /// Close a text item whose content was already streamed through
    /// [`oms_provider_support::StreamMarkupHealer`] without overwriting its healed text with raw
    /// unhealed text from `done`/`completed`.
    pub(super) fn close_healed_text_item(
        &mut self,
        key: OutputSlotKey,
        item_id: Option<&ProviderItemId>,
    ) {
        if let Some(OutputItemState::Text { closed, .. }) = self.items.get_mut(&key) {
            *closed = true;
            self.record_item_id(item_id, key);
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

    /// The call that an argument event names, together with its resolved [`OutputSlotKey`].
    /// Its arguments can arrive before the event that announces it, so an unknown call is created
    /// here.
    pub(super) fn pending_call(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&ProviderItemId>,
        id_alloc: &LogicalCallIdAllocator,
    ) -> Result<(OutputSlotKey, &mut PendingFunctionCall), AzureError> {
        let key =
            self.resolve_item_key(OutputItemKind::FunctionCall, output_index, item_id, None)?;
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
        Ok((key, call))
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
