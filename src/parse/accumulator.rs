//! Streaming response item accumulator tracking incremental text, reasoning, tool calls,
//! refusal diagnostics, and terminal status metadata across SSE frames and JSON bodies.

use std::collections::{BTreeMap, HashMap};

use oms_contracts::{LogicalCallId, ProviderItemId, TokenUsage};
use serde_json::Value;

use super::finish::aborted_responses_finish_reason;
use crate::{config::LogicalCallIdAllocator, error::AzureError, replay::encrypted_content};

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
    pub(super) const fn matches_kind(&self, kind: StreamedTextKind) -> bool {
        matches!(
            (self, kind),
            (Self::Text { .. }, StreamedTextKind::Text)
                | (Self::Reasoning { .. }, StreamedTextKind::Reasoning)
        )
    }

    pub(super) fn matches_type(&self, item_type: &str) -> bool {
        match self {
            Self::Text { .. } => item_type == "message",
            Self::Reasoning { .. } => item_type == "reasoning",
            Self::FunctionCall(_) => item_type == "function_call",
            Self::ProviderCall { tool_name, .. } => tool_name == item_type,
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
    pub(super) healed_reasoning_for_text: BTreeMap<usize, String>,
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
    pub(super) fn is_content_filter(&self) -> bool {
        self.incomplete_reason.as_deref() == Some("content_filter")
            || self.status.as_deref() == Some("content_filter")
    }

    pub(super) fn is_refused_or_filtered(&self) -> bool {
        self.had_refusal || self.is_content_filter()
    }

    pub(super) fn is_aborted(&self) -> bool {
        aborted_responses_finish_reason(self.status.as_deref(), self.incomplete_reason.as_deref())
            .is_some()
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
    pub(super) fn resolve_ingest_index(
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

    pub(super) fn record_item_id(&mut self, item_id: Option<&ProviderItemId>, index: usize) {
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

    pub(super) fn record_id_on_existing_stream_item(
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

    /// Ensure `output_index` holds a text item, append healed visible text `delta`, and record any
    /// `item_id`. Returns `true` when `output_index` is a text item.
    pub(super) fn push_healed_text_delta(
        &mut self,
        output_index: usize,
        item_id: Option<&ProviderItemId>,
        delta: &str,
    ) -> bool {
        let matched = match self.items.entry(output_index) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text, .. } = occ.get_mut() {
                    text.push_str(delta);
                    true
                } else {
                    false
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: delta.to_owned(),
                    has_id: item_id.is_some(),
                    closed: false,
                });
                true
            }
        };
        if matched {
            self.record_item_id(item_id, output_index);
        }
        matched
    }

    /// Close a text item whose content was already streamed through
    /// [`oms_provider_support::StreamMarkupHealer`] without overwriting its healed text with raw
    /// unhealed text from `done`/`completed`.
    pub(super) fn close_healed_text_item(
        &mut self,
        output_index: usize,
        item_id: Option<&ProviderItemId>,
    ) {
        if let Some(OutputItemState::Text { closed, .. }) = self.items.get_mut(&output_index) {
            *closed = true;
            self.record_item_id(item_id, output_index);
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
