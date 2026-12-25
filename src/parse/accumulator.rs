//! Streaming response item accumulator tracking incremental text, reasoning, tool calls,
//! refusal diagnostics, and terminal status metadata across SSE frames and JSON bodies.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use oms_contracts::{LogicalCallId, TokenUsage};
use serde_json::Value;

use super::finish::aborted_responses_finish_reason;
use crate::{config::LogicalCallIdAllocator, error::AzureError, replay::encrypted_content};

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
pub(super) struct OpenItems {
    /// Indices of open items of one kind.
    all: BTreeSet<usize>,
    /// Subset of `all` that do not have an `item_id` yet.
    without_id: BTreeSet<usize>,
}

impl OpenItems {
    pub(super) fn open_new(&mut self, index: usize, has_id: bool) {
        self.all.insert(index);
        if !has_id {
            self.without_id.insert(index);
        }
    }

    pub(super) fn mark_identified(&mut self, index: usize) {
        self.without_id.remove(&index);
    }

    pub(super) fn mark_closed(&mut self, index: usize) {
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

pub(super) fn non_empty_id(item_id: Option<&str>) -> Option<&str> {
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
    pub(super) open_text: OpenItems,
    pub(super) open_reasoning: OpenItems,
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

    pub(super) fn set_item_id(&mut self, item_id: Option<&str>, index: usize) {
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

    /// Close a text item whose content was already streamed through
    /// [`oms_provider_support::StreamMarkupHealer`] without overwriting its healed text with raw
    /// unhealed text from `done`/`completed`.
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
