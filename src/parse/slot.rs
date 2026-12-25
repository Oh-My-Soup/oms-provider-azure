//! Output item slot keys, typed item state, and contract ID parsing for Azure `OpenAI`
//! Responses stream accumulation.

use oms_contracts::{LogicalCallId, ProviderItemId};
use serde_json::Value;

use super::finish::malformed_correlation;
use crate::error::{AzureError, MalformedCorrelationKind};

/// Deterministic storage key for an output item.
///
/// Server events identify items by `output_index`. When a colliding item arrives at an
/// already-occupied `output_index`, it receives `(output_index, collision_slot)` with the next
/// free `collision_slot` so it never steals a subsequent server `output_index`.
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

/// Resolved target metadata for ingesting a single output item into [`super::output_items::StreamAccumulator`].
#[derive(Debug, Clone, Copy)]
pub(super) struct OutputItemTarget<'a> {
    pub(super) slot_key: OutputSlotKey,
    pub(super) event_output_index: Option<usize>,
    pub(super) kind: OutputItemKind<'a>,
    pub(super) item_id: Option<&'a ProviderItemId>,
    pub(super) is_final: bool,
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

    pub(super) const fn streamed_text_kind(self) -> Option<StreamedTextKind> {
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
    pub(super) fn matches_kind(&self, kind: OutputItemKind<'_>) -> bool {
        match kind {
            OutputItemKind::Text => matches!(self, Self::Text { .. }),
            OutputItemKind::Reasoning => matches!(self, Self::Reasoning { .. }),
            OutputItemKind::FunctionCall => matches!(self, Self::FunctionCall(_)),
            OutputItemKind::ProviderCall(expected) => {
                matches!(self, Self::ProviderCall { tool_name, .. } if tool_name == expected)
            }
        }
    }

    /// Fill in the text of a repeated message whose streamed text was absent or empty.
    pub(super) fn merge_text(&mut self, incoming: String, is_final: bool) {
        let Self::Text { text, closed, .. } = self else {
            return;
        };

        if text.is_empty() && !incoming.is_empty() {
            *text = incoming;
        }

        if is_final {
            *closed = true;
        }
    }

    /// Fill in the text and signature that a repeated reasoning item still lacks.
    pub(super) fn merge_reasoning(
        &mut self,
        incoming: String,
        incoming_signature: Option<String>,
        is_final: bool,
    ) {
        let Self::Reasoning {
            text,
            signature,
            closed,
            ..
        } = self
        else {
            return;
        };

        if text.is_empty() && !incoming.is_empty() {
            *text = incoming;
        }

        if signature.is_none() {
            *signature = incoming_signature;
        }

        if is_final {
            *closed = true;
        }
    }

    /// Update a hosted call that arrived again, now with its ID or its final fields.
    pub(super) fn merge_provider_call(
        &mut self,
        item_type: &str,
        item_id: Option<&ProviderItemId>,
        item: &Value,
    ) {
        let Self::ProviderCall {
            provider_item_id,
            tool_name,
            arguments_json,
            ..
        } = self
        else {
            return;
        };

        if tool_name != item_type {
            return;
        }

        if provider_item_id.is_none() {
            *provider_item_id = item_id.cloned();
        }
        *arguments_json = item.clone();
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

    /// Reject a repeated call arriving at a different `output_index` with conflicting arguments
    /// or tool name after final arguments were already recorded (RFC-0001 B4).
    pub(super) fn check_repeated_call_conflict(
        &self,
        slot_key: OutputSlotKey,
        event_output_index: Option<usize>,
        incoming_args: Option<&str>,
        incoming_name: Option<&str>,
    ) -> Result<(), AzureError> {
        let Some(existing_args) = self.final_arguments.as_deref() else {
            return Ok(());
        };
        let Some(event_idx) = event_output_index.filter(|&idx| idx != slot_key.output_index) else {
            return Ok(());
        };
        let args_conflict = incoming_args.is_some_and(|args| !json_args_equal(existing_args, args));
        let name_conflict = incoming_name
            .filter(|name| !name.is_empty())
            .is_some_and(|name| !self.tool_name.is_empty() && self.tool_name != name);
        if args_conflict || name_conflict {
            return Err(malformed_correlation(
                MalformedCorrelationKind::DuplicateCallId,
                vec![self.logical_call_id],
                self.raw_call_id.as_deref(),
                &format!(
                    "repeated function call `{}` ({}) at output_index {event_idx} conflicts with completed call at output_index {}; batch rejected before execution",
                    self.tool_name, self.logical_call_id, slot_key.output_index
                ),
            ));
        }
        Ok(())
    }
}

fn json_args_equal(left: &str, right: &str) -> bool {
    let (lhs, rhs) = (left.trim(), right.trim());
    if lhs == rhs {
        return true;
    }
    matches!(
        (
            serde_json::from_str::<Value>(lhs),
            serde_json::from_str::<Value>(rhs),
        ),
        (Ok(first), Ok(second)) if first == second
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamedTextKind {
    Text,
    Reasoning,
}

impl StreamedTextKind {
    pub(super) const fn into_item_kind(self) -> OutputItemKind<'static> {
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
