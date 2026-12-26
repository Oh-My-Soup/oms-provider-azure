//! Input items of a Responses request.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    mem,
};

use oms_contracts::{BlobRef, LogicalCallId, ProviderCallId, ToolCallSpec};
use serde::Serialize;
use serde_json::{Value, json, value::RawValue};

use crate::error::{AzureError, MalformedCorrelationKind, scrub_error_label};

/// Images by blob and declared media type.
pub(super) type ImageSet = BTreeSet<(BlobRef, String)>;

/// The `input` of a request that is being built.
#[derive(Debug, Default)]
pub(super) struct InputItems {
    pub(super) items: Vec<Value>,
    /// Exact JSON text of the items that must be sent as the API returned them, by index.
    pub(super) verbatim: BTreeMap<usize, String>,
    /// Whether at least one replayed encrypted reasoning item was pushed into `items`.
    pub(super) has_encrypted_reasoning: bool,
    /// Images that the server has as data and not as placeholder text.
    pub(super) native_images: ImageSet,
}

impl InputItems {
    pub(super) fn push_user_text(&mut self, text: &str) {
        self.items.push(json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": text }],
        }));
    }

    fn push_verbatim(&mut self, item_json: &str) -> Result<(), AzureError> {
        let item =
            serde_json::from_str(item_json).map_err(|error| AzureError::Json(error.to_string()))?;
        self.verbatim.insert(self.items.len(), item_json.to_owned());
        self.items.push(item);
        Ok(())
    }

    fn push_verbatim_reasoning(&mut self, item_json: &str) -> Result<(), AzureError> {
        self.push_verbatim(item_json)?;
        self.has_encrypted_reasoning = true;
        Ok(())
    }

    /// Append verified replacement history items from a [`oms_contracts::ReplayMode::NativeCompaction`]
    /// attachment, preserving exact verbatim JSON text whenever captured for encrypted compaction
    /// items.
    pub(super) fn push_compaction_history(
        &mut self,
        history: &[Value],
        verbatim_items: &BTreeMap<usize, String>,
    ) -> Result<(), AzureError> {
        for (idx, item) in history.iter().enumerate() {
            if let Some(raw_json) = verbatim_items.get(&idx) {
                self.push_verbatim(raw_json)?;
            } else {
                self.items.push(item.clone());
            }
        }
        Ok(())
    }
}

/// Part of an assistant message: reasoning and the output that follows it.
///
/// The API rejects a reasoning item without the output that followed it, so reasoning is only
/// sent together with output.
#[derive(Debug, Default)]
pub(super) struct AssistantSegment<'a> {
    reasoning_items: Vec<&'a str>,
    text_parts: Vec<Value>,
    function_calls: Vec<Value>,
}

impl<'a> AssistantSegment<'a> {
    fn has_output(&self) -> bool {
        !self.text_parts.is_empty() || !self.function_calls.is_empty()
    }

    /// Add a stored reasoning item. It starts a new segment when this one has output.
    pub(super) fn push_reasoning(
        &mut self,
        item_json: &'a str,
        input: &mut InputItems,
    ) -> Result<(), AzureError> {
        if self.has_output() {
            mem::take(self).write_to(input)?;
        }
        self.reasoning_items.push(item_json);
        Ok(())
    }

    pub(super) fn push_text(&mut self, text: &str) {
        self.text_parts
            .push(json!({ "type": "output_text", "text": text }));
    }

    /// Add a host call, with the ID that `call_ids` has for it, or else its own native ID.
    pub(super) fn push_function_call(
        &mut self,
        call: &ToolCallSpec,
        call_ids: &HashMap<LogicalCallId, ProviderCallId>,
    ) -> Result<(), AzureError> {
        self.function_calls
            .push(encode_function_call(call, call_ids)?);
        Ok(())
    }

    /// Note output that is not sent back, such as a hosted tool call. Reasoning right before it
    /// has lost its output.
    pub(super) fn skip_output(&mut self) {
        if !self.has_output() {
            self.reasoning_items.clear();
        }
    }

    /// Append the reasoning, the text and then the calls. Reasoning without output is left out.
    pub(super) fn write_to(self, input: &mut InputItems) -> Result<(), AzureError> {
        if !self.has_output() {
            return Ok(());
        }
        for item_json in self.reasoning_items {
            input.push_verbatim_reasoning(item_json)?;
        }
        if !self.text_parts.is_empty() {
            input.items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": self.text_parts,
            }));
        }
        input.items.extend(self.function_calls);
        Ok(())
    }
}

fn encode_function_call(
    spec: &ToolCallSpec,
    call_ids: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<Value, AzureError> {
    let native_call_id = call_ids
        .get(&spec.logical_call_id)
        .or(spec.provider_call_id.as_ref())
        .map(|id| id.as_str().trim())
        .filter(|call_id| !call_id.is_empty())
        .ok_or_else(|| AzureError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                scrub_error_label(&spec.tool_name),
                spec.logical_call_id
            ),
        })?;
    let arguments = serde_json::to_string(&spec.arguments_json)
        .map_err(|error| AzureError::Json(error.to_string()))?;
    Ok(json!({
        "type": "function_call",
        "call_id": native_call_id,
        "name": spec.tool_name,
        "arguments": arguments,
    }))
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireValue<'a> {
    Plain(&'a Value),
    Verbatim(&'a RawValue),
    Input(Vec<Self>),
}

/// Serialize a request `body`, with the exact text of the `verbatim` input items.
pub(crate) fn serialize_body(
    body: &Value,
    verbatim: &BTreeMap<usize, String>,
) -> Result<Vec<u8>, serde_json::Error> {
    let Some(fields) = body.as_object().filter(|_| !verbatim.is_empty()) else {
        return serde_json::to_vec(body);
    };
    let mut wire_fields: BTreeMap<&str, WireValue<'_>> = BTreeMap::new();
    for (name, value) in fields {
        let wire_value = match value {
            Value::Array(items) if name == "input" => WireValue::Input(
                items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| match verbatim.get(&index) {
                        Some(item_json) => {
                            serde_json::from_str::<&RawValue>(item_json).map(WireValue::Verbatim)
                        }
                        None => Ok(WireValue::Plain(item)),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            _ => WireValue::Plain(value),
        };
        wire_fields.insert(name, wire_value);
    }
    serde_json::to_vec(&wire_fields)
}
