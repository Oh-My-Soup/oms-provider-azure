//! Encrypted reasoning items in the replay store (RFC-0001 §4.4 Slot 1).
//!
//! The API returns the reasoning of a turn as items with `encrypted_content`. Each item is stored
//! as the text that arrived, and a full history request sends the same text back.

use std::collections::HashMap;

use oms_contracts::{ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode, TurnId};
use oms_provider_support::load_verified_payload;
pub use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::config::PROVIDER_MODULE_ID;

/// Payload of a [`ReplayMode::SignedBlock`] attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedReasoningPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    /// JSON text of each reasoning item, exactly as the API returned it.
    pub items: Vec<String>,
}

/// The `encrypted_content` of a reasoning item, or `None` for any other JSON text.
pub(crate) fn encrypted_content(item_json: &str) -> Option<String> {
    #[derive(Deserialize)]
    struct ReasoningItem {
        #[serde(rename = "type")]
        item_type: String,
        encrypted_content: Option<String>,
    }

    serde_json::from_str::<ReasoningItem>(item_json)
        .ok()
        .filter(|item| item.item_type == "reasoning")
        .and_then(|item| item.encrypted_content)
        .filter(|content| !content.is_empty())
}

/// Stored reasoning items that a request with `compatibility_key` may contain, by their
/// `encrypted_content`.
///
/// A payload that is missing, damaged or changed is left out: the request is valid without it.
pub(crate) fn load_reasoning_items(
    plan: &ProviderRequestPlan,
    compatibility_key: &ReplayCompatibilityKey,
    store: &dyn ReplayPayloadStore,
) -> HashMap<String, String> {
    plan.replay_attachments
        .iter()
        .filter(|attachment| {
            attachment.owner.as_str() == PROVIDER_MODULE_ID
                && attachment.replay_mode == ReplayMode::SignedBlock
                && attachment.compatibility_key == *compatibility_key
        })
        .filter_map(|attachment| {
            let bytes = load_verified_payload(store, &attachment.payload_ref).ok()??;
            serde_json::from_slice::<SignedReasoningPayload>(&bytes).ok()
        })
        .flat_map(|payload| payload.items)
        .filter_map(|item_json| Some((encrypted_content(&item_json)?, item_json)))
        .collect()
}

/// Exact JSON text of the `item` in a stream frame.
pub(crate) fn frame_item(frame_json: &str) -> Option<&str> {
    #[derive(Deserialize)]
    struct Frame<'a> {
        #[serde(borrow)]
        item: &'a RawValue,
    }

    serde_json::from_str::<Frame<'_>>(frame_json)
        .ok()
        .map(|frame| frame.item.get())
}

/// Exact JSON text of each `output` item of a response, or of the `response` in a stream frame.
pub(crate) fn response_output_items(json: &str) -> Vec<&str> {
    #[derive(Deserialize)]
    struct Response<'a> {
        #[serde(borrow, default)]
        output: Vec<&'a RawValue>,
    }
    #[derive(Deserialize)]
    struct Frame<'a> {
        #[serde(borrow)]
        response: Response<'a>,
    }

    serde_json::from_str::<Frame<'_>>(json)
        .map(|frame| frame.response)
        .or_else(|_| serde_json::from_str::<Response<'_>>(json))
        .map_or_default(|response| response.output.into_iter().map(RawValue::get).collect())
}
