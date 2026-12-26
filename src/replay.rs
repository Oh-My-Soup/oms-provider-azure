//! Encrypted reasoning and native compaction items in the replay store (RFC-0001 §4.4 Slot 1).
//!
//! The API returns reasoning items and remote compaction items with `encrypted_content`. Each item
//! is stored verbatim as the text that arrived, and a full history request sends the same text
//! back strictly under a matching [`ReplayCompatibilityKey`].

use std::collections::{BTreeMap, HashMap};

use oms_contracts::{ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode, TurnId};
use oms_provider_support::load_verified_payload;
pub use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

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

/// Verified [`ReplayMode::NativeCompaction`] replacement history ready for verbatim replay.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeCompactionReplay {
    pub(crate) replacement_history: Vec<Value>,
    pub(crate) verbatim_items: BTreeMap<usize, String>,
}

#[derive(Deserialize)]
struct StoredNativeCompactionEnvelope {
    #[serde(default)]
    replacement_history: Vec<Value>,
    #[serde(default)]
    verbatim_items: BTreeMap<usize, String>,
}

/// Load the most comprehensive compatible [`ReplayMode::NativeCompaction`] attachment for `plan`,
/// returning `(consumed_prefix_len, replay)` when it applies to `plan.messages`.
///
/// - When `attachment.covered_entries` is a non-empty exact prefix of `plan.messages`, returns
///   `(covered_entries.len(), replay)` so callers replace that prefix with `replacement_history`
///   and encode only the uncompacted suffix.
/// - When `plan.messages` has already pruned the compacted prefix and its first message chains
///   directly off `covered_entries.last()` (`parent_entry_id == covered_entries.last()`), returns
///   `(0, replay)` so callers prepend `replacement_history` ahead of `plan.messages`.
/// - Matching attachments are ranked by `(consumed_prefix_len, covered_entries.len())` so a newer
///   compaction replacing entries still present in `plan.messages` always beats a stale attachment
///   covering an already-pruned earlier prefix.
/// - Missing, tampered, or incompatible attachments are silently ignored so full canonical
///   history fallback proceeds with zero plaintext downgrade of encrypted compaction payloads.
pub(crate) fn load_native_compaction_prefix(
    plan: &ProviderRequestPlan,
    compatibility_key: &ReplayCompatibilityKey,
    store: &dyn ReplayPayloadStore,
) -> Option<(usize, NativeCompactionReplay)> {
    let mut best_match: Option<(usize, usize, NativeCompactionReplay)> = None;

    for attachment in &plan.replay_attachments {
        if attachment.owner.as_str() != PROVIDER_MODULE_ID
            || attachment.replay_mode != ReplayMode::NativeCompaction
            || attachment.compatibility_key != *compatibility_key
            || attachment.covered_entries.is_empty()
        {
            continue;
        }

        let Some(consumed_len) =
            match_compaction_attachment_prefix(plan, &attachment.covered_entries)
        else {
            continue;
        };
        let covered_len = attachment.covered_entries.len();

        let rank = (consumed_len, covered_len);
        let should_consider = best_match
            .as_ref()
            .is_none_or(|(best_consumed, best_covered, _)| rank >= (*best_consumed, *best_covered));
        if !should_consider {
            continue;
        }

        let Ok(Some(bytes)) = load_verified_payload(store, &attachment.payload_ref) else {
            continue;
        };
        let Ok(envelope) = serde_json::from_slice::<StoredNativeCompactionEnvelope>(&bytes) else {
            continue;
        };
        if envelope.replacement_history.is_empty() {
            continue;
        }

        best_match = Some((
            consumed_len,
            covered_len,
            NativeCompactionReplay {
                replacement_history: envelope.replacement_history,
                verbatim_items: envelope.verbatim_items,
            },
        ));
    }

    best_match.map(|(consumed_len, _, replay)| (consumed_len, replay))
}

fn match_compaction_attachment_prefix(
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> Option<usize> {
    if let Some(prefix) = plan.messages.get(..covered_entries.len()) {
        if prefix
            .iter()
            .zip(covered_entries)
            .all(|(message, expected)| message.entry_id == *expected)
        {
            return Some(covered_entries.len());
        }
    }

    let last_covered = covered_entries.last().copied()?;
    let first_message = plan.messages.first()?;
    let overlaps = plan
        .messages
        .iter()
        .any(|message| covered_entries.contains(&message.entry_id));
    if !overlaps && first_message.parent_entry_id == Some(last_covered) {
        return Some(0);
    }

    None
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
