//! Azure `OpenAI` Responses incremental UTF-8-safe SSE streaming parser, non-streaming
//! JSON fallback parser, and RFC-0001 B4 native `(call_id, item_id)` correlation
//! enforcement (Scenario 2).
//!
//! Replay payloads are stored before the attachments that refer to them are announced.

use std::collections::BTreeSet;

use oms_contracts::{
    ConnectionEpoch, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, ProviderItemId,
    ReplayCompatibilityKey, TokenUsage, TurnId,
};
pub use oms_provider_support::is_sse_response;
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod accumulator;
mod finish;
mod gate;
mod output_items;
mod stream;
mod stream_guards;

pub use finish::build_replay_attachments;
pub(crate) use gate::{GatedTurnError, GatedTurnOutput, race_receiver_closed};
pub(crate) use stream::parse_response_gated;
pub use stream::{
    AzureSseParser, parse_responses_body, parse_responses_body_with_guards, parse_responses_chunks,
    parse_responses_chunks_with_guards, parse_responses_stream, parse_responses_stream_with_guards,
};
pub use stream_guards::{AzureStreamGuards, StreamHealHook, ThinkingLoopHook};

pub(crate) fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
    output_items::parse_token_usage(val)
}

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s and ephemeral
/// [`oms_contracts::Continuation`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of the contributions that the server has after the request.
    pub delivered_injection_ids: BTreeSet<String>,
    pub now_unix_ms: u64,
    pub continuation_ttl_ms: Option<u64>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Structured durable payload hashed to derive [`oms_contracts::ReplayAttachment::payload_ref`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureReplayPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub correlations: Vec<AzureCallCorrelation>,
}
