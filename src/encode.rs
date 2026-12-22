//! Azure `OpenAI` Responses API request encoding with Valid Continuation Mode,
//! Scenario 12 Canonical Full-History Fallback Mode, Azure deployment-name routing,
//! reasoning effort, and service-tier support (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4, Scenario 12).
//!
//! Guarantees:
//! - Valid unexpired matching [`oms_contracts::Continuation`] encodes `previous_response_id`
//!   + delta items only.
//! - Missing, expired, invalidated, server-evicted, or digest-mismatched continuations
//!   drop `previous_response_id` and cleanly encode full canonical history + frozen prompt
//!   contributions with zero duplicated native input and zero plaintext downgrade of
//!   signed/encrypted reasoning payloads.
//! - `"model"` is routed through [`crate::resolve_deployment_name`].
//! - Host-owned `function_call_output` items are emitted strictly in canonical call order
//!   correlated by native [`oms_contracts::ProviderCallId`].

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId,
    MessageRole, ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey, ToolCallSpec,
    ToolDescriptor, ToolResultBlock,
};
pub use oms_provider_support::encode_tool_outcome;
use oms_provider_support::{
    MissingNativeCallId, collect_contributions, extract_host_call_order, join_instructions,
    order_tool_results,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use crate::{
    config::{
        AzureOpenAiResponsesConfig, PROVIDER_MODULE_ID, resolve_azure_endpoint,
        resolve_deployment_name,
    },
    error::{AzureError, MalformedCorrelationKind, scrub_error_label},
};

/// Options controlling request encoding (time, connection epoch fencing, forced fallback,
/// and frozen contribution lookup).
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    /// Forces full-history canonical fallback (used on Scenario 12 reactive 404 retry).
    pub force_full_history_fallback: bool,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
            force_full_history_fallback: false,
        }
    }

    pub const fn with_connection_epoch(mut self, epoch: ConnectionEpoch) -> Self {
        self.expected_connection_epoch = Some(epoch);
        self
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_force_full_history_fallback(mut self, force: bool) -> Self {
        self.force_full_history_fallback = force;
        self
    }
}

/// Selected replay strategy for an encoded Azure `OpenAI` Responses request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestReplayStrategy {
    /// Incremental continuation using `previous_response_id` + delta items only.
    Continuation,
    /// Full canonical transcript replay (Scenario 12 fallback; zero `previous_response_id`).
    CanonicalFullHistoryFallback { reason: FallbackReason },
}

/// Reason why canonical full-history fallback was selected over incremental continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    NoContinuation,
    MissingPreviousResponseId,
    Expired,
    ServerRejectedContinuation,
    ConnectionEpochMismatch,
    AcknowledgedPrefixMismatch,
    ProjectionDigestMismatch,
    IncompatibleReplayAttachment,
    EmptyDelta,
    StaleTurnLag,
}

/// Output of [`encode_azure_responses_request`] / [`encode_azure_responses_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedResponsesRequest {
    /// Validated Azure `OpenAI` Responses endpoint URL.
    pub endpoint_url: String,
    /// Resolved Azure deployment name placed into `body["model"]`.
    pub deployment_name: String,
    /// Serialized Azure `OpenAI` Responses JSON request body.
    pub body: Value,
    /// Whether incremental continuation or full canonical fallback was selected.
    pub strategy: RequestReplayStrategy,
    /// Projection digest covering ALL messages currently in `plan.messages`, used
    /// to mint the next turn's [`oms_contracts::Continuation`] and [`oms_contracts::ReplayAttachment`].
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection.
    pub compatibility_key: ReplayCompatibilityKey,
}

/// Resolve the effective logical model name for a request plan (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(
    config: &'a AzureOpenAiResponsesConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Deterministically compute the projection digest for a prefix of `plan.messages`
/// matching `covered_entries`.
///
/// Includes:
/// - full [`ReplayCompatibilityKey`] (`provider_impl`, `api_family`, `endpoint`,
///   `account_scope`, `model_compat_class`, `encoding_rev`)
/// - resolved Azure deployment name, reasoning settings, service tier, and `instructions_override`
/// - canonical tool descriptors
/// - immutable content identity of prefix-region frozen `InjectionReceipt`s
/// - canonical messages in `covered_entries`.
pub fn compute_projection_digest(
    config: &AzureOpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    let deployment_name = resolve_deployment_name(config, effective_model(config, plan));
    oms_provider_support::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key(),
        [
            ("deployment_name", json!(deployment_name)),
            ("instructions_override", json!(config.instructions_override)),
            ("reasoning_effort", json!(config.reasoning_effort)),
            ("reasoning_summary", json!(config.reasoning_summary)),
            ("service_tier", json!(config.service_tier)),
        ],
    )
}

/// Encode a frozen [`ProviderRequestPlan`] into an Azure `OpenAI` Responses API JSON request.
///
/// Convenience wrapper around [`encode_azure_responses_request_with_options`].
pub fn encode_azure_responses_request(
    config: &AzureOpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedResponsesRequest, AzureError> {
    encode_azure_responses_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an Azure `OpenAI` Responses API JSON request
/// with explicit encoding options (connection epoch check, Scenario 12 fallback flag, and
/// optional contribution resolver).
pub fn encode_azure_responses_request_with_options(
    config: &AzureOpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedResponsesRequest, AzureError> {
    config.validate()?;
    let endpoint_url = resolve_azure_endpoint(config)?.to_string();
    let deployment_name = resolve_deployment_name(config, effective_model(config, plan));

    let compat_key = config.compatibility_key();
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // Build global lookup of host-owned LogicalCallId -> ProviderCallId across the entire
    // canonical transcript so tool results always correlate strictly by native ProviderCallId.
    let mut call_id_by_logical: HashMap<LogicalCallId, ProviderCallId> = HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_id_by_logical.insert(spec.logical_call_id, native_id.clone());
                    }
                }
            }
        }
    }

    // Decide Valid Continuation Mode vs Canonical Full-History Fallback Mode (Scenario 12).
    let continuation_decision = if options.force_full_history_fallback {
        Err(FallbackReason::ServerRejectedContinuation)
    } else {
        evaluate_continuation(config, plan, &compat_key, options)
    };

    let (strategy, previous_response_id, delta_start) = match continuation_decision {
        Ok((prev_id, start_idx)) => (
            RequestReplayStrategy::Continuation,
            Some(prev_id),
            start_idx,
        ),
        Err(reason) => (
            RequestReplayStrategy::CanonicalFullHistoryFallback { reason },
            None,
            0usize,
        ),
    };

    // Collect injection IDs already embedded inside canonical messages so we NEVER duplicate them.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    // Deterministically order & deduplicate non-embedded frozen prompt contributions.
    let (system_contributions, developer_contributions) = collect_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        matches!(strategy, RequestReplayStrategy::Continuation),
    );

    let instructions = join_instructions(
        config.instructions_override.as_deref(),
        &system_contributions,
    );

    // Seed canonical tool-call ordering from the assistant message immediately preceding `delta_start`.
    let initial_expected_calls = if delta_start > 0 {
        plan.messages
            .get(delta_start - 1)
            .filter(|msg| msg.role == MessageRole::Assistant)
            .map_or_default(extract_host_call_order)
    } else {
        Vec::new()
    };

    let mut input_items: Vec<Value> = Vec::new();

    for contribution_text in developer_contributions {
        if !contribution_text.is_empty() {
            input_items.push(json!({
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": contribution_text }],
            }));
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "delta_start is 0 or an index `evaluate_continuation` bounded by the message count"
    )]
    let slice = &plan.messages[delta_start..];
    encode_message_slice(
        slice,
        &call_id_by_logical,
        initial_expected_calls,
        &mut input_items,
    )?;

    // Build Azure OpenAI Responses request body.
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(deployment_name.clone()));
    body.insert("stream".to_owned(), Value::Bool(config.stream));
    body.insert("input".to_owned(), Value::Array(input_items));

    if let Some(instr) = instructions {
        body.insert("instructions".to_owned(), Value::String(instr));
    }
    if let Some(prev_id) = previous_response_id {
        body.insert("previous_response_id".to_owned(), Value::String(prev_id));
    }
    if let Some(max_tokens) = config.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(store) = config.store_responses {
        body.insert("store".to_owned(), Value::Bool(store));
    }
    if config.reasoning_effort.is_some() || config.reasoning_summary.is_some() {
        let mut reasoning = Map::new();
        if let Some(effort) = config.reasoning_effort {
            reasoning.insert(
                "effort".to_owned(),
                Value::String(effort.as_wire_str().to_owned()),
            );
        }
        if let Some(summary) = config.reasoning_summary {
            reasoning.insert(
                "summary".to_owned(),
                Value::String(summary.as_wire_str().to_owned()),
            );
        }
        body.insert("reasoning".to_owned(), Value::Object(reasoning));
    }
    if let Some(tier) = config.service_tier {
        body.insert(
            "service_tier".to_owned(),
            Value::String(tier.as_wire_str().to_owned()),
        );
    }
    if let Some(ref routing_key) = plan.cache_routing_key {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(routing_key.as_str().to_owned()),
        );
    }
    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok(EncodedResponsesRequest {
        endpoint_url,
        deployment_name,
        body: Value::Object(body),
        strategy,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
    })
}

fn evaluate_continuation(
    config: &AzureOpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    options: &EncodeOptions<'_>,
) -> Result<(String, usize), FallbackReason> {
    let cont = plan
        .continuation
        .as_ref()
        .ok_or(FallbackReason::NoContinuation)?;

    let prev_id = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or(FallbackReason::MissingPreviousResponseId)?;

    if let Some(expires_at) = cont.expires_at_unix_ms {
        if options.now_unix_ms >= expires_at {
            return Err(FallbackReason::Expired);
        }
    }

    if let Some(expected_epoch) = options.expected_connection_epoch {
        if cont.connection_epoch != expected_epoch {
            return Err(FallbackReason::ConnectionEpochMismatch);
        }
    }

    if cont.acknowledged_input.is_empty() || plan.messages.len() < cont.acknowledged_input.len() {
        return Err(FallbackReason::AcknowledgedPrefixMismatch);
    }
    for (msg, expected_entry_id) in plan.messages.iter().zip(&cont.acknowledged_input) {
        if msg.entry_id != *expected_entry_id {
            return Err(FallbackReason::AcknowledgedPrefixMismatch);
        }
    }

    for att in &plan.replay_attachments {
        if att.owner.as_str() == PROVIDER_MODULE_ID
            && att.covered_entries == cont.acknowledged_input
        {
            if &att.compatibility_key != compat_key {
                return Err(FallbackReason::IncompatibleReplayAttachment);
            }
            if att.base_projection_digest != cont.projection_digest {
                return Err(FallbackReason::ProjectionDigestMismatch);
            }
        }
    }

    let expected_prefix_digest = compute_projection_digest(config, plan, &cont.acknowledged_input);
    if cont.projection_digest != expected_prefix_digest {
        return Err(FallbackReason::ProjectionDigestMismatch);
    }

    let mut delta_start = cont.acknowledged_input.len();
    let last_ack_is_assistant = plan
        .messages
        .get(delta_start - 1)
        .ok_or(FallbackReason::AcknowledgedPrefixMismatch)?
        .role
        == MessageRole::Assistant;
    if !last_ack_is_assistant
        && plan
            .messages
            .get(delta_start)
            .is_some_and(|msg| msg.role == MessageRole::Assistant)
    {
        delta_start += 1;
    }

    let delta = plan
        .messages
        .get(delta_start..)
        .ok_or(FallbackReason::EmptyDelta)?;
    if delta.is_empty() {
        return Err(FallbackReason::EmptyDelta);
    }

    if delta.iter().any(|msg| msg.role == MessageRole::Assistant) {
        return Err(FallbackReason::StaleTurnLag);
    }

    Ok((prev_id.to_owned(), delta_start))
}

/// Map a canonical [`ToolDescriptor`] to an Azure `OpenAI` Responses function tool definition.
pub fn encode_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
        "strict": false,
    })
}

fn encode_message_slice(
    messages: &[CanonicalMessage],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)>,
    out_items: &mut Vec<Value>,
) -> Result<(), AzureError> {
    let mut idx = 0;
    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = match msg.role {
                    MessageRole::System => "system",
                    MessageRole::Developer => "developer",
                    _ => "user",
                };
                let mut content_parts: Vec<Value> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    #[expect(
                        clippy::match_same_arms,
                        reason = "reasoning is dropped by its own security rule, not with tool calls"
                    )]
                    match block {
                        ContentBlock::Text { text } => {
                            content_parts.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentBlock::Reasoning { .. } => {
                            // Never downgrade reasoning or encrypted/signed payloads to plain text.
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[image_ref: {media_type} {blob_ref}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[artifact: {display_label} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                        ContentBlock::ToolCall(_) => {}
                    };
                }

                if !content_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": role_str,
                        "content": content_parts,
                    }));
                }
                if !inline_tool_results.is_empty() {
                    emit_ordered_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_items,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_parts: Vec<Value> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    #[expect(
                        clippy::match_same_arms,
                        reason = "reasoning is dropped by its own security rule, not with other blocks"
                    )]
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_parts.push(json!({ "type": "output_text", "text": text }));
                        }
                        ContentBlock::Text { .. } => {}
                        ContentBlock::Reasoning { .. } => {
                            // RFC-0001 §4.4 Slot 1 & Scenario 12:
                            // Never serialize encrypted/signed reasoning payloads as plain text!
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[artifact: {display_label} ({media_type})]"),
                            }));
                        }
                        ContentBlock::ImageRef { .. } | ContentBlock::ToolResult(_) => {}
                    };
                }

                if !text_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": text_parts,
                    }));
                }

                for spec in function_calls {
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|text| !text.is_empty())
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

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|err| AzureError::Json(err.to_string()))?;

                    out_items.push(json!({
                        "type": "function_call",
                        "call_id": native_call_id,
                        "name": spec.tool_name,
                        "arguments": arguments_str,
                    }));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_items,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn emit_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_items: &mut Vec<Value>,
) -> Result<(), AzureError> {
    let ordered = order_tool_results(results, call_id_by_logical, expected_call_order).map_err(
        |MissingNativeCallId { result }| AzureError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![result.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot encode function_call_output for `{}` ({}) without native ProviderCallId",
                scrub_error_label(&result.tool_name),
                result.logical_call_id
            ),
        },
    )?;

    for (native_id, result) in ordered {
        out_items.push(json!({
            "type": "function_call_output",
            "call_id": native_id,
            "output": encode_tool_outcome(&result.outcome),
        }));
    }

    Ok(())
}
