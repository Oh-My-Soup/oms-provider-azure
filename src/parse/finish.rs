//! End of a turn: refusal isolation, B4 validation, tool calls, replay attachments and continuation.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, Continuation, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayMode, ToolCallSpec,
};
use oms_provider_support::{
    NativeCall, NativeCallIdFault, check_native_call_ids, store_verified_payload,
};
use serde::de::IgnoredAny;
use serde_json::{Value, json};

use super::{
    AzureCallCorrelation, AzureReplayPayload, ParseContext,
    accumulator::{OutputItemState, OutputSlotKey, StreamAccumulator},
    gate::{EventSink, send_event},
    stream_guards::ActiveStreamGuards,
};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{AzureError, MalformedCorrelationKind, scrub_error_label, scrub_error_message},
    replay::{ReplayPayloadStore, SignedReasoningPayload},
};

/// Build a correlation error. The ids and tool names in it come from the response body,
/// so they are scrubbed and size limited like any other upstream text.
pub(super) fn malformed_correlation(
    kind: MalformedCorrelationKind,
    logical_call_ids: Vec<LogicalCallId>,
    native_call_id: Option<&str>,
    detail: &str,
) -> AzureError {
    AzureError::MalformedNativeCorrelation {
        kind,
        logical_call_ids,
        native_call_id: native_call_id.map(scrub_error_label),
        detail: scrub_error_message(detail),
    }
}

pub(super) async fn finalize_turn(
    mut acc: StreamAccumulator,
    ctx: &ParseContext,
    allow_continuation: bool,
    sink: &mut EventSink<'_, '_>,
    replay_store: Option<&dyn ReplayPayloadStore>,
    guards: &ActiveStreamGuards,
) -> Result<ProviderTurnResult, AzureError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    let normal_end = match classify_response_end(
        acc.status.as_deref(),
        acc.incomplete_reason.as_deref(),
        acc.had_refusal,
    ) {
        ResponseEnd::ContentFilter => {
            return finish_isolated_refusal(&mut acc, true, usage, has_usage, sink).await;
        }
        ResponseEnd::Refusal => {
            return finish_isolated_refusal(&mut acc, false, usage, has_usage, sink).await;
        }
        ResponseEnd::Cancelled => {
            // A cancelled turn never proposes tool calls, produces replay attachments,
            // or establishes a continuation.
            let mut assistant_content: Vec<ContentBlock> = Vec::new();
            for item_state in acc.items.into_values() {
                match item_state {
                    OutputItemState::Text { text, .. } if !text.is_empty() => {
                        assistant_content.push(ContentBlock::Text { text });
                    }
                    OutputItemState::Reasoning {
                        text, signature, ..
                    } if !text.is_empty() || signature.is_some() => {
                        assistant_content.push(ContentBlock::Reasoning { text, signature });
                    }
                    OutputItemState::Text { .. }
                    | OutputItemState::Reasoning { .. }
                    | OutputItemState::FunctionCall(_)
                    | OutputItemState::ProviderCall { .. } => {}
                }
            }

            if has_usage {
                send_event(sink, ProviderEvent::UsageUpdate(usage)).await?;
            }

            let result = ProviderTurnResult {
                response_id: acc.response_id,
                assistant_content,
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Cancelled,
                usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            send_event(sink, ProviderEvent::Completed(result.clone())).await?;
            return Ok(result);
        }
        ResponseEnd::UnexpectedStatus {
            status,
            incomplete_reason,
        } => {
            return Err(unexpected_status_error(status, incomplete_reason));
        }
        ResponseEnd::Complete => NormalEnd::Complete,
        ResponseEnd::TokenLimit => NormalEnd::TokenLimit,
    };

    // RFC-0001 B4 / Scenario 2: Validate native `call_id` correlation across the ENTIRE
    // host-owned batch BEFORE emitting ANY `ToolCallProposed` or `Completed` event.
    validate_host_call_batch(&acc.items)?;
    // The token limit can only cut off the last item. Without the final response, any call can
    // lack its arguments.
    let unconfirmed_items = if acc.lacks_final_response {
        acc.items.len()
    } else {
        usize::from(normal_end == NormalEnd::TokenLimit)
    };
    for item in acc.items.values().rev().take(unconfirmed_items) {
        if let OutputItemState::FunctionCall(fc) = item {
            reject_cut_off_call(&fc.tool_name, fc.arguments())?;
        }
    }

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_items: Vec<String> = Vec::new();
    let mut has_host_tool_calls = false;

    for (output_index, item_state) in acc.items {
        match item_state {
            OutputItemState::Text { text, .. } => {
                if let Some(healed_reasoning) = acc.healed_reasoning_for_text.remove(&output_index)
                {
                    if !healed_reasoning.is_empty() {
                        assistant_content.push(ContentBlock::Reasoning {
                            text: healed_reasoning,
                            signature: None,
                        });
                    }
                }
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
            }
            OutputItemState::Reasoning {
                text,
                signature,
                signed_item,
                ..
            } => {
                signed_items.extend(signed_item);
                if !text.is_empty() || signature.is_some() {
                    assistant_content.push(ContentBlock::Reasoning { text, signature });
                }
            }
            OutputItemState::FunctionCall(fc) => {
                let native_call_id_str = fc
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| {
                        malformed_correlation(
                            MalformedCorrelationKind::MissingOrEmptyCallId,
                            vec![fc.logical_call_id],
                            None,
                            &format!(
                                "host function call `{}` ({}) missing native call_id",
                                fc.tool_name, fc.logical_call_id
                            ),
                        )
                    })?;
                let provider_call_id = ProviderCallId::new(native_call_id_str).map_err(|err| {
                    malformed_correlation(
                        MalformedCorrelationKind::MissingOrEmptyCallId,
                        vec![fc.logical_call_id],
                        Some(native_call_id_str),
                        &format!("invalid native call_id: {err}"),
                    )
                })?;

                let raw_args = fc.arguments();
                let mut arguments_json: Value = if raw_args.is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(raw_args).map_err(|err| {
                        AzureError::MalformedResponse(format!(
                            "invalid JSON arguments for tool `{}` ({}): {err}",
                            scrub_error_label(&fc.tool_name),
                            fc.logical_call_id
                        ))
                    })?
                };
                guards.sanitize_tool_arguments(&mut arguments_json);

                if fc.tool_name.trim().is_empty() {
                    return Err(AzureError::MalformedResponse(format!(
                        "function call ({}) missing tool name",
                        fc.logical_call_id
                    )));
                }

                let spec = ToolCallSpec {
                    logical_call_id: fc.logical_call_id,
                    provider_call_id: Some(provider_call_id),
                    provider_item_id: fc.provider_item_id,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: fc.tool_name,
                    arguments_json,
                };
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
            OutputItemState::ProviderCall {
                logical_call_id,
                provider_item_id,
                tool_name,
                arguments_json,
            } => {
                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id: None,
                    provider_item_id,
                    execution_owner: ExecutionOwner::Provider,
                    tool_name,
                    arguments_json,
                };
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
        }
    }

    for spec in &tool_calls {
        send_event(sink, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(sink, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &tool_calls,
        signed_items,
        replay_store,
    )?;
    for att in &replay_attachments {
        send_event(sink, ProviderEvent::ReplayAttachmentProduced(att.clone())).await?;
    }

    let stored_response_id = acc
        .response_id
        .as_ref()
        .filter(|_| allow_continuation && !acc.is_unstored);
    let continuation = stored_response_id.map(|resp_id| Continuation {
        connection_epoch: ctx.connection_epoch,
        remote_conversation_id: None,
        previous_response_id: Some(resp_id.clone()),
        acknowledged_input: ctx.covered_entries.clone(),
        projection_digest: ctx.base_projection_digest.clone(),
        delivered_injection_ids: Some(ctx.delivered_injection_ids.clone()),
        expires_at_unix_ms: ctx
            .continuation_ttl_ms
            .map(|ttl| ctx.now_unix_ms.saturating_add(ttl)),
    });
    if let Some(ref cont) = continuation {
        send_event(sink, ProviderEvent::ContinuationUpdated(cont.clone())).await?;
    }

    let finish_reason = determine_finish_reason(has_host_tool_calls, normal_end);

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation,
    };

    send_event(sink, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

/// Refuse a reply that ended inside the arguments of a call, so that the call never runs with a
/// part of them.
///
/// Arguments are a JSON object, so a part of them is empty or not valid JSON.
fn reject_cut_off_call(tool_name: &str, arguments: &str) -> Result<(), AzureError> {
    if serde_json::from_str::<IgnoredAny>(arguments).is_ok() {
        return Ok(());
    }
    Err(AzureError::MalformedResponse(format!(
        "the reply ended inside the arguments of tool call `{}`, so no call was run",
        scrub_error_label(tool_name)
    )))
}

fn validate_host_call_batch(
    items: &BTreeMap<OutputSlotKey, OutputItemState>,
) -> Result<(), AzureError> {
    let native_calls = items.values().filter_map(|item| match item {
        OutputItemState::FunctionCall(fc) => Some(NativeCall {
            logical_call_id: fc.logical_call_id,
            native_call_id: fc.raw_call_id.as_deref(),
            tool_name: &fc.tool_name,
        }),
        _ => None,
    });
    check_native_call_ids(native_calls).map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => malformed_correlation(
            MalformedCorrelationKind::MissingOrEmptyCallId,
            vec![call.logical_call_id],
            None,
            &format!(
                "host-owned function_call `{}` assigned {} has missing or empty native call_id; batch rejected before execution",
                call.tool_name, call.logical_call_id
            ),
        ),
        NativeCallIdFault::Invalid {
            call,
            native_call_id,
            error,
        } => malformed_correlation(
            MalformedCorrelationKind::MissingOrEmptyCallId,
            vec![call.logical_call_id],
            Some(native_call_id),
            &format!(
                "host-owned function_call `{}` assigned {} has invalid native call_id: {error}",
                call.tool_name, call.logical_call_id
            ),
        ),
        NativeCallIdFault::Duplicate {
            native_call_id,
            logical_call_ids,
        } => {
            let detail = format!(
                "duplicate native call_id `{native_call_id}` across {} host-owned function calls ({logical_call_ids:?}); batch rejected before execution",
                logical_call_ids.len()
            );
            malformed_correlation(
                MalformedCorrelationKind::DuplicateCallId,
                logical_call_ids,
                Some(native_call_id),
                &detail,
            )
        }
    })
}

/// Build deterministic durable [`ReplayAttachment`]s carrying the full
/// [`oms_contracts::ReplayCompatibilityKey`], and put their payloads in `replay_store`:
/// `AppendDelta` and, when there are any, `CorrelationMetadata` for the tool calls and
/// `SignedBlock` for the encrypted reasoning items.
pub fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    tool_calls: &[ToolCallSpec],
    signed_items: Vec<String>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<Vec<ReplayAttachment>, AzureError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));
    let attachment =
        |scope: &str, payload: Vec<u8>, replay_mode| -> Result<ReplayAttachment, AzureError> {
            Ok(ReplayAttachment {
                owner: owner.clone(),
                format_version: format_version.clone(),
                scope: format!("turn:{}:{scope}", ctx.turn_id.as_u64()),
                covered_entries: ctx.covered_entries.clone(),
                base_projection_digest: ctx.base_projection_digest.clone(),
                compatibility_key: ctx.compatibility_key.clone(),
                payload_ref: store_verified_payload(replay_store, payload)?,
                replay_mode,
            })
        };

    let correlations: Vec<AzureCallCorrelation> = tool_calls
        .iter()
        .map(|tc| AzureCallCorrelation {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: tc.provider_item_id.clone(),
            execution_owner: tc.execution_owner,
            tool_name: tc.tool_name.clone(),
        })
        .collect();

    let mut attachments = Vec::new();

    if response_id.is_some() {
        let delta_payload = AzureReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations: Vec::new(),
        };
        let bytes =
            serde_json::to_vec(&delta_payload).map_err(|err| AzureError::Json(err.to_string()))?;
        attachments.push(attachment("append_delta", bytes, ReplayMode::AppendDelta)?);
    }

    if !correlations.is_empty() {
        let corr_payload = AzureReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations,
        };
        let bytes =
            serde_json::to_vec(&corr_payload).map_err(|err| AzureError::Json(err.to_string()))?;
        attachments.push(attachment(
            "correlation_metadata",
            bytes,
            ReplayMode::CorrelationMetadata,
        )?);
    }

    if !signed_items.is_empty() {
        let signed_payload = SignedReasoningPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            items: signed_items,
        };
        let bytes =
            serde_json::to_vec(&signed_payload).map_err(|err| AzureError::Json(err.to_string()))?;
        attachments.push(attachment(
            "signed_reasoning",
            bytes,
            ReplayMode::SignedBlock,
        )?);
    }

    Ok(attachments)
}

/// Isolated terminal finish for refusal or `content_filter`: never proposes tool calls and
/// returns no assistant content, replay attachments, or continuation.
async fn finish_isolated_refusal(
    acc: &mut StreamAccumulator,
    is_content_filter: bool,
    usage: oms_contracts::TokenUsage,
    has_usage: bool,
    sink: &mut EventSink<'_, '_>,
) -> Result<ProviderTurnResult, AzureError> {
    if !acc.refusal_emitted {
        acc.refusal_emitted = true;
        let buffered = std::mem::take(&mut acc.refusal_buf);
        let (provider_code, message) = if is_content_filter {
            let msg = if buffered.trim().is_empty() {
                "Azure OpenAI Responses turn isolated due to content_filter".to_owned()
            } else {
                buffered
            };
            (Some("content_filter".to_owned()), msg)
        } else {
            let msg = if buffered.trim().is_empty() {
                "Azure OpenAI Responses turn ended with refusal".to_owned()
            } else {
                buffered
            };
            (Some("refusal".to_owned()), msg)
        };
        send_event(
            sink,
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            },
        )
        .await?;
    }

    if has_usage {
        send_event(sink, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let finish_reason = if is_content_filter {
        ProviderFinishReason::ContentFilter
    } else {
        ProviderFinishReason::Refusal
    };

    let result = ProviderTurnResult {
        response_id: acc.response_id.take(),
        assistant_content: Vec::new(),
        tool_calls: Vec::new(),
        finish_reason,
        usage,
        replay_attachments: Vec::new(),
        continuation: None,
    };
    send_event(sink, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

/// Normalized terminal disposition derived once from `response.status`,
/// `response.incomplete_details.reason`, and refusal flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseEnd<'a> {
    Complete,
    TokenLimit,
    ContentFilter,
    Refusal,
    Cancelled,
    UnexpectedStatus {
        status: Option<&'a str>,
        incomplete_reason: Option<&'a str>,
    },
}

/// Normal turn endings after refusal, cancellation, and unexpected-status errors are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalEnd {
    Complete,
    TokenLimit,
}

pub(super) fn classify_response_end<'a>(
    status: Option<&'a str>,
    incomplete_reason: Option<&'a str>,
    had_refusal: bool,
) -> ResponseEnd<'a> {
    if status == Some("content_filter") || incomplete_reason == Some("content_filter") {
        return ResponseEnd::ContentFilter;
    }
    if had_refusal {
        return ResponseEnd::Refusal;
    }
    if status == Some("cancelled") || incomplete_reason == Some("cancelled") {
        return ResponseEnd::Cancelled;
    }
    match status {
        Some("completed") | None => match incomplete_reason {
            None => ResponseEnd::Complete,
            Some("max_output_tokens") => ResponseEnd::TokenLimit,
            Some(_) => ResponseEnd::UnexpectedStatus {
                status,
                incomplete_reason,
            },
        },
        Some("incomplete") => match incomplete_reason {
            None | Some("max_output_tokens") => ResponseEnd::TokenLimit,
            Some(_) => ResponseEnd::UnexpectedStatus {
                status,
                incomplete_reason,
            },
        },
        Some(_) => ResponseEnd::UnexpectedStatus {
            status,
            incomplete_reason,
        },
    }
}

/// Returns `true` for cancelled, non-terminal, or unexpected Responses termination statuses so
/// stream ingestion suppresses tool calls, healer flushes, and delta emission before finalization.
pub(super) fn is_cancelled_or_unexpected_status(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
) -> bool {
    matches!(
        classify_response_end(status, incomplete_reason, false),
        ResponseEnd::Cancelled | ResponseEnd::UnexpectedStatus { .. }
    )
}

/// Convert a non-terminal (`queued`, `in_progress`) or unknown Responses status/reason into a
/// typed failure so the caller never adopts an empty or aborted turn as a completed reply.
fn unexpected_status_error(status: Option<&str>, incomplete_reason: Option<&str>) -> AzureError {
    match (status, incomplete_reason) {
        (Some("incomplete"), Some(reason)) => AzureError::ProviderResponseFailed {
            code: Some(scrub_error_label(reason)),
            message: scrub_error_message(&format!(
                "Azure OpenAI response ended incomplete with unexpected reason `{reason}`"
            )),
        },
        (Some(st), _) => AzureError::ProviderResponseFailed {
            code: Some(scrub_error_label(st)),
            message: scrub_error_message(&format!(
                "Azure OpenAI response ended with non-terminal or unexpected status `{st}`"
            )),
        },
        (None, Some(reason)) => AzureError::ProviderResponseFailed {
            code: Some(scrub_error_label(reason)),
            message: scrub_error_message(&format!(
                "Azure OpenAI response ended with unexpected incomplete reason `{reason}`"
            )),
        },
        (None, None) => AzureError::ProviderResponseFailed {
            code: None,
            message: "Azure OpenAI response ended with unexpected status".to_owned(),
        },
    }
}

const fn determine_finish_reason(
    has_host_tool_calls: bool,
    normal_end: NormalEnd,
) -> ProviderFinishReason {
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match normal_end {
        NormalEnd::Complete => ProviderFinishReason::Stop,
        NormalEnd::TokenLimit => ProviderFinishReason::Length,
    }
}
