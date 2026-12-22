//! Error definitions for `oms-provider-azure` (RFC-0001 v5 §4.4 Slot 1, B4, B5, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_sdk::SdkError;
use thiserror::Error;

use crate::scrub;

/// Classification of an RFC-0001 B4 malformed native correlation failure (Scenario 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned function call omitted or sent an empty/whitespace native `call_id`.
    MissingOrEmptyCallId,
    /// Two or more host-owned function calls in the same batch shared a native `call_id`.
    DuplicateCallId,
    /// Streamed events for the same output item supplied conflicting non-empty native `call_id`s.
    ConflictingCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyCallId => f.write_str("missing_or_empty_call_id"),
            Self::DuplicateCallId => f.write_str("duplicate_call_id"),
            Self::ConflictingCallId => f.write_str("conflicting_call_id"),
        }
    }
}

/// Typed errors produced by [`crate::AzureOpenAiResponsesProvider`], Azure endpoint
/// resolution, request encoding, and SSE/JSON response parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AzureError {
    /// RFC-0001 B4 / Scenario 2: Provider batch contained duplicate, conflicting or
    /// missing/empty native `call_id`s on host-owned function calls.
    ///
    /// Distinct internal [`LogicalCallId`]s are assigned for diagnostics, and the
    /// malformed batch is rejected BEFORE execution without fabricating synthetic
    /// native call IDs.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping `LogicalCallId` or `ConnectionEpoch` allocation overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid Azure configuration, malformed resource/URL, embedded credential query param,
    /// or forbidden redirect policy (RFC-0001 R19, B5).
    #[error("invalid Azure OpenAI Responses provider config: {0}")]
    InvalidConfig(String),

    /// HTTP credential broker returned a non-2xx status code.
    #[error("Azure OpenAI Responses HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
    },

    /// Provider emitted an explicit `response.failed` or `error` event.
    #[error("Azure OpenAI Responses provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed Azure OpenAI Responses payload: {0}")]
    MalformedResponse(String),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl AzureError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<AzureError> for SdkError {
    fn from(err: AzureError) -> Self {
        match err {
            AzureError::Broker(sdk_err) => sdk_err,
            AzureError::Contract(contract_err) => Self::Contract(contract_err),
            AzureError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            AzureError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

/// Match a bare Azure API key at `start`. These keys have no prefix, only a fixed shape:
/// 32 hex digits, or 84 letters and digits.
fn match_azure_api_key(bytes: &[u8], start: usize) -> Option<usize> {
    let rest = bytes.get(start..)?;
    let len = rest
        .iter()
        .take_while(|byte| byte.is_ascii_alphanumeric())
        .count();
    if matches!(rest.get(len), Some(b'-' | b'_')) {
        return None;
    }
    let is_key = len == 84 || (len == 32 && rest.iter().take(len).all(u8::is_ascii_hexdigit));
    is_key.then_some(start + len)
}

/// Scrub bare Azure API keys, which the shared credential patterns cannot recognize.
fn scrub_azure_api_keys(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0;

    // `pos` only advances by whole chars or past ASCII bytes, so it is always a char boundary.
    while let Some(ch) = input.get(pos..).and_then(|rest| rest.chars().next()) {
        let at_word_boundary = pos
            .checked_sub(1)
            .and_then(|before| bytes.get(before))
            .is_none_or(|byte| !byte.is_ascii_alphanumeric() && !matches!(byte, b'_' | b'-'));
        if let Some(key_end) = at_word_boundary
            .then(|| match_azure_api_key(bytes, pos))
            .flatten()
        {
            out.push_str("[REDACTED]");
            pos = key_end;
        } else {
            out.push(ch);
            pos += ch.len_utf8();
        }
    }

    out
}

/// Scrub and bound an upstream error message.
pub(crate) fn scrub_error_message(raw: &str) -> String {
    scrub::scrub_error_message(&scrub_azure_api_keys(raw))
}

/// Scrub and bound a short upstream value (error code, tool name or native ID) for error text.
pub(crate) fn scrub_error_label(raw: &str) -> String {
    scrub::scrub_error_label(&scrub_azure_api_keys(raw))
}

/// Scrub and bound an error body that carried no usable error message.
pub(crate) fn scrub_raw_body_excerpt(body: &[u8]) -> String {
    scrub::scrub_raw_body_excerpt(scrub_azure_api_keys(&String::from_utf8_lossy(body)).as_bytes())
}
