//! Error definitions for `oms-provider-azure` (RFC-0001 v5 §4.4 Slot 1, B4, B5, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of an RFC-0001 B4 malformed native correlation failure (Scenario 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned function call omitted or sent an empty/whitespace native `call_id`.
    MissingOrEmptyCallId,
    /// Two or more host-owned function calls in the same batch shared a native `call_id`.
    DuplicateCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyCallId => f.write_str("missing_or_empty_call_id"),
            Self::DuplicateCallId => f.write_str("duplicate_call_id"),
        }
    }
}

/// Typed errors produced by [`crate::AzureOpenAiResponsesProvider`], Azure endpoint
/// resolution, request encoding, and SSE/JSON response parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AzureError {
    /// RFC-0001 B4 / Scenario 2: Provider batch contained duplicate or missing/empty
    /// native `call_id`s on host-owned function calls.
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
