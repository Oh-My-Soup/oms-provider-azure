//! Error definitions for `oms-provider-azure` (RFC-0001 v5 §4.4 Slot 1, B4, B5, R19).

use std::time::Duration;

use oms_contracts::{ContractError, LogicalCallId};
pub use oms_provider_support::MalformedCorrelationKind;
use oms_provider_support::{
    ErrorCodeField, ErrorScrub, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    REDACTED_CREDENTIAL, ThinkingLoopDetection, ThinkingLoopKind, UnresolvedContribution,
    WireCallIdConflict, retry::StreamReceiverClosed,
};
use oms_sdk::SdkError;
use thiserror::Error;
use zeroize::Zeroizing;

/// Error values of Azure responses.
pub(crate) const ERROR_FORMAT: JsonErrorFormat = JsonErrorFormat::new(ErrorCodeField::Code)
    .with_scrub(ErrorScrub {
        label: scrub_error_label,
        message: scrub_error_message,
        raw_body: scrub_raw_body_excerpt,
    });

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
    /// A caller supplied a request option that this provider cannot represent safely.
    #[error("invalid Azure OpenAI Responses request argument: {0}")]
    InvalidArgument(String),

    /// Native Azure Entra ID, Managed Identity `IMDS`, or Azure CLI authentication error.
    ///
    /// Never contains raw API keys, client secrets, or bearer tokens (`R19`, `CS-54`, `CS-56`).
    #[error("Azure authentication failed: {0}")]
    Auth(String),

    /// Streaming or finalized model reasoning entered a degenerate loop caught by
    /// [`oms_provider_support::ThinkingLoopDetector`].
    #[error("Azure OpenAI Responses thinking loop detected ({kind:?}): {detection}")]
    ThinkingLoopDetected {
        detection: ThinkingLoopDetection,
        kind: Option<ThinkingLoopKind>,
    },

    /// HTTP credential broker returned a non-2xx status code.
    #[error(
        "Azure OpenAI Responses HTTP error {status} (code={provider_code:?}, retryable={retryable}): {body_excerpt}"
    )]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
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

    /// The request must contain a prompt contribution whose text is gone.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Inline image validation, size cap, digest verification, or payload resolution failed.
    #[error(transparent)]
    ImageEncode(#[from] ImageEncodeError),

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

    /// Returns `true` if this error was caused by [`oms_provider_support::ThinkingLoopDetector`].
    pub const fn is_thinking_loop(&self) -> bool {
        matches!(self, Self::ThinkingLoopDetected { .. })
    }

    /// Returns `true` if this error is a native Azure authentication chain failure.
    pub const fn is_auth_error(&self) -> bool {
        matches!(self, Self::Auth(_))
    }

    /// Whether the server no longer has the response that the request continues.
    ///
    /// The server rejects such a request before it generates anything, so sending the full
    /// history instead does not repeat work.
    pub fn is_lost_response(&self) -> bool {
        match self {
            Self::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                ..
            } => names_lost_response(*status, provider_code.as_deref(), body_excerpt),
            Self::ProviderResponseFailed {
                code: Some(code), ..
            } => is_lost_response_code(code),
            _ => false,
        }
    }

    /// Whether the server refused encrypted reasoning: it cannot read an item, it wants the
    /// output that followed one, or the model or API version does not support them.
    pub(crate) fn is_rejected_reasoning(&self) -> bool {
        const INVALID_CONTENT: &str = "invalid_encrypted_content";
        match self {
            Self::HttpStatus {
                status: 400,
                provider_code,
                body_excerpt,
                ..
            } => {
                let message = body_excerpt.to_ascii_lowercase();
                provider_code.as_deref() == Some(INVALID_CONTENT)
                    || message.contains("encrypted")
                    || message.contains("required following item")
                    || message.contains("include")
            }
            Self::ProviderResponseFailed { code, .. } => code.as_deref() == Some(INVALID_CONTENT),
            _ => false,
        }
    }
}

fn is_lost_response_code(code: &str) -> bool {
    code.eq_ignore_ascii_case("previous_response_not_found")
        || code.eq_ignore_ascii_case("response_not_found")
}

/// Whether an HTTP error means that the response a request continues expired or was evicted.
pub(crate) fn names_lost_response(status: u16, code: Option<&str>, message: &str) -> bool {
    if status != 404 && status != 400 {
        return false;
    }
    let message = message.to_ascii_lowercase();
    code.is_some_and(is_lost_response_code)
        || message.contains("previous_response_not_found")
        || message.contains("previous_response_id")
        || message.contains("previous response")
        // A bare 404 on a continuation turn whose body mentions response not found / expired.
        || (status == 404 && (message.contains("not found") || message.contains("expired")))
}

impl From<WireCallIdConflict> for AzureError {
    fn from(error: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            logical_call_ids: vec![error.logical_call_id],
            native_call_id: Some(scrub_error_label(error.call_id.as_str())),
            detail: error.to_string(),
        }
    }
}

impl From<LogicalCallIdsExhausted> for AzureError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<StreamReceiverClosed> for AzureError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<AzureError> for SdkError {
    fn from(err: AzureError) -> Self {
        match err {
            AzureError::Broker(sdk_err) => sdk_err,
            AzureError::Contract(contract_err) => Self::Contract(contract_err),
            AzureError::InvalidConfig(msg) | AzureError::InvalidArgument(msg) => {
                Self::InvalidArgument(msg)
            }
            AzureError::HttpStatus {
                status,
                ref provider_code,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow =
                    is_azure_context_overflow(status, provider_code.as_deref(), body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            AzureError::ProviderResponseFailed {
                ref code,
                ref message,
            } => {
                let (status, retryable) = classify_azure_stream_error(code.as_deref());
                let context_overflow = is_azure_context_overflow(status, code.as_deref(), message);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            AzureError::ImageEncode(img_err) => match &img_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(img_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. }
                | ImageEncodeError::DigestMismatch(_) => Self::InvalidArgument(img_err.to_string()),
            },
            AzureError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            AzureError::MalformedNativeCorrelation { .. }
            | AzureError::IdOverflow(_)
            | AzureError::Auth(_)
            | AzureError::ThinkingLoopDetected { .. }
            | AzureError::MalformedResponse(_)
            | AzureError::Json(_)
            | AzureError::UnresolvedContribution(_) => Self::Internal(err.to_string()),
        }
    }
}

/// Classify an Azure Responses in-stream `response.failed` / `error` code into a synthetic HTTP
/// status and retryability flag (`CS-85`).
pub(crate) fn classify_azure_stream_error(code: Option<&str>) -> (u16, bool) {
    let Some(raw) = code else {
        return (400, false);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "rate_limit_exceeded" | "too_many_requests" => (429, true),
        "server_is_overloaded"
        | "slow_down"
        | "overloaded"
        | "overloaded_error"
        | "service_unavailable" => (503, true),
        "server_error" | "internal_error" => (500, true),
        "authentication_error" | "invalid_api_key" | "unauthorized" => (401, false),
        "permission_denied" | "forbidden" | "insufficient_quota" => (403, false),
        "not_found"
        | "model_not_found"
        | "deployment_not_found"
        | "previous_response_not_found"
        | "response_not_found" => (404, false),
        "request_too_large" => (413, false),
        _ => (400, false),
    }
}

/// Whether the body of an HTTP error names a reason that no retry can fix: a context overflow or an
/// exhausted quota.
pub(crate) fn is_final_http_error(status: u16, code: Option<&str>, message: &str) -> bool {
    code == Some("insufficient_quota") || is_azure_context_overflow(status, code, message)
}

/// Detect Azure `OpenAI` Responses context-window overflow rejections without misclassifying rate
/// limits or token-per-minute quota errors.
fn is_azure_context_overflow(status: u16, code: Option<&str>, message: &str) -> bool {
    if status == 429
        || code.is_some_and(|raw| {
            raw.eq_ignore_ascii_case("rate_limit_exceeded")
                || raw.eq_ignore_ascii_case("too_many_requests")
        })
    {
        return false;
    }
    if code.is_some_and(|raw| raw.eq_ignore_ascii_case("context_length_exceeded")) {
        return true;
    }
    if !matches!(status, 400 | 413) {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("per min") || lower.contains("per minute") || lower.contains("rate limit") {
        return false;
    }
    lower.contains("context_length_exceeded")
        || lower.contains("maximum context length")
        || lower.contains("exceeds the context window")
        || lower.contains("exceed the model's maximum context")
        || lower.contains("prompt is too long")
        || lower.contains("input is too long")
        || lower.contains("context window")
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
            out.push_str(REDACTED_CREDENTIAL);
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
    oms_provider_support::scrub_error_message(&scrub_azure_api_keys(raw))
}

/// Scrub and bound a short upstream value (error code, tool name or native ID) for error text.
pub(crate) fn scrub_error_label(raw: &str) -> String {
    oms_provider_support::scrub_error_label(&scrub_azure_api_keys(raw))
}

/// Scrub and bound an upstream error message, additionally redacting any explicit secret literals.
pub(crate) fn scrub_error_message_with_literals(raw: &str, literals: &[&str]) -> String {
    let mut sanitized = Zeroizing::new(raw.to_owned());
    for literal in literals {
        if !literal.is_empty() && sanitized.contains(literal) {
            sanitized = Zeroizing::new(sanitized.replace(literal, REDACTED_CREDENTIAL));
        }
    }
    scrub_error_message(&sanitized)
}

/// Scrub and bound an error body that carried no usable error message.
fn scrub_raw_body_excerpt(body: &[u8]) -> String {
    oms_provider_support::scrub_raw_body_excerpt(
        scrub_azure_api_keys(&String::from_utf8_lossy(body)).as_bytes(),
    )
}
