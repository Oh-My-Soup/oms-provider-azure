//! `oms-provider-azure` — Azure `OpenAI` Responses API Provider for OMS v2 (Slot 1,
//! RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Brokered HTTP & Credential Isolation (`R19`, `B5`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   supporting both `AzureAuthKind::ApiKeyHeader` (`api-key: <secret>`) and
//!   `AzureAuthKind::EntraBearer` (`Authorization: Bearer <secret>`) with explicit
//!   [`oms_contracts::RedirectPolicy::DenyAll`] (or `SameOriginOnly`). Rejects
//!   embedded `?api-key=` query parameters fail-closed and never holds or logs raw
//!   API keys or Entra ID bearer tokens.
//! - **Azure Deployment Routing & Endpoint Normalization**: Parses
//!   `AZURE_OPENAI_DEPLOYMENT_NAME_MAP` (`parse_azure_deployment_name_map`), routes
//!   deployment names cleanly via `resolve_deployment_name`, and resolves both Azure v1
//!   `/openai/v1/responses` and legacy `?api-version=` endpoints via `resolve_azure_endpoint`.
//! - **Strict Correlation Separation & B4 Enforcement (Scenario 2)**: Separates
//!   checked monotonic `LogicalCallId`, native `ProviderCallId`, native `ProviderItemId`,
//!   and `ExecutionOwner`; rejects duplicate, conflicting or missing/empty native `call_id`s
//!   fail-closed before execution without fabricating synthetic IDs.
//! - **Refused and filtered turns**: A turn with a refusal or a content filter stop returns
//!   no text, tool calls, replay attachments or continuation.
//! - **Error text**: Upstream error text is scrubbed of credential patterns, then size limited.
//! - **Valid Continuation & Clean Full-History Fallback (Scenario 12)**: Uses
//!   `previous_response_id` + delta items when continuation is valid and cleanly drops
//!   `previous_response_id` for full canonical replay on pre-flight expiry/mismatch OR
//!   server-side `404`/`previous_response_not_found` eviction with zero duplicated native input.
//! - **Encrypted reasoning**: Reasoning items with `encrypted_content` are kept in a
//!   [`ReplayPayloadStore`] and sent back as the text that arrived, but only for the same
//!   endpoint, account and deployment family.
//! - **Bounded Pre-Delta Transient HTTP & Empty-Completion Retry (`R9`, `R13`)**: Retries
//!   transient HTTP statuses (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`), honors
//!   `Retry-After` / `retry-after-ms`, and retries benign empty completions strictly before
//!   any observable assistant delta is emitted downstream.
//! - **Multimodal `ImageRef` Native Wire Encoding**: Validates image MIME allowlist, size
//!   caps, and `blob:sha256:` digests fail-closed via [`ImagePayloadResolver`] and emits native
//!   Azure `OpenAI` Responses `input_image` data-URI blocks.
//! - **Wave 0 `ModelRequestOptions`**: Implements [`oms_sdk::Provider::stream_turn_with_options`]
//!   mapping `ServiceTier`, `CacheRetention`, and supported `SamplingParams` (`temperature`,
//!   `top_p`, `max_output_tokens`; omitting unsupported Responses top-level `top_k` and
//!   `stop`) onto wire requests while keeping `stream_turn` backwards-compatible.
//! - **Streaming**: Events are sent as the response arrives.
//! - **UTF-8-Safe Chunked SSE Parsing**: Incrementally buffers raw bytes across network
//!   chunk boundaries so multi-byte UTF-8 characters split across frames decode losslessly.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod replay;

pub use config::{
    AZURE_OPENAI_RESPONSES_API_FAMILY, AtomicEpochProvider, AzureAuthKind,
    AzureOpenAiResponsesConfig, AzureReasoningEffort, AzureReasoningSummary, AzureServiceTier,
    Clock, DEFAULT_COMPAT_CLASS, DEFAULT_CONTINUATION_TTL_MS, DEFAULT_ENCODING_REV,
    DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    PROVIDER_ID, PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider,
    SystemClock, model_family, parse_azure_deployment_name_map, resolve_azure_endpoint,
    resolve_deployment_name,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedImageBlock, EncodedResponsesRequest,
    FallbackReason, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryContributionResolver, InMemoryImagePayloadResolver, RequestReplayStrategy,
    compute_projection_digest, effective_model, encode_azure_responses_request,
    encode_azure_responses_request_with_options, encode_tool_descriptor, encode_tool_outcome,
};
pub use error::{AzureError, MalformedCorrelationKind};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    AzureCallCorrelation, AzureReplayPayload, AzureSseParser, ParseContext,
    build_replay_attachments, is_sse_response, parse_responses_body, parse_responses_chunks,
    parse_responses_stream,
};
pub use provider::{AzureOpenAiResponsesProvider, is_continuation_expired_http_error};
pub use replay::{InMemoryReplayPayloadStore, ReplayPayloadStore, SignedReasoningPayload};
