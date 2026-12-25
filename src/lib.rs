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
//! - **Native Azure Entra ID Auth Chain (`[P1-04]`)**: 4-tier [`AzureAuthChain`]
//!   (`AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_BEARER_TOKEN` -> Service Principal
//!   client-credentials via `login.microsoftonline.com` with `RedirectPolicy::DenyAll` ->
//!   opt-in `IMDS` `169.254.169.254` with `Metadata: true` -> opt-in `az` CLI fallback)
//!   registering bearer tokens and API keys strictly through
//!   [`oms_security_runtime::ScopedHttpCredentialBroker`] with zeroized transient secrets.
//! - **Remote Compaction (`compact_remote`)**: Azure `OpenAI` Responses `/responses/compact`
//!   encoding, response parsing, bounded pre-delta retry, and durable
//!   [`oms_contracts::ReplayMode::NativeCompaction`] attachment storage.
//! - **Streaming Guard Hooks**: Configurable [`AzureStreamGuards`] wiring
//!   [`oms_provider_support::ThinkingLoopDetector`] and
//!   [`oms_provider_support::StreamMarkupHealer`] into SSE and JSON parsing while preserving
//!   100% Wave 1 backwards compatibility.
//! - **Streaming**: Events are sent as the response arrives.
//! - **UTF-8-Safe Chunked SSE Parsing**: Incrementally buffers raw bytes across network
//!   chunk boundaries so multi-byte UTF-8 characters split across frames decode losslessly.

#![forbid(unsafe_code)]

pub mod auth;
pub mod compaction;
pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod replay;

pub use auth::{
    AzureAuthChain, AzureAuthChainConfig, AzureBrokerTarget, AzureBrokeredCredential,
    AzureCliOutput, AzureCliRunner, AzureCredentialSource, AzureEnvSource,
    AzureManagedIdentitySelector, DEFAULT_AZURE_CLI_PROGRAM, DEFAULT_AZURE_CLI_TIMEOUT_MS,
    DEFAULT_AZURE_COGNITIVE_RESOURCE, DEFAULT_AZURE_COGNITIVE_SCOPE, DEFAULT_ENTRA_AUTHORITY_URL,
    DEFAULT_ENTRA_TIMEOUT_MS, DEFAULT_IMDS_API_VERSION, DEFAULT_IMDS_ENDPOINT_URL,
    DEFAULT_IMDS_TIMEOUT_MS, DEFAULT_TOKEN_REFRESH_SKEW_MS, ENV_AZURE_CLIENT_ID,
    ENV_AZURE_CLIENT_SECRET, ENV_AZURE_OPENAI_API_KEY, ENV_AZURE_OPENAI_BEARER_TOKEN,
    ENV_AZURE_OPENAI_ENTRA_TOKEN, ENV_AZURE_TENANT_ID, HARD_MAX_AZURE_CLI_TIMEOUT_MS,
    HARD_MAX_ENTRA_TIMEOUT_MS, HARD_MAX_IMDS_TIMEOUT_MS, MAX_AZURE_SECRET_BYTES,
    MAX_CLI_OUTPUT_BYTES, MapEnvSource, ProcessEnvSource, TokioAzureCliRunner, ZeroizingSecret,
};
pub use compaction::{
    AzureCompactionItem, AzureCompactionOptions, AzureCompactionReplayPayload,
    AzureCompactionResult, EncodedAzureCompactionRequest, encode_azure_compaction_request,
    parse_azure_compaction_response, resolve_azure_compact_endpoint,
};
pub use config::{
    AZURE_OPENAI_RESPONSES_API_FAMILY, AtomicEpochProvider, AzureAuthKind,
    AzureOpenAiResponsesConfig, AzureReasoningEffort, AzureReasoningSummary, AzureServiceTier,
    CacheRetention, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_CONTINUATION_TTL_MS, DEFAULT_ENCODING_REV,
    DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    PROVIDER_ID, PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, ServiceTier,
    StaticEpochProvider, SystemClock, model_family, parse_azure_deployment_name_map,
    resolve_azure_endpoint, resolve_deployment_name,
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
pub use oms_provider_support::{
    DsmlHealMode, StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind,
};
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    AzureCallCorrelation, AzureReplayPayload, AzureSseParser, AzureStreamGuards, ParseContext,
    StreamHealHook, ThinkingLoopHook, build_replay_attachments, is_sse_response,
    parse_responses_body, parse_responses_body_with_guards, parse_responses_chunks,
    parse_responses_chunks_with_guards, parse_responses_stream, parse_responses_stream_with_guards,
};
pub use provider::{AzureOpenAiResponsesProvider, is_continuation_expired_http_error};
pub use replay::{InMemoryReplayPayloadStore, ReplayPayloadStore, SignedReasoningPayload};
