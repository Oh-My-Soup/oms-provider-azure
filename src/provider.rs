//! [`AzureOpenAiResponsesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{
    ImageDetail, ImagePayloadResolver, ProjectionOutline, ResponseBody, RetryPolicy,
    StreamHealConfig, ThinkingLoopConfig, estimate_plan_tokens,
    retry::{
        PreDeltaAttemptOutcome, PreDeltaRetryError, RetryableHttpOutcome, classify_http_response,
        evaluate_empty_completion_retry, execute_pre_delta_with_retry,
    },
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::{mpsc, watch};

use crate::{
    compaction::{
        AzureCompactionOptions, AzureCompactionResult, EncodedAzureCompactionRequest,
        encode_azure_compaction_request, parse_azure_compaction_response, validate_operation_id,
    },
    config::{
        AzureOpenAiResponsesConfig, Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedResponsesRequest, RequestReplayStrategy,
        effective_model, encode_azure_responses_request_with_options,
    },
    error::{AzureError, ERROR_FORMAT, names_lost_response},
    parse::{
        AzureStreamGuards, GatedTurnError, GatedTurnOutput, ParseContext, StreamHealHook,
        ThinkingLoopHook, parse_response_gated, race_receiver_closed,
    },
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
};

/// Azure `OpenAI` Responses API provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or Microsoft Entra ID bearer tokens.
/// - NEVER emits `api-key` or `authorization` headers directly; delegates credential injection
///   to the host broker with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct AzureOpenAiResponsesProvider {
    config: AzureOpenAiResponsesConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    image_detail: Option<ImageDetail>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    stream_guards: AzureStreamGuards,
    /// The server refused to return encrypted reasoning, so later requests do not ask for it.
    no_encrypted_reasoning: AtomicBool,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "output shows only the provider id, config and connection epoch; host handles and the call id allocator stay out"
)]
impl fmt::Debug for AzureOpenAiResponsesProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AzureOpenAiResponsesProvider")
            .field("provider_id", &PROVIDER_ID)
            .field("config", &self.config)
            .field("connection_epoch", &self.connection_epoch())
            .finish()
    }
}

impl AzureOpenAiResponsesProvider {
    /// Construct a validated [`AzureOpenAiResponsesProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: AzureOpenAiResponsesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, AzureError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            image_detail: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            stream_guards: AzureStreamGuards::disabled(),
            no_encrypted_reasoning: AtomicBool::new(false),
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s
    /// stored outside `CanonicalMessage` bodies.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an [`ImagePayloadResolver`] used to validate and inline-encode canonical
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks as native `input_image` data URIs.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Supply an optional [`ImageDetail`] hint forwarded on encoded `input_image` blocks.
    pub const fn with_image_detail(mut self, detail: ImageDetail) -> Self {
        self.image_detail = Some(detail);
        self
    }

    /// Override the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Return the active bounded pre-delta [`RetryPolicy`].
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.config.retry_policy
    }

    /// Supply the store for replay payloads, such as encrypted reasoning items. The default store
    /// is in memory.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Attach [`AzureStreamGuards`] (`ThinkingLoopDetector` and/or `StreamMarkupHealer`) applied
    /// to streamed and non-streamed responses.
    pub fn with_stream_guards(mut self, guards: AzureStreamGuards) -> Self {
        self.stream_guards = guards;
        self
    }

    /// Enable or disable [`oms_provider_support::ThinkingLoopDetector`] on this provider.
    pub const fn with_thinking_loop_config(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.stream_guards.thinking_loop_config = config;
        self
    }

    /// Enable or disable [`oms_provider_support::StreamMarkupHealer`] on this provider.
    pub const fn with_stream_heal_config(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_guards.stream_heal_config = config;
        self
    }

    /// Register an observer hook fired when [`oms_provider_support::ThinkingLoopDetector`] trips.
    pub fn with_thinking_loop_hook(mut self, hook: ThinkingLoopHook) -> Self {
        self.stream_guards.on_thinking_loop = Some(hook);
        self
    }

    /// Register an observer hook fired whenever [`oms_provider_support::StreamMarkupHealer`]
    /// produces healed output or strips leaked internal markup.
    pub fn with_stream_heal_hook(mut self, hook: StreamHealHook) -> Self {
        self.stream_guards.on_stream_heal = Some(hook);
        self
    }

    /// Borrow the active [`AzureStreamGuards`] configuration.
    pub const fn stream_guards(&self) -> &AzureStreamGuards {
        &self.stream_guards
    }

    /// Override the initial [`ConnectionEpoch`] stamped on produced continuations.
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &AzureOpenAiResponsesConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Increment the active [`ConnectionEpoch`] using checked non-wrapping arithmetic,
    /// invalidating any ephemeral continuations tied to earlier connection epochs.
    pub fn bump_connection_epoch(&self) -> Result<ConnectionEpoch, AzureError> {
        let mut current = self.connection_epoch.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(1)
                .ok_or_else(|| AzureError::IdOverflow("connection_epoch overflow".to_owned()))?;
            match self.connection_epoch.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(ConnectionEpoch::new(next)),
                Err(observed) => current = observed,
            }
        }
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Azure `OpenAI` Responses request.
    ///
    /// Strictly passes [`AzureOpenAiResponsesConfig::secret_handle`] and [`crate::AzureAuthKind`]
    /// (`api-key` or `authorization: Bearer `) to the host broker and NEVER embeds raw
    /// credentials in `headers`, `url`, or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, AzureError> {
        let body_bytes = encoded.body_bytes()?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );
        if let Some(ref routing_key) = plan.cache_routing_key {
            headers.insert(
                "x-oms-prompt-cache-key".to_owned(),
                routing_key.as_str().to_owned(),
            );
        }

        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_kind.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_kind
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Azure `OpenAI` Responses remote
    /// compaction (`/responses/compact`) call.
    ///
    /// Strictly delegates `api-key` or Entra `Authorization: Bearer` injection to the host broker
    /// via [`AzureOpenAiResponsesConfig::secret_handle`] with explicit [`oms_contracts::RedirectPolicy`].
    pub fn build_compaction_http_request(
        &self,
        encoded: &EncodedAzureCompactionRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, AzureError> {
        let body_bytes = encoded.body_bytes()?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if let Some(ref routing_key) = plan.cache_routing_key {
            headers.insert(
                "x-oms-prompt-cache-key".to_owned(),
                routing_key.as_str().to_owned(),
            );
        }
        if let Some(ref operation_id) = encoded.operation_id {
            let validated = validate_operation_id(operation_id)?;
            headers.insert("x-client-request-id".to_owned(), validated);
        }

        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_kind.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_kind
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Execute an Azure `OpenAI` Responses remote compaction (`/responses/compact`) call through
    /// the brokered HTTP boundary with bounded pre-delta transient retry, persisting the resulting
    /// [`ReplayMode::NativeCompaction`] attachment into [`ReplayPayloadStore`].
    pub async fn compact_remote(
        &self,
        plan: &ProviderRequestPlan,
        compaction_options: &AzureCompactionOptions,
    ) -> Result<AzureCompactionResult, AzureError> {
        let connection_epoch = self.connection_epoch();
        let mut encode_opts = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(connection_epoch)
            .with_force_full_history_fallback(true)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(self.no_encrypted_reasoning.load(Ordering::Relaxed));
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            encode_opts = encode_opts.with_image_detail(detail);
        }

        let encoded =
            encode_azure_compaction_request(&self.config, plan, &encode_opts, compaction_options)?;
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();

        execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            },
            |_attempt_num| self.execute_compaction_attempt(&encoded, plan, &retry_policy),
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => AzureError::Broker(SdkError::Cancelled(
                "Azure OpenAI Responses compaction cancelled during retry backoff".to_owned(),
            )),
            PreDeltaRetryError::Attempt(err) => err,
        })
    }

    async fn execute_compaction_attempt(
        &self,
        encoded: &EncodedAzureCompactionRequest,
        plan: &ProviderRequestPlan,
        retry_policy: &RetryPolicy,
    ) -> PreDeltaAttemptOutcome<AzureCompactionResult, AzureError> {
        let http_req = match self.build_compaction_http_request(encoded, plan) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let stream_resp = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => {
                let is_retryable = matches!(sdk_err, SdkError::TimedOut(_));
                let error = AzureError::Broker(sdk_err);
                return if is_retryable {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after: None,
                    }
                } else {
                    PreDeltaAttemptOutcome::FatalError(error)
                };
            }
        };

        let status = stream_resp.status;
        if !(200..300).contains(&status) {
            let classification = classify_http_response(
                status,
                &stream_resp.headers,
                self.clock.now_unix_ms(),
                retry_policy,
            );
            let body = ResponseBody::new(stream_resp);
            let error_bytes = body.read_error_body().await;
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_bytes);
            let error = AzureError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            };
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                    PreDeltaAttemptOutcome::FatalError(error)
                }
            };
        }

        let body = ResponseBody::new(stream_resp);
        let bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            Err(sdk_err) => {
                let is_retryable = matches!(sdk_err, SdkError::TimedOut(_));
                let error = AzureError::Broker(sdk_err);
                return if is_retryable {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after: None,
                    }
                } else {
                    PreDeltaAttemptOutcome::FatalError(error)
                };
            }
        };

        match parse_azure_compaction_response(
            &bytes,
            plan.turn_id,
            encoded,
            Some(self.replay_store.as_ref()),
        ) {
            Ok(result) => PreDeltaAttemptOutcome::Completed(result),
            Err(error) => PreDeltaAttemptOutcome::FatalError(error),
        }
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let compat_key = self
            .config
            .compatibility_key_for(effective_model(&self.config, plan));

        let mut outline = ProjectionOutline::new(&plan.messages);
        // A SignedBlock attachment covers the whole input of its turn, and its reasoning is only
        // sent with the assistant message that it belongs to, so it does not keep any message
        // from compaction.
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.compatibility_key == compat_key && att.replay_mode == ReplayMode::NativeCompaction
        }));
        outline.mark_exchange_ends();
        if let Some(continuation) = &plan.continuation {
            outline.mark_acknowledged_prefix(&continuation.acknowledged_input);
        }
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "forbid_plaintext_downgrade_of_signed_payloads",
                "fallback_full_history_without_previous_response_id_on_invalidation",
            ],
            estimate_plan_tokens(plan, self.config.instructions_override.as_deref(), true),
        )
    }

    /// Execute a streaming provider turn returning the strongly typed [`AzureError`].
    ///
    /// Implements Scenario 12 cleanly on BOTH pre-flight invalidation (expired TTL,
    /// mismatched projection digest / connection epoch) AND server-side continuation
    /// eviction (`404` or `400` with `previous_response_not_found`), retrying once with
    /// full canonical history and zero `previous_response_id`.
    ///
    /// Applies bounded pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/
    /// `504`/`529` and `Retry-After`) and benign empty-completion retry ONLY before any
    /// observable assistant delta is emitted (`R9`, `R13`). Events are sent as the response
    /// arrives. When the server refuses encrypted reasoning, the request is sent once more
    /// without it.
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::default(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with additive [`ModelRequestOptions`]
    /// (`ServiceTier`, `CacheRetention`, `SamplingParams`) returning the strongly typed
    /// [`AzureError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        request_options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        request_options.validate()?;
        let connection_epoch = self.connection_epoch();
        let mut lost_response = false;
        let mut omit_reasoning = self.no_encrypted_reasoning.load(Ordering::Relaxed);
        let mut include_was_rejected = false;

        loop {
            if event_tx.is_closed() {
                return Err(AzureError::StreamReceiverClosed);
            }
            let mut options = EncodeOptions::new(self.clock.now_unix_ms())
                .with_connection_epoch(connection_epoch)
                .with_force_full_history_fallback(lost_response)
                .with_request_options(&request_options)
                .with_replay_store(self.replay_store.as_ref())
                .with_omit_encrypted_reasoning(omit_reasoning);
            if let Some(resolver) = &self.contribution_resolver {
                options = options.with_contribution_resolver(resolver.as_ref());
            }
            if let Some(resolver) = &self.image_resolver {
                options = options.with_image_resolver(resolver.as_ref());
            }
            if let Some(detail) = self.image_detail {
                options = options.with_image_detail(detail);
            }
            let encoded =
                encode_azure_responses_request_with_options(&self.config, &plan, &options)?;

            let attempt_err = match self
                .send_encoded_with_retry(&encoded, &plan, connection_epoch, &event_tx)
                .await
            {
                Ok(result) => {
                    if include_was_rejected {
                        self.no_encrypted_reasoning.store(true, Ordering::Relaxed);
                    }
                    return Ok(result);
                }
                Err(attempt_err) => attempt_err,
            };

            // Each case changes the next request so that the case cannot occur again,
            // and never replays after any observable assistant delta was already emitted (R9/R13).
            if !attempt_err.emitted_any_delta
                && encoded.strategy == RequestReplayStrategy::Continuation
                && attempt_err.error.is_lost_response()
            {
                lost_response = true;
            } else if !attempt_err.emitted_any_delta
                && encoded.uses_encrypted_reasoning()
                && attempt_err.error.is_rejected_reasoning()
            {
                omit_reasoning = true;
                include_was_rejected = !encoded.has_encrypted_reasoning_input;
            } else {
                return Err(attempt_err.error);
            }
        }
    }

    async fn send_encoded_with_retry(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
        connection_epoch: ConnectionEpoch,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AttemptError> {
        if event_tx.is_closed() {
            return Err(AttemptError {
                error: AzureError::StreamReceiverClosed,
                emitted_any_delta: false,
            });
        }
        let retry_policy = self.config.retry_policy;
        let (cancel_tx, cancel) = CancelSignal::channel();

        let outcome = execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_or_cancel_on_close(delay, event_tx, &cancel_tx),
            |_attempt_num| async move {
                self.execute_single_attempt(
                    encoded,
                    plan,
                    connection_epoch,
                    event_tx,
                    &retry_policy,
                )
                .await
            },
        )
        .await;

        match outcome {
            Ok(AttemptCompletion {
                result,
                deferred_events,
            }) => {
                if event_tx.is_closed() {
                    return Err(AttemptError {
                        error: AzureError::StreamReceiverClosed,
                        emitted_any_delta: false,
                    });
                }
                for event in deferred_events {
                    event_tx.send(event).await.map_err(|_| AttemptError {
                        error: AzureError::StreamReceiverClosed,
                        emitted_any_delta: true,
                    })?;
                }
                Ok(result)
            }
            Err(PreDeltaRetryError::Cancelled) => Err(AttemptError {
                error: if event_tx.is_closed() {
                    AzureError::StreamReceiverClosed
                } else {
                    AzureError::Broker(SdkError::Cancelled(
                        "Azure OpenAI Responses request cancelled during retry backoff".to_owned(),
                    ))
                },
                emitted_any_delta: false,
            }),
            Err(PreDeltaRetryError::Attempt(attempt_err)) => Err(attempt_err),
        }
    }

    async fn execute_single_attempt(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
        connection_epoch: ConnectionEpoch,
        event_tx: &mpsc::Sender<ProviderEvent>,
        retry_policy: &RetryPolicy,
    ) -> PreDeltaAttemptOutcome<AttemptCompletion, AttemptError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(AttemptError {
                error: AzureError::StreamReceiverClosed,
                emitted_any_delta: false,
            });
        }

        let http_req = match self.build_http_request(encoded, plan) {
            Ok(req) => req,
            Err(error) => {
                return PreDeltaAttemptOutcome::FatalError(AttemptError {
                    error,
                    emitted_any_delta: false,
                });
            }
        };

        let stream_resp =
            match race_receiver_closed(self.http_broker.execute_http_stream(http_req), event_tx)
                .await
            {
                Ok(Ok(resp)) => resp,
                Ok(Err(sdk_err)) => {
                    if event_tx.is_closed() {
                        return PreDeltaAttemptOutcome::FatalError(AttemptError {
                            error: AzureError::StreamReceiverClosed,
                            emitted_any_delta: false,
                        });
                    }
                    let is_retryable = matches!(sdk_err, SdkError::TimedOut(_));
                    let error = AttemptError {
                        error: AzureError::Broker(sdk_err),
                        emitted_any_delta: false,
                    };
                    return if is_retryable {
                        PreDeltaAttemptOutcome::RetryableError {
                            error,
                            emitted_any_delta: false,
                            retry_after: None,
                        }
                    } else {
                        PreDeltaAttemptOutcome::FatalError(error)
                    };
                }
                Err(error) => {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError {
                        error,
                        emitted_any_delta: false,
                    });
                }
            };

        let status = stream_resp.status;
        if !(200..300).contains(&status) {
            if event_tx.is_closed() {
                return PreDeltaAttemptOutcome::FatalError(AttemptError {
                    error: AzureError::StreamReceiverClosed,
                    emitted_any_delta: false,
                });
            }
            let classification = classify_http_response(
                status,
                &stream_resp.headers,
                self.clock.now_unix_ms(),
                retry_policy,
            );
            let body = ResponseBody::new(stream_resp);
            let error_bytes = match race_receiver_closed(body.read_error_body(), event_tx).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError {
                        error,
                        emitted_any_delta: false,
                    });
                }
            };
            if event_tx.is_closed() {
                return PreDeltaAttemptOutcome::FatalError(AttemptError {
                    error: AzureError::StreamReceiverClosed,
                    emitted_any_delta: false,
                });
            }
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_bytes);
            let error = AttemptError {
                error: AzureError::HttpStatus {
                    status,
                    provider_code,
                    body_excerpt,
                },
                emitted_any_delta: false,
            };
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                    PreDeltaAttemptOutcome::FatalError(error)
                }
            };
        }

        let parse_ctx = ParseContext {
            connection_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            delivered_injection_ids: encoded.delivered_injection_ids.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let allow_continuation = self.config.store_responses != Some(false);
        let body = ResponseBody::new(stream_resp);
        match parse_response_gated(
            body,
            &parse_ctx,
            allow_continuation,
            &self.logical_call_ids,
            event_tx,
            self.replay_store.as_ref(),
            &self.stream_guards,
        )
        .await
        {
            Ok(GatedTurnOutput {
                result,
                deferred_events,
                emitted_any_delta,
            }) => {
                if event_tx.is_closed() {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError {
                        error: AzureError::StreamReceiverClosed,
                        emitted_any_delta,
                    });
                }
                let decision = evaluate_empty_completion_retry(
                    &result,
                    emitted_any_delta,
                    0,
                    Duration::ZERO,
                    retry_policy,
                    0.0,
                );
                let completion = AttemptCompletion {
                    result,
                    deferred_events,
                };
                if decision.should_retry() {
                    PreDeltaAttemptOutcome::EmptyCompletion {
                        result: completion,
                        emitted_any_delta,
                    }
                } else {
                    PreDeltaAttemptOutcome::Completed(completion)
                }
            }
            Err(GatedTurnError {
                error,
                emitted_any_delta,
            }) => {
                if event_tx.is_closed() {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError {
                        error: AzureError::StreamReceiverClosed,
                        emitted_any_delta,
                    });
                }
                let is_retryable = is_retryable_stream_error(&error);
                let attempt_err = AttemptError {
                    error,
                    emitted_any_delta,
                };
                if is_retryable {
                    PreDeltaAttemptOutcome::RetryableError {
                        error: attempt_err,
                        emitted_any_delta,
                        retry_after: None,
                    }
                } else {
                    PreDeltaAttemptOutcome::FatalError(attempt_err)
                }
            }
        }
    }
}

async fn sleep_or_cancel_on_close(
    delay: Duration,
    event_tx: &mpsc::Sender<ProviderEvent>,
    cancel_tx: &watch::Sender<bool>,
) {
    if event_tx.is_closed() {
        let _previous = cancel_tx.send_replace(true);
        return;
    }
    if delay.is_zero() {
        return;
    }
    if race_receiver_closed(tokio::time::sleep(delay), event_tx)
        .await
        .is_err()
    {
        let _previous = cancel_tx.send_replace(true);
    }
}

struct AttemptCompletion {
    result: ProviderTurnResult,
    deferred_events: Vec<ProviderEvent>,
}

struct AttemptError {
    error: AzureError,
    emitted_any_delta: bool,
}

fn is_retryable_stream_error(error: &AzureError) -> bool {
    match error {
        AzureError::Broker(SdkError::TimedOut(_)) => true,
        AzureError::ProviderResponseFailed {
            code: Some(code), ..
        } => {
            code.eq_ignore_ascii_case("server_error")
                || code.eq_ignore_ascii_case("rate_limit_exceeded")
                || code.eq_ignore_ascii_case("overloaded")
                || code.eq_ignore_ascii_case("service_unavailable")
        }
        // Thinking-loop interruptions and all other errors never retry blindly inside the provider.
        _ => false,
    }
}

#[async_trait]
impl Provider for AzureOpenAiResponsesProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

/// Detect whether an Azure `OpenAI` Responses HTTP error indicates an expired or evicted
/// `previous_response_id` continuation (RFC-0001 Scenario 12).
pub fn is_continuation_expired_http_error(status: u16, body: &[u8]) -> bool {
    let (code, excerpt) = ERROR_FORMAT.read_http_error(body);
    names_lost_response(status, code.as_deref(), &excerpt)
}
