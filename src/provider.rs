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
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan,
    ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{
    ImageDetail, ImagePayloadResolver, ProjectionOutline, ResponseBody, RetryPolicy,
    StreamHealConfig, ThinkingLoopConfig, estimate_plan_tokens,
    retry::{
        EventGate, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
        RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker, classify_http_response,
        classify_turn_completion, execute_pre_delta_with_retry, is_retryable_sdk_error,
        run_pre_delta_turn,
    },
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::{Mutex, mpsc};

use crate::{
    compaction::{
        AzureCompactionOptions, AzureCompactionResult, EncodedAzureCompactionRequest,
        encode_azure_compaction_request, parse_azure_compaction_response, validate_operation_id,
    },
    config::{
        AzureOpenAiResponsesConfig, Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator,
        PROVIDER_ID, PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedResponsesRequest, RequestReplayStrategy,
        effective_model, encode_azure_responses_request_with_options,
    },
    error::{
        AzureError, ERROR_FORMAT, classify_azure_stream_error, is_final_http_error,
        names_lost_response,
    },
    parse::{
        AzureStreamGuards, ParseContext, StreamHealHook, ThinkingLoopHook, parse_response_gated,
        race_receiver_closed,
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
        self.build_http_request_with_epochs(encoded, plan, self.epoch_provider.current_epochs())
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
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
        self.build_compaction_http_request_with_epochs(
            encoded,
            plan,
            self.epoch_provider.current_epochs(),
        )
    }

    fn build_compaction_http_request_with_epochs(
        &self,
        encoded: &EncodedAzureCompactionRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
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
        let epochs = self.epoch_provider.current_epochs();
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
            |_attempt_num| self.execute_compaction_attempt(&encoded, plan, epochs),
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
        epochs: EpochSnapshot,
    ) -> PreDeltaAttemptOutcome<AzureCompactionResult, AzureError> {
        let http_req = match self.build_compaction_http_request_with_epochs(encoded, plan, epochs) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let stream_resp = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => {
                let is_retryable = is_retryable_sdk_error(&sdk_err);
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
            let classification =
                classify_http_response(status, &stream_resp.headers, self.clock.now_unix_ms());
            let body = ResponseBody::new(stream_resp);
            let error_bytes = body.read_error_body().await;
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_bytes);
            // The body can name a reason that no retry can fix, whatever the headers say.
            let classification =
                if is_final_http_error(status, provider_code.as_deref(), &body_excerpt) {
                    RetryableHttpOutcome::NonRetryable { status }
                } else {
                    classification
                };
            let error = AzureError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                retryable: classification.is_retryable(),
                retry_after: classification.retry_after(),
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

        // Once HTTP 200 has arrived, transport errors must not automatically replay compaction.
        let body = ResponseBody::new(stream_resp);
        let bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(AzureError::Broker(sdk_err));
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
    /// without it. All requests of the turn share one retry budget.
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
        if event_tx.is_closed() {
            return Err(AzureError::StreamReceiverClosed);
        }

        let turn = Turn {
            plan: &plan,
            request_options: &request_options,
            connection_epoch: self.connection_epoch(),
            // Snapshot epochs ONCE at turn start so policy/lease changes during backoff fail closed
            // with StaleEpoch at the broker instead of silently re-authorizing a retry.
            epochs: self.epoch_provider.current_epochs(),
            event_tx: &event_tx,
        };
        let refused = Refused {
            reasoning: self.no_encrypted_reasoning.load(Ordering::Relaxed),
            ..Refused::default()
        };
        let request = Mutex::new(TurnRequest {
            encoded: self.encode_turn(&turn, refused)?,
            refused,
        });

        let result = run_pre_delta_turn(
            &self.config.retry_policy,
            &CancelSignal::never(),
            self.clock.as_ref(),
            &TokioRetrySleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => {
                    AttemptError::BeforeOutput(if event_tx.is_closed() {
                        AzureError::StreamReceiverClosed
                    } else {
                        AzureError::Broker(SdkError::Cancelled(
                            "Azure OpenAI Responses request cancelled during retry backoff"
                                .to_owned(),
                        ))
                    })
                }
                PreDeltaRetryError::Attempt(attempt_err) => attempt_err,
            },
            |closed| AttemptError::BeforeOutput(AzureError::from(closed)),
            |_attempt_num, ack_tracker| self.send_turn_attempt(&turn, &request, ack_tracker),
        )
        .await
        .map_err(AttemptError::into_error)?;

        if request.into_inner().refused.include {
            self.no_encrypted_reasoning.store(true, Ordering::Relaxed);
        }
        Ok(result)
    }

    fn encode_turn(
        &self,
        turn: &Turn<'_>,
        refused: Refused,
    ) -> Result<EncodedResponsesRequest, AzureError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(turn.connection_epoch)
            .with_force_full_history_fallback(refused.continuation)
            .with_request_options(turn.request_options)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(refused.reasoning);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            options = options.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            options = options.with_image_detail(detail);
        }
        encode_azure_responses_request_with_options(&self.config, turn.plan, &options)
    }

    /// Run one attempt of the retry policy.
    ///
    /// When the server refuses a part of the request, the request without it is sent inside the
    /// same attempt. A second run of the retry policy would start with a new budget.
    async fn send_turn_attempt(
        &self,
        turn: &Turn<'_>,
        request: &Mutex<TurnRequest>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, AttemptError> {
        // Attempts run one after another, so nothing else waits for this lock.
        let mut request = request.lock().await;
        let TurnRequest { encoded, refused } = &mut *request;

        loop {
            let outcome = self
                .execute_single_attempt(encoded, turn, ack_tracker.clone())
                .await;
            let (PreDeltaAttemptOutcome::FatalError(error)
            | PreDeltaAttemptOutcome::RetryableError { error, .. }) = &outcome
            else {
                return outcome;
            };

            // Never replay after any observable assistant delta was already emitted (R9/R13).
            if error.emitted_any_delta() || !refused.note(encoded, error.error()) {
                return outcome;
            }

            *encoded = match self.encode_turn(turn, *refused) {
                Ok(next) => next,
                Err(error) => {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(error));
                }
            };
        }
    }

    async fn execute_single_attempt(
        &self,
        encoded: &EncodedResponsesRequest,
        turn: &Turn<'_>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, AttemptError> {
        let event_tx = turn.event_tx;
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(
                AzureError::StreamReceiverClosed,
            ));
        }

        let http_req = match self.build_http_request_with_epochs(encoded, turn.plan, turn.epochs) {
            Ok(req) => req,
            Err(error) => {
                return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(error));
            }
        };

        let stream_resp =
            match race_receiver_closed(self.http_broker.execute_http_stream(http_req), event_tx)
                .await
            {
                Ok(Ok(resp)) => resp,
                Ok(Err(sdk_err)) => {
                    if event_tx.is_closed() {
                        return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(
                            AzureError::StreamReceiverClosed,
                        ));
                    }
                    // Never retry TimedOut (the request may still be running on Azure); only retry
                    // pre-response ConnectionLost before any HTTP response headers arrive.
                    let is_retryable = is_retryable_sdk_error(&sdk_err);
                    let error = AttemptError::BeforeOutput(AzureError::Broker(sdk_err));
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
                    return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(error));
                }
            };

        let status = stream_resp.status;
        if !(200..300).contains(&status) {
            if event_tx.is_closed() {
                return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(
                    AzureError::StreamReceiverClosed,
                ));
            }
            let classification =
                classify_http_response(status, &stream_resp.headers, self.clock.now_unix_ms());
            let body = ResponseBody::new(stream_resp);
            let error_bytes = match race_receiver_closed(body.read_error_body(), event_tx).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(error));
                }
            };
            if event_tx.is_closed() {
                return PreDeltaAttemptOutcome::FatalError(AttemptError::BeforeOutput(
                    AzureError::StreamReceiverClosed,
                ));
            }
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_bytes);
            // The body can name a reason that no retry can fix, whatever the headers say.
            let classification =
                if is_final_http_error(status, provider_code.as_deref(), &body_excerpt) {
                    RetryableHttpOutcome::NonRetryable { status }
                } else {
                    classification
                };
            let error = AttemptError::BeforeOutput(AzureError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                retryable: classification.is_retryable(),
                retry_after: classification.retry_after(),
            });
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
            connection_epoch: turn.connection_epoch,
            turn_id: turn.plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            delivered_injection_ids: encoded.delivered_injection_ids.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let allow_continuation = self.config.store_responses != Some(false);
        let body = ResponseBody::new(stream_resp);
        let mut gate = EventGate::pre_delta_with_ack(event_tx, ack_tracker);
        let parsed = parse_response_gated(
            body,
            &parse_ctx,
            allow_continuation,
            &self.logical_call_ids,
            event_tx,
            &mut gate,
            self.replay_store.as_ref(),
            &self.stream_guards,
        )
        .await;
        let emitted_any_delta = gate.emitted_any_delta();

        match parsed {
            Ok(result) => {
                if event_tx.is_closed() {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError::from_parts(
                        AzureError::StreamReceiverClosed,
                        emitted_any_delta,
                    ));
                }
                classify_turn_completion(result, gate)
            }
            Err(error) => {
                if event_tx.is_closed() {
                    return PreDeltaAttemptOutcome::FatalError(AttemptError::from_parts(
                        AzureError::StreamReceiverClosed,
                        emitted_any_delta,
                    ));
                }
                let is_retryable = !emitted_any_delta && is_retryable_stream_error(&error);
                let attempt_err = AttemptError::from_parts(error, emitted_any_delta);
                if is_retryable {
                    PreDeltaAttemptOutcome::RetryableError {
                        error: attempt_err,
                        emitted_any_delta: false,
                        retry_after: None,
                    }
                } else {
                    PreDeltaAttemptOutcome::FatalError(attempt_err)
                }
            }
        }
    }
}

/// The values that all requests of one turn share.
struct Turn<'a> {
    plan: &'a ProviderRequestPlan,
    request_options: &'a ModelRequestOptions,
    connection_epoch: ConnectionEpoch,
    epochs: EpochSnapshot,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
}

/// The next request of a turn.
struct TurnRequest {
    encoded: EncodedResponsesRequest,
    refused: Refused,
}

/// The parts of a request that the server refused, so that the next request leaves them out.
#[derive(Debug, Clone, Copy, Default)]
struct Refused {
    /// The server lost the response that the request continued.
    continuation: bool,
    /// The server refused stored encrypted reasoning, or the wish to get some.
    reasoning: bool,
    /// The request had no stored reasoning, so the server refused the wish to get some.
    include: bool,
}

impl Refused {
    /// Note the part of `encoded` that `error` refuses. Returns `false` when there is none.
    ///
    /// Each case changes the next request so that the case cannot occur again.
    fn note(&mut self, encoded: &EncodedResponsesRequest, error: &AzureError) -> bool {
        if encoded.strategy == RequestReplayStrategy::Continuation && error.is_lost_response() {
            self.continuation = true;
            return true;
        }

        if encoded.uses_encrypted_reasoning() && error.is_rejected_reasoning() {
            self.reasoning = true;
            self.include = !encoded.has_encrypted_reasoning_input;
            return true;
        }

        false
    }
}

enum AttemptError {
    BeforeOutput(AzureError),
    AfterOutput(AzureError),
}

impl AttemptError {
    const fn from_parts(error: AzureError, emitted_any_delta: bool) -> Self {
        if emitted_any_delta {
            Self::AfterOutput(error)
        } else {
            Self::BeforeOutput(error)
        }
    }

    const fn emitted_any_delta(&self) -> bool {
        matches!(self, Self::AfterOutput(_))
    }

    const fn error(&self) -> &AzureError {
        match self {
            Self::BeforeOutput(error) | Self::AfterOutput(error) => error,
        }
    }

    fn into_error(self) -> AzureError {
        match self {
            Self::BeforeOutput(error) | Self::AfterOutput(error) => error,
        }
    }
}

fn is_retryable_stream_error(error: &AzureError) -> bool {
    match error {
        AzureError::ProviderResponseFailed { code, .. } => {
            classify_azure_stream_error(code.as_deref()).1
        }
        AzureError::MalformedNativeCorrelation { .. }
        | AzureError::IdOverflow(_)
        | AzureError::InvalidConfig(_)
        | AzureError::Auth(_)
        | AzureError::ThinkingLoopDetected { .. }
        | AzureError::HttpStatus { .. }
        | AzureError::MalformedResponse(_)
        | AzureError::Json(_)
        | AzureError::UnresolvedContribution(_)
        | AzureError::ImageEncode(_)
        | AzureError::StreamReceiverClosed
        | AzureError::Contract(_)
        | AzureError::Broker(_) => false,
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
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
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
