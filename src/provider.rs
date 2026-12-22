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
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{ProjectionOutline, ResponseBody, estimate_plan_tokens};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        AzureOpenAiResponsesConfig, Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedResponsesRequest, RequestReplayStrategy,
        effective_model, encode_azure_responses_request_with_options,
    },
    error::{AzureError, ERROR_FORMAT, names_lost_response},
    parse::{ParseContext, parse_response},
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
    replay_store: Arc<dyn ReplayPayloadStore>,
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
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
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

    /// Supply the store for replay payloads, such as encrypted reasoning items. The default store
    /// is in memory.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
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
    /// Events are sent as the response arrives. When the server refuses encrypted reasoning, the
    /// request is sent once more without it.
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        let connection_epoch = self.connection_epoch();
        let mut lost_response = false;
        let mut omit_reasoning = self.no_encrypted_reasoning.load(Ordering::Relaxed);
        let mut include_was_rejected = false;

        loop {
            let mut options = EncodeOptions::new(self.clock.now_unix_ms())
                .with_connection_epoch(connection_epoch)
                .with_force_full_history_fallback(lost_response);
            if !omit_reasoning {
                options = options.with_replay_store(self.replay_store.as_ref());
            }
            if let Some(resolver) = &self.contribution_resolver {
                options = options.with_contribution_resolver(resolver.as_ref());
            }
            let encoded =
                encode_azure_responses_request_with_options(&self.config, &plan, &options)?;

            let error = match self
                .send_encoded(&encoded, &plan, connection_epoch, &event_tx)
                .await
            {
                Ok(result) => {
                    if include_was_rejected {
                        self.no_encrypted_reasoning.store(true, Ordering::Relaxed);
                    }
                    return Ok(result);
                }
                Err(error) => error,
            };

            // Each case changes the next request so that the case cannot occur again.
            if encoded.strategy == RequestReplayStrategy::Continuation && error.is_lost_response() {
                lost_response = true;
            } else if encoded.uses_encrypted_reasoning() && error.is_rejected_reasoning() {
                omit_reasoning = true;
                include_was_rejected = encoded.verbatim_input.is_empty();
            } else {
                return Err(error);
            }
        }
    }

    async fn send_encoded(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
        connection_epoch: ConnectionEpoch,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AzureError> {
        let http_req = self.build_http_request(encoded, plan)?;
        let body = ResponseBody::new(self.http_broker.execute_http_stream(http_req).await?);

        let status = body.status();
        if !(200..300).contains(&status) {
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            return Err(AzureError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            });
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
        parse_response(
            body,
            &parse_ctx,
            &self.logical_call_ids,
            event_tx,
            self.replay_store.as_ref(),
        )
        .await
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
}

/// Detect whether an Azure `OpenAI` Responses HTTP error indicates an expired or evicted
/// `previous_response_id` continuation (RFC-0001 Scenario 12).
pub fn is_continuation_expired_http_error(status: u16, body: &[u8]) -> bool {
    let (code, excerpt) = ERROR_FORMAT.read_http_error(body);
    names_lost_response(status, code.as_deref(), &excerpt)
}
