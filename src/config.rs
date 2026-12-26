//! Azure `OpenAI` Responses configuration, deployment-name mapping, endpoint resolution,
//! and brokered auth modes (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5), with the epoch, clock and
//! `LogicalCallId` items that the provider accepts.

use std::collections::BTreeMap;

pub use oms_contracts::{CacheRetention, ServiceTier};
use oms_contracts::{
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
pub use oms_provider_support::{ImageDetail, LogicalCallIdAllocator, RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::AzureError;

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-azure";

/// Stable provider identifier returned by [`oms_sdk::Provider::provider_id`].
pub const PROVIDER_ID: &str = "azure-openai-responses";

/// Package version of `oms-provider-azure`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const AZURE_OPENAI_RESPONSES_API_FAMILY: &str = "azure_openai_responses";

/// Default prefix of the model compatibility class in [`ReplayCompatibilityKey`]. The
/// [`model_family`] of the deployment follows it.
pub const DEFAULT_COMPAT_CLASS: &str = "azure-openai-responses-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "responses-v1";

/// Default limit in milliseconds for the response headers and for each pause in the response body.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;
/// Default aggregate raw-image byte budget for one Azure Responses request.
pub const DEFAULT_MAX_REQUEST_IMAGE_BYTES: usize = oms_provider_support::MAX_INLINE_IMAGE_BYTES;

/// Family of a deployment for [`ReplayCompatibilityKey`]: its name without the date of a model
/// snapshot, such as `gpt-5.4` for `gpt-5.4-2026-03-05`.
///
/// Deployments with different names are different families, because encrypted reasoning of one
/// model need not be readable for another.
pub fn model_family(deployment_name: &str) -> String {
    const SNAPSHOT_DATE: &[u8] = b"-dddd-dd-dd";

    let mut family = deployment_name.trim().to_ascii_lowercase();
    if let Some((name, date)) = family
        .len()
        .checked_sub(SNAPSHOT_DATE.len())
        .and_then(|start| family.split_at_checked(start))
    {
        let is_date = date.bytes().zip(SNAPSHOT_DATE).all(|(byte, shape)| {
            if *shape == b'd' {
                byte.is_ascii_digit()
            } else {
                byte == *shape
            }
        });
        if is_date && !name.is_empty() {
            let family_len = name.len();
            family.truncate(family_len);
        }
    }
    family
}

/// Parse an Azure `OpenAI` deployment-name map string (`model_a=dep_a,model_b=dep_b`),
/// trimming whitespace and skipping empty or malformed entries cleanly.
///
/// Faithfully mirrors upstream `parseAzureDeploymentNameMap` in
/// `packages/ai/src/providers/openai-shared.ts`.
pub fn parse_azure_deployment_name_map(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((model_id, deployment_name)) = trimmed.split_once('=') else {
            continue;
        };
        let model_id = model_id.trim();
        let deployment_name = deployment_name.trim();
        if model_id.is_empty() || deployment_name.is_empty() || deployment_name.contains('=') {
            continue;
        }
        map.insert(model_id.to_owned(), deployment_name.to_owned());
    }
    map
}

/// Brokered authentication scheme for Azure `OpenAI` Responses endpoints.
///
/// Raw API keys and Microsoft Entra ID bearer tokens are NEVER held in
/// [`AzureOpenAiResponsesConfig`] or emitted by provider code; credentials are
/// injected strictly at the transport boundary by [`oms_sdk::HttpCredentialBroker`]
/// using an opaque [`SecretHandleId`] (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureAuthKind {
    /// Azure `OpenAI` API key injected by the broker into the `api-key` header.
    #[default]
    ApiKeyHeader,
    /// Microsoft Entra ID bearer token injected by the broker into
    /// `authorization` with `"Bearer "` prefix.
    EntraBearer,
}

impl AzureAuthKind {
    /// Header name passed to [`oms_contracts::HttpBrokerRequest::credential_header`].
    pub const fn credential_header(self) -> &'static str {
        match self {
            Self::ApiKeyHeader => "api-key",
            Self::EntraBearer => "authorization",
        }
    }

    /// Optional prefix passed to [`oms_contracts::HttpBrokerRequest::credential_prefix`].
    pub const fn credential_prefix(self) -> Option<&'static str> {
        match self {
            Self::ApiKeyHeader => None,
            Self::EntraBearer => Some("Bearer "),
        }
    }
}

/// Reasoning effort level serialized into Azure Responses `reasoning.effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureReasoningEffort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl AzureReasoningEffort {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Reasoning summary verbosity serialized into Azure Responses `reasoning.summary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

impl AzureReasoningSummary {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

/// Azure `OpenAI` Responses `service_tier` request setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureServiceTier {
    Auto,
    Default,
    Flex,
    Priority,
}

impl AzureServiceTier {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }

    /// Map a canonical [`ServiceTier`] contract hint onto the corresponding Azure Responses tier.
    ///
    /// Returns `None` for [`ServiceTier::Default`] so callers can fall back to the provider
    /// configuration default.
    pub const fn from_service_tier(tier: ServiceTier) -> Option<Self> {
        match tier {
            ServiceTier::Default => None,
            ServiceTier::Fast | ServiceTier::UltraFast => Some(Self::Priority),
            ServiceTier::Slow => Some(Self::Flex),
        }
    }
}

/// Configuration for [`crate::AzureOpenAiResponsesProvider`].
///
/// Strictly stores an opaque [`SecretHandleId`] rather than raw API keys or Entra ID
/// bearer tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureOpenAiResponsesConfig {
    /// Azure `OpenAI` resource name (e.g. `"my-org-openai"` -> `https://my-org-openai.openai.azure.com/openai/v1/responses`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azure_resource_name: Option<String>,
    /// Explicit Azure `OpenAI` base or Responses URL (takes precedence over `azure_resource_name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azure_base_url: Option<String>,
    /// Optional legacy or explicit `?api-version={version}` query parameter.
    /// Omit (`None`) for pure Azure `OpenAI` v1 `/openai/v1/responses` endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azure_api_version: Option<String>,
    /// Optional explicit Azure deployment name overriding both `deployment_name_map` and `model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azure_deployment_name: Option<String>,
    /// Mapping from logical model ID to Azure deployment name (`model=deployment`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub deployment_name_map: BTreeMap<String, String>,
    /// Default logical model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key or Entra bearer token bytes!).
    pub secret_handle: SecretHandleId,
    /// Brokered auth scheme (`api-key` header vs Entra ID `Authorization: Bearer`).
    #[serde(default)]
    pub auth_kind: AzureAuthKind,
    /// Prefix of the model compatibility class in [`ReplayCompatibilityKey`]. The
    /// [`model_family`] of the deployment follows it.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit `max_output_tokens` ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system/developer instructions override sent via Responses `instructions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Optional reasoning effort (`minimal` / `low` / `medium` / `high` / `xhigh`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<AzureReasoningEffort>,
    /// Optional reasoning summary verbosity (`auto` / `concise` / `detailed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<AzureReasoningSummary>,
    /// Optional Azure Responses `service_tier`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<AzureServiceTier>,
    /// Default prompt-cache retention hint (`in_memory` / `24h`) when per-request
    /// [`oms_contracts::ModelRequestOptions::cache_retention`] is [`CacheRetention::Default`].
    #[serde(default, skip_serializing_if = "is_default_cache_retention")]
    pub cache_retention: CacheRetention,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed per B5).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Limit in milliseconds for the response headers and for each pause in the response body.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional TTL in milliseconds for ephemeral [`oms_contracts::Continuation`] handles.
    #[serde(default = "default_continuation_ttl_ms")]
    pub continuation_ttl_ms: Option<u64>,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Optional Azure Responses `store` flag (`Some(true)` / `Some(false)` / `None` to omit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_responses: Option<bool>,
    /// Optional vision detail hint forwarded on native `input_image` blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_detail: Option<ImageDetail>,
    /// Aggregate raw-image byte budget for one request. Newest images are kept first and older
    /// images that exceed the remaining budget degrade to text placeholders.
    #[serde(default = "default_max_request_image_bytes")]
    pub max_request_image_bytes: usize,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy (`R9`, `R13`).
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}
const fn default_max_request_image_bytes() -> usize {
    DEFAULT_MAX_REQUEST_IMAGE_BYTES
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for an `Option<u64>` field must return the field type"
)]
const fn default_continuation_ttl_ms() -> Option<u64> {
    Some(DEFAULT_CONTINUATION_TTL_MS)
}

const fn default_true() -> bool {
    true
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires a shared reference parameter"
)]
const fn is_default_cache_retention(retention: &CacheRetention) -> bool {
    matches!(retention, CacheRetention::Default)
}

impl AzureOpenAiResponsesConfig {
    /// Create a configuration targeting an Azure `OpenAI` resource name
    /// (`https://{resource}.openai.azure.com/openai/v1/responses`) with secure defaults
    /// (`RedirectPolicy::DenyAll`, `AzureAuthKind::ApiKeyHeader`, SSE streaming enabled).
    pub fn from_resource(
        azure_resource_name: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            azure_resource_name: Some(azure_resource_name.into()),
            azure_base_url: None,
            azure_api_version: None,
            azure_deployment_name: None,
            deployment_name_map: BTreeMap::new(),
            model: model.into(),
            account_affinity,
            secret_handle,
            auth_kind: AzureAuthKind::ApiKeyHeader,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            reasoning_effort: None,
            reasoning_summary: None,
            service_tier: None,
            cache_retention: CacheRetention::Default,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
            image_detail: None,
            max_request_image_bytes: DEFAULT_MAX_REQUEST_IMAGE_BYTES,
            retry_policy: RetryPolicy::default(),
        }
    }

    /// Create a configuration targeting an explicit Azure `OpenAI` base or Responses URL
    /// with secure defaults (`RedirectPolicy::DenyAll`, `AzureAuthKind::ApiKeyHeader`,
    /// SSE streaming enabled).
    pub fn from_base_url(
        azure_base_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            azure_resource_name: None,
            azure_base_url: Some(azure_base_url.into()),
            azure_api_version: None,
            azure_deployment_name: None,
            deployment_name_map: BTreeMap::new(),
            model: model.into(),
            account_affinity,
            secret_handle,
            auth_kind: AzureAuthKind::ApiKeyHeader,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            reasoning_effort: None,
            reasoning_summary: None,
            service_tier: None,
            cache_retention: CacheRetention::Default,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
            image_detail: None,
            max_request_image_bytes: DEFAULT_MAX_REQUEST_IMAGE_BYTES,
            retry_policy: RetryPolicy::default(),
        }
    }

    pub fn with_auth_kind(mut self, auth_kind: AzureAuthKind) -> Self {
        self.auth_kind = auth_kind;
        self
    }

    pub fn with_api_version(mut self, api_version: impl Into<String>) -> Self {
        self.azure_api_version = Some(api_version.into());
        self
    }

    pub fn with_deployment_name(mut self, deployment_name: impl Into<String>) -> Self {
        self.azure_deployment_name = Some(deployment_name.into());
        self
    }

    pub fn with_deployment_name_map(mut self, map: BTreeMap<String, String>) -> Self {
        self.deployment_name_map = map;
        self
    }

    pub fn with_deployment_name_map_str(mut self, raw: &str) -> Self {
        self.deployment_name_map = parse_azure_deployment_name_map(raw);
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_reasoning_effort(mut self, effort: AzureReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn with_reasoning_summary(mut self, summary: AzureReasoningSummary) -> Self {
        self.reasoning_summary = Some(summary);
        self
    }

    pub fn with_service_tier(mut self, tier: AzureServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    /// Map a canonical [`ServiceTier`] onto `service_tier` (`Fast`/`UltraFast` -> `Priority`,
    /// `Slow` -> `Flex`, `Default` -> `None`).
    pub const fn with_contract_service_tier(mut self, tier: ServiceTier) -> Self {
        self.service_tier = AzureServiceTier::from_service_tier(tier);
        self
    }

    /// Configure the default [`CacheRetention`] hint sent as `prompt_cache_retention`.
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.cache_retention = cache_retention;
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_continuation_ttl_ms(mut self, ttl_ms: Option<u64>) -> Self {
        self.continuation_ttl_ms = ttl_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_store_responses(mut self, store: Option<bool>) -> Self {
        self.store_responses = store;
        self
    }

    /// Configure the vision detail hint sent on native `input_image` blocks.
    pub const fn with_image_detail(mut self, image_detail: ImageDetail) -> Self {
        self.image_detail = Some(image_detail);
        self
    }

    /// Configure the aggregate raw-image budget for one request.
    pub const fn with_max_request_image_bytes(mut self, max_bytes: usize) -> Self {
        self.max_request_image_bytes = max_bytes;
        self
    }

    /// Configure the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Resolve the Azure deployment name for `model` using the precedence:
    /// 1. Explicit `azure_deployment_name`
    /// 2. `deployment_name_map` lookup for `model`
    /// 3. `model` itself (falling back to `self.model` when blank).
    pub fn resolve_deployment_name(&self, model: &str) -> String {
        resolve_deployment_name(self, model)
    }

    /// Resolve and validate the Azure `OpenAI` Responses endpoint URL.
    pub fn resolve_endpoint(&self) -> Result<Url, AzureError> {
        resolve_azure_endpoint(self)
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), AzureError> {
        let _ = resolve_azure_endpoint(self)?;
        if self.model.trim().is_empty() {
            return Err(AzureError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if let Some(ref dep) = self.azure_deployment_name {
            if dep.trim().is_empty() {
                return Err(AzureError::InvalidConfig(
                    "azure_deployment_name must not be empty when set".to_owned(),
                ));
            }
        }
        if self.compat_class.trim().is_empty() {
            return Err(AzureError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(AzureError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(AzureError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if self.max_request_image_bytes == 0
            || self.max_request_image_bytes > oms_provider_support::MAX_INLINE_IMAGE_BYTES
        {
            return Err(AzureError::InvalidConfig(format!(
                "max_request_image_bytes must be in 1..={}",
                oms_provider_support::MAX_INLINE_IMAGE_BYTES
            )));
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(AzureError::InvalidConfig(
                    "Azure OpenAI Responses provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// and ephemeral `Continuation` validity (RFC-0001 §4.4 Slot 1), for the default model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for(&self.model)
    }

    /// The [`ReplayCompatibilityKey`] of requests to `model`, which depends on its deployment.
    pub fn compatibility_key_for(&self, model: &str) -> ReplayCompatibilityKey {
        let endpoint = resolve_azure_endpoint(self).map_or_else(
            |_| {
                self.azure_base_url
                    .clone()
                    .or_else(|| self.azure_resource_name.clone())
                    .unwrap_or_default()
            },
            |url| url.to_string(),
        );
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: AZURE_OPENAI_RESPONSES_API_FAMILY.to_owned(),
            endpoint,
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!(
                "{}/{}",
                self.compat_class,
                model_family(&resolve_deployment_name(self, model))
            ),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Resolve the Azure deployment name for `model` matching upstream `resolveDeploymentName`.
pub fn resolve_deployment_name(config: &AzureOpenAiResponsesConfig, model: &str) -> String {
    if let Some(ref explicit) = config.azure_deployment_name {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    let effective = {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            config.model.trim()
        } else {
            trimmed
        }
    };
    if let Some(mapped) = config.deployment_name_map.get(effective) {
        let trimmed = mapped.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    effective.to_owned()
}

/// Resolve and strictly validate the Azure `OpenAI` Responses endpoint URL.
///
/// Supports:
/// - Azure v1 Responses endpoint derived from `azure_resource_name`:
///   `https://{resource}.openai.azure.com/openai/v1/responses`
/// - Explicit `azure_base_url` normalized cleanly (e.g. `/openai/v1` -> `/openai/v1/responses`,
///   `/openai` -> `/openai/responses`, root host -> `/openai/v1/responses`, or an already-complete
///   `.../responses` URL)
/// - Optional legacy `?api-version={version}` query parameter
///
/// Enforces RFC-0001 R19 / B5 fail-closed:
/// - Rejects any embedded credential query parameter (`?api-key=`, `?api_key=`, `?apikey=`,
///   `?key=`, `?access_token=`, `?token=`, `?authorization=`)
/// - Rejects embedded URL userinfo (`user:pass@host`), non-HTTP(S) schemes, fragments,
///   and path traversal (`..`, `%2e`, `%2f`, `%5c`)
/// - Rejects malformed resource names or API versions.
pub fn resolve_azure_endpoint(config: &AzureOpenAiResponsesConfig) -> Result<Url, AzureError> {
    let mut url = if let Some(ref raw_base) = config.azure_base_url {
        let trimmed = raw_base.trim();
        if trimmed.is_empty() {
            return Err(AzureError::InvalidConfig(
                "azure_base_url must not be empty when provided".to_owned(),
            ));
        }
        validate_raw_url_path_no_traversal(raw_base)?;
        // The URL is not shown, because it can contain a password or a key.
        let parsed = Url::parse(trimmed)
            .map_err(|err| AzureError::InvalidConfig(format!("invalid azure_base_url: {err}")))?;
        validate_base_url_security(&parsed)?;
        normalize_azure_responses_path(parsed)
    } else if let Some(ref raw_resource) = config.azure_resource_name {
        let resource = validate_azure_resource_name(raw_resource)?;
        let built = format!("https://{resource}.openai.azure.com/openai/v1/responses");
        Url::parse(&built).map_err(|err| {
            AzureError::InvalidConfig(format!(
                "failed to construct Azure endpoint for resource `{resource}`: {err}"
            ))
        })?
    } else {
        return Err(AzureError::InvalidConfig(
            "either azure_base_url or azure_resource_name must be configured".to_owned(),
        ));
    };

    if let Some(ref raw_version) = config.azure_api_version {
        let api_version = validate_azure_api_version(raw_version)?;
        let existing_versions: Vec<String> = url
            .query_pairs()
            .filter(|(key, _)| key.eq_ignore_ascii_case("api-version"))
            .map(|(_, value)| value.into_owned())
            .collect();
        if existing_versions.is_empty() {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        } else if existing_versions
            .iter()
            .any(|version| version != api_version)
        {
            return Err(AzureError::InvalidConfig(format!(
                "conflicting api-version in azure_base_url ({existing_versions:?}) and azure_api_version (`{api_version}`)"
            )));
        }
    }

    // Re-validate final assembled URL fail-closed.
    validate_base_url_security(&url)?;
    Ok(url)
}

fn validate_azure_resource_name(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 63 {
        return Err(AzureError::InvalidConfig(
            "azure_resource_name must be 1..=63 characters".to_owned(),
        ));
    }
    if trimmed.starts_with('-') || trimmed.ends_with('-') {
        return Err(AzureError::InvalidConfig(format!(
            "azure_resource_name `{trimmed}` must not start or end with '-'"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    {
        return Err(AzureError::InvalidConfig(format!(
            "azure_resource_name `{trimmed}` may only contain ASCII letters, digits, and '-'"
        )));
    }
    Ok(trimmed)
}

pub(crate) fn validate_azure_api_version(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(AzureError::InvalidConfig(
            "azure_api_version must be 1..=64 characters".to_owned(),
        ));
    }
    if trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(AzureError::InvalidConfig(format!(
            "azure_api_version `{trimmed}` contains invalid characters"
        )));
    }
    Ok(trimmed)
}

pub(crate) fn validate_raw_url_path_no_traversal(raw: &str) -> Result<(), AzureError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must not contain ASCII control characters".to_owned(),
        ));
    }
    if raw.contains('\\') {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must not contain backslashes".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    let after_scheme = trimmed
        .get(..8)
        .filter(|prefix| prefix.eq_ignore_ascii_case("https://"))
        .and_then(|_| trimmed.get(8..))
        .or_else(|| {
            trimmed
                .get(..7)
                .filter(|prefix| prefix.eq_ignore_ascii_case("http://"))
                .and_then(|_| trimmed.get(7..))
        })
        .ok_or_else(|| {
            AzureError::InvalidConfig(
                "Azure endpoint URL must start with explicit https:// or http://".to_owned(),
            )
        })?;
    let before_query_or_fragment = after_scheme.split(['?', '#']).next().unwrap_or("");
    if before_query_or_fragment.is_empty() || before_query_or_fragment.starts_with('/') {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must include a non-empty authority after scheme://".to_owned(),
        ));
    }
    let raw_path = before_query_or_fragment
        .find('/')
        .map_or("", |idx| before_query_or_fragment.split_at(idx).1);
    let lower = raw_path.to_ascii_lowercase();
    if raw_path.split('/').any(|seg| seg == ".." || seg == ".")
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
    {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL path must not contain traversal segments".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_base_url_security(url: &Url) -> Result<(), AzureError> {
    match url.scheme() {
        "https" | "http" => {}
        other => {
            return Err(AzureError::InvalidConfig(format!(
                "unsupported Azure endpoint scheme `{other}`; only https and http are permitted"
            )));
        }
    }
    if url.host_str().is_none() {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must contain a host".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must not contain embedded userinfo (user:pass@host)".to_owned(),
        ));
    }
    if url.fragment().is_some() {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL must not contain a fragment".to_owned(),
        ));
    }
    let raw_path = url.path();
    let lower_path = raw_path.to_ascii_lowercase();
    if raw_path.split('/').any(|seg| seg == ".." || seg == ".")
        || raw_path.contains('\\')
        || lower_path.contains("%2e")
        || lower_path.contains("%2f")
        || lower_path.contains("%5c")
    {
        return Err(AzureError::InvalidConfig(
            "Azure endpoint URL path must not contain traversal segments".to_owned(),
        ));
    }

    // RFC-0001 R19: Strictly reject any embedded credential query parameters fail-closed.
    for (key, _) in url.query_pairs() {
        let lower = key.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "api-key" | "api_key" | "apikey" | "key" | "access_token" | "token" | "authorization"
        ) {
            return Err(AzureError::InvalidConfig(format!(
                "Azure endpoint URL must NOT embed credential query parameter `{key}`; use opaque SecretHandleId"
            )));
        }
    }
    if let Some(raw_q) = url.query() {
        let lower_q = raw_q.to_ascii_lowercase();
        for forbidden in ["api-key=", "api_key=", "apikey=", "access_token="] {
            if lower_q.contains(forbidden) {
                return Err(AzureError::InvalidConfig(
                    "Azure endpoint URL must NOT embed credentials in query string; use opaque SecretHandleId"
                        .to_owned(),
                ));
            }
        }
    }

    Ok(())
}

fn normalize_azure_responses_path(mut url: Url) -> Url {
    let trimmed_path = url.path().trim_end_matches('/');
    let normalized = if trimmed_path.is_empty() {
        "/openai/v1/responses".to_owned()
    } else if trimmed_path.ends_with("/responses") {
        trimmed_path.to_owned()
    } else {
        format!("{trimmed_path}/responses")
    };
    url.set_path(&normalized);
    url
}
