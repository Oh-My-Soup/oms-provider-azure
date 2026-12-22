//! Azure `OpenAI` Responses configuration, deployment-name mapping, endpoint resolution,
//! brokered auth modes, epoch fencing, clock abstraction, and checked `LogicalCallId`
//! allocation (RFC-0001 v5 §2.2, §4.3, §4.4 Slot 1, R19, B5).

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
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

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "azure-openai-responses-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "responses-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;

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
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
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
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed per B5).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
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
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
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
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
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
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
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
    /// and ephemeral `Continuation` validity (RFC-0001 §4.4 Slot 1).
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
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
            model_compat_class: self.compat_class.clone(),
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
        validate_raw_url_path_no_traversal(trimmed)?;
        let parsed = Url::parse(trimmed).map_err(|err| {
            AzureError::InvalidConfig(format!("invalid azure_base_url `{trimmed}`: {err}"))
        })?;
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

fn validate_azure_api_version(raw: &str) -> Result<&str, AzureError> {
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

fn validate_raw_url_path_no_traversal(raw: &str) -> Result<(), AzureError> {
    if let Some(after_scheme) = raw.split_once("://").map(|(_, rest)| rest) {
        let path_and_more = after_scheme
            .find('/')
            .map_or("", |idx| after_scheme.split_at(idx).1);
        let raw_path = path_and_more.split(['?', '#']).next().unwrap_or("");
        let lower = raw_path.to_ascii_lowercase();
        if raw_path.split('/').any(|seg| seg == "..")
            || raw_path.contains('\\')
            || lower.contains("%2e")
            || lower.contains("%2f")
            || lower.contains("%5c")
        {
            return Err(AzureError::InvalidConfig(
                "Azure endpoint URL path must not contain traversal segments".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_base_url_security(url: &Url) -> Result<(), AzureError> {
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
    if raw_path.split('/').any(|seg| seg == "..")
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

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`)
/// forwarded to [`oms_sdk::HttpCredentialBroker`] for dispatch-time revalidation.
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live `oms-runtime` integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "fields mirror the `EpochSnapshot` epoch names"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps and continuation expiration.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests (e.g., Scenario 12 continuation expiry).
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    /// Create an allocator starting from `first_id` (must be non-zero).
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    /// Allocate the next unique [`LogicalCallId`] using checked non-wrapping arithmetic.
    ///
    /// Never wraps or reuses an identifier.
    pub fn allocate(&self) -> Result<LogicalCallId, AzureError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(AzureError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
