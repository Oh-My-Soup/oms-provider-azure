//! Native 4-tier Azure Entra ID & API-key authentication chain ([`AzureAuthChain`]) registering
//! credentials strictly into [`oms_security_runtime::ScopedHttpCredentialBroker`]
//! (`R19`, `CS-34`, `CS-36`, `CS-37`, `CS-54`, `CS-56`).
//!
//! # Precedence
//! 1. **Explicit environment credentials**:
//!    - `AZURE_OPENAI_API_KEY` -> [`AzureAuthKind::ApiKeyHeader`] (`api-key` header)
//!    - `AZURE_OPENAI_BEARER_TOKEN` -> [`AzureAuthKind::EntraBearer`] (`Authorization: Bearer`)
//! 2. **Service Principal client-credentials flow**:
//!    `AZURE_TENANT_ID` + `AZURE_CLIENT_ID` + `AZURE_CLIENT_SECRET` ->
//!    `POST https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token` via
//!    [`ScopedHttpCredentialBroker`] with [`RedirectPolicy::DenyAll`].
//! 3. **Azure Managed Identity `IMDS`** (**strictly opt-in**, bounded timeout):
//!    `GET http://169.254.169.254/metadata/identity/oauth2/token` with `Metadata: true` and
//!    [`RedirectPolicy::DenyAll`].
//! 4. **Azure CLI fallback** (**strictly opt-in**, bounded timeout):
//!    `az account get-access-token --resource https://cognitiveservices.azure.com --output json`
//!    executed directly without a shell.
//!
//! # Security Guarantees
//! - Raw API keys, client secrets, and Entra ID bearer tokens are held strictly inside
//!   [`ZeroizingSecret`] / [`zeroize::Zeroizing`] transient buffers and zeroized immediately on
//!   drop after registration into [`ScopedHttpCredentialBroker`].
//! - Public [`AzureBrokeredCredential`] leases contain **ZERO** raw secret material — only an
//!   opaque [`SecretHandleId`] and non-secret metadata.
//! - Every outbound token exchange enforces [`RedirectPolicy::DenyAll`] and live broker epochs.

mod cli;
mod entra;
mod imds;
mod secret;
mod target;

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_contracts::{
    CapabilityEpoch, CredentialScope, ProviderAccountAffinity, RedirectPolicy, SecretHandleId,
};
use oms_sdk::{Clock, SystemClock};
use oms_security_runtime::{
    BrokerSecretEntry, ScopedHttpCredentialBroker, canonical_origin, parse_canonical_origin,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use url::Url;
use zeroize::Zeroizing;

pub use self::{
    cli::{
        AzureCliOutput, AzureCliRunner, DEFAULT_AZURE_CLI_PROGRAM, DEFAULT_AZURE_CLI_TIMEOUT_MS,
        HARD_MAX_AZURE_CLI_TIMEOUT_MS, MAX_CLI_OUTPUT_BYTES, TokioAzureCliRunner,
    },
    entra::{
        DEFAULT_AZURE_COGNITIVE_SCOPE, DEFAULT_ENTRA_AUTHORITY_URL, DEFAULT_ENTRA_TIMEOUT_MS,
        HARD_MAX_ENTRA_TIMEOUT_MS,
    },
    imds::{
        DEFAULT_AZURE_COGNITIVE_RESOURCE, DEFAULT_IMDS_API_VERSION, DEFAULT_IMDS_ENDPOINT_URL,
        DEFAULT_IMDS_TIMEOUT_MS, HARD_MAX_IMDS_TIMEOUT_MS,
    },
    secret::{MAX_AZURE_SECRET_BYTES, ZeroizingSecret},
};
use self::{
    cli::{fetch_azure_cli_token, validate_cli_program},
    entra::{exchange_service_principal_token, validate_entra_authority_url, validate_token_scope},
    imds::{ImdsOutcome, fetch_imds_token, validate_imds_endpoint_url, validate_token_resource},
};
use crate::{
    config::{
        AzureAuthKind, AzureOpenAiResponsesConfig, PROVIDER_MODULE_ID, resolve_azure_endpoint,
        validate_azure_api_version,
    },
    error::AzureError,
};

/// Environment variable supplying an explicit Azure `OpenAI` API key (Tier 1a).
pub const ENV_AZURE_OPENAI_API_KEY: &str = "AZURE_OPENAI_API_KEY";

/// Environment variable supplying an explicit Entra ID bearer token (Tier 1b).
pub const ENV_AZURE_OPENAI_BEARER_TOKEN: &str = "AZURE_OPENAI_BEARER_TOKEN";

/// Legacy alias environment variable supplying an explicit Entra ID bearer token (Tier 1b).
pub const ENV_AZURE_OPENAI_ENTRA_TOKEN: &str = "AZURE_OPENAI_ENTRA_TOKEN";

/// Environment variable supplying the Microsoft Entra ID tenant ID (Tier 2 & optional Tier 4).
pub const ENV_AZURE_TENANT_ID: &str = "AZURE_TENANT_ID";

/// Environment variable supplying the Entra ID Service Principal application/client ID (Tier 2).
pub const ENV_AZURE_CLIENT_ID: &str = "AZURE_CLIENT_ID";

/// Environment variable supplying the Entra ID Service Principal client secret (Tier 2).
pub const ENV_AZURE_CLIENT_SECRET: &str = "AZURE_CLIENT_SECRET";

/// Default proactive refresh lead time before Entra bearer token expiry (2 minutes).
pub const DEFAULT_TOKEN_REFRESH_SKEW_MS: u64 = 120_000;

/// Minimum bounded timeout accepted for Entra / `IMDS` / CLI network or subprocess operations.
const MIN_AUTH_TIMEOUT_MS: u64 = 100;

/// Monotonic generation counter ensuring every brokered registration gets a distinct handle ID.
static AZURE_AUTH_HANDLE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Environment variable lookup abstraction so [`AzureAuthChain`] can be tested cleanly without
/// mutating global process environment state.
pub trait AzureEnvSource: Send + Sync {
    /// Return the value of `key`, or `None` when unset.
    fn get(&self, key: &str) -> Option<String>;
}

/// Live OS process environment variable source reading [`std::env::var`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessEnvSource;

impl AzureEnvSource for ProcessEnvSource {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
}

/// Deterministic in-memory environment map for tests and explicit credential injection.
///
/// Redacts all values in [`fmt::Debug`] so secrets stored in the map are never logged (`CS-54`).
#[derive(Clone, Default)]
pub struct MapEnvSource {
    vars: BTreeMap<String, Zeroizing<String>>,
}

impl MapEnvSource {
    /// Construct an empty environment map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a key/value entry into the environment map.
    pub fn with_var(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.vars.insert(key.into(), Zeroizing::new(value.into()));
        self
    }

    /// Insert a key/value entry mutably.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.vars.insert(key.into(), Zeroizing::new(value.into()));
    }
}

impl AzureEnvSource for MapEnvSource {
    fn get(&self, key: &str) -> Option<String> {
        self.vars.get(key).map(|val| val.as_str().to_owned())
    }
}

impl fmt::Debug for MapEnvSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<&str> = self.vars.keys().map(String::as_str).collect();
        formatter
            .debug_struct("MapEnvSource")
            .field("keys", &keys)
            .finish()
    }
}

/// Which tier of [`AzureAuthChain`] produced a brokered credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureCredentialSource {
    /// Tier 1a: `AZURE_OPENAI_API_KEY` (`api-key` header).
    EnvApiKey,
    /// Tier 1b: `AZURE_OPENAI_BEARER_TOKEN` (`Authorization: Bearer`).
    EnvBearerToken,
    /// Tier 2: Entra ID Service Principal `OAuth2` client-credentials flow.
    ServicePrincipal,
    /// Tier 3: Opt-in Azure Managed Identity `IMDS`.
    ManagedIdentityImds,
    /// Tier 4: Opt-in Azure CLI (`az account get-access-token`).
    AzureCli,
}

impl AzureCredentialSource {
    const fn handle_segment(self) -> &'static str {
        match self {
            Self::EnvApiKey => "env-key",
            Self::EnvBearerToken => "env-bearer",
            Self::ServicePrincipal => "sp",
            Self::ManagedIdentityImds => "imds",
            Self::AzureCli => "az-cli",
        }
    }
}

/// Optional Managed Identity selector forwarded to Azure `IMDS` when Tier 3 is enabled.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum AzureManagedIdentitySelector {
    /// System-assigned managed identity on the host VM / pod.
    #[default]
    SystemAssigned,
    /// User-assigned managed identity selected by Entra application `client_id`.
    ClientId(String),
    /// User-assigned managed identity selected by Entra principal `object_id`.
    ObjectId(String),
    /// User-assigned managed identity selected by Azure ARM resource ID (`msi_res_id`).
    ResourceId(String),
}

/// Bounded configuration for [`AzureAuthChain`].
///
/// Both Tier 3 (`IMDS`) and Tier 4 (`az` CLI) default to **disabled** (`false`) so callers must
/// explicitly opt in to link-local metadata probing or local subprocess execution (`CS-34`, `CS-37`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzureAuthChainConfig {
    /// Entra ID authority base URL (default: `https://login.microsoftonline.com`).
    pub entra_authority_url: String,
    /// `OAuth2` v2.0 scope for Tier 2 Service Principal client-credentials exchange.
    pub token_scope: String,
    /// Resource URI for Tier 3 `IMDS` and Tier 4 Azure CLI token acquisition.
    pub token_resource: String,
    /// Bounded timeout in milliseconds for Tier 2 Entra ID token exchange (`100..=60_000`).
    pub entra_timeout_ms: u64,
    /// Opt-in gate for Tier 3 Azure Managed Identity `IMDS` (default: `false`).
    pub allow_imds: bool,
    /// Azure `IMDS` token endpoint URL (default: `http://169.254.169.254/metadata/identity/oauth2/token`).
    pub imds_endpoint_url: String,
    /// Azure `IMDS` `api-version` query parameter (default: `"2018-02-01"`).
    pub imds_api_version: String,
    /// Bounded timeout in milliseconds for Tier 3 `IMDS` requests (`100..=10_000`).
    pub imds_timeout_ms: u64,
    /// Managed Identity selector for Tier 3 `IMDS` (default: system-assigned).
    pub imds_identity: AzureManagedIdentitySelector,
    /// Opt-in gate for Tier 4 Azure CLI fallback (default: `false`).
    pub allow_azure_cli: bool,
    /// Azure CLI executable name or path (default: `"az"`).
    pub azure_cli_program: String,
    /// Bounded timeout in milliseconds for Tier 4 Azure CLI execution (`100..=30_000`).
    pub azure_cli_timeout_ms: u64,
    /// Optional explicit tenant ID passed as `--tenant` to Azure CLI (overrides `AZURE_TENANT_ID`).
    pub azure_cli_tenant_id: Option<String>,
    /// Proactive token refresh skew in milliseconds prior to expiry (default: 120s).
    pub refresh_skew_ms: u64,
    /// Non-secret namespace prefix used when minting opaque [`SecretHandleId`]s.
    pub handle_prefix: String,
}

impl Default for AzureAuthChainConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AzureAuthChainConfig {
    /// Construct secure defaults: Tier 1 + Tier 2 enabled, Tier 3 (`IMDS`) and Tier 4 (`az` CLI)
    /// strictly opt-in (`false`), all timeouts bounded.
    pub fn new() -> Self {
        Self {
            entra_authority_url: DEFAULT_ENTRA_AUTHORITY_URL.to_owned(),
            token_scope: DEFAULT_AZURE_COGNITIVE_SCOPE.to_owned(),
            token_resource: DEFAULT_AZURE_COGNITIVE_RESOURCE.to_owned(),
            entra_timeout_ms: DEFAULT_ENTRA_TIMEOUT_MS,
            allow_imds: false,
            imds_endpoint_url: DEFAULT_IMDS_ENDPOINT_URL.to_owned(),
            imds_api_version: DEFAULT_IMDS_API_VERSION.to_owned(),
            imds_timeout_ms: DEFAULT_IMDS_TIMEOUT_MS,
            imds_identity: AzureManagedIdentitySelector::SystemAssigned,
            allow_azure_cli: false,
            azure_cli_program: DEFAULT_AZURE_CLI_PROGRAM.to_owned(),
            azure_cli_timeout_ms: DEFAULT_AZURE_CLI_TIMEOUT_MS,
            azure_cli_tenant_id: None,
            refresh_skew_ms: DEFAULT_TOKEN_REFRESH_SKEW_MS,
            handle_prefix: "azure-auth".to_owned(),
        }
    }

    /// Override the Entra ID authority URL (e.g., sovereign cloud or local mock server).
    pub fn with_entra_authority_url(mut self, url: impl Into<String>) -> Self {
        self.entra_authority_url = url.into();
        self
    }

    /// Override the `OAuth2` v2.0 token scope used by Tier 2 Service Principal auth.
    pub fn with_token_scope(mut self, scope: impl Into<String>) -> Self {
        self.token_scope = scope.into();
        self
    }

    /// Override the resource URI requested from Tier 3 `IMDS` and Tier 4 Azure CLI.
    pub fn with_token_resource(mut self, resource: impl Into<String>) -> Self {
        self.token_resource = resource.into();
        self
    }

    /// Configure Tier 2 Entra token exchange timeout (clamped to `100..=60_000` ms).
    pub const fn with_entra_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.entra_timeout_ms =
            clamp_u64(timeout_ms, MIN_AUTH_TIMEOUT_MS, HARD_MAX_ENTRA_TIMEOUT_MS);
        self
    }

    /// Explicitly opt in or out of Tier 3 Azure Managed Identity `IMDS`.
    pub const fn with_imds_enabled(mut self, enabled: bool) -> Self {
        self.allow_imds = enabled;
        self
    }

    /// Override the `IMDS` endpoint URL (must be `169.254.169.254`, loopback, or `https://`).
    pub fn with_imds_endpoint_url(mut self, url: impl Into<String>) -> Self {
        self.imds_endpoint_url = url.into();
        self
    }

    /// Override the `IMDS` `api-version` query parameter.
    pub fn with_imds_api_version(mut self, api_version: impl Into<String>) -> Self {
        self.imds_api_version = api_version.into();
        self
    }

    /// Configure Tier 3 `IMDS` timeout (clamped to `100..=10_000` ms).
    pub const fn with_imds_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.imds_timeout_ms = clamp_u64(timeout_ms, MIN_AUTH_TIMEOUT_MS, HARD_MAX_IMDS_TIMEOUT_MS);
        self
    }

    /// Select a user-assigned or system-assigned Managed Identity for Tier 3 `IMDS`.
    pub fn with_imds_identity(mut self, identity: AzureManagedIdentitySelector) -> Self {
        self.imds_identity = identity;
        self
    }

    /// Explicitly opt in or out of Tier 4 Azure CLI fallback.
    pub const fn with_azure_cli_enabled(mut self, enabled: bool) -> Self {
        self.allow_azure_cli = enabled;
        self
    }

    /// Override the Azure CLI executable name/path (default: `"az"`).
    pub fn with_azure_cli_program(mut self, program: impl Into<String>) -> Self {
        self.azure_cli_program = program.into();
        self
    }

    /// Configure Tier 4 Azure CLI timeout (clamped to `100..=30_000` ms).
    pub const fn with_azure_cli_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.azure_cli_timeout_ms = clamp_u64(
            timeout_ms,
            MIN_AUTH_TIMEOUT_MS,
            HARD_MAX_AZURE_CLI_TIMEOUT_MS,
        );
        self
    }

    /// Configure an explicit tenant ID for Tier 4 Azure CLI `--tenant`.
    pub fn with_azure_cli_tenant_id(mut self, tenant_id: impl Into<String>) -> Self {
        self.azure_cli_tenant_id = Some(tenant_id.into());
        self
    }

    /// Configure proactive refresh lead time before token expiry in milliseconds.
    pub const fn with_refresh_skew_ms(mut self, skew_ms: u64) -> Self {
        self.refresh_skew_ms = skew_ms;
        self
    }

    /// Configure the non-secret prefix for minted [`SecretHandleId`]s.
    pub fn with_handle_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.handle_prefix = prefix.into();
        self
    }

    /// Validate all structural and security bounds fail-closed.
    pub fn validate(&self) -> Result<(), AzureError> {
        let _ = validate_entra_authority_url(&self.entra_authority_url)?;
        let _ = validate_token_scope(&self.token_scope)?;
        let _ = validate_token_resource(&self.token_resource)?;
        let _ = validate_imds_endpoint_url(&self.imds_endpoint_url)?;
        let _ = validate_azure_api_version(&self.imds_api_version)
            .map_err(|err| AzureError::Auth(format!("invalid imds_api_version: {err}")))?;
        let _ = validate_cli_program(&self.azure_cli_program)?;
        if self.entra_timeout_ms < MIN_AUTH_TIMEOUT_MS
            || self.entra_timeout_ms > HARD_MAX_ENTRA_TIMEOUT_MS
        {
            return Err(AzureError::Auth(format!(
                "entra_timeout_ms must be within {MIN_AUTH_TIMEOUT_MS}..={HARD_MAX_ENTRA_TIMEOUT_MS}"
            )));
        }
        if self.imds_timeout_ms < MIN_AUTH_TIMEOUT_MS
            || self.imds_timeout_ms > HARD_MAX_IMDS_TIMEOUT_MS
        {
            return Err(AzureError::Auth(format!(
                "imds_timeout_ms must be within {MIN_AUTH_TIMEOUT_MS}..={HARD_MAX_IMDS_TIMEOUT_MS}"
            )));
        }
        if self.azure_cli_timeout_ms < MIN_AUTH_TIMEOUT_MS
            || self.azure_cli_timeout_ms > HARD_MAX_AZURE_CLI_TIMEOUT_MS
        {
            return Err(AzureError::Auth(format!(
                "azure_cli_timeout_ms must be within {MIN_AUTH_TIMEOUT_MS}..={HARD_MAX_AZURE_CLI_TIMEOUT_MS}"
            )));
        }
        Ok(())
    }
}

/// Authorized destination scope used when registering resolved Azure credentials inside
/// [`ScopedHttpCredentialBroker`] (`R19`, `B5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AzureBrokerTarget {
    /// Canonical `scheme://host:port` origin authorized to receive this credential.
    pub allowed_origin: String,
    /// Segment-bounded URL path prefixes authorized to receive this credential.
    pub allowed_path_prefixes: Vec<String>,
    /// Allowed uppercase HTTP methods (defaults to `["POST"]` for Responses & `/responses/compact`).
    pub allowed_methods: Vec<String>,
    /// Account affinity tag bound into [`CredentialScope`].
    pub account_affinity: ProviderAccountAffinity,
    /// Maximum redirect policy permitted for requests using this credential (default: `DenyAll`).
    pub max_redirect_policy: RedirectPolicy,
}

impl AzureBrokerTarget {
    /// Derive a strictly scoped [`AzureBrokerTarget`] from an [`AzureOpenAiResponsesConfig`].
    ///
    /// Authorizes ONLY the resolved endpoint's canonical origin, its segment-bounded `/responses`
    /// path prefix (which automatically covers both `/responses` and `/responses/compact` while
    /// blocking unrelated paths), `POST` requests, and the config's validated [`RedirectPolicy`].
    pub fn from_config(config: &AzureOpenAiResponsesConfig) -> Result<Self, AzureError> {
        config.validate()?;
        let endpoint = resolve_azure_endpoint(config)?;
        Self::from_endpoint_url(&endpoint, config.account_affinity.clone())
            .map(|target| target.with_max_redirect_policy(config.redirect_policy.clone()))
    }

    /// Derive a strictly scoped [`AzureBrokerTarget`] from an already-validated endpoint [`Url`].
    pub fn from_endpoint_url(
        endpoint: &Url,
        account_affinity: ProviderAccountAffinity,
    ) -> Result<Self, AzureError> {
        let allowed_origin = canonical_origin(endpoint).map_err(AzureError::Broker)?;
        let path = endpoint.path().to_owned();
        if !path.starts_with('/') {
            return Err(AzureError::InvalidConfig(
                "Azure broker target endpoint path must start with '/'".to_owned(),
            ));
        }
        Ok(Self {
            allowed_origin,
            allowed_path_prefixes: vec![path],
            allowed_methods: vec!["POST".to_owned()],
            account_affinity,
            max_redirect_policy: RedirectPolicy::DenyAll,
        })
    }

    /// Override the authorized path prefixes.
    pub fn with_allowed_path_prefixes(mut self, prefixes: Vec<String>) -> Self {
        self.allowed_path_prefixes = prefixes;
        self
    }

    /// Override the authorized HTTP methods.
    pub fn with_allowed_methods(mut self, methods: Vec<String>) -> Self {
        self.allowed_methods = methods;
        self
    }

    /// Override the maximum redirect policy (strictly `DenyAll` or `SameOriginOnly`).
    pub fn with_max_redirect_policy(mut self, policy: RedirectPolicy) -> Self {
        self.max_redirect_policy = policy;
        self
    }

    fn normalized(&self) -> Result<Self, AzureError> {
        let allowed_origin =
            parse_canonical_origin(&self.allowed_origin).map_err(AzureError::Broker)?;
        match &self.max_redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(AzureError::InvalidConfig(
                    "Azure broker target only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        if self.allowed_methods.is_empty() {
            return Err(AzureError::InvalidConfig(
                "Azure broker target requires at least one allowed HTTP method".to_owned(),
            ));
        }

        let mut allowed_path_prefixes = Vec::with_capacity(self.allowed_path_prefixes.len());
        for prefix in &self.allowed_path_prefixes {
            if !prefix.starts_with('/') {
                return Err(AzureError::InvalidConfig(format!(
                    "Azure broker target allowed path prefix `{prefix}` must start with '/'"
                )));
            }
            allowed_path_prefixes.push(prefix.clone());
        }
        allowed_path_prefixes.sort();
        allowed_path_prefixes.dedup();

        let mut allowed_methods = Vec::with_capacity(self.allowed_methods.len());
        for method in &self.allowed_methods {
            let trimmed = method.trim();
            if trimmed.is_empty()
                || trimmed
                    .bytes()
                    .any(|byte| byte <= 0x20 || byte == 0x7F || !byte.is_ascii())
            {
                return Err(AzureError::InvalidConfig(format!(
                    "Azure broker target contains invalid HTTP method `{method}`"
                )));
            }
            allowed_methods.push(trimmed.to_ascii_uppercase());
        }
        allowed_methods.sort();
        allowed_methods.dedup();

        Ok(Self {
            allowed_origin,
            allowed_path_prefixes,
            allowed_methods,
            account_affinity: self.account_affinity.clone(),
            max_redirect_policy: self.max_redirect_policy.clone(),
        })
    }
}

/// Opaque credential lease registered inside [`ScopedHttpCredentialBroker`] (`R19`, `CS-54`).
///
/// Contains **ZERO** raw API key or Entra ID bearer token bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AzureBrokeredCredential {
    /// Opaque handle registered inside [`ScopedHttpCredentialBroker`].
    pub secret_handle: SecretHandleId,
    /// Authentication scheme matching the registered credential (`api-key` vs `Authorization: Bearer`).
    pub auth_kind: AzureAuthKind,
    /// Chain tier that produced this credential.
    pub source: AzureCredentialSource,
    /// Canonical origin bound on the broker entry.
    pub target_origin: String,
    /// Account affinity tag bound in the broker's [`CredentialScope`].
    pub account_affinity: ProviderAccountAffinity,
    /// Absolute expiration timestamp in Unix epoch milliseconds (`None` for static env secrets).
    pub expires_at_unix_ms: Option<u64>,
    /// Proactive refresh timestamp in Unix epoch milliseconds (`None` for static env secrets).
    pub refresh_after_unix_ms: Option<u64>,
    /// Monotonic lease generation counter.
    pub generation: u64,
}

impl AzureBrokeredCredential {
    /// Returns `true` if this brokered lease is still valid and outside its proactive refresh
    /// window at `now_unix_ms`.
    pub const fn is_fresh_at(&self, now_unix_ms: u64) -> bool {
        match (self.refresh_after_unix_ms, self.expires_at_unix_ms) {
            (Some(refresh_after), Some(expires_at)) => {
                now_unix_ms < refresh_after && now_unix_ms < expires_at
            }
            (None, Some(expires_at)) => now_unix_ms < expires_at,
            (_, None) => true,
        }
    }

    /// Return a copy of `config` updated with this lease's opaque [`SecretHandleId`] and
    /// [`AzureAuthKind`].
    pub fn apply_to_config(
        &self,
        mut config: AzureOpenAiResponsesConfig,
    ) -> AzureOpenAiResponsesConfig {
        config.secret_handle = self.secret_handle.clone();
        config.auth_kind = self.auth_kind;
        config
    }
}

/// Transient internal raw credential destroyed & zeroized immediately after broker registration.
struct ResolvedRawCredential {
    secret: ZeroizingSecret,
    auth_kind: AzureAuthKind,
    source: AzureCredentialSource,
    expires_at_unix_ms: Option<u64>,
}

struct CachedBrokeredLease {
    /// Address identity of the broker instance where `lease.secret_handle` was registered.
    broker_addr: usize,
    /// Broker `capability_epoch` recorded immediately after registering this lease (and revoking
    /// any superseded handle on the same broker). Any external `revoke_secret` or narrowing
    /// overwrite bumps `capability_epoch` and invalidates the cache fail-closed.
    capability_epoch: CapabilityEpoch,
    target: AzureBrokerTarget,
    lease: AzureBrokeredCredential,
}

/// Native 4-tier Azure Entra ID & API-key authentication chain registering resolved secrets
/// strictly through [`ScopedHttpCredentialBroker`] (`R19`, `CS-54`, `CS-56`).
pub struct AzureAuthChain {
    config: AzureAuthChainConfig,
    env: Arc<dyn AzureEnvSource>,
    clock: Arc<dyn Clock>,
    cli_runner: Arc<dyn AzureCliRunner>,
    cached: Mutex<Option<CachedBrokeredLease>>,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "env source, clock, and CLI runner are trait objects; config stays visible with zero secret values"
)]
impl fmt::Debug for AzureAuthChain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AzureAuthChain")
            .field("config", &self.config)
            .finish()
    }
}

impl AzureAuthChain {
    /// Construct a validated [`AzureAuthChain`] backed by the live OS environment, system clock,
    /// and direct `tokio::process` Azure CLI runner.
    pub fn new(config: AzureAuthChainConfig) -> Result<Self, AzureError> {
        config.validate()?;
        Ok(Self {
            config,
            env: Arc::new(ProcessEnvSource),
            clock: Arc::new(SystemClock),
            cli_runner: Arc::new(TokioAzureCliRunner),
            cached: Mutex::new(None),
        })
    }

    /// Construct an [`AzureAuthChain`] with secure default settings (Tier 1 + Tier 2 enabled;
    /// Tier 3 `IMDS` and Tier 4 Azure CLI opt-in disabled).
    pub fn with_defaults() -> Result<Self, AzureError> {
        Self::new(AzureAuthChainConfig::default())
    }

    /// Supply a custom [`AzureEnvSource`] (e.g., [`MapEnvSource`] in tests).
    pub fn with_env_source(mut self, env: Arc<dyn AzureEnvSource>) -> Self {
        self.env = env;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] in tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply a custom [`AzureCliRunner`] for Tier 4 Azure CLI fallback testing.
    pub fn with_cli_runner(mut self, cli_runner: Arc<dyn AzureCliRunner>) -> Self {
        self.cli_runner = cli_runner;
        self
    }

    /// Borrow the chain's immutable configuration.
    pub const fn config(&self) -> &AzureAuthChainConfig {
        &self.config
    }

    /// Resolve a credential through the 4-tier precedence chain, register it strictly inside
    /// `broker` bound to `target`, zeroize the transient secret buffer, and return ONLY an opaque
    /// [`AzureBrokeredCredential`] lease.
    ///
    /// Reuses an existing cached lease while it matches `target` and remains fresh under
    /// [`AzureAuthChainConfig::refresh_skew_ms`]; concurrent callers serialize single-flight.
    pub async fn resolve_and_register(
        &self,
        broker: &ScopedHttpCredentialBroker,
        target: &AzureBrokerTarget,
    ) -> Result<AzureBrokeredCredential, AzureError> {
        self.resolve_internal(broker, target, false).await
    }

    /// Bypass any cached lease, acquire a fresh credential through the 4-tier chain, register it
    /// in `broker`, and revoke the previously cached handle.
    pub async fn force_refresh(
        &self,
        broker: &ScopedHttpCredentialBroker,
        target: &AzureBrokerTarget,
    ) -> Result<AzureBrokeredCredential, AzureError> {
        self.resolve_internal(broker, target, true).await
    }

    /// Convenience helper resolving credentials for `config`, registering them in `broker`, and
    /// returning both the updated [`AzureOpenAiResponsesConfig`] and its opaque
    /// [`AzureBrokeredCredential`] lease.
    pub async fn resolve_for_config(
        &self,
        broker: &ScopedHttpCredentialBroker,
        config: &AzureOpenAiResponsesConfig,
    ) -> Result<(AzureOpenAiResponsesConfig, AzureBrokeredCredential), AzureError> {
        let target = AzureBrokerTarget::from_config(config)?;
        let lease = self.resolve_and_register(broker, &target).await?;
        Ok((lease.apply_to_config(config.clone()), lease))
    }

    /// Revoke any currently cached broker handle and clear the cached lease.
    pub async fn invalidate(&self, broker: &ScopedHttpCredentialBroker) -> bool {
        let previous = self.cached.lock().await.take();
        previous.is_some_and(|cached| broker.revoke_secret(&cached.lease.secret_handle))
    }

    /// Inspect the currently cached opaque lease metadata without triggering refresh.
    pub async fn cached_credential(&self) -> Option<AzureBrokeredCredential> {
        self.cached
            .lock()
            .await
            .as_ref()
            .map(|cached| cached.lease.clone())
    }

    async fn resolve_internal(
        &self,
        broker: &ScopedHttpCredentialBroker,
        target: &AzureBrokerTarget,
        force: bool,
    ) -> Result<AzureBrokeredCredential, AzureError> {
        let normalized_target = target.normalized()?;
        let mut cache_guard = self.cached.lock().await;
        let now_unix_ms = self.clock.now_unix_ms();
        let broker_addr = std::ptr::from_ref(broker).addr();
        let current_capability_epoch = broker.epochs().current().capability_epoch;

        if !force {
            if let Some(ref existing) = *cache_guard {
                if existing.broker_addr == broker_addr
                    && existing.capability_epoch == current_capability_epoch
                    && existing.target == normalized_target
                    && existing.lease.is_fresh_at(now_unix_ms)
                {
                    return Ok(existing.lease.clone());
                }
            }
        }

        let resolved = self.acquire_raw_credential(broker, now_unix_ms).await?;
        let lease = self.register_in_broker(broker, &normalized_target, &resolved)?;
        drop(resolved);

        if let Some(previous) = cache_guard.take() {
            if previous.broker_addr == broker_addr {
                let _revoked = broker.revoke_secret(&previous.lease.secret_handle);
            }
        }
        // Snapshot `capability_epoch` AFTER revoking any superseded handle on the same broker so
        // self-rotation bumps do not immediately invalidate the newly cached lease.
        let capability_epoch = broker.epochs().current().capability_epoch;
        *cache_guard = Some(CachedBrokeredLease {
            broker_addr,
            capability_epoch,
            target: normalized_target,
            lease: lease.clone(),
        });

        Ok(lease)
    }

    async fn acquire_raw_credential(
        &self,
        broker: &ScopedHttpCredentialBroker,
        now_unix_ms: u64,
    ) -> Result<ResolvedRawCredential, AzureError> {
        // Tier 1a: Explicit Azure OpenAI API key.
        if let Some(secret) = self.trimmed_env_secret(ENV_AZURE_OPENAI_API_KEY)? {
            return Ok(ResolvedRawCredential {
                secret,
                auth_kind: AzureAuthKind::ApiKeyHeader,
                source: AzureCredentialSource::EnvApiKey,
                expires_at_unix_ms: None,
            });
        }

        // Tier 1b: Explicit Azure OpenAI Entra ID bearer token (and legacy `AZURE_OPENAI_ENTRA_TOKEN` alias).
        let explicit_bearer = match self.trimmed_env_secret(ENV_AZURE_OPENAI_BEARER_TOKEN)? {
            Some(secret) => Some(secret),
            None => self.trimmed_env_secret(ENV_AZURE_OPENAI_ENTRA_TOKEN)?,
        };
        if let Some(secret) = explicit_bearer {
            return Ok(ResolvedRawCredential {
                secret,
                auth_kind: AzureAuthKind::EntraBearer,
                source: AzureCredentialSource::EnvBearerToken,
                expires_at_unix_ms: None,
            });
        }

        // Tier 2: Service Principal client-credentials flow (requires all 3 env vars).
        let env_tenant = self.trimmed_env(ENV_AZURE_TENANT_ID);
        let env_client = self.trimmed_env(ENV_AZURE_CLIENT_ID);
        let env_secret = self.trimmed_env_secret(ENV_AZURE_CLIENT_SECRET)?;
        if let (Some(tenant_id), Some(client_id), Some(client_secret)) =
            (env_tenant.as_deref(), env_client.as_deref(), env_secret)
        {
            return exchange_service_principal_token(
                broker,
                &self.config,
                tenant_id,
                client_id,
                &client_secret,
                now_unix_ms,
            )
            .await;
        }

        let mut diagnostics: Vec<String> = Vec::new();

        // Tier 3: Opt-in Azure Managed Identity IMDS (169.254.169.254).
        if self.config.allow_imds {
            match fetch_imds_token(broker, &self.config, now_unix_ms).await? {
                ImdsOutcome::Token(credential) => return Ok(credential),
                ImdsOutcome::Unavailable(reason) => diagnostics.push(reason),
            }
        } else {
            diagnostics.push("IMDS disabled (opt-in)".to_owned());
        }

        // Tier 4: Opt-in Azure CLI (`az account get-access-token`) fallback.
        if self.config.allow_azure_cli {
            match fetch_azure_cli_token(
                self.cli_runner.as_ref(),
                &self.config,
                env_tenant.as_deref(),
                now_unix_ms,
            )
            .await
            {
                Ok(credential) => return Ok(credential),
                Err(AzureError::Auth(reason)) => diagnostics.push(reason),
                Err(other) => return Err(other),
            }
        } else {
            diagnostics.push("Azure CLI fallback disabled (opt-in)".to_owned());
        }

        Err(AzureError::Auth(format!(
            "no Azure OpenAI credential available (checked AZURE_OPENAI_API_KEY, AZURE_OPENAI_BEARER_TOKEN, Service Principal env, and optional fallbacks: {})",
            diagnostics.join("; ")
        )))
    }

    fn register_in_broker(
        &self,
        broker: &ScopedHttpCredentialBroker,
        target: &AzureBrokerTarget,
        resolved: &ResolvedRawCredential,
    ) -> Result<AzureBrokeredCredential, AzureError> {
        let generation = AZURE_AUTH_HANDLE_GENERATION.fetch_add(1, Ordering::Relaxed);
        let prefix = sanitize_handle_segment(&self.config.handle_prefix, 24);
        let account = sanitize_handle_segment(target.account_affinity.as_str(), 32);
        let handle_raw = format!(
            "{prefix}:{}:{account}:g{generation}",
            resolved.source.handle_segment()
        );
        let secret_handle = SecretHandleId::new(handle_raw)?;

        let mut entry = BrokerSecretEntry::new(
            secret_handle.clone(),
            resolved.secret.expose_secret(),
            vec![target.allowed_origin.clone()],
            target.allowed_path_prefixes.clone(),
        )
        .map_err(AzureError::Broker)?
        .with_credential_scope(CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: target.account_affinity.clone(),
        })
        .with_allowed_methods(target.allowed_methods.clone())
        .with_max_redirect_policy(target.max_redirect_policy.clone());

        if let Some(expires_at) = resolved.expires_at_unix_ms {
            entry = entry.with_expires_at_unix_ms(expires_at);
        }

        broker.register_secret(entry).map_err(AzureError::Broker)?;
        // `resolved` (and its `ZeroizingSecret`) drops immediately on return, zeroizing memory.

        let refresh_after_unix_ms = resolved
            .expires_at_unix_ms
            .map(|expires_at| expires_at.saturating_sub(self.config.refresh_skew_ms));

        Ok(AzureBrokeredCredential {
            secret_handle,
            auth_kind: resolved.auth_kind,
            source: resolved.source,
            target_origin: target.allowed_origin.clone(),
            account_affinity: target.account_affinity.clone(),
            expires_at_unix_ms: resolved.expires_at_unix_ms,
            refresh_after_unix_ms,
            generation,
        })
    }

    fn trimmed_env(&self, key: &str) -> Option<String> {
        self.env
            .get(key)
            .map(|val| val.trim().to_owned())
            .filter(|val| !val.is_empty())
    }

    fn trimmed_env_secret(&self, key: &str) -> Result<Option<ZeroizingSecret>, AzureError> {
        let Some(raw) = self.env.get(key) else {
            return Ok(None);
        };
        let raw_guard = Zeroizing::new(raw);
        let trimmed = raw_guard.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        ZeroizingSecret::new(trimmed).map(Some)
    }
}

const fn clamp_u64(value: u64, low: u64, high: u64) -> u64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

fn sanitize_handle_segment(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        "default".to_owned()
    } else {
        out
    }
}
