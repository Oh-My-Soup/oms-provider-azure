//! Tier 3: Azure Managed Identity `IMDS` token acquisition
//! (`GET http://169.254.169.254/metadata/identity/oauth2/token` with mandatory `Metadata: true`),
//! strictly opt-in, bounded timeout, and [`oms_contracts::RedirectPolicy::DenyAll`]
//! (`R19`, `CS-34`, `CS-37`, `CS-54`, `CS-56`).

use std::{collections::BTreeMap, net::IpAddr};

use oms_contracts::{HttpBrokerRequest, RedirectPolicy};
use oms_sdk::{HttpCredentialBroker as _, SdkError};
use oms_security_runtime::ScopedHttpCredentialBroker;
use serde_json::Value;
use url::Url;
use zeroize::Zeroizing;

use super::{
    AzureAuthChainConfig, AzureCredentialSource, AzureManagedIdentitySelector,
    ResolvedRawCredential,
    secret::{
        MAX_AUTH_RESPONSE_BYTES, ZeroizingSecret, is_loopback_host, parse_token_expiry_unix_ms,
        scrub_auth_text, validate_identifier, zeroize_json_string_field,
    },
    target::{TargetPolicy, resolve_pinned_addrs},
};
use crate::{
    config::{
        AzureAuthKind, validate_azure_api_version, validate_base_url_security,
        validate_raw_url_path_no_traversal,
    },
    error::AzureError,
};

/// Canonical Azure Instance Metadata Service (`IMDS`) `OAuth2` token endpoint.
pub const DEFAULT_IMDS_ENDPOINT_URL: &str = "http://169.254.169.254/metadata/identity/oauth2/token";

/// Default Azure `IMDS` `OAuth2` `api-version` query parameter.
pub const DEFAULT_IMDS_API_VERSION: &str = "2018-02-01";

/// Canonical Azure Cognitive Services / Azure `OpenAI` token resource URI.
pub const DEFAULT_AZURE_COGNITIVE_RESOURCE: &str = "https://cognitiveservices.azure.com";

/// Default bounded timeout in milliseconds for `IMDS` requests.
pub const DEFAULT_IMDS_TIMEOUT_MS: u64 = 2_000;

/// Hard upper bound on `IMDS` request timeout in milliseconds (`CS-37`).
pub const HARD_MAX_IMDS_TIMEOUT_MS: u64 = 10_000;

/// Outcome of an opt-in Azure `IMDS` probe.
pub(super) enum ImdsOutcome {
    /// Managed Identity token acquired cleanly.
    Token(ResolvedRawCredential),
    /// `IMDS` was unreachable, timed out, or had no attached identity (allows optional Tier 4 fallback).
    Unavailable(String),
}

/// Validate an Azure `IMDS` token endpoint URL fail-closed:
/// permits link-local `169.254.169.254`, local loopback (`127.0.0.1`, `[::1]`, `localhost`),
/// or `https://`; rejects cleartext public hosts, userinfo, fragments, and path traversal.
pub(super) fn validate_imds_endpoint_url(raw: &str) -> Result<Url, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AzureError::Auth(
            "imds_endpoint_url must not be empty".to_owned(),
        ));
    }
    validate_raw_url_path_no_traversal(raw)
        .map_err(|err| AzureError::Auth(format!("invalid imds_endpoint_url: {err}")))?;
    let parsed = Url::parse(trimmed)
        .map_err(|err| AzureError::Auth(format!("invalid imds_endpoint_url: {err}")))?;
    validate_base_url_security(&parsed)
        .map_err(|err| AzureError::Auth(format!("invalid imds_endpoint_url: {err}")))?;
    match parsed.scheme() {
        "https" => {}
        "http" if is_azure_imds_host(&parsed) || is_loopback_host(&parsed) => {}
        other => {
            return Err(AzureError::Auth(format!(
                "imds_endpoint_url must target 169.254.169.254, loopback, or https (got `{other}`)"
            )));
        }
    }
    if parsed.host_str().is_none() {
        return Err(AzureError::Auth(
            "imds_endpoint_url must contain a host".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(AzureError::Auth(
            "imds_endpoint_url must not contain embedded userinfo".to_owned(),
        ));
    }
    if parsed.fragment().is_some() {
        return Err(AzureError::Auth(
            "imds_endpoint_url must not contain a fragment".to_owned(),
        ));
    }
    Ok(parsed)
}

/// Validate the Azure Cognitive Services resource URI (`https://...`, no whitespace/control chars).
pub(super) fn validate_token_resource(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err(AzureError::Auth(
            "Azure token_resource must be 1..=256 characters".to_owned(),
        ));
    }
    if trimmed
        .bytes()
        .any(|byte| byte <= 0x20 || byte == 0x7F || !byte.is_ascii())
    {
        return Err(AzureError::Auth(
            "Azure token_resource must contain only printable non-whitespace ASCII characters"
                .to_owned(),
        ));
    }
    validate_raw_url_path_no_traversal(raw)
        .map_err(|err| AzureError::Auth(format!("invalid Azure token_resource URL: {err}")))?;
    let parsed = Url::parse(trimmed)
        .map_err(|err| AzureError::Auth(format!("invalid Azure token_resource URL: {err}")))?;
    validate_base_url_security(&parsed)
        .map_err(|err| AzureError::Auth(format!("invalid Azure token_resource URL: {err}")))?;
    if parsed.scheme() != "https" || parsed.host_str().is_none() {
        return Err(AzureError::Auth(
            "Azure token_resource must be a valid https:// URL".to_owned(),
        ));
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err(AzureError::Auth(
            "Azure token_resource must not contain userinfo, query parameters, or fragments"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

fn is_azure_imds_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host.trim_start_matches('[').trim_end_matches(']');
    matches!(normalized.parse::<IpAddr>(), Ok(IpAddr::V4(v4)) if v4.octets() == [169, 254, 169, 254])
}

/// Fetch a Managed Identity bearer token from Azure `IMDS` with `Metadata: true`,
/// bounded timeout, and [`RedirectPolicy::DenyAll`].
pub(super) async fn fetch_imds_token(
    broker: &ScopedHttpCredentialBroker,
    config: &AzureAuthChainConfig,
    now_unix_ms: u64,
) -> Result<ImdsOutcome, AzureError> {
    let mut url = validate_imds_endpoint_url(&config.imds_endpoint_url)?;
    let api_version = validate_azure_api_version(&config.imds_api_version)
        .map_err(|err| AzureError::Auth(format!("invalid imds_api_version: {err}")))?;
    let resource = validate_token_resource(&config.token_resource)?;

    {
        let mut query = url.query_pairs_mut();
        query.append_pair("api-version", api_version);
        query.append_pair("resource", resource);
        match &config.imds_identity {
            AzureManagedIdentitySelector::SystemAssigned => {}
            AzureManagedIdentitySelector::ClientId(raw) => {
                let id = validate_identifier("imds_identity.client_id", raw, 256)?;
                query.append_pair("client_id", id);
            }
            AzureManagedIdentitySelector::ObjectId(raw) => {
                let id = validate_identifier("imds_identity.object_id", raw, 256)?;
                query.append_pair("object_id", id);
            }
            AzureManagedIdentitySelector::ResourceId(raw) => {
                let id = validate_identifier("imds_identity.msi_res_id", raw, 512)?;
                query.append_pair("msi_res_id", id);
            }
        }
    }

    let pinned_addrs = resolve_pinned_addrs(
        &url,
        TargetPolicy::PublicLoopbackOrAzureImds,
        config.imds_timeout_ms,
    )
    .await?;

    let mut headers = BTreeMap::new();
    headers.insert("metadata".to_owned(), "true".to_owned());
    headers.insert("accept".to_owned(), "application/json".to_owned());

    let epochs = broker.epochs().current();
    let request = HttpBrokerRequest {
        method: "GET".to_owned(),
        url: url.to_string(),
        headers,
        body: Vec::new(),
        secret_handle: None,
        credential_header: None,
        credential_prefix: None,
        credential_scope: None,
        redirect_policy: RedirectPolicy::DenyAll,
        timeout_ms: config.imds_timeout_ms,
        lease_epoch: epochs.lease_epoch,
        policy_epoch: epochs.policy_epoch,
        capability_epoch: epochs.capability_epoch,
    };

    let response = match broker.execute_http_pinned(request, &pinned_addrs).await {
        Ok(resp) => resp,
        Err(SdkError::CapabilityDenied(reason)) => {
            // Policy/redirect denials always fail closed and are never masked by fallback.
            return Err(AzureError::Auth(format!(
                "Azure IMDS request denied by broker policy: {}",
                scrub_auth_text(&broker.scrub_diagnostic(&reason), &[])
            )));
        }
        Err(SdkError::TimedOut(reason)) => {
            return Ok(ImdsOutcome::Unavailable(format!(
                "Azure IMDS timed out after {}ms: {}",
                config.imds_timeout_ms,
                scrub_auth_text(&broker.scrub_diagnostic(&reason), &[])
            )));
        }
        Err(other) => {
            return Ok(ImdsOutcome::Unavailable(format!(
                "Azure IMDS unavailable: {}",
                scrub_auth_text(&broker.scrub_diagnostic(&other.to_string()), &[])
            )));
        }
    };

    let body = Zeroizing::new(response.body);
    if body.len() > MAX_AUTH_RESPONSE_BYTES {
        return Err(AzureError::Auth(format!(
            "Azure IMDS token response exceeded maximum allowed size of {MAX_AUTH_RESPONSE_BYTES} bytes"
        )));
    }

    if !(200..300).contains(&response.status) {
        let excerpt = scrub_auth_text(&String::from_utf8_lossy(&body), &[]);
        return Ok(ImdsOutcome::Unavailable(format!(
            "Azure IMDS returned HTTP {}: {excerpt}",
            response.status
        )));
    }

    let mut doc: Value = serde_json::from_slice(&body).map_err(|err| {
        AzureError::Auth(format!(
            "Azure IMDS returned malformed JSON: {}",
            scrub_auth_text(&err.to_string(), &[])
        ))
    })?;
    if !doc.is_object() {
        return Err(AzureError::Auth(
            "Azure IMDS returned non-object JSON payload".to_owned(),
        ));
    }

    if let Some(token_type) = doc.get("token_type").and_then(Value::as_str) {
        if !token_type.trim().eq_ignore_ascii_case("bearer") {
            let scrubbed_type = scrub_auth_text(token_type, &[]);
            zeroize_json_string_field(&mut doc, "access_token");
            return Err(AzureError::Auth(format!(
                "Azure IMDS returned unsupported token_type `{scrubbed_type}`"
            )));
        }
    }

    let raw_token = doc
        .get("access_token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            AzureError::Auth(
                "Azure IMDS token response missing non-empty `access_token` field".to_owned(),
            )
        })?;
    let secret = ZeroizingSecret::new(raw_token);
    zeroize_json_string_field(&mut doc, "access_token");
    let secret = secret?;
    let expires_at_unix_ms = parse_token_expiry_unix_ms(&doc, now_unix_ms)?;

    Ok(ImdsOutcome::Token(ResolvedRawCredential {
        secret,
        auth_kind: AzureAuthKind::EntraBearer,
        source: AzureCredentialSource::ManagedIdentityImds,
        expires_at_unix_ms,
    }))
}
