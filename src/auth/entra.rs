//! Tier 2: Azure Entra ID Service Principal `OAuth2` client-credentials token exchange
//! (`POST https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token`) executed strictly
//! through [`oms_security_runtime::ScopedHttpCredentialBroker`] with
//! [`oms_contracts::RedirectPolicy::DenyAll`] (`R19`, `CS-34`, `CS-37`, `CS-54`, `CS-56`).

use std::collections::BTreeMap;

use oms_contracts::{HttpBrokerRequest, RedirectPolicy};
use oms_sdk::{HttpCredentialBroker as _, SdkError};
use oms_security_runtime::ScopedHttpCredentialBroker;
use serde_json::Value;
use url::{Url, form_urlencoded};
use zeroize::Zeroizing;

use super::{
    AzureAuthChainConfig, ResolvedRawCredential,
    secret::{
        MAX_AUTH_RESPONSE_BYTES, ZeroizingSecret, is_loopback_host, parse_token_expiry_unix_ms,
        scrub_auth_text, validate_identifier, validate_tenant_id, zeroize_json_string_field,
    },
    target::{TargetPolicy, resolve_pinned_addrs},
};
use crate::{
    config::{AzureAuthKind, validate_base_url_security, validate_raw_url_path_no_traversal},
    error::AzureError,
};

/// Canonical Microsoft Entra ID public cloud authority.
pub const DEFAULT_ENTRA_AUTHORITY_URL: &str = "https://login.microsoftonline.com";

/// Default `OAuth2` v2.0 scope for Azure `OpenAI` / Cognitive Services bearer authentication.
pub const DEFAULT_AZURE_COGNITIVE_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

/// Default timeout in milliseconds for Entra ID Service Principal token exchange.
pub const DEFAULT_ENTRA_TIMEOUT_MS: u64 = 15_000;

/// Hard upper bound on Entra ID Service Principal token exchange timeout (`CS-37`).
pub const HARD_MAX_ENTRA_TIMEOUT_MS: u64 = 60_000;

/// Validate an Entra ID authority URL fail-closed (`https://` required except explicit local
/// loopback mock servers; rejects userinfo, query strings, fragments, and path traversal).
pub(super) fn validate_entra_authority_url(raw: &str) -> Result<Url, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AzureError::Auth(
            "entra_authority_url must not be empty".to_owned(),
        ));
    }
    validate_raw_url_path_no_traversal(raw)
        .map_err(|err| AzureError::Auth(format!("invalid entra_authority_url: {err}")))?;
    let parsed = Url::parse(trimmed)
        .map_err(|err| AzureError::Auth(format!("invalid entra_authority_url: {err}")))?;
    validate_base_url_security(&parsed)
        .map_err(|err| AzureError::Auth(format!("invalid entra_authority_url: {err}")))?;
    match parsed.scheme() {
        "https" => {}
        "http" if is_loopback_host(&parsed) => {}
        other => {
            return Err(AzureError::Auth(format!(
                "entra_authority_url must use https (or loopback http for local testing), got `{other}`"
            )));
        }
    }
    if parsed.host_str().is_none() {
        return Err(AzureError::Auth(
            "entra_authority_url must contain a host".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(AzureError::Auth(
            "entra_authority_url must not contain embedded userinfo".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(AzureError::Auth(
            "entra_authority_url must not contain query parameters or fragments".to_owned(),
        ));
    }
    Ok(parsed)
}

/// Validate the `OAuth2` v2.0 token scope string (`CS-34`).
pub(super) fn validate_token_scope(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err(AzureError::Auth(
            "Entra token_scope must be 1..=256 characters".to_owned(),
        ));
    }
    if trimmed
        .bytes()
        .any(|byte| byte < 0x20 || byte == 0x7F || matches!(byte, b'\r' | b'\n'))
    {
        return Err(AzureError::Auth(
            "Entra token_scope must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Exchange Azure Service Principal credentials (`tenant_id`, `client_id`, `client_secret`) for
/// a Microsoft Entra ID bearer token via `POST {authority}/{tenant_id}/oauth2/v2.0/token` with
/// strict [`RedirectPolicy::DenyAll`] enforcement.
pub(super) async fn exchange_service_principal_token(
    broker: &ScopedHttpCredentialBroker,
    config: &AzureAuthChainConfig,
    raw_tenant_id: &str,
    raw_client_id: &str,
    client_secret: &ZeroizingSecret,
    now_unix_ms: u64,
) -> Result<ResolvedRawCredential, AzureError> {
    let authority = validate_entra_authority_url(&config.entra_authority_url)?;
    let tenant_id = validate_tenant_id(raw_tenant_id)?;
    let client_id = validate_identifier("AZURE_CLIENT_ID", raw_client_id, 256)?;
    let scope = validate_token_scope(&config.token_scope)?;

    let mut token_url = authority;
    let base_path = token_url.path().trim_end_matches('/');
    token_url.set_path(&format!("{base_path}/{tenant_id}/oauth2/v2.0/token"));

    let pinned_addrs = resolve_pinned_addrs(
        &token_url,
        TargetPolicy::PublicOrLoopback,
        config.entra_timeout_ms,
    )
    .await?;

    let secret_redactor = EntraSecretRedactionSet::from_client_secret(client_secret);

    let encoded_form = Zeroizing::new(
        form_urlencoded::Serializer::new(String::new())
            .append_pair("grant_type", "client_credentials")
            .append_pair("client_id", client_id)
            .append_pair("client_secret", client_secret.expose_secret())
            .append_pair("scope", scope)
            .finish(),
    );

    let mut headers = BTreeMap::new();
    headers.insert(
        "content-type".to_owned(),
        "application/x-www-form-urlencoded".to_owned(),
    );
    headers.insert("accept".to_owned(), "application/json".to_owned());

    let epochs = broker.epochs().current();
    let request = HttpBrokerRequest {
        method: "POST".to_owned(),
        url: token_url.to_string(),
        headers,
        body: encoded_form.as_bytes().to_vec(),
        secret_handle: None,
        credential_header: None,
        credential_prefix: None,
        credential_scope: None,
        redirect_policy: RedirectPolicy::DenyAll,
        timeout_ms: config.entra_timeout_ms,
        lease_epoch: epochs.lease_epoch,
        policy_epoch: epochs.policy_epoch,
        capability_epoch: epochs.capability_epoch,
    };

    let response = broker
        .execute_http_pinned(request, &pinned_addrs)
        .await
        .map_err(|sdk_err| {
            let scrubbed = secret_redactor.scrub(&broker.scrub_diagnostic(&sdk_err.to_string()));
            match sdk_err {
                SdkError::CapabilityDenied(_) => AzureError::Auth(format!(
                    "Entra ID Service Principal token exchange denied by broker policy: {scrubbed}"
                )),
                SdkError::TimedOut(_) => AzureError::Auth(format!(
                    "Entra ID Service Principal token exchange timed out after {}ms: {scrubbed}",
                    config.entra_timeout_ms
                )),
                _ => AzureError::Auth(format!(
                    "Entra ID Service Principal token exchange transport failure: {scrubbed}"
                )),
            }
        })?;

    let body = Zeroizing::new(response.body);
    if body.len() > MAX_AUTH_RESPONSE_BYTES {
        return Err(AzureError::Auth(format!(
            "Entra ID token response exceeded maximum allowed size of {MAX_AUTH_RESPONSE_BYTES} bytes"
        )));
    }

    if !(200..300).contains(&response.status) {
        let detail = extract_entra_error_detail(&body, &secret_redactor);
        return Err(AzureError::Auth(format!(
            "Entra ID Service Principal token endpoint returned HTTP {}: {detail}",
            response.status
        )));
    }

    let mut doc: Value = serde_json::from_slice(&body).map_err(|err| {
        AzureError::Auth(format!(
            "Entra ID token endpoint returned malformed JSON: {}",
            secret_redactor.scrub(&err.to_string())
        ))
    })?;

    if !doc.is_object() {
        return Err(AzureError::Auth(
            "Entra ID token endpoint returned non-object JSON payload".to_owned(),
        ));
    }

    if let Some(token_type) = doc.get("token_type").and_then(Value::as_str) {
        if !token_type.trim().eq_ignore_ascii_case("bearer") {
            let scrubbed_type = secret_redactor.scrub(token_type);
            zeroize_json_string_field(&mut doc, "access_token");
            return Err(AzureError::Auth(format!(
                "Entra ID token endpoint returned unsupported token_type `{scrubbed_type}`"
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
                "Entra ID token response missing non-empty `access_token` field".to_owned(),
            )
        })?;
    let secret = ZeroizingSecret::new(raw_token);
    zeroize_json_string_field(&mut doc, "access_token");
    let secret = secret?;
    let expires_at_unix_ms = parse_token_expiry_unix_ms(&doc, now_unix_ms)?;

    Ok(ResolvedRawCredential {
        secret,
        auth_kind: AzureAuthKind::EntraBearer,
        source: super::AzureCredentialSource::ServicePrincipal,
        expires_at_unix_ms,
    })
}

struct EntraSecretRedactionSet {
    literals: Vec<Zeroizing<String>>,
}

impl EntraSecretRedactionSet {
    fn from_client_secret(client_secret: &ZeroizingSecret) -> Self {
        let raw = client_secret.expose_secret();
        let form_encoded =
            Zeroizing::new(form_urlencoded::byte_serialize(raw.as_bytes()).collect::<String>());
        let form_encoded_lower_hex = Zeroizing::new(lowercase_percent_escapes(&form_encoded));
        let percent_space = Zeroizing::new(form_encoded.replace('+', "%20"));
        let percent_space_lower_hex = Zeroizing::new(lowercase_percent_escapes(&percent_space));
        let raw_owned = Zeroizing::new(raw.to_owned());

        let mut literals: Vec<Zeroizing<String>> = Vec::new();
        for wrapped in [
            form_encoded,
            form_encoded_lower_hex,
            percent_space,
            percent_space_lower_hex,
            raw_owned,
        ] {
            if !wrapped.is_empty()
                && !literals
                    .iter()
                    .any(|existing| existing.as_str() == wrapped.as_str())
            {
                literals.push(wrapped);
            }
        }
        Self { literals }
    }

    fn scrub(&self, text: &str) -> String {
        let refs: Vec<&str> = self.literals.iter().map(|lit| lit.as_str()).collect();
        scrub_auth_text(text, &refs)
    }
}

fn lowercase_percent_escapes(encoded: &str) -> String {
    let bytes = encoded.as_bytes();
    let mut out = String::with_capacity(encoded.len());
    let mut idx = 0;
    while idx < bytes.len() {
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if byte == b'%' {
            if let (Some(&hi), Some(&lo)) = (
                bytes.get(idx.saturating_add(1)),
                bytes.get(idx.saturating_add(2)),
            ) {
                if hi.is_ascii_hexdigit() && lo.is_ascii_hexdigit() {
                    out.push('%');
                    out.push(char::from(hi.to_ascii_lowercase()));
                    out.push(char::from(lo.to_ascii_lowercase()));
                    idx = idx.saturating_add(3);
                    continue;
                }
            }
        }
        if let Some(ch) = encoded.get(idx..).and_then(|rest| rest.chars().next()) {
            out.push(ch);
            idx = idx.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    out
}

fn extract_entra_error_detail(body: &[u8], secret_redactor: &EntraSecretRedactionSet) -> String {
    if let Ok(doc) = serde_json::from_slice::<Value>(body) {
        let code = doc.get("error").and_then(Value::as_str);
        let desc = doc.get("error_description").and_then(Value::as_str);
        if let Some(description) = desc {
            let formatted = match code {
                Some(err_code) => format!("{err_code}: {description}"),
                None => description.to_owned(),
            };
            return secret_redactor.scrub(&formatted);
        }
        if let Some(err_code) = code {
            return secret_redactor.scrub(err_code);
        }
    }
    let raw_lossy = String::from_utf8_lossy(body);
    secret_redactor.scrub(&raw_lossy)
}
