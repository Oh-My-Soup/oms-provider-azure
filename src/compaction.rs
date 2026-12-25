//! Azure `OpenAI` Responses remote compaction (`/responses/compact`), preserving encrypted
//! compaction payloads as durable [`ReplayMode::NativeCompaction`] attachments
//! (RFC-0001 §4.4 Slot 1, R19, B5).

use std::collections::BTreeMap;

use oms_contracts::{
    ContentDigest, ModelRequestOptions, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderRequestPlan,
    ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage, TurnId,
};
use oms_provider_support::{MAX_SSE_BODY_BYTES, store_verified_payload};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

use crate::{
    config::{
        AzureOpenAiResponsesConfig, PROVIDER_MODULE_ID, resolve_azure_endpoint,
        resolve_deployment_name, validate_azure_api_version, validate_base_url_security,
        validate_raw_url_path_no_traversal,
    },
    encode::{
        EncodeOptions, effective_cache_retention, effective_model, effective_service_tier,
        encode_azure_responses_request_with_options, serialize_body, wire_cache_retention,
    },
    error::{AzureError, ERROR_FORMAT},
    parse::parse_token_usage,
    replay::{ReplayPayloadStore, response_output_items},
};

/// Maximum byte length of a validated compaction `operation_id` header token (`CS-37`).
const MAX_OPERATION_ID_BYTES: usize = 128;

/// Options controlling an Azure `OpenAI` Responses remote compaction (`/responses/compact`) call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AzureCompactionOptions {
    /// Optional additional compaction guidance appended to the request instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_instructions: Option<String>,
    /// Optional logical compaction operation identifier forwarded via `x-client-request-id`
    /// and persisted inside [`AzureCompactionReplayPayload`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<String>,
    /// Optional model/deployment override routed through [`resolve_deployment_name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<String>,
    /// Optional explicit compaction endpoint URL override (validated fail-closed against
    /// embedded credentials, userinfo, and path traversal).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_override: Option<String>,
    /// Optional additive [`ModelRequestOptions`] (`ServiceTier`, `CacheRetention`) forwarded onto
    /// the compaction request to match the live turn's serving lane and prompt-cache retention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_options: Option<ModelRequestOptions>,
}

impl AzureCompactionOptions {
    /// Construct empty default compaction options.
    pub const fn new() -> Self {
        Self {
            extra_instructions: None,
            operation_id: None,
            model_override: None,
            endpoint_override: None,
            request_options: None,
        }
    }

    /// Append extra instructions for remote compaction.
    pub fn with_extra_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.extra_instructions = Some(instructions.into());
        self
    }

    /// Attach a logical compaction operation identifier.
    pub fn with_operation_id(mut self, operation_id: impl Into<String>) -> Self {
        self.operation_id = Some(operation_id.into());
        self
    }

    /// Override the logical model ID routed through Azure deployment mapping.
    pub fn with_model_override(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }

    /// Override the resolved `/responses/compact` endpoint URL.
    pub fn with_endpoint_override(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint_override = Some(endpoint.into());
        self
    }

    /// Attach [`ModelRequestOptions`] (`ServiceTier`, `CacheRetention`) to the compaction request.
    pub fn with_request_options(mut self, options: ModelRequestOptions) -> Self {
        self.request_options = Some(options);
        self
    }
}

/// Encoded request payload and metadata for an Azure `OpenAI` Responses `/responses/compact` POST.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedAzureCompactionRequest {
    /// Validated Azure `/responses/compact` endpoint URL (preserving any `?api-version=`).
    pub endpoint_url: String,
    /// Resolved Azure deployment name placed into `body["model"]`.
    pub deployment_name: String,
    /// Serialized JSON request body for `/responses/compact`.
    pub body: Value,
    /// Exact JSON text of encrypted reasoning items in `body["input"]`, by index.
    pub verbatim_input: BTreeMap<usize, String>,
    /// Optional validated logical compaction operation identifier.
    pub operation_id: Option<String>,
    /// Projection digest covering `plan.messages`.
    pub base_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping the resulting [`ReplayMode::NativeCompaction`] attachment.
    pub compatibility_key: ReplayCompatibilityKey,
}

impl EncodedAzureCompactionRequest {
    /// Serialize the wire bytes of `body`, preserving exact JSON text of `verbatim_input` items.
    pub fn body_bytes(&self) -> Result<Vec<u8>, AzureError> {
        serialize_body(&self.body, &self.verbatim_input)
            .map_err(|error| AzureError::Json(error.to_string()))
    }
}

/// Authoritative compaction checkpoint item returned by Azure `OpenAI` `/responses/compact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AzureCompactionItem {
    /// Classic encrypted compaction item (`type: "compaction"`, non-empty `encrypted_content`).
    EncryptedCompaction {
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Opaque encrypted compaction state returned by Azure `OpenAI`.
        encrypted_content: String,
    },
    /// Summary-style compaction item (`type: "compaction_summary"`).
    CompactionSummary {
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Human-readable summary text when provided.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
}

/// Durable payload persisted in [`ReplayPayloadStore`] for a [`ReplayMode::NativeCompaction`]
/// attachment produced by Azure `OpenAI` remote compaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AzureCompactionReplayPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub deployment_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<String>,
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept compaction items by index in `replacement_history`,
    /// preserving encrypted compaction payloads byte-for-byte on subsequent replay.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub verbatim_items: BTreeMap<usize, String>,
    pub compaction_item: AzureCompactionItem,
}

/// Parsed result of an Azure `OpenAI` Responses remote compaction (`/responses/compact`) call.
#[derive(Debug, Clone, PartialEq)]
pub struct AzureCompactionResult {
    /// Optional server-assigned compaction response ID.
    pub response_id: Option<String>,
    /// Filtered replacement history items (`compaction`, `compaction_summary`, and `user`/`assistant`
    /// messages) returned by `/responses/compact`.
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept compaction items by index in `replacement_history`.
    pub verbatim_items: BTreeMap<usize, String>,
    /// Extracted authoritative compaction checkpoint item.
    pub compaction_item: AzureCompactionItem,
    /// Optional token usage reported by `/responses/compact`.
    pub usage: Option<TokenUsage>,
    /// Durable [`ReplayAttachment`] (`ReplayMode::NativeCompaction`) referencing the persisted
    /// compaction payload when a [`ReplayPayloadStore`] was supplied.
    pub replay_attachment: Option<ReplayAttachment>,
}

/// Resolve and strictly validate the Azure `OpenAI` Responses remote compaction URL
/// (`.../responses/compact`, preserving any `?api-version=` query parameter).
///
/// Enforces identical RFC-0001 `R19`/`B5` fail-closed checks as [`resolve_azure_endpoint`]:
/// rejects embedded credential query params, userinfo, non-HTTP(S) schemes, fragments, and path
/// traversal.
pub fn resolve_azure_compact_endpoint(
    config: &AzureOpenAiResponsesConfig,
    endpoint_override: Option<&str>,
) -> Result<Url, AzureError> {
    let mut url = if let Some(raw_override) = endpoint_override {
        let trimmed = raw_override.trim();
        if trimmed.is_empty() {
            return Err(AzureError::InvalidConfig(
                "compaction endpoint_override must not be empty when provided".to_owned(),
            ));
        }
        validate_raw_url_path_no_traversal(raw_override)?;
        let parsed = Url::parse(trimmed).map_err(|err| {
            AzureError::InvalidConfig(format!("invalid compaction endpoint_override: {err}"))
        })?;
        validate_base_url_security(&parsed)?;
        let mut normalized = normalize_azure_compact_path(parsed);
        if let Some(ref raw_version) = config.azure_api_version {
            let api_version = validate_azure_api_version(raw_version)?;
            let existing: Vec<String> = normalized
                .query_pairs()
                .filter(|(key, _)| key.eq_ignore_ascii_case("api-version"))
                .map(|(_, val)| val.into_owned())
                .collect();
            if existing.is_empty() {
                normalized
                    .query_pairs_mut()
                    .append_pair("api-version", api_version);
            } else if existing.iter().any(|ver| ver != api_version) {
                return Err(AzureError::InvalidConfig(format!(
                    "conflicting api-version in compaction endpoint_override ({existing:?}) and azure_api_version (`{api_version}`)"
                )));
            }
        }
        normalized
    } else {
        let responses_url = resolve_azure_endpoint(config)?;
        normalize_azure_compact_path(responses_url)
    };

    // Strip any trailing slash on the final normalized path while keeping query intact.
    let clean_path = url.path().trim_end_matches('/').to_owned();
    if !clean_path.is_empty() {
        url.set_path(&clean_path);
    }
    validate_base_url_security(&url)?;
    Ok(url)
}

fn normalize_azure_compact_path(mut url: Url) -> Url {
    let trimmed = url.path().trim_end_matches('/');
    let normalized = if trimmed.is_empty() {
        "/openai/v1/responses/compact".to_owned()
    } else if trimmed.ends_with("/responses/compact") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/responses") {
        format!("{trimmed}/compact")
    } else {
        format!("{trimmed}/responses/compact")
    };
    url.set_path(&normalized);
    url
}

/// Validate a header-safe logical `operation_id` token (`CS-34`, `CS-37`).
pub(crate) fn validate_operation_id(raw: &str) -> Result<String, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_OPERATION_ID_BYTES {
        return Err(AzureError::InvalidConfig(format!(
            "compaction operation_id must be 1..={MAX_OPERATION_ID_BYTES} bytes"
        )));
    }
    if trimmed
        .bytes()
        .any(|byte| byte <= 0x20 || byte == 0x7F || !byte.is_ascii())
    {
        return Err(AzureError::InvalidConfig(
            "compaction operation_id must contain only printable non-whitespace ASCII characters"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Encode a canonical [`ProviderRequestPlan`] into an Azure `OpenAI` Responses `/responses/compact`
/// JSON request.
///
/// Reuses the full canonical Responses input serializer (including frozen prompt contributions,
/// inline images, and verbatim `SignedBlock` encrypted reasoning items) so remote compaction
/// shares the normal turn's cached prompt prefix while omitting streaming and continuation fields.
pub fn encode_azure_compaction_request(
    config: &AzureOpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    encode_options: &EncodeOptions<'_>,
    compaction_options: &AzureCompactionOptions,
) -> Result<EncodedAzureCompactionRequest, AzureError> {
    config.validate()?;
    if let Some(ref req_opts) = compaction_options.request_options {
        req_opts.validate()?;
    }

    let endpoint_url =
        resolve_azure_compact_endpoint(config, compaction_options.endpoint_override.as_deref())?
            .to_string();

    let operation_id = compaction_options
        .operation_id
        .as_deref()
        .map(validate_operation_id)
        .transpose()?;

    let effective_req_options = compaction_options
        .request_options
        .as_ref()
        .or(encode_options.request_options);

    // Always encode full canonical history (never `previous_response_id`) for `/responses/compact`.
    let mut full_history_opts = EncodeOptions::new(encode_options.now_unix_ms)
        .with_force_full_history_fallback(true)
        .with_omit_encrypted_reasoning(encode_options.omit_encrypted_reasoning);
    if let Some(epoch) = encode_options.expected_connection_epoch {
        full_history_opts = full_history_opts.with_connection_epoch(epoch);
    }
    if let Some(resolver) = encode_options.contribution_resolver {
        full_history_opts = full_history_opts.with_contribution_resolver(resolver);
    }
    if let Some(store) = encode_options.replay_store {
        full_history_opts = full_history_opts.with_replay_store(store);
    }
    if let Some(resolver) = encode_options.image_resolver {
        full_history_opts = full_history_opts.with_image_resolver(resolver);
    }
    if let Some(detail) = encode_options.image_detail {
        full_history_opts = full_history_opts.with_image_detail(detail);
    }
    if let Some(req_opts) = effective_req_options {
        full_history_opts = full_history_opts.with_request_options(req_opts);
    }

    let logical_model = compaction_options
        .model_override
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| effective_model(config, plan));

    let effective_plan;
    let plan_ref = if compaction_options.model_override.is_some() {
        let mut overridden = plan.clone();
        logical_model.clone_into(&mut overridden.model);
        effective_plan = overridden;
        &effective_plan
    } else {
        plan
    };

    let encoded_turn =
        encode_azure_responses_request_with_options(config, plan_ref, &full_history_opts)?;

    let deployment_name = resolve_deployment_name(config, logical_model);

    let base_instructions = encoded_turn
        .body
        .get("instructions")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let extra_instructions = compaction_options
        .extra_instructions
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let instructions = match (base_instructions, extra_instructions) {
        (Some(base), Some(extra)) => Some(format!("{base}\n\n{extra}")),
        (Some(base), None) => Some(base),
        (None, Some(extra)) => Some(extra.to_owned()),
        (None, None) => None,
    };

    let input_value = encoded_turn
        .body
        .get("input")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(deployment_name.clone()));
    body.insert("input".to_owned(), input_value);
    if let Some(instr) = instructions {
        body.insert("instructions".to_owned(), Value::String(instr));
    }
    if let Some(ref routing_key) = plan.cache_routing_key {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(routing_key.as_str().to_owned()),
        );
    }
    if let Some(retention) =
        wire_cache_retention(effective_cache_retention(config, effective_req_options))
    {
        body.insert(
            "prompt_cache_retention".to_owned(),
            Value::String(retention.to_owned()),
        );
    }
    if let Some(tier) = effective_service_tier(config, effective_req_options) {
        body.insert(
            "service_tier".to_owned(),
            Value::String(tier.as_wire_str().to_owned()),
        );
    }

    Ok(EncodedAzureCompactionRequest {
        endpoint_url,
        deployment_name,
        body: Value::Object(body),
        verbatim_input: encoded_turn.verbatim_input,
        operation_id,
        base_projection_digest: encoded_turn.next_projection_digest,
        covered_entries: encoded_turn.covered_entries,
        compatibility_key: encoded_turn.compatibility_key,
    })
}

/// Parse an Azure `OpenAI` Responses `/responses/compact` JSON body fail-closed (`CS-34`, `CS-37`)
/// and optionally persist a durable [`ReplayMode::NativeCompaction`] [`ReplayAttachment`] into
/// `replay_store`.
pub fn parse_azure_compaction_response(
    json_bytes: &[u8],
    turn_id: TurnId,
    encoded: &EncodedAzureCompactionRequest,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<AzureCompactionResult, AzureError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(AzureError::MalformedResponse(format!(
            "Azure compaction response length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        AzureError::MalformedResponse(format!("invalid Azure compaction JSON body: {error}"))
    })?;
    if !payload.is_object() {
        return Err(AzureError::MalformedResponse(
            "expected top-level JSON object for Azure compaction response".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|err| !err.is_null()) && payload.get("output").is_none() {
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "Azure OpenAI compaction failed");
        return Err(AzureError::ProviderResponseFailed { code, message });
    }

    let response_id = payload
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);

    let raw_output = payload
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AzureError::MalformedResponse(
                "Azure compaction response missing `output` array".to_owned(),
            )
        })?;

    let raw_item_texts = std::str::from_utf8(json_bytes).map_or_default(response_output_items);

    let mut replacement_history: Vec<Value> = Vec::new();
    let mut verbatim_items: BTreeMap<usize, String> = BTreeMap::new();
    let mut latest_compaction: Option<AzureCompactionItem> = None;

    for (raw_idx, item) in raw_output.iter().enumerate() {
        if !should_keep_compact_output_item(item) {
            continue;
        }
        let raw_text = raw_item_texts.get(raw_idx).copied();
        let kept_idx = replacement_history.len();
        if let Some(compaction_item) = extract_compaction_item(item) {
            latest_compaction = Some(compaction_item);
            if let Some(exact_json) = raw_text {
                verbatim_items.insert(kept_idx, exact_json.to_owned());
            }
        } else if is_compaction_type(item) {
            // Malformed compaction items (for example `type: "compaction"` with missing,
            // non-string, or empty `encrypted_content`, or empty `compaction_summary`) must never
            // be retained in `replacement_history` or persisted into
            // `AzureCompactionReplayPayload`.
            continue;
        }
        replacement_history.push(item.clone());
    }

    let compaction_item = latest_compaction.ok_or_else(|| {
        AzureError::MalformedResponse(
            "Azure compaction response missing valid `compaction` or `compaction_summary` item"
                .to_owned(),
        )
    })?;

    let usage = payload.get("usage").and_then(parse_token_usage);

    let replay_attachment = if let Some(store) = replay_store {
        let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
        let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
            .unwrap_or_else(|_| semver::Version::new(0, 1, 0));
        let replay_payload = AzureCompactionReplayPayload {
            response_id: response_id.clone(),
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            deployment_name: encoded.deployment_name.clone(),
            operation_id: encoded.operation_id.clone(),
            replacement_history: replacement_history.clone(),
            verbatim_items: verbatim_items.clone(),
            compaction_item: compaction_item.clone(),
        };
        let bytes = serde_json::to_vec(&replay_payload)
            .map_err(|error| AzureError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(Some(store), bytes)?;
        Some(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:native_compaction", turn_id.as_u64()),
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.base_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::NativeCompaction,
        })
    } else {
        None
    };

    Ok(AzureCompactionResult {
        response_id,
        replacement_history,
        verbatim_items,
        compaction_item,
        usage,
        replay_attachment,
    })
}

fn is_compaction_type(item: &Value) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("compaction" | "compaction_summary")
    )
}

/// Filter `/responses/compact` output items matching upstream `shouldKeepOpenAiCompactOutputItem`,
/// excluding malformed `compaction` items without a non-empty string `encrypted_content`.
fn should_keep_compact_output_item(item: &Value) -> bool {
    let Some(obj) = item.as_object() else {
        return false;
    };
    let Some(item_type) = obj.get("type").and_then(Value::as_str) else {
        return false;
    };
    match item_type {
        "compaction" => obj
            .get("encrypted_content")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty()),
        "compaction_summary" => true,
        "message" => matches!(
            obj.get("role").and_then(Value::as_str),
            Some("assistant" | "user")
        ),
        _ => false,
    }
}

fn extract_compaction_item(item: &Value) -> Option<AzureCompactionItem> {
    let item_type = item.get("type").and_then(Value::as_str)?;
    let id = item
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    match item_type {
        "compaction" => {
            let encrypted_content = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())?
                .to_owned();
            Some(AzureCompactionItem::EncryptedCompaction {
                id,
                encrypted_content,
            })
        }
        "compaction_summary" => {
            let summary = item
                .get("summary")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .or_else(|| {
                    item.get("text")
                        .and_then(Value::as_str)
                        .filter(|value| !value.trim().is_empty())
                })
                .map(ToOwned::to_owned);
            let encrypted_content = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty());
            if summary.is_none() && encrypted_content.is_none() {
                return None;
            }
            Some(AzureCompactionItem::CompactionSummary { id, summary })
        }
        _ => None,
    }
}
