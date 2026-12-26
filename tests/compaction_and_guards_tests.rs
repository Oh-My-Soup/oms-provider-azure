//! Behavior-named integration tests for Azure `OpenAI` Responses remote compaction
//! (`compact_remote`), `ServiceTier`/`CacheRetention` config & override wiring,
//! `StreamMarkupHealer` streaming hooks, and `ThinkingLoopDetector` interruption.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CacheRetention, CanonicalMessage, ContentBlock,
    ContentDigest, Continuation, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse,
    LogicalCallId, MessageRole, ModelRequestOptions, ModuleId, PROVIDER_ATTACHMENT_VERSION,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ReplayAttachment, ReplayMode, RunId, SecretHandleId,
    ServiceTier, SessionId, TokenUsage, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_azure::{
    AzureAuthChain, AzureAuthChainConfig, AzureAuthKind, AzureCompactionItem,
    AzureCompactionOptions, AzureCompactionReplayPayload, AzureError, AzureOpenAiResponsesConfig,
    AzureOpenAiResponsesProvider, AzureReasoningEffort, AzureServiceTier, AzureStreamGuards,
    Clock as _, ENV_AZURE_CLIENT_ID, ENV_AZURE_CLIENT_SECRET, ENV_AZURE_TENANT_ID, EncodeOptions,
    FixedClock, InMemoryReplayPayloadStore, LogicalCallIdAllocator, MapEnvSource,
    PROVIDER_MODULE_ID, ParseContext, RequestReplayStrategy, RetryPolicy, SignedReasoningPayload,
    StreamHealChunk, StreamHealConfig, SystemClock, ThinkingLoopConfig, ThinkingLoopDetection,
    ThinkingLoopKind, compute_projection_digest, encode_azure_compaction_request,
    encode_azure_responses_request_with_options, parse_azure_compaction_response,
    parse_responses_body_with_guards, parse_responses_chunks_with_guards,
    resolve_azure_compact_endpoint,
};
use oms_provider_support::{load_verified_payload, store_verified_payload};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0_u8; 1024];
        let bytes_read = stream.read(&mut tmp).await.expect("read HTTP request");
        if bytes_read == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..bytes_read]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0_usize;

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let val = value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read_body = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read_body {
        let mut rest = vec![0_u8; content_length - already_read_body];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status_line: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) {
    let mut head = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.write_all(body).await.expect("write body");
    stream.flush().await.expect("flush response");
}

fn build_scoped_broker(
    responses_url: &str,
    handle_name: &str,
    secret_literal: &str,
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
    let parsed = Url::parse(responses_url).expect("valid endpoint url");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        secret_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

    // Prefix `/openai/v1/responses` authorizes both `/responses` and `/responses/compact`.
    let entry = BrokerSecretEntry::new(
        handle.clone(),
        secret_literal,
        vec![origin],
        vec![parsed.path().to_owned()],
    )
    .expect("broker secret entry");

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
        .expect("broker")
        .with_redactor(redactor)
        .expect("redactor");
    broker.register_secret(entry).expect("register secret");

    (handle, Arc::new(broker))
}

type QueuedReply = (
    u16,
    BTreeMap<String, String>,
    Vec<Result<Vec<u8>, SdkError>>,
);

type ObservedLoopSlot = Arc<Mutex<Option<(ThinkingLoopDetection, Option<ThinkingLoopKind>)>>>;

#[derive(Default)]
struct QueuedStreamBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    replies: Mutex<VecDeque<QueuedReply>>,
}

impl QueuedStreamBroker {
    fn push_body(&self, status: u16, headers: &[(&str, &str)], body: &str) {
        self.push_chunks(status, headers, vec![Ok(body.as_bytes().to_vec())]);
    }

    fn push_chunks(
        &self,
        status: u16,
        headers: &[(&str, &str)],
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    ) {
        let map = headers
            .iter()
            .map(|(key, val)| ((*key).to_owned(), (*val).to_owned()))
            .collect();
        self.replies
            .lock()
            .unwrap()
            .push_back((status, map, chunks));
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "Azure provider must use execute_http_stream".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        let (status, headers, chunks) = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("queued broker reply");
        let (tx, rx) = mpsc::channel(chunks.len().max(1));
        for chunk in chunks {
            tx.try_send(chunk).unwrap();
        }
        Ok(HttpBrokerStreamResponse {
            status,
            headers,
            final_url,
            redirect_count: 0,
            chunks: rx,
        })
    }
}

fn sample_config() -> AzureOpenAiResponsesConfig {
    AzureOpenAiResponsesConfig::from_resource(
        "contoso-azure",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-azure").unwrap(),
        SecretHandleId::new("azure-api-key").unwrap(),
    )
}

fn message(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role,
        content,
        created_at_unix_ms: 1_700_950_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn sample_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(4),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("sess-cache-key-42").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-azure").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"azure-plan"),
    }
}

fn sse_frame(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// Remote Compaction Endpoint Resolution, Wire Payload, & Response Parsing
// ============================================================================

#[test]
fn resolve_azure_compact_endpoint_normalizes_paths_preserves_api_version_and_fails_closed() {
    let resource_v1 = sample_config().with_api_version("v1");
    assert_eq!(
        resolve_azure_compact_endpoint(&resource_v1, None)
            .unwrap()
            .as_str(),
        "https://contoso-azure.openai.azure.com/openai/v1/responses/compact?api-version=v1"
    );

    let resource_no_ver = sample_config();
    assert_eq!(
        resolve_azure_compact_endpoint(&resource_no_ver, None)
            .unwrap()
            .as_str(),
        "https://contoso-azure.openai.azure.com/openai/v1/responses/compact"
    );

    let explicit_responses = AzureOpenAiResponsesConfig::from_base_url(
        "https://example-resource.openai.azure.com/openai/v1/responses",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-compact").unwrap(),
        SecretHandleId::new("key").unwrap(),
    )
    .with_api_version("2025-04-01-preview");
    assert_eq!(
        resolve_azure_compact_endpoint(&explicit_responses, None)
            .unwrap()
            .as_str(),
        "https://example-resource.openai.azure.com/openai/v1/responses/compact?api-version=2025-04-01-preview"
    );

    // Override already ending in `/responses/compact` is preserved without double `/compact`.
    assert_eq!(
        resolve_azure_compact_endpoint(
            &resource_v1,
            Some("https://override.openai.azure.com/openai/v1/responses/compact")
        )
        .unwrap()
        .as_str(),
        "https://override.openai.azure.com/openai/v1/responses/compact?api-version=v1"
    );

    // Embedded credentials, userinfo, traversal, and conflicting api-version all fail closed.
    for bad_override in [
        "https://override.openai.azure.com/openai/v1/responses/compact?api-key=leak",
        "https://user:pass@override.openai.azure.com/openai/v1/responses/compact",
        "https://override.openai.azure.com/openai/../v1/responses/compact",
        "https://override.openai.azure.com/openai/v1/responses/compact?api-version=2024-01-01",
    ] {
        assert!(
            resolve_azure_compact_endpoint(&resource_v1, Some(bad_override)).is_err(),
            "expected fail-closed error for {bad_override}"
        );
    }
}

#[tokio::test]
async fn compact_remote_sends_azure_wire_payload_and_persists_native_compaction_attachment() {
    let api_key_secret = "az-compact-api-key-secret-value";
    let entra_secret = "eyJhbGciOiJSUzI1NiJ9.compact-entra-bearer.sig";

    for (auth_kind, handle_name, secret_val) in [
        (
            AzureAuthKind::ApiKeyHeader,
            "az-compact-key",
            api_key_secret,
        ),
        (AzureAuthKind::EntraBearer, "az-compact-entra", entra_secret),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
        let captured_srv = captured.clone();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            captured_srv.lock().unwrap().push(req);
            let body = json!({
                "id": "cmp_az_9001",
                "output": [
                    {
                        "type": "message",
                        "role": "system",
                        "content": [{ "type": "input_text", "text": "drop system noise" }]
                    },
                    {
                        "type": "message",
                        "id": "msg_u1",
                        "role": "user",
                        "content": [{ "type": "input_text", "text": "Retained user prompt" }]
                    },
                    {
                        "type": "compaction",
                        "id": "cmp_item_1",
                        "encrypted_content": "enc_azure_compaction_blob_v1"
                    },
                    "non_object_noise"
                ],
                "usage": {
                    "input_tokens": 1200,
                    "output_tokens": 180,
                    "input_tokens_details": { "cached_tokens": 900 }
                }
            })
            .to_string();
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                body.as_bytes(),
            )
            .await;
        });

        let base_url = format!("http://{addr}/openai/v1");
        let responses_url = format!("http://{addr}/openai/v1/responses");
        let (handle, broker) = build_scoped_broker(&responses_url, handle_name, secret_val);
        let replay_store = Arc::new(InMemoryReplayPayloadStore::new());

        let cfg = AzureOpenAiResponsesConfig::from_base_url(
            &base_url,
            "gpt-5.4",
            ProviderAccountAffinity::new("acct-compact-live").unwrap(),
            handle,
        )
        .with_auth_kind(auth_kind)
        .with_api_version("v1")
        .with_deployment_name_map_str("gpt-5-compact=azure-gpt-5-compact")
        .with_instructions_override("System prompt prefix");

        let provider = AzureOpenAiResponsesProvider::new(cfg, broker)
            .unwrap()
            .with_clock(Arc::new(FixedClock::new(1_700_950_000_000)))
            .with_replay_store(replay_store.clone());

        let plan = sample_plan(vec![
            message(
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Summarize architecture".to_owned(),
                }],
            ),
            message(
                2,
                MessageRole::Assistant,
                vec![ContentBlock::Text {
                    text: "Here is the summary.".to_owned(),
                }],
            ),
        ]);

        let compaction_opts = AzureCompactionOptions::new()
            .with_model_override("gpt-5-compact")
            .with_extra_instructions("Preserve file paths and API contracts")
            .with_operation_id("op-compact-77")
            .with_request_options(
                ModelRequestOptions::new()
                    .with_service_tier(ServiceTier::Fast)
                    .with_cache_retention(CacheRetention::Persistent),
            );

        let result = provider
            .compact_remote(&plan, &compaction_opts)
            .await
            .expect("compact_remote must succeed");

        server.await.expect("server join");

        assert_eq!(result.response_id.as_deref(), Some("cmp_az_9001"));
        assert_eq!(
            result.compaction_item,
            AzureCompactionItem::EncryptedCompaction {
                id: Some("cmp_item_1".to_owned()),
                encrypted_content: "enc_azure_compaction_blob_v1".to_owned(),
            }
        );
        // Only `user`/`assistant` messages and `compaction`/`compaction_summary` items survive.
        assert_eq!(result.replacement_history.len(), 2);
        assert_eq!(result.replacement_history[0]["type"], "message");
        assert_eq!(result.replacement_history[1]["type"], "compaction");
        assert_eq!(
            result.usage,
            Some(TokenUsage {
                input_tokens: 1200,
                output_tokens: 180,
                cached_input_tokens: 900,
                reasoning_tokens: 0,
            })
        );

        let attachment = result
            .replay_attachment
            .as_ref()
            .expect("NativeCompaction attachment must be persisted");
        assert_eq!(attachment.replay_mode, ReplayMode::NativeCompaction);
        assert_eq!(attachment.covered_entries, vec![1, 2]);
        let stored_bytes = load_verified_payload(replay_store.as_ref(), &attachment.payload_ref)
            .unwrap()
            .expect("stored compaction payload bytes");
        let stored_payload: AzureCompactionReplayPayload =
            serde_json::from_slice(&stored_bytes).unwrap();
        assert_eq!(stored_payload.deployment_name, "azure-gpt-5-compact");
        assert_eq!(
            stored_payload.operation_id.as_deref(),
            Some("op-compact-77")
        );
        assert_eq!(stored_payload.compaction_item, result.compaction_item);

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].request_line,
            "POST /openai/v1/responses/compact?api-version=v1 HTTP/1.1"
        );
        assert_eq!(
            reqs[0]
                .headers
                .get("x-client-request-id")
                .map(String::as_str),
            Some("op-compact-77")
        );
        assert_eq!(
            reqs[0]
                .headers
                .get("x-oms-prompt-cache-key")
                .map(String::as_str),
            Some("sess-cache-key-42")
        );
        match auth_kind {
            AzureAuthKind::ApiKeyHeader => {
                assert_eq!(
                    reqs[0].headers.get("api-key").map(String::as_str),
                    Some(api_key_secret)
                );
                assert!(!reqs[0].headers.contains_key("authorization"));
            }
            AzureAuthKind::EntraBearer => {
                assert_eq!(
                    reqs[0].headers.get("authorization").map(String::as_str),
                    Some(format!("Bearer {entra_secret}").as_str())
                );
                assert!(!reqs[0].headers.contains_key("api-key"));
            }
        }

        let body_json: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(body_json["model"], "azure-gpt-5-compact");
        assert_eq!(body_json["prompt_cache_key"], "sess-cache-key-42");
        assert_eq!(body_json["prompt_cache_retention"], "24h");
        assert_eq!(body_json["service_tier"], "priority");
        assert_eq!(
            body_json["instructions"],
            "System prompt prefix\n\nPreserve file paths and API contracts"
        );
        assert!(body_json.get("stream").is_none());
        assert!(body_json.get("previous_response_id").is_none());
    }
}

#[tokio::test]
async fn compact_remote_supports_summary_retries_transient_http_and_fails_closed_on_malformed() {
    let broker = Arc::new(QueuedStreamBroker::default());
    broker.push_body(
        429,
        &[("retry-after-ms", "10")],
        r#"{"error":{"code":"rate_limit_exceeded","message":"retry compaction"}}"#,
    );
    broker.push_body(
        200,
        &[("content-type", "application/json")],
        &json!({
            "id": "cmp_summary_1",
            "output": [{
                "type": "compaction_summary",
                "id": "cs_1",
                "summary": "Compacted conversation summary."
            }]
        })
        .to_string(),
    );

    let cfg = sample_config().with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(3)
            .with_base_delay(Duration::from_millis(5))
            .with_max_delay(Duration::from_millis(20)),
    );
    let provider = AzureOpenAiResponsesProvider::new(cfg.clone(), broker.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_950_000_000)));
    let plan = sample_plan(vec![message(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Compact me".to_owned(),
        }],
    )]);

    let res = provider
        .compact_remote(&plan, &AzureCompactionOptions::new())
        .await
        .expect("transient 429 on compact_remote must retry cleanly");
    assert_eq!(broker.request_count(), 2);
    assert_eq!(
        res.compaction_item,
        AzureCompactionItem::CompactionSummary {
            id: Some("cs_1".to_owned()),
            summary: Some("Compacted conversation summary.".to_owned()),
        }
    );

    // Malformed payloads fail closed: missing compaction item, empty encrypted_content, API error.
    let encoded = encode_azure_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_950_000_000),
        &AzureCompactionOptions::new(),
    )
    .unwrap();
    let missing_item_err = parse_azure_compaction_response(
        br#"{"output":[{"type":"message","role":"user","content":[]}]}"#,
        TurnId::new(1),
        &encoded,
        None,
    )
    .unwrap_err();
    assert!(matches!(missing_item_err, AzureError::MalformedResponse(_)));

    let empty_enc_err = parse_azure_compaction_response(
        br#"{"output":[{"type":"compaction","encrypted_content":""}]}"#,
        TurnId::new(1),
        &encoded,
        None,
    )
    .unwrap_err();
    assert!(matches!(empty_enc_err, AzureError::MalformedResponse(_)));

    let api_err = parse_azure_compaction_response(
        br#"{"error":{"code":"invalid_request","message":"rejected sk-1234567890abcdef1234567890"}}"#,
        TurnId::new(1),
        &encoded,
        None,
    )
    .unwrap_err();
    assert!(matches!(api_err, AzureError::ProviderResponseFailed { .. }));
    assert!(
        !api_err
            .to_string()
            .contains("sk-1234567890abcdef1234567890")
    );
}

#[tokio::test]
async fn compact_remote_preserves_verbatim_encrypted_reasoning_and_shares_brokered_entra_scope() {
    // End-to-end: Service Principal auth chain -> ScopedHttpCredentialBroker -> `/responses/compact`
    // while preserving exact verbatim `SignedBlock` encrypted reasoning JSON bytes!
    const RAW_REASONING_ITEM: &str = r#"{"type":"reasoning", "id":"rs_compact_1","summary":[{"type":"summary_text","text":"Trace"}],"encrypted_content":"enc-\u0042"}"#;

    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();
    let entra_token = "eyJhbGciOiJSUzI1NiJ9.entra-for-compact-token.sig";
    let entra_srv = tokio::spawn(async move {
        let (mut stream, _) = entra_listener.accept().await.unwrap();
        let _req = read_http_request(&mut stream).await;
        let body = json!({
            "token_type": "Bearer",
            "expires_in": 3600,
            "access_token": entra_token
        })
        .to_string();
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            &[],
            body.as_bytes(),
        )
        .await;
    });

    let azure_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let azure_addr = azure_listener.local_addr().unwrap();
    let captured_compact = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_compact_srv = captured_compact.clone();
    let azure_srv = tokio::spawn(async move {
        let (mut stream, _) = azure_listener.accept().await.unwrap();
        let req = read_http_request(&mut stream).await;
        captured_compact_srv.lock().unwrap().push(req);
        let body = json!({
            "id": "cmp_verbatim_1",
            "output": [{
                "type": "compaction",
                "id": "cmp_item_v1",
                "encrypted_content": "enc_compacted_after_reasoning"
            }]
        })
        .to_string();
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            &[],
            body.as_bytes(),
        )
        .await;
    });

    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_TENANT_ID, "contoso-compact-tenant")
            .with_var(ENV_AZURE_CLIENT_ID, "compact-client-id")
            .with_var(ENV_AZURE_CLIENT_SECRET, "compact-client-secret-999"),
    );
    let now_ms = SystemClock.now_unix_ms();
    let auth_chain = AzureAuthChain::new(
        AzureAuthChainConfig::new().with_entra_authority_url(format!("http://{entra_addr}")),
    )
    .unwrap()
    .with_env_source(env)
    .with_clock(Arc::new(FixedClock::new(now_ms)));

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        format!("http://{azure_addr}/openai/v1"),
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-entra-compact").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    )
    .with_reasoning_effort(AzureReasoningEffort::High);

    let (resolved_cfg, _lease) = auth_chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("Service Principal auth should register broker scope covering /responses/compact");

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let signed_payload = SignedReasoningPayload {
        response_id: Some("resp_prev".to_owned()),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        items: vec![RAW_REASONING_ITEM.to_owned()],
    };
    let signed_bytes = serde_json::to_vec(&signed_payload).unwrap();
    let payload_ref = store_verified_payload(Some(replay_store.as_ref()), signed_bytes).unwrap();

    let mut plan = sample_plan(vec![
        message(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Start".to_owned(),
            }],
        ),
        message(
            2,
            MessageRole::Assistant,
            vec![
                ContentBlock::Reasoning {
                    text: "Trace".to_owned(),
                    signature: Some("enc-B".to_owned()),
                },
                ContentBlock::Text {
                    text: "Reply".to_owned(),
                },
            ],
        ),
    ]);
    plan.replay_attachments.push(ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::parse(PROVIDER_ATTACHMENT_VERSION).unwrap(),
        scope: "turn:1:signed_reasoning".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"prev"),
        compatibility_key: resolved_cfg.compatibility_key(),
        payload_ref,
        replay_mode: ReplayMode::SignedBlock,
    });

    let provider = AzureOpenAiResponsesProvider::new(resolved_cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(now_ms)))
        .with_replay_store(replay_store);

    let result = provider
        .compact_remote(&plan, &AzureCompactionOptions::new())
        .await
        .expect("compact_remote with brokered Entra token and SignedBlock must succeed");
    assert_eq!(result.response_id.as_deref(), Some("cmp_verbatim_1"));

    entra_srv.await.unwrap();
    azure_srv.await.unwrap();

    let reqs = captured_compact.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].request_line,
        "POST /openai/v1/responses/compact HTTP/1.1"
    );
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {entra_token}").as_str())
    );
    let raw_body = std::str::from_utf8(&reqs[0].body).unwrap();
    assert!(
        raw_body.contains(RAW_REASONING_ITEM),
        "compact_remote must preserve exact verbatim encrypted reasoning JSON: {raw_body}"
    );
}

// ============================================================================
// ServiceTier & CacheRetention Config Defaults + Per-Request Overrides
// ============================================================================

#[test]
fn config_service_tier_and_cache_retention_map_to_wire_and_yield_to_request_overrides() {
    assert_eq!(
        AzureServiceTier::from_service_tier(ServiceTier::Fast),
        Some(AzureServiceTier::Priority)
    );
    assert_eq!(
        AzureServiceTier::from_service_tier(ServiceTier::UltraFast),
        Some(AzureServiceTier::Priority)
    );
    assert_eq!(
        AzureServiceTier::from_service_tier(ServiceTier::Slow),
        Some(AzureServiceTier::Flex)
    );
    assert_eq!(
        AzureServiceTier::from_service_tier(ServiceTier::Default),
        None
    );

    let plan = sample_plan(vec![message(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "tier & retention test".to_owned(),
        }],
    )]);

    // Config-level defaults apply when ModelRequestOptions is Default.
    let cfg = sample_config()
        .with_contract_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral);
    let encoded_default = encode_azure_responses_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_950_000_000).with_request_options(&ModelRequestOptions::new()),
    )
    .unwrap();
    assert_eq!(encoded_default.body["service_tier"], "flex");
    assert_eq!(encoded_default.body["prompt_cache_retention"], "in_memory");

    // Per-request ModelRequestOptions overrides config defaults cleanly.
    let override_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent);
    let encoded_override = encode_azure_responses_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_950_000_000).with_request_options(&override_opts),
    )
    .unwrap();
    assert_eq!(encoded_override.body["service_tier"], "priority");
    assert_eq!(encoded_override.body["prompt_cache_retention"], "24h");

    // Legacy JSON config omitting `cache_retention` deserializes cleanly with Default.
    let legacy: AzureOpenAiResponsesConfig = serde_json::from_value(json!({
        "azure_resource_name": "contoso-legacy",
        "model": "gpt-5.4",
        "account_affinity": "acct-legacy",
        "secret_handle": "az-key",
        "compat_class": "azure-openai-responses-v1",
        "encoding_rev": "responses-v1"
    }))
    .unwrap();
    assert_eq!(legacy.cache_retention, CacheRetention::Default);
}

// ============================================================================
// StreamMarkupHealer & ThinkingLoopDetector Streaming Hooks
// ============================================================================

#[tokio::test]
async fn stream_markup_healer_routes_thinking_harmony_and_dsml_across_split_chunks_and_preserves_fences()
 {
    let raw_leaked = concat!(
        "<think>hidden step 1</think>",
        "<|channel|>analysis<|message|>harmony thought<|end|>",
        "<|start|>assistant<|channel|>final<|message|>",
        "Visible prose. ",
        "<｜DSML｜function_calls><｜DSML｜invoke name=\"shell\">ls</｜DSML｜invoke></｜DSML｜function_calls>",
        "\n```xml\n<think>literal code example</think>\n```"
    );

    // Split text into tiny UTF-8 chunks (splitting multi-byte `｜` and markup tags across deltas).
    let mut frames = String::new();
    frames.push_str(&sse_frame(&json!({
        "type": "response.created",
        "response": { "id": "resp_heal_1", "status": "in_progress" }
    })));
    for ch in raw_leaked.chars() {
        frames.push_str(&sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_heal_1",
            "delta": ch.to_string()
        })));
    }
    // Also attach a tool call carrying a leaked DSML parameter tail in its string argument.
    frames.push_str(&sse_frame(&json!({
        "type": "response.output_item.done",
        "output_index": 1,
        "item": {
            "type": "function_call",
            "id": "fc_heal_1",
            "call_id": "call_heal_1",
            "name": "read_file",
            "arguments": "{\"path\":\"src/lib.rs</｜DSML｜parameter>\"}"
        }
    })));
    // Terminal `response.completed` carries raw unhealed text — healer must NOT let it overwrite!
    frames.push_str(&sse_frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_heal_1",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_heal_1",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": raw_leaked }]
            }],
            "usage": { "input_tokens": 20, "output_tokens": 30 }
        }
    })));
    frames.push_str("data: [DONE]\n\n");

    let broker = Arc::new(QueuedStreamBroker::default());
    // Feed SSE payload in 7-byte raw network slices to exercise UTF-8 + SSE + healer chunking together.
    let raw_chunks: Vec<Result<Vec<u8>, SdkError>> = frames
        .as_bytes()
        .chunks(7)
        .map(|slice| Ok(slice.to_vec()))
        .collect();
    broker.push_chunks(200, &[("content-type", "text/event-stream")], raw_chunks);

    let stripped_tokens = Arc::new(AtomicUsize::new(0));
    let stripped_hook = stripped_tokens.clone();
    let hook = Arc::new(move |chunk: &StreamHealChunk| {
        stripped_hook.fetch_add(chunk.stripped_tokens, Ordering::SeqCst);
    });

    let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker)
        .unwrap()
        .with_stream_guards(AzureStreamGuards::standard().with_stream_heal_hook(hook));

    let (tx, rx) = mpsc::channel(1024);
    let result = provider
        .stream_turn_typed(
            sample_plan(vec![message(
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "heal stream".to_owned(),
                }],
            )]),
            tx,
        )
        .await
        .expect("healed stream should complete cleanly");
    let events = drain_events(rx).await;

    let streamed_text: String = events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    let streamed_reasoning: String = events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert!(stripped_tokens.load(Ordering::SeqCst) > 0);
    assert!(streamed_reasoning.contains("hidden step 1"));
    assert!(streamed_reasoning.contains("harmony thought"));
    assert!(streamed_text.contains("Visible prose."));
    assert!(streamed_text.contains("```xml\n<think>literal code example</think>\n```"));
    assert!(!streamed_text.contains("hidden step 1"));
    assert!(!streamed_text.contains("<|channel|>"));
    assert!(!streamed_text.contains("DSML"));

    // Final assistant_content mirrors healed reasoning + clean prose + DSML-cleaned tool args.
    assert!(result.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Reasoning { text, signature: None }
            if text.contains("hidden step 1") && text.contains("harmony thought")
    )));
    let final_text: String = result
        .assistant_content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(final_text, streamed_text);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(
        result.tool_calls[0].arguments_json,
        json!({ "path": "src/lib.rs" })
    );
    assert_eq!(result.tool_calls[0].execution_owner, ExecutionOwner::Host);

    // Non-streaming JSON body parser also heals leaked markup cleanly when armed with guards.
    let cfg = sample_config();
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"json-heal"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: None,
    };
    let json_body = json!({
        "id": "resp_json_heal",
        "status": "completed",
        "output": [{
            "type": "message",
            "id": "msg_j1",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "<think>json reasoning</think>Clean JSON answer"
            }]
        }]
    });
    let (json_tx, json_rx) = mpsc::channel(16);
    let json_result = parse_responses_body_with_guards(
        serde_json::to_vec(&json_body).unwrap().as_slice(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        &json_tx,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap();
    drop(json_tx);
    let json_events = drain_events(json_rx).await;
    assert!(json_events.contains(&ProviderEvent::ReasoningDelta {
        delta: "json reasoning".to_owned(),
    }));
    assert!(json_events.contains(&ProviderEvent::TextDelta {
        delta: "Clean JSON answer".to_owned(),
    }));
    assert_eq!(
        json_result.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "json reasoning".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Clean JSON answer".to_owned(),
            },
        ]
    );
}

#[tokio::test]
async fn thinking_loop_detector_interrupts_native_and_healed_loops_without_retrying() {
    let repeating_unit = "Wait let me re-verify the exact same invariant again. ";
    assert!(repeating_unit.len() <= 60);

    // 1. Native `response.reasoning_text.delta` loop interrupts stream mid-flight without retry.
    let mut native_sse = sse_frame(&json!({
        "type": "response.created",
        "response": { "id": "resp_loop_native", "status": "in_progress" }
    }));
    for _ in 0..10 {
        native_sse.push_str(&sse_frame(&json!({
            "type": "response.reasoning_text.delta",
            "output_index": 0,
            "item_id": "rs_loop_1",
            "delta": repeating_unit
        })));
    }
    native_sse.push_str(&sse_frame(&json!({
        "type": "response.completed",
        "response": { "id": "resp_loop_native", "status": "completed" }
    })));

    let broker = Arc::new(QueuedStreamBroker::default());
    broker.push_body(200, &[("content-type", "text/event-stream")], &native_sse);
    // Queue a second response that MUST NEVER be requested (thinking loops must not auto-retry).
    broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_never", "status": "completed" }
        })),
    );

    let observed_loop: ObservedLoopSlot = Arc::new(Mutex::new(None));
    let observed_writer = observed_loop.clone();

    let cfg = sample_config()
        .with_reasoning_effort(AzureReasoningEffort::High)
        .with_retry_policy(RetryPolicy::default().with_max_attempts(4));
    let provider = AzureOpenAiResponsesProvider::new(cfg, broker.clone())
        .unwrap()
        .with_thinking_loop_config(Some(ThinkingLoopConfig::new()))
        .with_thinking_loop_hook(Arc::new(move |detection, kind| {
            *observed_writer.lock().unwrap() = Some((detection, kind));
        }));

    let (tx, rx) = mpsc::channel(64);
    let err = provider
        .stream_turn_typed(
            sample_plan(vec![message(
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "trigger native loop".to_owned(),
                }],
            )]),
            tx,
        )
        .await
        .unwrap_err();
    let events = drain_events(rx).await;

    assert!(
        err.is_thinking_loop(),
        "expected ThinkingLoopDetected, got {err:?}"
    );
    assert_eq!(
        broker.request_count(),
        1,
        "ThinkingLoopDetected must not trigger provider pre-delta retry"
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::Completed(_))),
        "interrupted loop must never emit Completed"
    );
    let (detection, kind) = observed_loop
        .lock()
        .unwrap()
        .expect("ThinkingLoopHook must fire");
    assert_eq!(kind, Some(ThinkingLoopKind::ExactCycle));
    assert!(detection.repeat_count >= 4);

    // 2. Leaked `<think>` reasoning loop extracted by StreamMarkupHealer is ALSO caught.
    let healed_loop_text = format!("<think>{}</think>never reached", repeating_unit.repeat(8));
    let healed_sse = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_loop_healed", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_loop_healed",
            "delta": healed_loop_text
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_loop_healed", "status": "completed" }
        })),
    ]
    .concat();

    let healed_hook_fired = Arc::new(AtomicBool::new(false));
    let healed_hook_writer = healed_hook_fired.clone();
    let guards = AzureStreamGuards::standard().with_thinking_loop_hook(Arc::new(move |_, _| {
        healed_hook_writer.store(true, Ordering::SeqCst);
    }));
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(2),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"healed-loop"),
        compatibility_key: sample_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: None,
    };
    let (tx_h, _rx_h) = mpsc::channel(32);
    let healed_err = parse_responses_chunks_with_guards(
        [healed_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx_h,
        &guards,
    )
    .await
    .unwrap_err();
    assert!(healed_err.is_thinking_loop(), "{healed_err:?}");
    assert!(healed_hook_fired.load(Ordering::SeqCst));

    // 3. Non-streaming JSON body reasoning loop is also caught fail-closed.
    let json_loop_body = json!({
        "id": "resp_json_loop",
        "status": "completed",
        "output": [{
            "type": "reasoning",
            "id": "rs_json_1",
            "summary": [{ "type": "summary_text", "text": repeating_unit.repeat(8) }]
        }]
    });
    let (tx_j, _rx_j) = mpsc::channel(16);
    let json_loop_err = parse_responses_body_with_guards(
        serde_json::to_vec(&json_loop_body).unwrap().as_slice(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx_j,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap_err();
    assert!(json_loop_err.is_thinking_loop(), "{json_loop_err:?}");
}

#[tokio::test]
async fn disabled_stream_guards_preserve_exact_legacy_passthrough_behavior() {
    let literal_text = "<think>keep literal when disabled</think>Hello";
    let sse = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_legacy", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_legacy",
            "delta": literal_text
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_legacy", "status": "completed" }
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();

    let broker = Arc::new(QueuedStreamBroker::default());
    broker.push_body(200, &[("content-type", "text/event-stream")], &sse);

    // Default provider leaves AzureStreamGuards disabled for pass-through compatibility.
    let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker).unwrap();
    assert!(!provider.stream_guards().is_active());

    let (tx, rx) = mpsc::channel(16);
    let result = provider
        .stream_turn(
            sample_plan(vec![message(
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "legacy check".to_owned(),
                }],
            )]),
            tx,
        )
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: literal_text.to_owned(),
        }]
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::ReasoningDelta { .. }))
    );

    // Sanity check helper builder ergonomics on AzureStreamGuards + provider.
    let provider_custom =
        AzureOpenAiResponsesProvider::new(sample_config(), Arc::new(QueuedStreamBroker::default()))
            .unwrap()
            .with_stream_heal_config(Some(StreamHealConfig::new()))
            .with_thinking_loop_config(Some(ThinkingLoopConfig::new()));
    assert!(provider_custom.stream_guards().is_active());

    let _unused_spec_compile_check = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: None,
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "noop".to_owned(),
        arguments_json: json!({}),
    };
}

#[tokio::test]
async fn empty_text_delta_with_healer_does_not_drop_done_or_completed_message() {
    let cfg = sample_config();
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(10),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"empty-delta-heal"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: None,
    };

    // 1. Empty `response.output_text.delta` followed by `response.output_text.done` + `response.completed`.
    let sse_text_done = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_empty_delta_done", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_empty_1",
            "delta": ""
        })),
        sse_frame(&json!({
            "type": "response.output_text.done",
            "output_index": 0,
            "item_id": "msg_empty_1",
            "text": "<think>planned step</think>Recovered from output_text.done"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_empty_delta_done",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_empty_1",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "<think>planned step</think>Recovered from output_text.done"
                    }]
                }]
            }
        })),
    ]
    .concat();
    let (tx1, _rx1) = mpsc::channel(16);
    let res1 = parse_responses_chunks_with_guards(
        [sse_text_done.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx1,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap();
    assert_eq!(
        res1.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "planned step".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Recovered from output_text.done".to_owned(),
            },
        ]
    );

    // 2. Empty `response.output_text.delta` followed directly by `response.output_item.done`.
    let sse_item_done = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_empty_delta_item_done", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_empty_2",
            "delta": ""
        })),
        sse_frame(&json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_empty_2",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "<think>item thought</think>Recovered from output_item.done"
                }]
            }
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_empty_delta_item_done",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_empty_2",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "<think>item thought</think>Recovered from output_item.done"
                    }]
                }]
            }
        })),
    ]
    .concat();
    let (tx2, _rx2) = mpsc::channel(16);
    let res2 = parse_responses_chunks_with_guards(
        [sse_item_done.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx2,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap();
    assert_eq!(
        res2.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "item thought".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Recovered from output_item.done".to_owned(),
            },
        ]
    );

    // 3. Empty `response.output_text.delta` (item_id only) followed directly by `response.completed`.
    let sse_completed_only = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_empty_delta_completed", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "item_id": "msg_empty_3",
            "delta": ""
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_empty_delta_completed",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_empty_3",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "<think>final thought</think>Recovered from response.completed"
                    }]
                }]
            }
        })),
    ]
    .concat();
    let (tx3, _rx3) = mpsc::channel(16);
    let res3 = parse_responses_chunks_with_guards(
        [sse_completed_only.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx3,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap();
    assert_eq!(
        res3.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "final thought".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Recovered from response.completed".to_owned(),
            },
        ]
    );

    // 4. Non-empty thinking-only delta STILL marks the item healed so raw `<think>` in
    //    `response.completed` is never re-ingested as visible text.
    let sse_thinking_only = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_think_only", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_think_only",
            "delta": "<think>hidden only</think>"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_think_only",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_think_only",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "<think>hidden only</think>"
                    }]
                }]
            }
        })),
    ]
    .concat();
    let (tx4, _rx4) = mpsc::channel(16);
    let res4 = parse_responses_chunks_with_guards(
        [sse_thinking_only.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx4,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap();
    assert_eq!(
        res4.assistant_content,
        vec![ContentBlock::Reasoning {
            text: "hidden only".to_owned(),
            signature: None,
        }]
    );
}

#[test]
fn compaction_parser_excludes_malformed_compaction_items_from_replacement_history_and_replay_payload()
 {
    let cfg = sample_config();
    let plan = sample_plan(vec![message(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Keep history clean".to_owned(),
        }],
    )]);
    let encoded = encode_azure_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_950_000_000),
        &AzureCompactionOptions::new(),
    )
    .unwrap();
    let replay_store = InMemoryReplayPayloadStore::new();

    let body = json!({
        "id": "cmp_mixed_validity",
        "output": [
            {
                "type": "message",
                "id": "msg_u1",
                "role": "user",
                "content": [{ "type": "input_text", "text": "Kept user turn" }]
            },
            {
                "type": "compaction",
                "id": "cmp_valid",
                "encrypted_content": "enc_valid_checkpoint_blob"
            },
            {
                "type": "compaction",
                "id": "cmp_empty",
                "encrypted_content": ""
            },
            {
                "type": "compaction",
                "id": "cmp_whitespace",
                "encrypted_content": "   "
            },
            {
                "type": "compaction",
                "id": "cmp_missing_field"
            },
            {
                "type": "compaction",
                "id": "cmp_wrong_type",
                "encrypted_content": 42
            }
        ]
    });

    let result = parse_azure_compaction_response(
        serde_json::to_vec(&body).unwrap().as_slice(),
        TurnId::new(9),
        &encoded,
        Some(&replay_store),
    )
    .expect("valid compaction item should succeed while excluding malformed peers");

    assert_eq!(
        result.compaction_item,
        AzureCompactionItem::EncryptedCompaction {
            id: Some("cmp_valid".to_owned()),
            encrypted_content: "enc_valid_checkpoint_blob".to_owned(),
        }
    );
    assert_eq!(result.replacement_history.len(), 2);
    assert_eq!(result.replacement_history[0]["id"], "msg_u1");
    assert_eq!(result.replacement_history[1]["id"], "cmp_valid");

    let attachment = result
        .replay_attachment
        .as_ref()
        .expect("replay attachment must be stored");
    let stored_bytes = load_verified_payload(&replay_store, &attachment.payload_ref)
        .unwrap()
        .expect("stored compaction payload bytes");
    let stored_payload: AzureCompactionReplayPayload =
        serde_json::from_slice(&stored_bytes).unwrap();
    assert_eq!(stored_payload.replacement_history.len(), 2);
    assert!(stored_payload.replacement_history.iter().all(|item| {
        item.get("id").and_then(Value::as_str) != Some("cmp_empty")
            && item.get("id").and_then(Value::as_str) != Some("cmp_whitespace")
            && item.get("id").and_then(Value::as_str) != Some("cmp_missing_field")
            && item.get("id").and_then(Value::as_str) != Some("cmp_wrong_type")
    }));
}

#[test]
fn native_compaction_attachment_replays_verbatim_for_unpruned_and_pruned_histories() {
    let cfg = sample_config().with_reasoning_effort(AzureReasoningEffort::Medium);
    let replay_store = InMemoryReplayPayloadStore::new();
    let msg1 = message(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Early turn user question".to_owned(),
        }],
    );
    let msg2 = message(
        2,
        MessageRole::Assistant,
        vec![ContentBlock::Text {
            text: "Early turn assistant answer".to_owned(),
        }],
    );
    let msg3 = CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Post-compaction follow-up".to_owned(),
        }],
        created_at_unix_ms: 1_700_950_000_003,
        injection_receipts: Vec::new(),
    };

    let compact_plan = sample_plan(vec![msg1.clone(), msg2.clone()]);
    let encoded_compact = encode_azure_compaction_request(
        &cfg,
        &compact_plan,
        &EncodeOptions::new(1_700_950_000_000),
        &AzureCompactionOptions::new(),
    )
    .unwrap();

    // Non-alphabetical key order inside `"type":"compaction"` verifies byte-for-byte verbatim replay.
    let exact_compaction_item = r#"{"z_tag":9,"type":"compaction","id":"cmp_verbatim_1","encrypted_content":"enc_verbatim_checkpoint_v1","a_meta":1}"#;
    let raw_compact_response = format!(
        r#"{{"id":"cmp_resp_1","output":[{{"type":"reasoning","id":"rs_drop"}},{{"type":"message","id":"msg_keep","role":"user","content":[{{"type":"input_text","text":"Kept context"}}]}},{exact_compaction_item}]}}"#
    );

    let compact_result = parse_azure_compaction_response(
        raw_compact_response.as_bytes(),
        TurnId::new(4),
        &encoded_compact,
        Some(&replay_store),
    )
    .expect("compaction response should parse and store attachment");
    assert_eq!(
        compact_result.verbatim_items.get(&1).map(String::as_str),
        Some(exact_compaction_item)
    );
    let attachment = compact_result
        .replay_attachment
        .clone()
        .expect("NativeCompaction attachment must be produced");

    // 1. Unpruned history `[1, 2, 3]` replaces `[1, 2]` with `replacement_history` + `[3]`.
    let mut unpruned_plan = sample_plan(vec![msg1, msg2, msg3.clone()]);
    unpruned_plan.replay_attachments.push(attachment.clone());
    let unpruned_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &unpruned_plan,
        &EncodeOptions::new(1_700_950_001_000).with_replay_store(&replay_store),
    )
    .unwrap();
    let unpruned_input = unpruned_encoded.body["input"].as_array().unwrap();
    assert_eq!(unpruned_input.len(), 3);
    assert_eq!(unpruned_input[0]["id"], "msg_keep");
    assert_eq!(unpruned_input[1]["type"], "compaction");
    assert_eq!(unpruned_input[1]["id"], "cmp_verbatim_1");
    assert_eq!(
        unpruned_input[2]["content"][0]["text"],
        "Post-compaction follow-up"
    );
    let unpruned_wire = String::from_utf8(unpruned_encoded.body_bytes().unwrap()).unwrap();
    assert!(
        unpruned_wire.contains(exact_compaction_item),
        "verbatim compaction JSON must preserve exact key order on wire: {unpruned_wire}"
    );

    // 2. Pruned history `[3 (parent=2)]` prepends `replacement_history` ahead of `[3]`.
    let mut pruned_plan = sample_plan(vec![msg3]);
    pruned_plan.replay_attachments.push(attachment.clone());
    let pruned_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &pruned_plan,
        &EncodeOptions::new(1_700_950_002_000)
            .with_replay_store(&replay_store)
            .with_omit_encrypted_reasoning(true),
    )
    .unwrap();
    assert!(
        pruned_encoded.body.get("include").is_none(),
        "omit_encrypted_reasoning(true) must omit include while preserving NativeCompaction"
    );
    let pruned_input = pruned_encoded.body["input"].as_array().unwrap();
    assert_eq!(pruned_input.len(), 3);
    assert_eq!(pruned_input[0]["id"], "msg_keep");
    assert_eq!(pruned_input[1]["type"], "compaction");
    assert_eq!(
        pruned_input[2]["content"][0]["text"],
        "Post-compaction follow-up"
    );
    let pruned_wire = String::from_utf8(pruned_encoded.body_bytes().unwrap()).unwrap();
    assert!(
        pruned_wire.contains(exact_compaction_item),
        "pruned replay must also emit exact verbatim compaction JSON: {pruned_wire}"
    );

    // 3. Incompatible compatibility_key ignores NativeCompaction and falls back cleanly.
    let other_cfg = cfg.clone().with_deployment_name("different-deployment");
    let other_encoded = encode_azure_responses_request_with_options(
        &other_cfg,
        &unpruned_plan,
        &EncodeOptions::new(1_700_950_003_000).with_replay_store(&replay_store),
    )
    .unwrap();
    let other_input = other_encoded.body["input"].as_array().unwrap();
    assert_eq!(other_input.len(), 3);
    assert_eq!(
        other_input[0]["content"][0]["text"],
        "Early turn user question"
    );

    // 4. Empty `compaction_summary` with neither `summary` nor `encrypted_content` fails closed,
    //    while `compaction_summary` carrying non-empty `encrypted_content` is accepted verbatim.
    for empty_summary_json in [
        r#"{"output":[{"type":"compaction_summary"}]}"#,
        r#"{"output":[{"type":"compaction_summary","summary":"   "}]}"#,
        r#"{"output":[{"type":"compaction_summary","summary":"","encrypted_content":"  "}]}"#,
    ] {
        let err = parse_azure_compaction_response(
            empty_summary_json.as_bytes(),
            TurnId::new(5),
            &encoded_compact,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, AzureError::MalformedResponse(_)),
            "empty compaction_summary `{empty_summary_json}` must fail closed, got {err:?}"
        );
    }

    let encrypted_summary_raw = r#"{"z":2,"type":"compaction_summary","id":"cs_enc","encrypted_content":"enc_sum_blob","a":1}"#;
    let encrypted_summary_body = format!(r#"{{"output":[{encrypted_summary_raw}]}}"#);
    let summary_res = parse_azure_compaction_response(
        encrypted_summary_body.as_bytes(),
        TurnId::new(6),
        &encoded_compact,
        None,
    )
    .expect("compaction_summary with encrypted_content must be accepted");
    assert_eq!(
        summary_res.verbatim_items.get(&0).map(String::as_str),
        Some(encrypted_summary_raw)
    );
}

#[tokio::test]
async fn refusal_content_filter_and_cancelled_responses_isolate_deltas_and_thinking_loop() {
    let cfg = sample_config();
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(20),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"isolation-ctx"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: Some(60_000),
    };
    let repeating_thought =
        "Let me reconsider step alpha and verify invariant beta over and over again. ".repeat(12);

    // 1. Non-streaming content_filter + refusal + looping reasoning + text must NOT emit
    //    TextDelta / ReasoningDelta and must NOT let ThinkingLoopDetected override ContentFilter.
    let cf_body = json!({
        "id": "resp_cf_iso",
        "status": "incomplete",
        "incomplete_details": { "reason": "content_filter" },
        "output": [
            {
                "type": "reasoning",
                "id": "rs_cf",
                "summary": [{ "type": "summary_text", "text": repeating_thought }]
            },
            {
                "type": "message",
                "id": "msg_cf",
                "content": [
                    { "type": "output_text", "text": "<think>hidden</think>blocked text" },
                    { "type": "refusal", "refusal": "filtered" }
                ]
            }
        ]
    });
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = parse_responses_body_with_guards(
        serde_json::to_vec(&cf_body).unwrap().as_slice(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx1,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("content_filter must not be overridden by ThinkingLoopDetected");
    drop(tx1);
    let events1 = drain_events(rx1).await;
    assert_eq!(res1.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(res1.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(res1.tool_calls, [] as [ToolCallSpec; 0]);
    assert!(res1.continuation.is_none());
    assert!(
        !events1.iter().any(|ev| matches!(
            ev,
            ProviderEvent::TextDelta { .. } | ProviderEvent::ReasoningDelta { .. }
        )),
        "content_filter must leak zero TextDelta/ReasoningDelta: {events1:?}"
    );
    assert_eq!(
        events1
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RefusalDiagnostic { .. }))
            .count(),
        1
    );

    // 2. Non-streaming cancelled response with looping reasoning + text + tool call must NOT emit
    //    TextDelta / ReasoningDelta and must NOT trip ThinkingLoopDetected.
    let cancelled_body = json!({
        "id": "resp_cancel_iso",
        "status": "cancelled",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_cancel",
                "summary": [{ "type": "summary_text", "text": repeating_thought }]
            },
            {
                "type": "message",
                "id": "msg_cancel",
                "content": [{ "type": "output_text", "text": "<think>loop</think>cancelled text" }]
            },
            {
                "type": "function_call",
                "id": "fc_cancel",
                "call_id": "call_cancel",
                "name": "dangerous_tool",
                "arguments": "{}"
            }
        ]
    });
    let (tx2, rx2) = mpsc::channel(32);
    let res2 = parse_responses_body_with_guards(
        serde_json::to_vec(&cancelled_body).unwrap().as_slice(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx2,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("cancelled response must not be overridden by ThinkingLoopDetected");
    drop(tx2);
    let events2 = drain_events(rx2).await;
    assert_eq!(res2.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(res2.tool_calls, [] as [ToolCallSpec; 0]);
    assert!(res2.continuation.is_none());
    assert!(
        !events2.iter().any(|ev| matches!(
            ev,
            ProviderEvent::TextDelta { .. }
                | ProviderEvent::ReasoningDelta { .. }
                | ProviderEvent::ToolCallProposed(_)
        )),
        "cancelled body must leak zero deltas or tool proposals: {events2:?}"
    );

    // 3. SSE refusal delivered in `response.output_item.done` followed by `[DONE]` (or
    //    `response.completed` omitting `output`) sets `had_refusal`, emits `RefusalDiagnostic`,
    //    and suppresses earlier `function_call` items.
    let tool_added = sse_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_ref_1",
            "call_id": "call_ref_1",
            "name": "delete_everything",
            "arguments": "{}"
        }
    }));
    let refusal_item_done = sse_frame(&json!({
        "type": "response.output_item.done",
        "output_index": 1,
        "item": {
            "type": "message",
            "id": "msg_ref_done",
            "role": "assistant",
            "content": [{ "type": "refusal", "refusal": "Policy refused in output_item.done" }]
        }
    }));
    let post_refusal_text = sse_frame(&json!({
        "type": "response.output_text.delta",
        "output_index": 1,
        "item_id": "msg_ref_done",
        "delta": "leaked after refusal"
    }));
    let post_refusal_reasoning = sse_frame(&json!({
        "type": "response.reasoning_text.delta",
        "output_index": 2,
        "delta": "leaked reasoning after refusal"
    }));
    let post_refusal_args = sse_frame(&json!({
        "type": "response.function_call_arguments.delta",
        "output_index": 0,
        "item_id": "fc_ref_1",
        "delta": "{\"bad\":true}"
    }));
    let completed_no_output = sse_frame(&json!({
        "type": "response.completed",
        "response": { "id": "resp_ref_no_out", "status": "completed" }
    }));

    for (label, sse) in [
        (
            "output_item.done refusal + [DONE]",
            format!(
                "{tool_added}{refusal_item_done}{post_refusal_text}{post_refusal_reasoning}{post_refusal_args}data: [DONE]\n\n"
            ),
        ),
        (
            "output_item.done refusal + completed without output",
            format!(
                "{tool_added}{refusal_item_done}{post_refusal_text}{post_refusal_reasoning}{post_refusal_args}{completed_no_output}"
            ),
        ),
    ] {
        let (tx, rx) = mpsc::channel(32);
        let res = parse_responses_chunks_with_guards(
            [sse.as_bytes()],
            &ctx,
            &LogicalCallIdAllocator::default(),
            &tx,
            &AzureStreamGuards::standard(),
        )
        .await
        .expect(label);
        drop(tx);
        let events = drain_events(rx).await;
        assert_eq!(res.finish_reason, ProviderFinishReason::Refusal, "{label}");
        assert_eq!(res.tool_calls, [] as [ToolCallSpec; 0], "{label}");
        assert_eq!(res.assistant_content, [] as [ContentBlock; 0], "{label}");
        assert!(res.continuation.is_none(), "{label}");
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::RefusalDiagnostic { message, .. }
                    if message.contains("Policy refused in output_item.done")
            )),
            "{label}: missing RefusalDiagnostic in {events:?}"
        );
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
                    | ProviderEvent::ToolCallProposed(_)
            )),
            "{label}: leaked post-refusal delta or tool call in {events:?}"
        );
    }

    // 4. Held-back healer tag bytes before `response.cancelled` or `response.incomplete`
    //    (`content_filter`) are discarded without leaking `TextDelta`/`ReasoningDelta`.
    let held_tag = sse_frame(&json!({
        "type": "response.output_text.delta",
        "output_index": 0,
        "item_id": "msg_held",
        "delta": "<thi"
    }));
    let cancelled_frame = sse_frame(&json!({
        "type": "response.cancelled",
        "response": { "id": "resp_held_cancel", "status": "cancelled" }
    }));
    let (tx4, rx4) = mpsc::channel(32);
    let res4 = parse_responses_chunks_with_guards(
        [format!("{held_tag}{cancelled_frame}").as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx4,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("held healer buffer before response.cancelled must not fail");
    drop(tx4);
    let events4 = drain_events(rx4).await;
    assert_eq!(res4.finish_reason, ProviderFinishReason::Cancelled);
    assert!(
        !events4.iter().any(|ev| matches!(
            ev,
            ProviderEvent::TextDelta { .. } | ProviderEvent::ReasoningDelta { .. }
        )),
        "held-back healer prefix must not flush on response.cancelled: {events4:?}"
    );
}

#[tokio::test]
async fn store_responses_false_suppresses_continuation_when_response_omits_store_or_ends_on_done() {
    let cfg_unstored = sample_config().with_store_responses(Some(false));

    // 1. Provider with `store_responses: Some(false)`: SSE `response.completed` omitting `"store"`,
    //    SSE ending on `[DONE]`, and non-streaming JSON omitting `"store"` must NEVER mint a
    //    continuation or emit `ContinuationUpdated`.
    let sse_completed_omits_store = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_unstored_1", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "Hello unstored"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_unstored_1", "status": "completed" }
        })),
    ]
    .concat();
    let sse_done_only = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_unstored_2", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "Done only"
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();
    let json_omits_store = json!({
        "id": "resp_unstored_3",
        "status": "completed",
        "output": [{
            "type": "message",
            "content": [{ "type": "output_text", "text": "JSON unstored" }]
        }]
    })
    .to_string();

    for (label, content_type, body) in [
        (
            "SSE response.completed omitting store",
            "text/event-stream",
            sse_completed_omits_store,
        ),
        ("SSE [DONE] only", "text/event-stream", sse_done_only),
        (
            "JSON body omitting store",
            "application/json",
            json_omits_store,
        ),
    ] {
        let broker = Arc::new(QueuedStreamBroker::default());
        broker.push_body(200, &[("content-type", content_type)], &body);
        let provider = AzureOpenAiResponsesProvider::new(cfg_unstored.clone(), broker).unwrap();
        let (tx, rx) = mpsc::channel(16);
        let res = provider
            .stream_turn(
                sample_plan(vec![message(
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "ping".to_owned(),
                    }],
                )]),
                tx,
            )
            .await
            .expect(label);
        let events = drain_events(rx).await;
        assert!(
            res.continuation.is_none(),
            "{label}: expected continuation=None, got {:?}",
            res.continuation
        );
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::ContinuationUpdated(_))),
            "{label}: must not emit ContinuationUpdated: {events:?}"
        );
    }

    // 2. Direct parser (config store_responses=None): `"store": false` in `response.created`
    //    must survive a `response.completed` that omits `"store"`, as well as `[DONE]`.
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(21),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"created-store-false"),
        compatibility_key: sample_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: Some(60_000),
    };
    let sse_created_false_then_completed_omits = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_created_false_1", "status": "in_progress", "store": false }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "Hi"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_created_false_1", "status": "completed" }
        })),
    ]
    .concat();
    let sse_created_false_then_done = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_created_false_2", "status": "in_progress", "store": false }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "Hi"
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();

    for (label, sse) in [
        (
            "response.created store=false + completed omitting store",
            sse_created_false_then_completed_omits,
        ),
        (
            "response.created store=false + [DONE]",
            sse_created_false_then_done,
        ),
    ] {
        let (tx, rx) = mpsc::channel(16);
        let res = parse_responses_chunks_with_guards(
            [sse.as_bytes()],
            &ctx,
            &LogicalCallIdAllocator::default(),
            &tx,
            &AzureStreamGuards::disabled(),
        )
        .await
        .expect(label);
        drop(tx);
        let events = drain_events(rx).await;
        assert!(res.continuation.is_none(), "{label}");
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::ContinuationUpdated(_))),
            "{label}"
        );
    }
}

#[test]
fn parallel_tool_results_preserve_canonical_call_order_across_turn_local_split() {
    let cfg = sample_config();
    let call_a = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_A").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "read_file".to_owned(),
        arguments_json: json!({ "path": "a.rs" }),
    };
    let call_b = ToolCallSpec {
        logical_call_id: LogicalCallId::new(2),
        provider_call_id: Some(ProviderCallId::new("call_B").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "read_file".to_owned(),
        arguments_json: json!({ "path": "b.rs" }),
    };
    let messages = vec![
        message(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Read both files".to_owned(),
            }],
        ),
        message(
            2,
            MessageRole::Assistant,
            vec![
                ContentBlock::ToolCall(call_a.clone()),
                ContentBlock::ToolCall(call_b.clone()),
            ],
        ),
        message(
            3,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Steering note".to_owned(),
            }],
        ),
        message(
            4,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call_b.logical_call_id,
                provider_call_id: call_b.provider_call_id.clone(),
                provider_item_id: None,
                tool_name: "read_file".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("contents of b"),
                },
            })],
        ),
        message(
            5,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call_a.logical_call_id,
                provider_call_id: call_a.provider_call_id.clone(),
                provider_item_id: None,
                tool_name: "read_file".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("contents of a"),
                },
            })],
        ),
    ];

    // 1. Continuation mode: `known = [1, 2]`, `earlier = []`, `current = [3, 4, 5]` (split at
    //    steering User(3)) must still emit `call_A` BEFORE `call_B`.
    let mut cont_plan = sample_plan(messages.clone());
    let ack_digest = compute_projection_digest(&cfg, &cont_plan, &[1, 2]);
    cont_plan.continuation = Some(Continuation {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        remote_conversation_id: None,
        previous_response_id: Some("resp_prev_calls".to_owned()),
        acknowledged_input: vec![1, 2],
        projection_digest: ack_digest,
        delivered_injection_ids: Some(BTreeSet::new()),
        expires_at_unix_ms: Some(1_700_999_000_000),
    });
    let cont_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &cont_plan,
        &EncodeOptions::new(1_700_950_000_000),
    )
    .unwrap();
    assert_eq!(cont_encoded.strategy, RequestReplayStrategy::Continuation);
    let cont_outputs: Vec<&str> = cont_encoded.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| item.get("call_id").and_then(Value::as_str))
        .collect();
    assert_eq!(cont_outputs, vec!["call_A", "call_B"]);

    // 2. NativeCompaction mode covering `[1, 2]` with `known = [1, 2]`, `earlier = []`,
    //    `current = [3, 4, 5]` must also emit `call_A` BEFORE `call_B`.
    let replay_store = InMemoryReplayPayloadStore::new();
    let compact_payload = AzureCompactionReplayPayload {
        response_id: Some("cmp_order".to_owned()),
        turn_id: TurnId::new(1),
        covered_entries: vec![1, 2],
        deployment_name: "gpt-5.4".to_owned(),
        operation_id: None,
        replacement_history: vec![json!({
            "type": "compaction",
            "id": "cmp_1",
            "encrypted_content": "enc_order_blob"
        })],
        verbatim_items: BTreeMap::new(),
        compaction_item: AzureCompactionItem::EncryptedCompaction {
            id: Some("cmp_1".to_owned()),
            encrypted_content: "enc_order_blob".to_owned(),
        },
    };
    let payload_ref = store_verified_payload(
        Some(&replay_store),
        serde_json::to_vec(&compact_payload).unwrap(),
    )
    .unwrap();
    let mut compact_plan = sample_plan(messages);
    compact_plan.replay_attachments.push(ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::parse(PROVIDER_ATTACHMENT_VERSION).unwrap(),
        scope: "turn:1:native_compaction".to_owned(),
        covered_entries: vec![1, 2],
        base_projection_digest: ContentDigest::sha256_of(b"cmp-order"),
        compatibility_key: cfg.compatibility_key(),
        payload_ref,
        replay_mode: ReplayMode::NativeCompaction,
    });
    let compact_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &compact_plan,
        &EncodeOptions::new(1_700_950_000_000).with_replay_store(&replay_store),
    )
    .unwrap();
    let compact_outputs: Vec<&str> = compact_encoded.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| item.get("call_id").and_then(Value::as_str))
        .collect();
    assert_eq!(compact_outputs, vec!["call_A", "call_B"]);
}

#[tokio::test]
async fn colliding_output_index_with_stream_guards_heals_text_and_detects_reasoning_loops() {
    let cfg = sample_config();
    let ctx = ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(30),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"colliding-guards"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::default(),
        now_unix_ms: 1_700_950_000_000,
        continuation_ttl_ms: None,
    };

    // 1. StreamMarkupHealer heals streamed text deltas that collide on `output_index: 0` with an
    //    existing reasoning item and does not re-ingest raw `<think>` markup on `response.completed`.
    let colliding_healed_sse = [
        sse_frame(&json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": { "type": "reasoning", "id": "rs_0", "summary": [{ "text": "Native plan" }] }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_collide",
            "delta": "<think>healed thought</think>Hello"
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_collide",
            "delta": " world"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_collide_heal",
                "status": "completed",
                "output": [
                    { "type": "reasoning", "id": "rs_0", "summary": [{ "text": "Native plan" }] },
                    {
                        "type": "message",
                        "id": "msg_collide",
                        "content": [{ "type": "output_text", "text": "<think>healed thought</think>Hello world" }]
                    }
                ]
            }
        })),
    ]
    .concat();
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = parse_responses_chunks_with_guards(
        [colliding_healed_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx1,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("colliding healed deltas must preserve both reasoning and healed text");
    drop(tx1);
    let events1 = drain_events(rx1).await;
    assert_eq!(
        res1.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Native plan".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "healed thought".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Hello world".to_owned(),
            },
        ]
    );
    assert!(events1.contains(&ProviderEvent::ReasoningDelta {
        delta: "healed thought".to_owned(),
    }));
    assert!(events1.contains(&ProviderEvent::TextDelta {
        delta: "Hello".to_owned(),
    }));
    assert!(events1.contains(&ProviderEvent::TextDelta {
        delta: " world".to_owned(),
    }));

    // 2. Colliding `output_text.done` (without deltas) with StreamMarkupHealer heals cleanly.
    let colliding_done_sse = [
        sse_frame(&json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": { "type": "reasoning", "id": "rs_0", "summary": [{ "text": "Plan" }] }
        })),
        sse_frame(&json!({
            "type": "response.output_text.done",
            "output_index": 0,
            "item_id": "msg_done_collide",
            "text": "<think>hidden</think>Done answer"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_collide_done", "status": "completed" }
        })),
    ]
    .concat();
    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = parse_responses_chunks_with_guards(
        [colliding_done_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx2,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("colliding output_text.done with healer must succeed");
    assert_eq!(
        res2.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "hidden".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Done answer".to_owned(),
            },
        ]
    );

    // 3. Colliding reasoning delta on a message-occupied `output_index: 0` still feeds
    //    ThinkingLoopDetector and fails closed on a degenerate loop.
    let repeating_unit = "Wait let me re-verify the exact same invariant again. ";
    let mut colliding_loop_sse = sse_frame(&json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "message",
            "id": "msg_0",
            "content": [{ "type": "output_text", "text": "Hi" }]
        }
    }));
    for _ in 0..10 {
        colliding_loop_sse.push_str(&sse_frame(&json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "item_id": "rs_loop",
            "delta": repeating_unit
        })));
    }
    colliding_loop_sse.push_str(&sse_frame(&json!({
        "type": "response.completed",
        "response": { "id": "resp_collide_loop", "status": "completed" }
    })));
    let (tx3, _rx3) = mpsc::channel(32);
    let err3 = parse_responses_chunks_with_guards(
        [colliding_loop_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx3,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap_err();
    assert!(
        err3.is_thinking_loop(),
        "expected ThinkingLoopDetected on colliding reasoning delta, got {err3:?}"
    );

    // 4. Overlong `item_id` (>256 bytes) is treated as absent on non-call healed text deltas,
    //    while tool calls still fail closed with `AzureError::Contract` with stream guards armed.
    let bad_id = "x".repeat(300);
    let overlong_non_call_sse = [
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": bad_id,
            "delta": "<think>secret</think>Hello"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_bad_id", "status": "completed" }
        })),
    ]
    .concat();
    let (tx4a, _rx4a) = mpsc::channel(32);
    let res4a = parse_responses_chunks_with_guards(
        [overlong_non_call_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx4a,
        &AzureStreamGuards::standard(),
    )
    .await
    .expect("overlong non-call item_id must be ignored and still heal text");
    assert_eq!(
        res4a.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Hello".to_owned(),
            },
        ]
    );

    let invalid_call_id_sse = [
        sse_frame(&json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": bad_id,
            "delta": "{}"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_bad_call_id", "status": "completed" }
        })),
    ]
    .concat();
    let (tx4b, _rx4b) = mpsc::channel(32);
    let err4 = parse_responses_chunks_with_guards(
        [invalid_call_id_sse.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx4b,
        &AzureStreamGuards::standard(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err4, AzureError::Contract(_)));
}
