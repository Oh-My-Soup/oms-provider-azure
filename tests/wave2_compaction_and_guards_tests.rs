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
    ContentDigest, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, LogicalCallId,
    MessageRole, ModelRequestOptions, ModuleId, PROVIDER_ATTACHMENT_VERSION, PromptCacheRoutingKey,
    ProviderAccountAffinity, ProviderEvent, ProviderRequestPlan, ReplayAttachment, ReplayMode,
    RunId, SecretHandleId, ServiceTier, SessionId, TokenUsage, ToolCallSpec, TurnId,
};
use oms_provider_azure::{
    AzureAuthChain, AzureAuthChainConfig, AzureAuthKind, AzureCompactionItem,
    AzureCompactionOptions, AzureCompactionReplayPayload, AzureError, AzureOpenAiResponsesConfig,
    AzureOpenAiResponsesProvider, AzureReasoningEffort, AzureServiceTier, AzureStreamGuards,
    Clock as _, ENV_AZURE_CLIENT_ID, ENV_AZURE_CLIENT_SECRET, ENV_AZURE_TENANT_ID, EncodeOptions,
    FixedClock, InMemoryReplayPayloadStore, LogicalCallIdAllocator, MapEnvSource,
    PROVIDER_MODULE_ID, ParseContext, RetryPolicy, SignedReasoningPayload, StreamHealChunk,
    StreamHealConfig, SystemClock, ThinkingLoopConfig, ThinkingLoopDetection, ThinkingLoopKind,
    encode_azure_compaction_request, encode_azure_responses_request_with_options,
    parse_azure_compaction_response, parse_responses_body_with_guards,
    parse_responses_chunks_with_guards, resolve_azure_compact_endpoint,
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
        .with_redactor(redactor);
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
        "contoso-wave2",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-wave2").unwrap(),
        SecretHandleId::new("azure-wave2-key").unwrap(),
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
        authorization_domain: AuthorizationDomain::new("domain-wave2").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"wave2-plan"),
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
        "https://contoso-wave2.openai.azure.com/openai/v1/responses/compact?api-version=v1"
    );

    let resource_no_ver = sample_config();
    assert_eq!(
        resolve_azure_compact_endpoint(&resource_no_ver, None)
            .unwrap()
            .as_str(),
        "https://contoso-wave2.openai.azure.com/openai/v1/responses/compact"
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

    // Default provider leaves AzureStreamGuards disabled for 100% Wave 1 compatibility.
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
