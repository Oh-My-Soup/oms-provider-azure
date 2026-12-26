//! Integration tests for `oms-provider-azure`:
//! - Shared pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`),
//!   `Retry-After` / `retry-after-ms`, `x-should-retry`, zero-quota `429`, and `RedirectPolicy::DenyAll`
//! - Turn-start epoch snapshotting, non-retry of `TimedOut` or post-delta failures (`R9`, `R13`),
//!   and delivery of `RequestAcknowledged` on pre-delta failed responses
//! - Safe benign empty-completion retry via shared `oms_provider_support::retry` classification
//! - Native multimodal `ImageRef` wire encoding (`input_image` data URIs) with an aggregate
//!   newest-first byte budget; missing, unsupported-MIME, and oversized images degrade to text
//!   placeholders, while only a content-digest mismatch fails closed
//! - `ModelRequestOptions` (`ServiceTier`, `CacheRetention`, `SamplingParams`) via
//!   `Provider::stream_turn_with_options`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    CapabilityEpoch, ConnectionEpoch, ContentBlock, ContentDigest, Continuation, ExecutionOwner,
    HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch, LogicalCallId, MessageRole,
    ModelRequestOptions, PolicyEpoch, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams,
    SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_azure::{
    AtomicEpochProvider, AzureAuthKind, AzureError, AzureOpenAiResponsesConfig,
    AzureOpenAiResponsesProvider, AzureReasoningEffort, AzureServiceTier, EncodeOptions,
    EncodedResponsesRequest, EpochSnapshot, FallbackReason, FixedClock, ImageDetail,
    ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver, InMemoryImagePayloadResolver,
    RequestReplayStrategy, RetryPolicy, encode_azure_responses_request,
    encode_azure_responses_request_with_options,
};
use oms_provider_support::media::MAX_INLINE_IMAGE_BYTES;
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Notify, mpsc},
};
use url::Url;

// ============================================================================
// Mock HTTP/1.1 Server & Queued Stream Broker Helpers
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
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
    let mut content_length = 0usize;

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
        let remaining = content_length - already_read_body;
        let mut rest = vec![0u8; remaining];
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
    endpoint_url: &str,
    handle_name: &str,
    secret_literal: &str,
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
    let parsed = Url::parse(endpoint_url).expect("valid endpoint url");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        secret_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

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
        .expect("attach redactor");
    broker.register_secret(entry).expect("register secret");

    (handle, Arc::new(broker))
}

enum QueuedBrokerReply {
    Stream {
        status: u16,
        headers: BTreeMap<String, String>,
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    },
    Error(SdkError),
}

#[derive(Default)]
struct QueuedStreamBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    replies: Mutex<VecDeque<QueuedBrokerReply>>,
    on_first_request: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl QueuedStreamBroker {
    fn on_first_request(&self, callback: impl FnOnce() + Send + 'static) {
        *self.on_first_request.lock().unwrap() = Some(Box::new(callback));
    }

    fn push_body(&self, status: u16, headers: &[(&str, &str)], body: &str) {
        self.push_chunks(status, headers, vec![Ok(body.as_bytes().to_vec())]);
    }

    fn push_chunks(
        &self,
        status: u16,
        headers: &[(&str, &str)],
        chunks: Vec<Result<Vec<u8>, SdkError>>,
    ) {
        let header_map = headers
            .iter()
            .map(|(key, val)| ((*key).to_owned(), (*val).to_owned()))
            .collect();
        self.replies
            .lock()
            .unwrap()
            .push_back(QueuedBrokerReply::Stream {
                status,
                headers: header_map,
                chunks,
            });
    }

    fn push_error(&self, error: SdkError) {
        self.replies
            .lock()
            .unwrap()
            .push_back(QueuedBrokerReply::Error(error));
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn captured_requests(&self) -> Vec<HttpBrokerRequest> {
        self.requests.lock().unwrap().clone()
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
        if let Some(callback) = self.on_first_request.lock().unwrap().take() {
            callback();
        }
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("queued broker reply");
        match reply {
            QueuedBrokerReply::Error(err) => Err(err),
            QueuedBrokerReply::Stream {
                status,
                headers,
                chunks,
            } => {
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
    }
}

fn sample_config() -> AzureOpenAiResponsesConfig {
    AzureOpenAiResponsesConfig::from_resource(
        "contoso-test",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-azure-test").unwrap(),
        SecretHandleId::new("azure-test-key").unwrap(),
    )
}

fn fast_retry_policy() -> RetryPolicy {
    RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5))
        .with_max_delay(Duration::from_millis(40))
        .with_max_total_wait(Duration::from_secs(2))
        .with_empty_completion_retries(2)
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_700_800_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn basic_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-azure-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"azure-test-plan"),
    }
}

fn simple_text_plan(prompt: &str) -> ProviderRequestPlan {
    basic_plan(vec![user_message(
        1,
        vec![ContentBlock::Text {
            text: prompt.to_owned(),
        }],
    )])
}

fn sse_frame(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

fn sse_text_response(response_id: &str, text: &str) -> String {
    [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": response_id, "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_1",
            "delta": text
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "status": "completed",
                "usage": { "input_tokens": 14, "output_tokens": 6 }
            }
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat()
}

fn sse_empty_completion(response_id: &str, output_tokens: u64) -> String {
    [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": response_id, "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "status": "completed",
                "output": [],
                "usage": { "input_tokens": 10, "output_tokens": output_tokens }
            }
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat()
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

// ============================================================================
// Pre-Delta Transient HTTP Retries, Retry-After, and Empty-Completion Retry
// ============================================================================

#[tokio::test]
async fn pre_delta_transient_429_529_503_retry_honors_retry_after_and_scoped_broker() {
    let api_key_secret = "az-retry-api-key-secret-value";
    let entra_secret = "eyJhbGciOiJSUzI1NiJ9.retry-entra-bearer.sig";

    for (auth_kind, handle_name, secret_val) in [
        (AzureAuthKind::ApiKeyHeader, "az-retry-key", api_key_secret),
        (AzureAuthKind::EntraBearer, "az-retry-entra", entra_secret),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
        let captured_srv = captured.clone();

        let server = tokio::spawn(async move {
            let responses = [
                (
                    "429 Too Many Requests",
                    "application/json",
                    vec![("Retry-After", "0.02")],
                    r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#.to_owned(),
                ),
                (
                    "529 Overloaded",
                    "application/json",
                    vec![("retry-after-ms", "15")],
                    r#"{"error":{"code":"overloaded","message":"service overloaded"}}"#.to_owned(),
                ),
                (
                    "503 Service Unavailable",
                    "application/json",
                    Vec::new(),
                    r#"{"error":{"code":"unavailable","message":"temporarily unavailable"}}"#
                        .to_owned(),
                ),
                (
                    "200 OK",
                    "text/event-stream; charset=utf-8",
                    Vec::new(),
                    sse_text_response("az_recovered", "Recovered after transient errors"),
                ),
            ];

            for (status_line, content_type, headers, body) in responses {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let req = read_http_request(&mut stream).await;
                captured_srv.lock().unwrap().push(req);
                write_http_response(
                    &mut stream,
                    status_line,
                    content_type,
                    &headers,
                    body.as_bytes(),
                )
                .await;
            }
        });

        let base_url = format!("http://{addr}/openai/v1");
        let resolved_url = format!("http://{addr}/openai/v1/responses");
        let (handle, broker) = build_scoped_broker(&resolved_url, handle_name, secret_val);

        let config = AzureOpenAiResponsesConfig::from_base_url(
            &base_url,
            "gpt-5.4",
            ProviderAccountAffinity::new("acct-retry").unwrap(),
            handle,
        )
        .with_auth_kind(auth_kind)
        .with_retry_policy(fast_retry_policy());
        assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

        let provider = AzureOpenAiResponsesProvider::new(config, broker)
            .unwrap()
            .with_clock(Arc::new(FixedClock::new(1_700_800_000_000)));

        let started = tokio::time::Instant::now();
        let (tx, rx) = mpsc::channel(32);
        let result = provider
            .stream_turn(simple_text_plan("Retry test"), tx)
            .await
            .expect("transient 429/529/503 should recover on attempt 4");
        let elapsed = started.elapsed();
        let events = drain_events(rx).await;

        server.await.expect("server join");

        assert!(
            elapsed >= Duration::from_millis(35),
            "expected Retry-After waits (>= 35ms), elapsed={elapsed:?}"
        );
        assert_eq!(result.response_id.as_deref(), Some("az_recovered"));
        assert_eq!(
            result.assistant_content,
            vec![ContentBlock::Text {
                text: "Recovered after transient errors".to_owned(),
            }]
        );

        let ack_count = events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
            .count();
        let completed_count = events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count();
        assert_eq!(ack_count, 1);
        assert_eq!(completed_count, 1);

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 4);
        for req in reqs.iter() {
            assert_eq!(req.request_line, "POST /openai/v1/responses HTTP/1.1");
            match auth_kind {
                AzureAuthKind::ApiKeyHeader => {
                    assert_eq!(
                        req.headers.get("api-key").map(String::as_str),
                        Some(api_key_secret)
                    );
                    assert!(!req.headers.contains_key("authorization"));
                }
                AzureAuthKind::EntraBearer => {
                    assert_eq!(
                        req.headers.get("authorization").map(String::as_str),
                        Some(format!("Bearer {entra_secret}").as_str())
                    );
                    assert!(!req.headers.contains_key("api-key"));
                }
            }
        }
    }
}

#[tokio::test]
async fn pre_delta_retry_handles_all_transient_codes_imf_fixdate_and_preserves_turn_epoch_snapshot()
{
    // 2025-05-01T12:00:05 GMT = 1_746_100_805_000 ms; 60ms before target so IMF-fixdate sleeps 60ms.
    let now_unix_ms = 1_746_100_804_940;
    let imf_retry_after = "Thu, 01 May 2025 12:00:05 GMT";

    // Test every remaining retryable status code (408, 424, 500, 502, 504) and confirm the
    // turn-start epoch snapshot is preserved across retries so a live epoch fence catches changes.
    for status in [408u16, 424, 500, 502, 504] {
        let broker = Arc::new(QueuedStreamBroker::default());
        broker.push_body(status, &[], r#"{"error":{"message":"transient"}}"#);
        broker.push_body(
            200,
            &[("content-type", "text/event-stream")],
            &sse_text_response("resp_ok", "ok"),
        );

        let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(1),
            policy_epoch: PolicyEpoch::new(2),
            capability_epoch: CapabilityEpoch::new(3),
        }));
        let epochs_for_retry = epochs.clone();
        broker.on_first_request(move || {
            epochs_for_retry.set(EpochSnapshot {
                lease_epoch: LeaseEpoch::new(9),
                policy_epoch: PolicyEpoch::new(10),
                capability_epoch: CapabilityEpoch::new(11),
            });
        });

        let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
            .unwrap()
            .with_clock(Arc::new(FixedClock::new(now_unix_ms)))
            .with_epoch_provider(epochs)
            .with_retry_policy(fast_retry_policy().with_max_attempts(2));

        let (tx, _rx) = mpsc::channel(16);
        let res = provider
            .stream_turn_typed(simple_text_plan("ping"), tx)
            .await
            .unwrap_or_else(|err| panic!("expected status {status} to retry cleanly: {err}"));
        assert_eq!(res.response_id.as_deref(), Some("resp_ok"));
        let captured = broker.captured_requests();
        assert_eq!(captured.len(), 2, "status {status}");
        assert_eq!(captured[0].lease_epoch, LeaseEpoch::new(1));
        assert_eq!(captured[1].lease_epoch, LeaseEpoch::new(1));
        assert_eq!(captured[1].policy_epoch, PolicyEpoch::new(2));
        assert_eq!(captured[1].capability_epoch, CapabilityEpoch::new(3));
    }

    // Verify IMF-fixdate Retry-After parses cleanly and waits at least the 60ms delta.
    let broker = Arc::new(QueuedStreamBroker::default());
    broker.push_body(
        429,
        &[("Retry-After", imf_retry_after)],
        r#"{"error":{"message":"rate limited"}}"#,
    );
    broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_after_date", "ok after date"),
    );

    let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(now_unix_ms)))
        .with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(2)
                .with_base_delay(Duration::from_millis(5))
                .with_max_delay(Duration::from_secs(30))
                .with_max_total_wait(Duration::from_secs(60)),
        );

    let start = tokio::time::Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(simple_text_plan("imf date"), tx)
        .await
        .expect("should succeed after IMF-fixdate Retry-After");
    let waited = start.elapsed();

    assert_eq!(result.response_id.as_deref(), Some("resp_after_date"));
    assert_eq!(broker.request_count(), 2);
    assert!(
        waited >= Duration::from_millis(45),
        "expected >= 45ms IMF-fixdate wait, waited {waited:?}"
    );
}

#[tokio::test]
async fn non_retryable_headers_zero_quota_and_deny_all_redirect_never_retry() {
    let policy = fast_retry_policy();

    // 1. `x-should-retry: false` overrides transient 503.
    let broker_no_retry = Arc::new(QueuedStreamBroker::default());
    broker_no_retry.push_body(
        503,
        &[("x-should-retry", "false")],
        r#"{"error":{"message":"do not retry"}}"#,
    );
    let provider_no_retry =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_no_retry.clone())
            .unwrap()
            .with_retry_policy(policy);
    let (tx, _rx) = mpsc::channel(8);
    let err = provider_no_retry
        .stream_turn_typed(simple_text_plan("ping"), tx)
        .await
        .unwrap_err();
    assert!(matches!(err, AzureError::HttpStatus { status: 503, .. }));
    assert_eq!(broker_no_retry.request_count(), 1);

    // 2. Zero-quota 429 (`x-ratelimit-limit-requests: 0`) does not retry.
    let broker_zero_quota = Arc::new(QueuedStreamBroker::default());
    broker_zero_quota.push_body(
        429,
        &[("x-ratelimit-limit-requests", "0"), ("retry-after", "1")],
        r#"{"error":{"message":"zero quota"}}"#,
    );
    let provider_zero_quota =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_zero_quota.clone())
            .unwrap()
            .with_retry_policy(policy);
    let (tx, _rx) = mpsc::channel(8);
    let err = provider_zero_quota
        .stream_turn_typed(simple_text_plan("ping"), tx)
        .await
        .unwrap_err();
    assert!(matches!(err, AzureError::HttpStatus { status: 429, .. }));
    assert_eq!(broker_zero_quota.request_count(), 1);

    // 3. Live 302 redirect under RedirectPolicy::DenyAll fails closed on attempt 1 without retry.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_hit = Arc::new(AtomicBool::new(false));
    let evil_hit_srv = evil_hit.clone();
    let request_hits = Arc::new(Mutex::new(0usize));
    let request_hits_srv = request_hits.clone();

    let evil_server = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(120), evil_listener.accept()).await
        {
            evil_hit_srv.store(true, Ordering::SeqCst);
        }
    });

    let redirect_target = format!("http://{evil_addr}/stolen");
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        *request_hits_srv.lock().unwrap() += 1;
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", &redirect_target)],
            b"redirect",
        )
        .await;
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, broker) = build_scoped_broker(&resolved_url, "az-redir-key", "secret-redir-999");
    let cfg = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-redir").unwrap(),
        handle,
    )
    .with_retry_policy(policy);
    let provider = AzureOpenAiResponsesProvider::new(cfg, broker).unwrap();

    let (tx, _rx) = mpsc::channel(8);
    let err = provider
        .stream_turn_typed(simple_text_plan("hello"), tx)
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        AzureError::Broker(SdkError::CapabilityDenied(_))
    ));

    server.await.expect("server join");
    evil_server.await.expect("evil join");
    assert_eq!(*request_hits.lock().unwrap(), 1);
    assert!(!evil_hit.load(Ordering::SeqCst));
}

#[tokio::test]
async fn timeout_never_retries_while_pre_response_connection_loss_retries_and_pre_delta_failure_delivers_ack()
 {
    // 1. Pre-response SdkError::TimedOut must NOT retry (the request may still be running on Azure).
    let timeout_broker = Arc::new(QueuedStreamBroker::default());
    timeout_broker.push_error(SdkError::TimedOut("request timed out".to_owned()));
    timeout_broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_never_sent", "Should not run"),
    );
    let timeout_provider =
        AzureOpenAiResponsesProvider::new(sample_config(), timeout_broker.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx_to, _rx_to) = mpsc::channel(16);
    let to_err = timeout_provider
        .stream_turn_typed(simple_text_plan("ping"), tx_to)
        .await
        .expect_err("TimedOut must not retry");
    assert!(matches!(to_err, AzureError::Broker(SdkError::TimedOut(_))));
    assert_eq!(timeout_broker.request_count(), 1);

    // 1b. Pre-response SdkError::ConnectionLost retries cleanly and succeeds on attempt 2.
    let pre_delta_broker = Arc::new(QueuedStreamBroker::default());
    pre_delta_broker.push_error(SdkError::connection_lost("connection reset before headers"));
    pre_delta_broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_pre_ok", "Recovered from pre-response reset"),
    );
    let provider = AzureOpenAiResponsesProvider::new(sample_config(), pre_delta_broker.clone())
        .unwrap()
        .with_retry_policy(fast_retry_policy());
    let (tx, _rx) = mpsc::channel(16);
    let recovered = provider
        .stream_turn_typed(simple_text_plan("ping"), tx)
        .await
        .expect("pre-response connection loss must retry");
    assert_eq!(recovered.response_id.as_deref(), Some("resp_pre_ok"));
    assert_eq!(pre_delta_broker.request_count(), 2);

    // 1c. Response that receives `response.created` and then `response.failed` before any delta
    //     MUST still deliver `RequestAcknowledged` so the runtime records `Acknowledged` rather
    //     than `DeliveryUnknown`.
    let failed_after_ack = [
        sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_ack_then_failed", "status": "in_progress" }
        })),
        sse_frame(&json!({
            "type": "response.failed",
            "response": {
                "id": "resp_ack_then_failed",
                "status": "failed",
                "error": { "code": "invalid_prompt", "message": "Prompt failed" }
            }
        })),
    ]
    .concat();
    let ack_fail_broker = Arc::new(QueuedStreamBroker::default());
    ack_fail_broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &failed_after_ack,
    );
    let ack_fail_provider =
        AzureOpenAiResponsesProvider::new(sample_config(), ack_fail_broker.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx_ack, rx_ack) = mpsc::channel(16);
    let ack_err = ack_fail_provider
        .stream_turn_typed(simple_text_plan("fail after ack"), tx_ack)
        .await
        .expect_err("response.failed must return an error");
    let ack_events = drain_events(rx_ack).await;
    assert!(matches!(ack_err, AzureError::ProviderResponseFailed { .. }));
    assert!(ack_events.iter().any(|ev| matches!(
        ev,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(id),
            ..
        } if id == "resp_ack_then_failed"
    )));

    // 2. Post-delta SdkError::TimedOut after TextDelta NEVER retries (R9, R13).
    let post_text_broker = Arc::new(QueuedStreamBroker::default());
    post_text_broker.push_chunks(
        200,
        &[("content-type", "text/event-stream")],
        vec![
            Ok(sse_frame(&json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "delta": "Already emitted"
            }))
            .into_bytes()),
            Err(SdkError::TimedOut("mid-stream stall".to_owned())),
        ],
    );
    let provider_post_text =
        AzureOpenAiResponsesProvider::new(sample_config(), post_text_broker.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx, rx) = mpsc::channel(16);
    let err = provider_post_text
        .stream_turn_typed(simple_text_plan("ping"), tx)
        .await
        .unwrap_err();
    let events = drain_events(rx).await;
    assert!(matches!(err, AzureError::Broker(SdkError::TimedOut(_))));
    assert_eq!(post_text_broker.request_count(), 1);
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Already emitted".to_owned(),
    }));
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::Completed(_)))
    );

    // 3. Post-delta transient SSE `error` after ReasoningDelta or ToolCallArgumentsDelta NEVER retries.
    let reasoning_then_err = [
        sse_frame(&json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "delta": "Thinking..."
        })),
        sse_frame(&json!({
            "type": "error",
            "error": { "code": "server_error", "message": "upstream reset" }
        })),
    ]
    .concat();
    let tool_args_then_err = [
        sse_frame(&json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": ""
            }
        })),
        sse_frame(&json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": "{\"path\":"
        })),
        sse_frame(&json!({
            "type": "response.failed",
            "response": {
                "error": { "code": "overloaded", "message": "overloaded mid-stream" }
            }
        })),
    ]
    .concat();

    for body in [reasoning_then_err, tool_args_then_err] {
        let broker = Arc::new(QueuedStreamBroker::default());
        broker.push_body(200, &[("content-type", "text/event-stream")], &body);
        let prov = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
        let (tx, _rx) = mpsc::channel(16);
        let err = prov
            .stream_turn_typed(simple_text_plan("ping"), tx)
            .await
            .unwrap_err();
        assert!(matches!(err, AzureError::ProviderResponseFailed { .. }));
        assert_eq!(broker.request_count(), 1);
    }
}

#[tokio::test]
async fn benign_empty_completion_retries_cleanly_without_duplicate_events_and_enforces_guards() {
    // 1. SSE benign empty completion -> retried cleanly -> attempt 2 text delivered with single Completed.
    let broker_sse = Arc::new(QueuedStreamBroker::default());
    broker_sse.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_empty_completion("resp_empty_1", 0),
    );
    broker_sse.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_good_2", "Non-empty recovery"),
    );
    let provider_sse = AzureOpenAiResponsesProvider::new(sample_config(), broker_sse.clone())
        .unwrap()
        .with_retry_policy(fast_retry_policy());
    let (tx, rx) = mpsc::channel(32);
    let result = provider_sse
        .stream_turn_typed(simple_text_plan("hello"), tx)
        .await
        .expect("empty SSE completion should retry and recover");
    let events = drain_events(rx).await;

    assert_eq!(broker_sse.request_count(), 2);
    assert_eq!(result.response_id.as_deref(), Some("resp_good_2"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Non-empty recovery".to_owned(),
        }]
    );
    assert_eq!(
        events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert!(events.iter().any(|ev| matches!(
        ev,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(id),
            ..
        } if id == "resp_empty_1"
    )));
    assert_eq!(
        events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // 2. Non-streaming JSON empty completion -> retried cleanly -> attempt 2 JSON delivered.
    let broker_json = Arc::new(QueuedStreamBroker::default());
    broker_json.push_body(
        200,
        &[("content-type", "application/json")],
        &json!({
            "id": "resp_json_empty",
            "status": "completed",
            "output": [],
            "usage": { "input_tokens": 8, "output_tokens": 0 }
        })
        .to_string(),
    );
    broker_json.push_body(
        200,
        &[("content-type", "application/json")],
        &json!({
            "id": "resp_json_ok",
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{ "type": "output_text", "text": "JSON reply" }]
            }],
            "usage": { "input_tokens": 8, "output_tokens": 3 }
        })
        .to_string(),
    );
    let provider_json =
        AzureOpenAiResponsesProvider::new(sample_config().with_stream(false), broker_json.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx, rx) = mpsc::channel(32);
    let json_result = provider_json
        .stream_turn_typed(simple_text_plan("json"), tx)
        .await
        .expect("empty JSON completion should retry");
    let json_events = drain_events(rx).await;
    assert_eq!(broker_json.request_count(), 2);
    assert_eq!(json_result.response_id.as_deref(), Some("resp_json_ok"));
    assert_eq!(
        json_events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // 3. Exhausted empty-completion retry budget returns the final empty result cleanly once.
    let broker_exhausted = Arc::new(QueuedStreamBroker::default());
    for idx in 1..=3 {
        broker_exhausted.push_body(
            200,
            &[("content-type", "text/event-stream")],
            &sse_empty_completion(&format!("resp_empty_{idx}"), 0),
        );
    }
    let provider_exhausted =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_exhausted.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy().with_empty_completion_retries(2));
    let (tx, rx) = mpsc::channel(32);
    let exhausted_result = provider_exhausted
        .stream_turn_typed(simple_text_plan("always empty"), tx)
        .await
        .expect("exhausted empty completions should return final empty result");
    let exhausted_events = drain_events(rx).await;
    assert_eq!(broker_exhausted.request_count(), 3);
    assert_eq!(
        exhausted_result.response_id.as_deref(),
        Some("resp_empty_3")
    );
    assert_eq!(
        exhausted_events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // 4. Guards: `output_tokens > 1`, `Refusal`, and emitted whitespace delta must NOT retry.
    let broker_high_tokens = Arc::new(QueuedStreamBroker::default());
    broker_high_tokens.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_empty_completion("resp_tokens", 12),
    );
    let provider_high_tokens =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_high_tokens.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx, _rx) = mpsc::channel(16);
    let _ = provider_high_tokens
        .stream_turn_typed(simple_text_plan("tokens"), tx)
        .await
        .unwrap();
    assert_eq!(broker_high_tokens.request_count(), 1);

    let broker_refusal = Arc::new(QueuedStreamBroker::default());
    let refusal_sse = [
        sse_frame(&json!({
            "type": "response.refusal.done",
            "refusal": "Policy refusal"
        })),
        sse_frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_ref",
                "status": "completed",
                "output": [],
                "usage": { "input_tokens": 10, "output_tokens": 0 }
            }
        })),
    ]
    .concat();
    broker_refusal.push_body(200, &[("content-type", "text/event-stream")], &refusal_sse);
    let provider_refusal =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_refusal.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx, _rx) = mpsc::channel(16);
    let refusal_res = provider_refusal
        .stream_turn_typed(simple_text_plan("refuse"), tx)
        .await
        .unwrap();
    assert_eq!(refusal_res.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(broker_refusal.request_count(), 1);

    let broker_ws_delta = Arc::new(QueuedStreamBroker::default());
    broker_ws_delta.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_ws", "   "),
    );
    let provider_ws_delta =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_ws_delta.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());
    let (tx, _rx) = mpsc::channel(16);
    let _ = provider_ws_delta
        .stream_turn_typed(simple_text_plan("ws"), tx)
        .await
        .unwrap();
    assert_eq!(broker_ws_delta.request_count(), 1);
}

// ============================================================================
// Real Multimodal `ImageRef` Native Wire Encoding + Validation
// ============================================================================

#[tokio::test]
async fn multimodal_image_ref_encodes_native_input_image_data_uri_over_live_http() {
    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload".to_vec();
    let png_digest = ContentDigest::sha256_of(&png_bytes);
    let png_ref = BlobRef::new(format!("blob:sha256:{}", png_digest.as_hex())).unwrap();

    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBP".to_vec();
    let webp_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&webp_bytes));

    let mut image_resolver = InMemoryImagePayloadResolver::new();
    image_resolver.insert(png_ref.clone(), png_bytes);
    image_resolver.insert(webp_ref.clone(), webp_bytes);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let req = read_http_request(&mut stream).await;
        captured_srv.lock().unwrap().push(req);
        write_http_response(
            &mut stream,
            "200 OK",
            "text/event-stream; charset=utf-8",
            &[],
            sse_text_response("az_vision_1", "Saw both images clearly.").as_bytes(),
        )
        .await;
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, broker) = build_scoped_broker(&resolved_url, "az-vision-key", "secret-vision");
    let config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-vision").unwrap(),
        handle,
    )
    .with_image_detail(ImageDetail::High);
    let provider = AzureOpenAiResponsesProvider::new(config, broker)
        .unwrap()
        .with_image_resolver(Arc::new(image_resolver));

    let call = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_shot_1").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "capture_screen".to_owned(),
        arguments_json: json!({}),
    };
    let plan = basic_plan(vec![
        user_message(
            1,
            vec![
                ContentBlock::Text {
                    text: "Describe this diagram".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "image/png".to_owned(),
                },
            ],
        ),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolCall(call.clone())],
            created_at_unix_ms: 1_700_800_000_002,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 3,
            parent_entry_id: Some(2),
            turn_id: TurnId::new(1),
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call.logical_call_id,
                provider_call_id: call.provider_call_id.clone(),
                provider_item_id: None,
                tool_name: call.tool_name,
                outcome: ToolOutcome::Completed {
                    output: ToolOutput {
                        content_blocks: vec![
                            ContentBlock::Text {
                                text: "Captured frame".to_owned(),
                            },
                            ContentBlock::ImageRef {
                                blob_ref: webp_ref,
                                media_type: "image/webp".to_owned(),
                            },
                        ],
                        details_json: Value::Null,
                        is_error: false,
                        artifacts: Vec::new(),
                    },
                },
            })],
            created_at_unix_ms: 1_700_800_000_003,
            injection_receipts: Vec::new(),
        },
    ]);

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn(plan, tx).await.unwrap();
    assert_eq!(result.response_id.as_deref(), Some("az_vision_1"));
    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    let raw_body = String::from_utf8(reqs[0].body.clone()).unwrap();
    assert!(
        !raw_body.contains("[image_ref:"),
        "must emit native input_image instead of text placeholder: {raw_body}"
    );

    let body: Value = serde_json::from_str(&raw_body).unwrap();
    let user_content = body["input"][0]["content"].as_array().unwrap();
    assert_eq!(user_content.len(), 2);
    assert_eq!(
        user_content[0],
        json!({ "type": "input_text", "text": "Describe this diagram" })
    );
    assert_eq!(user_content[1]["type"], "input_image");
    assert_eq!(user_content[1]["detail"], "high");
    assert!(
        user_content[1]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );

    // Multimodal tool output encodes native input_image alongside input_text.
    let tool_out = &body["input"][2];
    assert_eq!(tool_out["type"], "function_call_output");
    assert_eq!(tool_out["call_id"], "call_shot_1");
    let tool_parts = tool_out["output"].as_array().unwrap();
    assert_eq!(
        tool_parts[0],
        json!({ "type": "input_text", "text": "Captured frame" })
    );
    assert_eq!(tool_parts[1]["type"], "input_image");
    assert_eq!(tool_parts[1]["detail"], "high");
    assert!(
        tool_parts[1]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/webp;base64,")
    );
}

#[tokio::test]
async fn multimodal_image_ref_degrades_unresolvable_images_to_placeholder_and_fails_closed_on_digest_mismatch()
 {
    struct TooLargeResolver;

    impl ImagePayloadResolver for TooLargeResolver {
        fn resolve_image_bytes(
            &self,
            _blob_ref: &BlobRef,
            _media_type: &str,
            max_bytes: usize,
        ) -> ImagePayloadLookup {
            ImagePayloadLookup::TooLarge {
                byte_len: max_bytes.saturating_add(1),
            }
        }
    }

    let cfg = sample_config();
    let ok_ref = BlobRef::new("blob:img-ok").unwrap();

    // 1. Missing resolver and missing blob preserve the text placeholder instead of wedging the session.
    let img_plan = basic_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: ok_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    let no_resolver_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &img_plan,
        &EncodeOptions::new(1_700_800_000_000),
    )
    .expect("missing resolver must fall back to text placeholder");
    assert_eq!(
        no_resolver_encoded.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": "[image_ref: image/png blob:img-ok]" })
    );

    let empty_resolver = InMemoryImagePayloadResolver::new();
    let missing_blob_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &img_plan,
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&empty_resolver),
    )
    .expect("missing blob must fall back to text placeholder");
    assert_eq!(
        missing_blob_encoded.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": "[image_ref: image/png blob:img-ok]" })
    );

    // 2. Disallowed MIME types (e.g. SVG, application/octet-stream from imports) degrade to text
    //    placeholders so historical/imported images never wedge the session.
    let mut mime_resolver = InMemoryImagePayloadResolver::new();
    mime_resolver.insert(ok_ref.clone(), b"raw-bytes".to_vec());
    for bad_mime in [
        "image/svg+xml",
        "application/octet-stream",
        "image/jpg",
        "text/html",
        "image/png\r\nX-Injected: 1",
    ] {
        let bad_plan = basic_plan(vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: ok_ref.clone(),
                media_type: bad_mime.to_owned(),
            }],
        )]);
        let encoded = encode_azure_responses_request_with_options(
            &cfg,
            &bad_plan,
            &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&mime_resolver),
        )
        .expect("unsupported MIME must degrade to placeholder text");
        assert_eq!(
            encoded.body["input"][0]["content"][0],
            json!({ "type": "input_text", "text": format!("[image_ref: {bad_mime} {ok_ref}]") })
        );
    }

    // 3. Oversized image payload (> 20 MiB) degrades to text placeholder via both resolver TooLarge
    //    and in-memory buffer check without wedging the session.
    let too_large_resolver = TooLargeResolver;
    let large_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &img_plan,
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&too_large_resolver),
    )
    .expect("oversized image must degrade to placeholder text");
    assert_eq!(
        large_encoded.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": format!("[image_ref: image/png {ok_ref}]") })
    );

    let mut mem_oversized = InMemoryImagePayloadResolver::new();
    mem_oversized.insert(ok_ref.clone(), vec![0u8; MAX_INLINE_IMAGE_BYTES + 1]);
    let mem_large_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &img_plan,
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&mem_oversized),
    )
    .expect("in-memory oversized image must degrade to placeholder text");
    assert_eq!(
        mem_large_encoded.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": format!("[image_ref: image/png {ok_ref}]") })
    );

    // 4. Empty payload degrades to text placeholder.
    let mut mem_empty = InMemoryImagePayloadResolver::new();
    mem_empty.insert(ok_ref.clone(), Vec::new());
    let empty_encoded = encode_azure_responses_request_with_options(
        &cfg,
        &img_plan,
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&mem_empty),
    )
    .expect("empty image must degrade to placeholder text");
    assert_eq!(
        empty_encoded.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": format!("[image_ref: image/png {ok_ref}]") })
    );

    // 5. SHA-256 content digest mismatch rejected fail-closed.
    let expected_digest = ContentDigest::sha256_of(b"authentic-png");
    let sha_ref = BlobRef::new(format!("blob:sha256:{}", expected_digest.as_hex())).unwrap();
    let mut mem_tampered = InMemoryImagePayloadResolver::new();
    mem_tampered.insert(sha_ref.clone(), b"tampered-png".to_vec());
    let sha_plan = basic_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: sha_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let err_digest = encode_azure_responses_request_with_options(
        &cfg,
        &sha_plan,
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&mem_tampered),
    )
    .unwrap_err();
    assert!(matches!(
        err_digest,
        AzureError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));
}
#[test]
fn aggregate_image_budget_keeps_newest_images_and_degrades_older_ones() {
    let payloads = [b"old".as_slice(), b"mid".as_slice(), b"new".as_slice()];
    let mut resolver = InMemoryImagePayloadResolver::new();
    let mut messages = Vec::new();
    for (idx, bytes) in payloads.into_iter().enumerate() {
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(bytes));
        resolver.insert(blob_ref.clone(), bytes.to_vec());
        messages.push(user_message(
            u64::try_from(idx + 1).unwrap(),
            vec![ContentBlock::ImageRef {
                blob_ref,
                media_type: "image/png".to_owned(),
            }],
        ));
    }

    let config = sample_config().with_max_request_image_bytes(6);
    let encoded = encode_azure_responses_request_with_options(
        &config,
        &basic_plan(messages),
        &EncodeOptions::new(1_700_800_000_000).with_image_resolver(&resolver),
    )
    .unwrap();

    assert_eq!(encoded.body["input"][0]["content"][0]["type"], "input_text");
    assert_eq!(
        encoded.body["input"][1]["content"][0]["type"],
        "input_image"
    );
    assert_eq!(
        encoded.body["input"][2]["content"][0]["type"],
        "input_image"
    );
}

#[test]
fn reasoning_models_omit_sampling_except_gpt_6_astra() {
    let sampling = SamplingParams::new()
        .with_temperature(0.4)
        .unwrap()
        .with_top_p(0.85)
        .unwrap();
    let request_options = ModelRequestOptions::new().with_sampling(sampling).unwrap();

    for model in ["o1", "o3-mini", "o4-mini", "gpt-5.4", "gpt-6-pro"] {
        let mut plan = simple_text_plan("reason");
        plan.model = model.to_owned();
        let encoded = encode_azure_responses_request_with_options(
            &sample_config(),
            &plan,
            &EncodeOptions::new(1).with_request_options(&request_options),
        )
        .unwrap();
        assert!(encoded.body.get("temperature").is_none(), "{model}");
        assert!(encoded.body.get("top_p").is_none(), "{model}");
    }

    let mut astra = simple_text_plan("reason");
    astra.model = "gpt-6-astra-2026-11-01".to_owned();
    let encoded = encode_azure_responses_request_with_options(
        &sample_config(),
        &astra,
        &EncodeOptions::new(1).with_request_options(&request_options),
    )
    .unwrap();
    assert_eq!(encoded.body["temperature"], 0.4);
    assert_eq!(encoded.body["top_p"], 0.85);
}

// ============================================================================
// `ModelRequestOptions` Support + Backwards Compatibility
// ============================================================================

#[tokio::test]
async fn stream_turn_with_options_maps_service_tier_cache_retention_and_sampling_over_live_http() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        for idx in 1..=4 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(
                &mut stream,
                "200 OK",
                "text/event-stream; charset=utf-8",
                &[],
                sse_text_response(&format!("az_opt_{idx}"), "ok").as_bytes(),
            )
            .await;
        }
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, broker) = build_scoped_broker(&resolved_url, "az-opt-key", "secret-opt");
    let config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-6-astra",
        ProviderAccountAffinity::new("acct-opt").unwrap(),
        handle,
    )
    .with_service_tier(AzureServiceTier::Auto)
    .with_max_output_tokens(512);

    let provider = AzureOpenAiResponsesProvider::new(config, broker).unwrap();
    let astra_plan = |prompt: &str| {
        let mut plan = simple_text_plan(prompt);
        plan.model = "gpt-6-astra".to_owned();
        plan
    };

    // 1. Full ModelRequestOptions via Provider::stream_turn_with_options.
    let sampling = SamplingParams::new()
        .with_temperature(0.35)
        .unwrap()
        .with_top_p(0.9)
        .unwrap()
        .with_max_output_tokens(1024)
        .unwrap();
    let opts_fast = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(sampling)
        .unwrap();
    let (tx1, _rx1) = mpsc::channel(16);
    provider
        .stream_turn_with_options(astra_plan("fast").with_options(opts_fast), tx1)
        .await
        .unwrap();

    // 2. ServiceTier::Slow + CacheRetention::Ephemeral.
    let opts_slow = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral);
    let (tx2, _rx2) = mpsc::channel(16);
    provider
        .stream_turn_with_options(astra_plan("slow").with_options(opts_slow), tx2)
        .await
        .unwrap();

    // 3. ServiceTier::UltraFast maps to priority lane.
    let opts_ultra = ModelRequestOptions::new().with_service_tier(ServiceTier::UltraFast);
    let (tx3, _rx3) = mpsc::channel(16);
    provider
        .stream_turn_with_options(astra_plan("ultra").with_options(opts_ultra), tx3)
        .await
        .unwrap();

    // 4. Backwards-compatible Provider::stream_turn preserves config defaults and omits option fields.
    let (tx4, _rx4) = mpsc::channel(16);
    provider
        .stream_turn(astra_plan("legacy"), tx4)
        .await
        .unwrap();

    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);

    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(body1["service_tier"], "priority");
    assert_eq!(body1["prompt_cache_retention"], "24h");
    assert_eq!(body1["temperature"], 0.35);
    assert_eq!(body1["top_p"], 0.9);
    assert_eq!(body1["max_output_tokens"], 1024);
    assert!(
        body1.get("stop").is_none(),
        "Azure OpenAI Responses must not emit unsupported top-level stop"
    );
    assert!(
        body1.get("stop_sequences").is_none(),
        "Azure OpenAI Responses must not emit unsupported top-level stop_sequences"
    );
    assert!(
        body1.get("top_k").is_none(),
        "Azure OpenAI Responses must not emit unsupported top_k"
    );

    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(body2["service_tier"], "flex");
    assert_eq!(body2["prompt_cache_retention"], "in_memory");
    assert_eq!(body2["max_output_tokens"], 512);
    assert!(body2.get("temperature").is_none());
    assert!(body2.get("top_p").is_none());
    assert!(body2.get("stop").is_none());

    let body3: Value = serde_json::from_slice(&reqs[2].body).unwrap();
    assert_eq!(body3["service_tier"], "priority");
    assert!(body3.get("prompt_cache_retention").is_none());

    let body4: Value = serde_json::from_slice(&reqs[3].body).unwrap();
    assert_eq!(body4["service_tier"], "auto");
    assert_eq!(body4["max_output_tokens"], 512);
    assert!(body4.get("temperature").is_none());
    assert!(body4.get("top_p").is_none());
    assert!(body4.get("stop").is_none());
    assert!(body4.get("prompt_cache_retention").is_none());
}

#[tokio::test]
async fn service_tier_change_via_model_request_options_triggers_clean_continuation_fallback() {
    let broker = Arc::new(QueuedStreamBroker::default());
    broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_fast_1", "Turn 1 reply"),
    );
    broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_slow_2", "Turn 2 reply"),
    );

    let clock = Arc::new(FixedClock::new(1_700_800_000_000));
    let config = sample_config();
    let provider = AzureOpenAiResponsesProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_clock(clock);

    let plan1 = simple_text_plan("First prompt");
    let opts_fast = ModelRequestOptions::new().with_service_tier(ServiceTier::Fast);
    let (tx1, _rx1) = mpsc::channel(16);
    let res1 = provider
        .stream_turn_with_options(plan1.clone().with_options(opts_fast), tx1)
        .await
        .unwrap();
    assert!(res1.continuation.is_some());

    let mut plan2 = basic_plan(vec![
        plan1.messages[0].clone(),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: res1.assistant_content,
            created_at_unix_ms: 1_700_800_000_002,
            injection_receipts: Vec::new(),
        },
        user_message(
            3,
            vec![ContentBlock::Text {
                text: "Second prompt".to_owned(),
            }],
        ),
    ]);
    plan2.turn_id = TurnId::new(2);
    plan2.continuation = res1.continuation;

    let opts_slow = ModelRequestOptions::new().with_service_tier(ServiceTier::Slow);
    let encoded_check = encode_azure_responses_request_with_options(
        &config,
        &plan2,
        &EncodeOptions::new(1_700_800_001_000).with_request_options(&opts_slow),
    )
    .unwrap();
    assert_eq!(
        encoded_check.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::ProjectionDigestMismatch,
        }
    );
    assert!(encoded_check.body.get("previous_response_id").is_none());
    assert_eq!(encoded_check.body["service_tier"], "flex");

    let (tx2, _rx2) = mpsc::channel(16);
    let res2 = provider
        .stream_turn_with_options(plan2.with_options(opts_slow), tx2)
        .await
        .unwrap();
    assert_eq!(res2.response_id.as_deref(), Some("resp_slow_2"));

    let requests = broker.captured_requests();
    assert_eq!(requests.len(), 2);
    let wire2: Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert!(wire2.get("previous_response_id").is_none());
    assert_eq!(wire2["service_tier"], "flex");
}

#[test]
fn config_owns_retry_and_image_settings_with_safe_defaults() {
    let legacy_json = json!({
        "azure_resource_name": "contoso-legacy",
        "model": "gpt-5.4",
        "account_affinity": "acct-legacy",
        "secret_handle": "az-key",
        "compat_class": "azure-openai-responses-v1",
        "encoding_rev": "responses-v1"
    });
    let decoded: AzureOpenAiResponsesConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(decoded.retry_policy, RetryPolicy::default());
    assert_eq!(decoded.image_detail, None);
    assert_eq!(decoded.max_request_image_bytes, MAX_INLINE_IMAGE_BYTES);

    let custom_policy = RetryPolicy::default()
        .with_max_attempts(6)
        .with_empty_completion_retries(1);
    let configured = decoded
        .with_retry_policy(custom_policy)
        .with_image_detail(ImageDetail::High)
        .with_max_request_image_bytes(1024);
    assert_eq!(configured.retry_policy, custom_policy);
    assert_eq!(configured.image_detail, Some(ImageDetail::High));
    assert_eq!(configured.max_request_image_bytes, 1024);

    let broker = Arc::new(QueuedStreamBroker::default());
    let provider = AzureOpenAiResponsesProvider::new(configured, broker).unwrap();
    assert_eq!(provider.config().retry_policy, custom_policy);
    assert_eq!(provider.config().image_detail, Some(ImageDetail::High));
    for invalid_budget in [0, MAX_INLINE_IMAGE_BYTES + 1] {
        let invalid = sample_config().with_max_request_image_bytes(invalid_budget);
        assert!(matches!(
            invalid.validate(),
            Err(AzureError::InvalidConfig(message))
                if message.contains("max_request_image_bytes")
        ));
    }
}

#[tokio::test]
async fn unsupported_stop_sequences_and_top_k_fail_as_invalid_arguments_before_http() {
    let top_k = SamplingParams::new().with_top_k(32).unwrap();
    let stop = SamplingParams::new()
        .with_stop_sequences(vec!["STOP".to_owned(), "DONE".to_owned()])
        .unwrap();

    for (parameter, sampling) in [("top_k", top_k), ("stop_sequences", stop)] {
        let request_options = ModelRequestOptions::new().with_sampling(sampling).unwrap();
        let direct = encode_azure_responses_request_with_options(
            &sample_config(),
            &simple_text_plan("reject unsupported sampling"),
            &EncodeOptions::new(1_700_800_000_000).with_request_options(&request_options),
        )
        .unwrap_err();
        assert!(
            matches!(&direct, AzureError::InvalidArgument(message) if message.contains(parameter)),
            "unexpected direct error for {parameter}: {direct:?}"
        );

        let broker = Arc::new(QueuedStreamBroker::default());
        let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone()).unwrap();
        let (tx, _rx) = mpsc::channel(4);
        let sdk_error = provider
            .stream_turn_with_options(
                simple_text_plan("reject unsupported sampling").with_options(request_options),
                tx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&sdk_error, SdkError::InvalidArgument(message) if message.contains(parameter)),
            "unexpected SDK error for {parameter}: {sdk_error:?}"
        );
        assert_eq!(broker.request_count(), 0);
    }
}

// ============================================================================
// Receiver-Closure Cancellation Guards During Pre-Delta Retries & Event Gating
// ============================================================================

type ChunkReceiver = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

struct ChannelStreamBroker {
    requests: Mutex<usize>,
    chunk_rx: Mutex<Option<ChunkReceiver>>,
    started: Arc<Notify>,
}

#[async_trait]
impl HttpCredentialBroker for ChannelStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("unused".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        *self.requests.lock().unwrap() += 1;
        self.started.notify_one();
        let chunks = self
            .chunk_rx
            .lock()
            .unwrap()
            .take()
            .expect("single stream expected");
        Ok(HttpBrokerStreamResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

struct HangingHttpBroker {
    requests: Mutex<usize>,
    started: Arc<Notify>,
}

#[async_trait]
impl HttpCredentialBroker for HangingHttpBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("unused".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        *self.requests.lock().unwrap() += 1;
        self.started.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn dropping_event_receiver_before_turn_aborts_without_issuing_http_request() {
    let broker = Arc::new(QueuedStreamBroker::default());
    let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
        .unwrap()
        .with_retry_policy(RetryPolicy::default());

    let (tx, rx) = mpsc::channel(8);
    drop(rx);

    let err = provider
        .stream_turn_typed(simple_text_plan("already cancelled"), tx)
        .await
        .unwrap_err();
    assert_eq!(err, AzureError::StreamReceiverClosed);
    assert_eq!(broker.request_count(), 0);

    let (tx_trait, rx_trait) = mpsc::channel(8);
    drop(rx_trait);
    let trait_err = provider
        .stream_turn(simple_text_plan("already cancelled trait"), tx_trait)
        .await
        .unwrap_err();
    assert!(matches!(trait_err, SdkError::Cancelled(_)));
    assert_eq!(broker.request_count(), 0);
}

#[tokio::test]
async fn dropping_event_receiver_during_retry_backoff_aborts_promptly_without_second_request() {
    // 1. Mock broker returning 429 with 30s Retry-After: dropping rx must abort immediately.
    let broker = Arc::new(QueuedStreamBroker::default());
    let first_attempt_sent = Arc::new(Notify::new());
    let first_attempt_notify = first_attempt_sent.clone();
    broker.on_first_request(move || {
        first_attempt_notify.notify_one();
    });
    broker.push_body(
        429,
        &[("Retry-After", "30")],
        r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#,
    );
    broker.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_never_called", "must never be reached"),
    );

    let slow_retry_policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_secs(30))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60));
    let provider = Arc::new(
        AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
            .unwrap()
            .with_clock(Arc::new(FixedClock::new(1_700_800_000_000)))
            .with_retry_policy(slow_retry_policy),
    );

    let (tx, rx) = mpsc::channel(16);
    let provider_task = provider.clone();
    let started = tokio::time::Instant::now();
    let handle = tokio::spawn(async move {
        provider_task
            .stream_turn_typed(simple_text_plan("cancel during 429 backoff"), tx)
            .await
    });

    first_attempt_sent.notified().await;
    drop(rx);

    let err = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("turn must abort promptly instead of sleeping 30s Retry-After")
        .expect("task join")
        .unwrap_err();
    let elapsed = started.elapsed();

    assert_eq!(err, AzureError::StreamReceiverClosed);
    assert_eq!(broker.request_count(), 1);
    assert!(
        elapsed < Duration::from_secs(2),
        "expected prompt cancellation during 30s Retry-After backoff, elapsed={elapsed:?}"
    );

    // 2. Live HTTP server returning 503 + 30s Retry-After through ScopedHttpCredentialBroker.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server_hits = Arc::new(Mutex::new(0usize));
    let server_hits_bg = server_hits.clone();
    let response_sent = Arc::new(Notify::new());
    let response_sent_bg = response_sent.clone();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        *server_hits_bg.lock().unwrap() += 1;
        write_http_response(
            &mut stream,
            "503 Service Unavailable",
            "application/json",
            &[("Retry-After", "30")],
            br#"{"error":{"code":"service_unavailable","message":"try later"}}"#,
        )
        .await;
        response_sent_bg.notify_one();
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (secret_handle, scoped_broker) =
        build_scoped_broker(&resolved_url, "az-cancel-key", "secret-cancel-key");
    let cfg = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-cancel").unwrap(),
        secret_handle,
    )
    .with_retry_policy(slow_retry_policy);
    let live_provider = Arc::new(AzureOpenAiResponsesProvider::new(cfg, scoped_broker).unwrap());

    let (tx_live, rx_live) = mpsc::channel(16);
    let live_provider_task = live_provider.clone();
    let live_started = tokio::time::Instant::now();
    let live_handle = tokio::spawn(async move {
        live_provider_task
            .stream_turn_with_options(
                simple_text_plan("cancel live 503 backoff")
                    .with_options(ModelRequestOptions::default()),
                tx_live,
            )
            .await
    });

    response_sent.notified().await;
    drop(rx_live);

    let live_err = tokio::time::timeout(Duration::from_secs(2), live_handle)
        .await
        .expect("live turn must abort promptly on receiver drop")
        .expect("live task join")
        .unwrap_err();
    server.await.expect("server join");

    assert!(matches!(live_err, SdkError::Cancelled(_)));
    assert_eq!(*server_hits.lock().unwrap(), 1);
    assert!(
        live_started.elapsed() < Duration::from_secs(2),
        "expected prompt live cancellation"
    );
}

#[tokio::test]
async fn dropping_event_receiver_during_empty_completion_aborts_without_empty_retry() {
    let slow_empty_policy = RetryPolicy::default()
        .with_max_attempts(1)
        .with_base_delay(Duration::from_secs(30))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60))
        .with_empty_completion_retries(2);

    // 1. Receiver dropped during empty-completion retry backoff sleep.
    let broker_backoff = Arc::new(QueuedStreamBroker::default());
    let first_sent = Arc::new(Notify::new());
    let first_sent_cb = first_sent.clone();
    broker_backoff.on_first_request(move || {
        first_sent_cb.notify_one();
    });
    broker_backoff.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_empty_completion("resp_empty_1", 0),
    );
    broker_backoff.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_never_sent", "must never retry"),
    );

    let provider_backoff = Arc::new(
        AzureOpenAiResponsesProvider::new(sample_config(), broker_backoff.clone())
            .unwrap()
            .with_clock(Arc::new(FixedClock::new(1_700_800_000_000)))
            .with_retry_policy(slow_empty_policy),
    );

    let (tx_backoff, rx_backoff) = mpsc::channel(16);
    let provider_task = provider_backoff.clone();
    let started = tokio::time::Instant::now();
    let handle = tokio::spawn(async move {
        provider_task
            .stream_turn_typed(simple_text_plan("cancel during empty backoff"), tx_backoff)
            .await
    });

    first_sent.notified().await;
    drop(rx_backoff);

    let err = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("empty-completion retry backoff must abort promptly when receiver drops")
        .expect("task join")
        .unwrap_err();
    assert_eq!(err, AzureError::StreamReceiverClosed);
    assert_eq!(broker_backoff.request_count(), 1);
    assert!(started.elapsed() < Duration::from_secs(2));

    // 2. Receiver dropped while SSE stream is open after `response.created`, before `response.completed`.
    let (chunk_tx, chunk_rx) = mpsc::channel(1);
    let stream_started = Arc::new(Notify::new());
    let stream_broker = Arc::new(ChannelStreamBroker {
        requests: Mutex::new(0),
        chunk_rx: Mutex::new(Some(chunk_rx)),
        started: stream_started.clone(),
    });
    let stream_provider = Arc::new(
        AzureOpenAiResponsesProvider::new(sample_config(), stream_broker.clone())
            .unwrap()
            .with_retry_policy(slow_empty_policy),
    );

    let (tx_stream, rx_stream) = mpsc::channel(16);
    let stream_provider_task = stream_provider.clone();
    let stream_handle = tokio::spawn(async move {
        stream_provider_task
            .stream_turn_typed(simple_text_plan("cancel mid-empty stream"), tx_stream)
            .await
    });

    stream_started.notified().await;
    chunk_tx
        .send(Ok(sse_frame(&json!({
            "type": "response.created",
            "response": { "id": "resp_open_empty", "status": "in_progress" }
        }))
        .into_bytes()))
        .await
        .unwrap();
    chunk_tx
        .send(Ok(Vec::new()))
        .await
        .expect("parser consumed the created frame");
    drop(rx_stream);

    let stream_err = tokio::time::timeout(Duration::from_secs(2), stream_handle)
        .await
        .expect("open pre-delta stream must abort promptly on receiver drop")
        .expect("stream task join")
        .unwrap_err();
    assert_eq!(stream_err, AzureError::StreamReceiverClosed);
    assert_eq!(*stream_broker.requests.lock().unwrap(), 1);
    drop(chunk_tx);
}

#[tokio::test]
async fn dropping_event_receiver_during_in_flight_http_request_aborts_promptly() {
    let started = Arc::new(Notify::new());
    let broker = Arc::new(HangingHttpBroker {
        requests: Mutex::new(0),
        started: started.clone(),
    });
    let provider = Arc::new(
        AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
            .unwrap()
            .with_retry_policy(RetryPolicy::default()),
    );

    let (tx, rx) = mpsc::channel(8);
    let provider_task = provider.clone();
    let handle = tokio::spawn(async move {
        provider_task
            .stream_turn_typed(simple_text_plan("hang in flight"), tx)
            .await
    });

    started.notified().await;
    drop(rx);

    let err = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("in-flight HTTP request must abort promptly when receiver drops")
        .expect("task join")
        .unwrap_err();
    assert_eq!(err, AzureError::StreamReceiverClosed);
    assert_eq!(*broker.requests.lock().unwrap(), 1);
}

#[tokio::test]
async fn provider_stream_turn_surfaces_http_and_stream_rejections_as_structured_provider_rejected()
{
    // 1. HTTP 429 with Retry-After surfaces structured retryable ProviderRejected with retry_after.
    let broker_429 = Arc::new(QueuedStreamBroker::default());
    broker_429.push_body(
        429,
        &[("Retry-After", "45")],
        r#"{"error":{"code":"rate_limit_exceeded","message":"rate limit hit"}}"#,
    );
    let provider_429 = AzureOpenAiResponsesProvider::new(sample_config(), broker_429)
        .unwrap()
        .with_retry_policy(RetryPolicy::no_retry());
    let (tx, _rx) = mpsc::channel(8);
    let err_429 = Provider::stream_turn(&provider_429, simple_text_plan("rate limit"), tx)
        .await
        .unwrap_err();
    match err_429 {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            message,
        } => {
            assert_eq!(status, 429);
            assert!(retryable);
            assert_eq!(retry_after, Some(Duration::from_secs(45)));
            assert!(!context_overflow);
            assert!(message.contains("rate limit hit"), "{message}");
        }
        other => panic!("expected SdkError::ProviderRejected for 429, got {other:?}"),
    }

    // 2. HTTP 400 with context_length_exceeded sets context_overflow=true and retryable=false.
    let broker_overflow = Arc::new(QueuedStreamBroker::default());
    broker_overflow.push_body(
        400,
        &[],
        r#"{"error":{"code":"context_length_exceeded","message":"Your input exceeds the context window of this model."}}"#,
    );
    let provider_overflow = AzureOpenAiResponsesProvider::new(sample_config(), broker_overflow)
        .unwrap()
        .with_retry_policy(RetryPolicy::no_retry());
    let (tx, _rx) = mpsc::channel(8);
    let err_overflow = Provider::stream_turn(&provider_overflow, simple_text_plan("too long"), tx)
        .await
        .unwrap_err();
    match err_overflow {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 400);
            assert!(!retryable);
            assert_eq!(retry_after, None);
            assert!(context_overflow);
        }
        other => panic!("expected SdkError::ProviderRejected for overflow, got {other:?}"),
    }

    // 3. In-stream `server_is_overloaded` and `slow_down` retry pre-delta, and when exhausted
    //    surface structured retryable ProviderRejected (503).
    let broker_overloaded = Arc::new(QueuedStreamBroker::default());
    let overloaded_sse = sse_frame(&json!({
        "type": "response.failed",
        "response": {
            "id": "resp_overloaded",
            "status": "failed",
            "error": { "code": "server_is_overloaded", "message": "server is overloaded" }
        }
    }));
    broker_overloaded.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &overloaded_sse,
    );
    broker_overloaded.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &overloaded_sse,
    );
    let provider_overloaded =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_overloaded.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy().with_max_attempts(2));
    let (tx, _rx) = mpsc::channel(8);
    let err_overloaded = Provider::stream_turn(
        &provider_overloaded,
        simple_text_plan("overloaded stream"),
        tx,
    )
    .await
    .unwrap_err();
    assert_eq!(broker_overloaded.request_count(), 2);
    match err_overloaded {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 503);
            assert!(retryable);
            assert_eq!(retry_after, None);
            assert!(!context_overflow);
        }
        other => panic!("expected SdkError::ProviderRejected for stream overload, got {other:?}"),
    }

    // 4. In-stream `slow_down` recovers cleanly on pre-delta retry.
    let broker_slow_down = Arc::new(QueuedStreamBroker::default());
    let slow_down_sse = sse_frame(&json!({
        "type": "error",
        "error": { "code": "slow_down", "message": "please slow down" }
    }));
    broker_slow_down.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &slow_down_sse,
    );
    broker_slow_down.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &sse_text_response("resp_after_slow_down", "Recovered after slow_down"),
    );
    let provider_slow_down =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_slow_down.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy().with_max_attempts(2));
    let (tx, _rx) = mpsc::channel(8);
    let recovered = Provider::stream_turn(&provider_slow_down, simple_text_plan("slow down"), tx)
        .await
        .expect("slow_down stream error should retry pre-delta");
    assert_eq!(broker_slow_down.request_count(), 2);
    assert_eq!(
        recovered.response_id.as_deref(),
        Some("resp_after_slow_down")
    );

    // 5. In-stream `context_length_exceeded` surfaces context_overflow=true without retrying.
    let broker_stream_overflow = Arc::new(QueuedStreamBroker::default());
    let stream_overflow_sse = sse_frame(&json!({
        "type": "response.failed",
        "response": {
            "id": "resp_ctx_overflow",
            "status": "failed",
            "error": {
                "code": "context_length_exceeded",
                "message": "Input exceeds context window."
            }
        }
    }));
    broker_stream_overflow.push_body(
        200,
        &[("content-type", "text/event-stream")],
        &stream_overflow_sse,
    );
    let provider_stream_overflow =
        AzureOpenAiResponsesProvider::new(sample_config(), broker_stream_overflow.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy().with_max_attempts(3));
    let (tx, _rx) = mpsc::channel(8);
    let err_stream_overflow = Provider::stream_turn(
        &provider_stream_overflow,
        simple_text_plan("stream overflow"),
        tx,
    )
    .await
    .unwrap_err();
    assert_eq!(broker_stream_overflow.request_count(), 1);
    match err_stream_overflow {
        SdkError::ProviderRejected {
            status,
            retryable,
            retry_after,
            context_overflow,
            ..
        } => {
            assert_eq!(status, 400);
            assert!(!retryable);
            assert_eq!(retry_after, None);
            assert!(context_overflow);
        }
        other => {
            panic!("expected SdkError::ProviderRejected for stream context overflow, got {other:?}")
        }
    }
}

fn text_block(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

/// The plan after a reply to `encoded`, which was the request of `plan`.
fn next_plan(plan: &ProviderRequestPlan, encoded: &EncodedResponsesRequest) -> ProviderRequestPlan {
    let mut next = plan.clone();
    let reply_id = u64::try_from(plan.messages.len()).unwrap() + 1;
    next.messages.extend([
        CanonicalMessage {
            role: MessageRole::Assistant,
            ..user_message(reply_id, vec![text_block("Done")])
        },
        user_message(reply_id + 1, vec![text_block("Next")]),
    ]);
    next.continuation = Some(Continuation {
        connection_epoch: ConnectionEpoch::initial(),
        remote_conversation_id: None,
        previous_response_id: Some("resp_previous".to_owned()),
        acknowledged_input: encoded.covered_entries.clone(),
        projection_digest: encoded.next_projection_digest.clone(),
        delivered_injection_ids: Some(BTreeSet::new()),
        expires_at_unix_ms: None,
    });
    next
}

#[tokio::test]
async fn a_fallback_does_not_renew_the_retry_budget() {
    let config = sample_config().with_reasoning_effort(AzureReasoningEffort::High);
    let first_plan = simple_text_plan("Ask");
    let first = encode_azure_responses_request(&config, &first_plan, 1).unwrap();
    let plan = next_plan(&first_plan, &first);
    // One wait of the time that the server asks for uses up the whole budget.
    let policy = fast_retry_policy().with_max_total_wait(Duration::from_millis(40));
    let busy = r#"{"error":{"code":"server_error","message":"busy"}}"#;

    for code in ["previous_response_not_found", "invalid_encrypted_content"] {
        let refusal = json!({"error": {"code": code, "message": "refused"}}).to_string();
        let broker = Arc::new(QueuedStreamBroker::default());
        broker.push_body(503, &[("retry-after-ms", "40")], busy);
        broker.push_body(400, &[], &refusal);
        broker.push_body(503, &[("retry-after-ms", "40")], busy);
        broker.push_body(200, &[], &sse_text_response("resp_late", "Too late"));
        let provider = AzureOpenAiResponsesProvider::new(config.clone(), broker.clone())
            .unwrap()
            .with_retry_policy(policy);

        let (tx, _rx) = mpsc::channel(16);
        let error = provider
            .stream_turn_typed(plan.clone(), tx)
            .await
            .unwrap_err();
        assert!(
            matches!(error, AzureError::HttpStatus { status: 503, .. }),
            "code={code} got={error:?}"
        );
        assert_eq!(broker.request_count(), 3, "code={code}");
    }
}

#[tokio::test]
async fn an_error_that_no_retry_can_fix_is_final() {
    for (status, code) in [
        (400, "context_length_exceeded"),
        (429, "insufficient_quota"),
    ] {
        let body = json!({"error": {"code": code, "message": "limit"}}).to_string();
        let broker = Arc::new(QueuedStreamBroker::default());
        broker.push_body(status, &[("x-should-retry", "true")], &body);
        broker.push_body(200, &[], &sse_text_response("resp_retry", "Retried"));
        let provider = AzureOpenAiResponsesProvider::new(sample_config(), broker.clone())
            .unwrap()
            .with_retry_policy(fast_retry_policy());

        let (tx, _rx) = mpsc::channel(16);
        let error = provider
            .stream_turn_typed(simple_text_plan("Ask"), tx)
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                AzureError::HttpStatus {
                    retryable: false,
                    ..
                }
            ),
            "code={code} got={error:?}"
        );
        assert_eq!(broker.request_count(), 1, "code={code}");
    }
}

#[test]
fn an_image_that_became_available_replaces_its_placeholder() {
    let png = b"\x89PNG\r\n\x1a\nlate".to_vec();
    let late_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png));
    let lost_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"lost"));
    let without_images = InMemoryImagePayloadResolver::new();
    let mut with_image = InMemoryImagePayloadResolver::new();
    with_image.insert(late_ref.clone(), png);

    let images: Vec<ContentBlock> = [late_ref, lost_ref]
        .into_iter()
        .map(|blob_ref| ContentBlock::ImageRef {
            blob_ref,
            media_type: "image/png".to_owned(),
        })
        .collect();
    let call = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_1").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "screenshot".to_owned(),
        arguments_json: json!({}),
    };
    let result = ToolResultBlock {
        logical_call_id: call.logical_call_id,
        provider_call_id: call.provider_call_id.clone(),
        provider_item_id: None,
        tool_name: call.tool_name.clone(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: images.clone(),
                details_json: Value::Null,
                is_error: false,
                artifacts: Vec::new(),
            },
        },
    };
    let user_images = vec![user_message(1, images)];
    let tool_images = vec![
        user_message(1, vec![text_block("Look")]),
        CanonicalMessage {
            role: MessageRole::Assistant,
            ..user_message(2, vec![ContentBlock::ToolCall(call)])
        },
        CanonicalMessage {
            role: MessageRole::Tool,
            ..user_message(3, vec![ContentBlock::ToolResult(result)])
        },
    ];
    let config = sample_config();
    let encode = |plan: &ProviderRequestPlan, options: &EncodeOptions<'_>| {
        encode_azure_responses_request_with_options(&config, plan, options).unwrap()
    };
    let changed = RequestReplayStrategy::CanonicalFullHistoryFallback {
        reason: FallbackReason::ProjectionDigestMismatch,
    };

    for messages in [user_images, tool_images] {
        let first_plan = basic_plan(messages);
        let first = encode(&first_plan, &EncodeOptions::new(1));
        let second_plan = next_plan(&first_plan, &first);

        let still_missing = EncodeOptions::new(1).with_image_resolver(&without_images);
        let unchanged = encode(&second_plan, &still_missing);
        assert_eq!(unchanged.strategy, RequestReplayStrategy::Continuation);

        let available = EncodeOptions::new(1).with_image_resolver(&with_image);
        let second = encode(&second_plan, &available);
        assert_eq!(second.strategy, changed);
        assert!(second.body.to_string().contains("data:image/png;base64,"));

        let third_plan = next_plan(&second_plan, &second);
        let third = encode(&third_plan, &available);
        assert_eq!(third.strategy, RequestReplayStrategy::Continuation);
        assert!(!third.body.to_string().contains("data:image/png;base64,"));

        let detail_config = sample_config().with_image_detail(ImageDetail::High);
        let other_detail =
            encode_azure_responses_request_with_options(&detail_config, &third_plan, &available)
                .unwrap();
        assert_eq!(other_detail.strategy, changed);
    }
}
