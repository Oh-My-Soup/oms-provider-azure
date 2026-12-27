//! Behavior-named integration tests for the native 4-tier Azure Entra ID authentication chain
//! (`AzureAuthChain`), mock Entra/IMDS HTTP servers, `RedirectPolicy::DenyAll` enforcement,
//! opt-in Azure CLI fallback, proactive token refresh, and secret redaction/zeroization.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ContentBlock, ContentDigest,
    CredentialScope, HttpBrokerRequest, MessageRole, ProviderAccountAffinity, ProviderRequestPlan,
    RedirectPolicy, RunId, SecretHandleId, SessionId, TurnId,
};
use oms_provider_azure::{
    AzureAuthChain, AzureAuthChainConfig, AzureAuthKind, AzureBrokerTarget, AzureCliOutput,
    AzureCliRunner, AzureCredentialSource, AzureError, AzureManagedIdentitySelector,
    AzureOpenAiResponsesConfig, AzureOpenAiResponsesProvider, Clock, ENV_AZURE_CLIENT_ID,
    ENV_AZURE_CLIENT_SECRET, ENV_AZURE_OPENAI_API_KEY, ENV_AZURE_OPENAI_BEARER_TOKEN,
    ENV_AZURE_OPENAI_ENTRA_TOKEN, ENV_AZURE_TENANT_ID, FixedClock, MapEnvSource,
    PROVIDER_MODULE_ID, SystemClock, ZeroizingSecret, resolve_azure_compact_endpoint,
};
use oms_sdk::{HttpCredentialBroker as _, Provider, SdkError};
use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker, StreamingLiteralRedactor};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use zeroize::Zeroizing;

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

async fn spawn_single_responses_server(
    response_text: &'static str,
) -> (
    String,
    Arc<Mutex<Vec<CapturedHttpRequest>>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_srv = captured.clone();

    let handle = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let req = read_http_request(&mut stream).await;
        captured_srv.lock().unwrap().push(req);
        let sse = format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({
                "type": "response.created",
                "response": { "id": "az_auth_resp_1", "status": "in_progress" }
            }),
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "item_id": "msg_1",
                "delta": response_text
            }),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "az_auth_resp_1",
                    "status": "completed",
                    "usage": { "input_tokens": 5, "output_tokens": 3 }
                }
            })
        );
        write_http_response(
            &mut stream,
            "200 OK",
            "text/event-stream; charset=utf-8",
            &[],
            sse.as_bytes(),
        )
        .await;
    });

    (format!("http://{addr}/openai/v1"), captured, handle)
}

fn simple_plan(prompt: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: prompt.to_owned(),
            }],
            created_at_unix_ms: 1_700_900_000_000,
            injection_receipts: Vec::new(),
        }],
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-auth").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"auth-plan"),
    }
}

struct MockCliRunner {
    invocations: Mutex<Vec<(String, Vec<String>, Duration)>>,
    reply: Mutex<Result<AzureCliOutput, AzureError>>,
}

impl MockCliRunner {
    fn succeeding(stdout_json: &str) -> Self {
        Self {
            invocations: Mutex::new(Vec::new()),
            reply: Mutex::new(Ok(AzureCliOutput {
                success: true,
                exit_code: Some(0),
                stdout: Zeroizing::new(stdout_json.as_bytes().to_vec()),
                stderr: Vec::new(),
            })),
        }
    }

    fn calls(&self) -> Vec<(String, Vec<String>, Duration)> {
        self.invocations.lock().unwrap().clone()
    }
}

#[async_trait]
impl AzureCliRunner for MockCliRunner {
    async fn run(
        &self,
        program: &str,
        args: &[String],
        timeout: Duration,
    ) -> Result<AzureCliOutput, AzureError> {
        self.invocations
            .lock()
            .unwrap()
            .push((program.to_owned(), args.to_vec(), timeout));
        let guard = self.reply.lock().unwrap();
        match &*guard {
            Ok(out) => Ok(AzureCliOutput {
                success: out.success,
                exit_code: out.exit_code,
                stdout: Zeroizing::new(out.stdout.as_slice().to_vec()),
                stderr: out.stderr.clone(),
            }),
            Err(err) => Err(err.clone()),
        }
    }
}

struct AtomicClock {
    now_ms: AtomicU64,
}

impl AtomicClock {
    fn new(start_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(start_ms),
        }
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for AtomicClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

#[tokio::test]
async fn explicit_env_api_key_takes_precedence_over_all_lower_tiers_and_authorizes_live_turn() {
    let (base_url, captured_api, api_server) = spawn_single_responses_server("api-key ok").await;

    // Bind mock Entra & IMDS servers that MUST NEVER be contacted when Tier 1a API key is set.
    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();
    let entra_hits = Arc::new(AtomicUsize::new(0));
    let entra_hits_bg = entra_hits.clone();
    let entra_task = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(120), entra_listener.accept()).await
        {
            entra_hits_bg.fetch_add(1, Ordering::SeqCst);
        }
    });

    let imds_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let imds_addr = imds_listener.local_addr().unwrap();
    let imds_hits = Arc::new(AtomicUsize::new(0));
    let imds_hits_bg = imds_hits.clone();
    let imds_task = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(120), imds_listener.accept()).await
        {
            imds_hits_bg.fetch_add(1, Ordering::SeqCst);
        }
    });

    let cli_runner = Arc::new(MockCliRunner::succeeding(r#"{"accessToken":"unused-cli"}"#));
    let api_key_literal = "az-explicit-api-key-tier1a-secret";
    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_OPENAI_API_KEY, format!("  {api_key_literal}  "))
            .with_var(ENV_AZURE_OPENAI_BEARER_TOKEN, "unused-env-bearer-token")
            .with_var(ENV_AZURE_TENANT_ID, "contoso-tenant")
            .with_var(ENV_AZURE_CLIENT_ID, "client-123")
            .with_var(ENV_AZURE_CLIENT_SECRET, "unused-client-secret"),
    );

    let chain_cfg = AzureAuthChainConfig::new()
        .with_entra_authority_url(format!("http://{entra_addr}"))
        .with_imds_enabled(true)
        .with_imds_endpoint_url(format!("http://{imds_addr}/metadata/identity/oauth2/token"))
        .with_azure_cli_enabled(true);
    let chain = AzureAuthChain::new(chain_cfg)
        .unwrap()
        .with_env_source(env)
        .with_cli_runner(cli_runner.clone())
        .with_clock(Arc::new(FixedClock::new(1_700_900_000_000)));

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-tier1a").unwrap(),
        SecretHandleId::new("placeholder-handle").unwrap(),
    );

    let (resolved_config, lease) = chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("Tier 1a API key should resolve cleanly");

    assert_eq!(lease.source, AzureCredentialSource::EnvApiKey);
    assert_eq!(lease.auth_kind, AzureAuthKind::ApiKeyHeader);
    assert_eq!(lease.expires_at_unix_ms, None);
    assert_eq!(resolved_config.auth_kind, AzureAuthKind::ApiKeyHeader);
    assert_eq!(resolved_config.secret_handle, lease.secret_handle);
    assert!(!format!("{lease:?}").contains(api_key_literal));

    let provider = AzureOpenAiResponsesProvider::new(resolved_config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let turn = provider
        .stream_turn(simple_plan("hello tier 1a"), tx)
        .await
        .expect("live turn using brokered Tier 1a API key must succeed");
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "api-key ok".to_owned(),
        }]
    );

    api_server.await.unwrap();
    entra_task.await.unwrap();
    imds_task.await.unwrap();

    assert_eq!(entra_hits.load(Ordering::SeqCst), 0);
    assert_eq!(imds_hits.load(Ordering::SeqCst), 0);
    assert_eq!(cli_runner.calls().len(), 0);

    let reqs = captured_api.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].headers.get("api-key").map(String::as_str),
        Some(api_key_literal)
    );
    assert!(!reqs[0].headers.contains_key("authorization"));
}

#[tokio::test]
async fn explicit_env_bearer_token_takes_precedence_when_api_key_is_blank() {
    let (base_url, captured_api, api_server) = spawn_single_responses_server("bearer ok").await;
    let bearer_literal = "eyJhbGciOiJSUzI1NiJ9.tier1b-env-bearer.signature";
    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_OPENAI_API_KEY, "   ")
            .with_var(ENV_AZURE_OPENAI_BEARER_TOKEN, bearer_literal)
            .with_var(ENV_AZURE_TENANT_ID, "contoso-tenant")
            .with_var(ENV_AZURE_CLIENT_ID, "client-123")
            .with_var(ENV_AZURE_CLIENT_SECRET, "unused-sp-secret"),
    );

    let chain = AzureAuthChain::with_defaults()
        .unwrap()
        .with_env_source(env);
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-tier1b").unwrap(),
        SecretHandleId::new("placeholder-handle").unwrap(),
    );

    let (resolved_config, lease) = chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("Tier 1b bearer token should resolve cleanly");
    assert_eq!(lease.source, AzureCredentialSource::EnvBearerToken);
    assert_eq!(lease.auth_kind, AzureAuthKind::EntraBearer);
    assert_eq!(resolved_config.auth_kind, AzureAuthKind::EntraBearer);
    assert!(!format!("{lease:?}").contains(bearer_literal));

    let provider = AzureOpenAiResponsesProvider::new(resolved_config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let _turn = provider
        .stream_turn(simple_plan("hello tier 1b"), tx)
        .await
        .expect("live turn using Tier 1b Entra bearer must succeed");

    api_server.await.unwrap();
    {
        let reqs = captured_api.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {bearer_literal}").as_str())
        );
        assert!(!reqs[0].headers.contains_key("api-key"));
    }

    // Legacy `AZURE_OPENAI_ENTRA_TOKEN` alias also resolves at Tier 1b when `AZURE_OPENAI_BEARER_TOKEN` is unset.
    let legacy_env = Arc::new(MapEnvSource::new().with_var(
        ENV_AZURE_OPENAI_ENTRA_TOKEN,
        "eyJhbGciOiJSUzI1NiJ9.legacy-entra-alias.sig",
    ));
    let legacy_chain = AzureAuthChain::with_defaults()
        .unwrap()
        .with_env_source(legacy_env);
    let legacy_target = AzureBrokerTarget::from_config(&base_config).unwrap();
    let legacy_lease = legacy_chain
        .resolve_and_register(&broker, &legacy_target)
        .await
        .unwrap();
    assert_eq!(legacy_lease.source, AzureCredentialSource::EnvBearerToken);
    assert_eq!(legacy_lease.auth_kind, AzureAuthKind::EntraBearer);
}

#[tokio::test]
async fn service_principal_client_credentials_exchanges_token_and_authorizes_live_responses_turn() {
    let (base_url, captured_api, api_server) =
        spawn_single_responses_server("service-principal ok").await;

    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();
    let captured_entra = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_entra_srv = captured_entra.clone();
    let minted_token = "eyJhbGciOiJSUzI1NiJ9.service-principal-minted-jwt.sig";
    let client_secret = "sp-super-secret-value-xyz987";

    let entra_server = tokio::spawn(async move {
        let (mut stream, _) = entra_listener.accept().await.unwrap();
        let req = read_http_request(&mut stream).await;
        captured_entra_srv.lock().unwrap().push(req);
        let body = json!({
            "token_type": "Bearer",
            "expires_in": 3600,
            "access_token": minted_token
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
            .with_var(ENV_AZURE_TENANT_ID, "contoso.onmicrosoft.com")
            .with_var(ENV_AZURE_CLIENT_ID, "app-client-id-001")
            .with_var(ENV_AZURE_CLIENT_SECRET, client_secret),
    );
    assert!(!format!("{env:?}").contains(client_secret));

    let now_ms = SystemClock.now_unix_ms();
    let chain_cfg = AzureAuthChainConfig::new()
        .with_entra_authority_url(format!("http://{entra_addr}"))
        .with_refresh_skew_ms(120_000);
    let chain = AzureAuthChain::new(chain_cfg)
        .unwrap()
        .with_env_source(env)
        .with_clock(Arc::new(FixedClock::new(now_ms)));

    let redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).unwrap();
    let redactor_probe = redactor.clone();
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
            .unwrap()
            .with_redactor(redactor)
            .unwrap(),
    );
    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-sp").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    );

    let (resolved_config, lease) = chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("Tier 2 Service Principal must exchange and register token");

    assert_eq!(lease.source, AzureCredentialSource::ServicePrincipal);
    assert_eq!(lease.auth_kind, AzureAuthKind::EntraBearer);
    assert_eq!(lease.expires_at_unix_ms, Some(now_ms + 3_600_000));
    assert_eq!(lease.refresh_after_unix_ms, Some(now_ms + 3_480_000));
    assert!(!format!("{lease:?}").contains(minted_token));
    assert!(!format!("{lease:?}").contains(client_secret));

    // Broker's attached streaming redactor must automatically redact the registered Entra token.
    assert_eq!(
        redactor_probe.redact_bytes(format!("Authorization: Bearer {minted_token}").as_bytes()),
        b"Authorization: Bearer [REDACTED]"
    );

    let provider = AzureOpenAiResponsesProvider::new(resolved_config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let turn = provider
        .stream_turn(simple_plan("hello service principal"), tx)
        .await
        .expect("live Responses turn using SP bearer token must succeed");
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "service-principal ok".to_owned(),
        }]
    );

    entra_server.await.unwrap();
    api_server.await.unwrap();

    let entra_reqs = captured_entra.lock().unwrap();
    assert_eq!(entra_reqs.len(), 1);
    assert_eq!(
        entra_reqs[0].request_line,
        "POST /contoso.onmicrosoft.com/oauth2/v2.0/token HTTP/1.1"
    );
    assert_eq!(
        entra_reqs[0]
            .headers
            .get("content-type")
            .map(String::as_str),
        Some("application/x-www-form-urlencoded")
    );
    let form_pairs: BTreeMap<String, String> = url::form_urlencoded::parse(&entra_reqs[0].body)
        .into_owned()
        .collect();
    assert_eq!(
        form_pairs.get("grant_type").map(String::as_str),
        Some("client_credentials")
    );
    assert_eq!(
        form_pairs.get("client_id").map(String::as_str),
        Some("app-client-id-001")
    );
    assert_eq!(
        form_pairs.get("client_secret").map(String::as_str),
        Some(client_secret)
    );
    assert_eq!(
        form_pairs.get("scope").map(String::as_str),
        Some("https://cognitiveservices.azure.com/.default")
    );

    let api_reqs = captured_api.lock().unwrap();
    assert_eq!(
        api_reqs[0].headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {minted_token}").as_str())
    );
    assert!(!api_reqs[0].headers.contains_key("api-key"));
}

#[tokio::test]
async fn service_principal_enforces_deny_all_redirect_validates_tenant_and_scrubs_secrets() {
    let evil_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let evil_addr = evil_listener.local_addr().unwrap();
    let evil_hit = Arc::new(AtomicBool::new(false));
    let evil_hit_bg = evil_hit.clone();
    let evil_task = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(120), evil_listener.accept()).await
        {
            evil_hit_bg.store(true, Ordering::SeqCst);
        }
    });

    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();
    let redirect_target = format!("http://{evil_addr}/steal-secret");
    let client_secret = "sp-top-secret-must-never-leak-445566";
    let secret_echo = client_secret.to_owned();

    let entra_server = tokio::spawn(async move {
        // Request 1: 302 redirect (must be denied by RedirectPolicy::DenyAll).
        let (mut stream1, _) = entra_listener.accept().await.unwrap();
        let _req1 = read_http_request(&mut stream1).await;
        write_http_response(
            &mut stream1,
            "302 Found",
            "text/plain",
            &[("Location", &redirect_target)],
            b"redirecting",
        )
        .await;

        // Request 2: 401 echoing raw client_secret in error_description (must be scrubbed!).
        let (mut stream2, _) = entra_listener.accept().await.unwrap();
        let _req2 = read_http_request(&mut stream2).await;
        let body = json!({
            "error": "invalid_client",
            "error_description": format!("Bad secret {secret_echo} provided")
        })
        .to_string();
        write_http_response(
            &mut stream2,
            "401 Unauthorized",
            "application/json",
            &[],
            body.as_bytes(),
        )
        .await;
    });

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap();
    let target = AzureBrokerTarget::from_config(&AzureOpenAiResponsesConfig::from_resource(
        "contoso-sec",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-sec").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    ))
    .unwrap();

    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_TENANT_ID, "tenant-valid-123")
            .with_var(ENV_AZURE_CLIENT_ID, "client-valid-123")
            .with_var(ENV_AZURE_CLIENT_SECRET, client_secret),
    );
    let chain = AzureAuthChain::new(
        AzureAuthChainConfig::new().with_entra_authority_url(format!("http://{entra_addr}")),
    )
    .unwrap()
    .with_env_source(env);

    // 1. 302 redirect must fail closed via RedirectPolicy::DenyAll without contacting evil_addr.
    let redirect_err = chain
        .resolve_and_register(&broker, &target)
        .await
        .unwrap_err();
    assert!(redirect_err.is_auth_error(), "{redirect_err:?}");
    let redirect_msg = redirect_err.to_string();
    assert!(
        redirect_msg.contains("RedirectPolicy::DenyAll") || redirect_msg.contains("denied"),
        "expected redirect denial detail, got: {redirect_msg}"
    );
    assert!(!redirect_msg.contains(client_secret));

    // 2. 401 echoing client_secret must scrub client_secret from AzureError::Auth.
    let auth_err = chain
        .resolve_and_register(&broker, &target)
        .await
        .unwrap_err();
    assert!(auth_err.is_auth_error(), "{auth_err:?}");
    let auth_msg = auth_err.to_string();
    assert!(auth_msg.contains("HTTP 401"), "{auth_msg}");
    assert!(
        !auth_msg.contains(client_secret),
        "client_secret leaked in error: {auth_msg}"
    );

    entra_server.await.unwrap();
    evil_task.await.unwrap();
    assert!(
        !evil_hit.load(Ordering::SeqCst),
        "evil redirect target must never be contacted"
    );

    // 3. Path-traversal tenant ID fails closed before any network I/O.
    for bad_tenant in ["../evil", "tenant/path", "tenant?x=1", "-bad-start"] {
        let bad_env = Arc::new(
            MapEnvSource::new()
                .with_var(ENV_AZURE_TENANT_ID, bad_tenant)
                .with_var(ENV_AZURE_CLIENT_ID, "client-1")
                .with_var(ENV_AZURE_CLIENT_SECRET, client_secret),
        );
        let bad_chain = AzureAuthChain::with_defaults()
            .unwrap()
            .with_env_source(bad_env);
        let err = bad_chain
            .resolve_and_register(&broker, &target)
            .await
            .unwrap_err();
        assert!(
            err.is_auth_error(),
            "expected auth error for {bad_tenant}: {err:?}"
        );
        assert!(!err.to_string().contains(client_secret));
    }
}

#[tokio::test]
async fn imds_is_opt_in_sends_metadata_header_and_selector_and_enforces_redirect_and_timeout() {
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let empty_env = Arc::new(MapEnvSource::new());

    // 1. Opt-in gate: default config (allow_imds = false, allow_azure_cli = false) fails closed
    //    without touching IMDS.
    let uncontacted_imds = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uncontacted_addr = uncontacted_imds.local_addr().unwrap();
    let uncontacted_hit = Arc::new(AtomicBool::new(false));
    let uncontacted_hit_bg = uncontacted_hit.clone();
    let guard_task = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(80), uncontacted_imds.accept()).await
        {
            uncontacted_hit_bg.store(true, Ordering::SeqCst);
        }
    });

    let target = AzureBrokerTarget::from_config(&AzureOpenAiResponsesConfig::from_resource(
        "contoso-imds",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-imds").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    ))
    .unwrap();
    let default_chain = AzureAuthChain::new(AzureAuthChainConfig::new().with_imds_endpoint_url(
        format!("http://{uncontacted_addr}/metadata/identity/oauth2/token"),
    ))
    .unwrap()
    .with_env_source(empty_env.clone());
    let opt_in_err = default_chain
        .resolve_and_register(&broker, &target)
        .await
        .unwrap_err();
    assert!(opt_in_err.is_auth_error());
    assert!(opt_in_err.to_string().contains("IMDS disabled"));
    guard_task.await.unwrap();
    assert!(!uncontacted_hit.load(Ordering::SeqCst));

    // 2. Opted-in IMDS success with user-assigned identity client_id + live Responses turn.
    let (base_url, captured_api, api_server) = spawn_single_responses_server("imds ok").await;
    let imds_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let imds_addr = imds_listener.local_addr().unwrap();
    let captured_imds = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_imds_srv = captured_imds.clone();
    let imds_token = "eyJhbGciOiJSUzI1NiJ9.imds-managed-identity-token.sig";
    let now_ms = SystemClock.now_unix_ms();
    let expires_on_secs = (now_ms / 1_000).saturating_add(3_600);

    let imds_server = tokio::spawn(async move {
        let (mut stream, _) = imds_listener.accept().await.unwrap();
        let req = read_http_request(&mut stream).await;
        captured_imds_srv.lock().unwrap().push(req);
        let body = json!({
            "access_token": imds_token,
            "expires_on": expires_on_secs.to_string(),
            "token_type": "Bearer"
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

    let imds_cfg = AzureAuthChainConfig::new()
        .with_imds_enabled(true)
        .with_imds_endpoint_url(format!("http://{imds_addr}/metadata/identity/oauth2/token"))
        .with_imds_identity(AzureManagedIdentitySelector::ClientId(
            "uami-client-42".to_owned(),
        ))
        .with_imds_timeout_ms(2_000);
    let imds_chain = AzureAuthChain::new(imds_cfg)
        .unwrap()
        .with_env_source(empty_env.clone())
        .with_clock(Arc::new(FixedClock::new(now_ms)));

    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-imds").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    );
    let (resolved_config, lease) = imds_chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("opted-in IMDS should resolve cleanly");

    assert_eq!(lease.source, AzureCredentialSource::ManagedIdentityImds);
    assert_eq!(lease.auth_kind, AzureAuthKind::EntraBearer);
    assert_eq!(lease.expires_at_unix_ms, Some(expires_on_secs * 1_000));

    let provider = AzureOpenAiResponsesProvider::new(resolved_config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let _turn = provider
        .stream_turn(simple_plan("hello imds"), tx)
        .await
        .expect("live Responses turn with IMDS bearer token must succeed");

    imds_server.await.unwrap();
    api_server.await.unwrap();

    {
        let imds_reqs = captured_imds.lock().unwrap();
        assert_eq!(imds_reqs.len(), 1);
        assert_eq!(
            imds_reqs[0].headers.get("metadata").map(String::as_str),
            Some("true")
        );
        assert!(
            imds_reqs[0]
                .request_line
                .starts_with("GET /metadata/identity/oauth2/token?")
        );
        assert!(imds_reqs[0].request_line.contains("api-version=2018-02-01"));
        assert!(
            imds_reqs[0]
                .request_line
                .contains("resource=https%3A%2F%2Fcognitiveservices.azure.com")
        );
        assert!(
            imds_reqs[0]
                .request_line
                .contains("client_id=uami-client-42")
        );
    }

    {
        let api_reqs = captured_api.lock().unwrap();
        assert_eq!(
            api_reqs[0].headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {imds_token}").as_str())
        );
    }

    // 3. IMDS 302 redirect fails closed even when Tier 4 Azure CLI is enabled!
    let redirect_imds = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirect_imds_addr = redirect_imds.local_addr().unwrap();
    let redirect_srv = tokio::spawn(async move {
        let (mut stream, _) = redirect_imds.accept().await.unwrap();
        let _req = read_http_request(&mut stream).await;
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", "http://127.0.0.1:9/evil")],
            b"redirect",
        )
        .await;
    });
    let cli_runner = Arc::new(MockCliRunner::succeeding(
        r#"{"accessToken":"should-not-run"}"#,
    ));
    let redirect_chain = AzureAuthChain::new(
        AzureAuthChainConfig::new()
            .with_imds_enabled(true)
            .with_imds_endpoint_url(format!(
                "http://{redirect_imds_addr}/metadata/identity/oauth2/token"
            ))
            .with_azure_cli_enabled(true),
    )
    .unwrap()
    .with_env_source(empty_env.clone())
    .with_cli_runner(cli_runner.clone());
    let redir_err = redirect_chain
        .resolve_and_register(&broker, &target)
        .await
        .unwrap_err();
    redirect_srv.await.unwrap();
    assert!(redir_err.is_auth_error());
    assert!(
        cli_runner.calls().is_empty(),
        "IMDS RedirectPolicy::DenyAll violation must fail closed without falling through to CLI"
    );

    // 4. IMDS bounded timeout aborts a hanging endpoint promptly.
    let hanging_imds = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hanging_addr = hanging_imds.local_addr().unwrap();
    let hanging_srv = tokio::spawn(async move {
        let (_stream, _) = hanging_imds.accept().await.unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
    });
    let timeout_chain = AzureAuthChain::new(
        AzureAuthChainConfig::new()
            .with_imds_enabled(true)
            .with_imds_endpoint_url(format!(
                "http://{hanging_addr}/metadata/identity/oauth2/token"
            ))
            .with_imds_timeout_ms(150),
    )
    .unwrap()
    .with_env_source(empty_env);
    let started = tokio::time::Instant::now();
    let timeout_err = timeout_chain
        .resolve_and_register(&broker, &target)
        .await
        .unwrap_err();
    let elapsed = started.elapsed();
    hanging_srv.abort();
    assert!(timeout_err.is_auth_error());
    assert!(
        timeout_err.to_string().contains("timed out"),
        "{timeout_err}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "expected bounded IMDS timeout, elapsed={elapsed:?}"
    );
}

#[tokio::test]
async fn azure_cli_fallback_runs_when_imds_unavailable_and_enforces_exact_args_and_timeout() {
    let (base_url, captured_api, api_server) = spawn_single_responses_server("az-cli ok").await;

    // Mock IMDS returns 404 (no managed identity attached on host) -> falls through cleanly to Tier 4.
    let imds_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let imds_addr = imds_listener.local_addr().unwrap();
    let imds_srv = tokio::spawn(async move {
        let (mut stream, _) = imds_listener.accept().await.unwrap();
        let _req = read_http_request(&mut stream).await;
        write_http_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            &[],
            br#"{"error":"identity not found"}"#,
        )
        .await;
    });

    let cli_token = "eyJhbGciOiJSUzI1NiJ9.azure-cli-fallback-token.sig";
    // Far-future ISO-8601 timestamp with numeric offset (+02:00) so the test stays unexpired forever.
    let cli_json = json!({
        "accessToken": cli_token,
        "expiresOn": "2099-12-25T05:30:00+02:00",
        "tokenType": "Bearer"
    })
    .to_string();
    let cli_runner = Arc::new(MockCliRunner::succeeding(&cli_json));
    let env =
        Arc::new(MapEnvSource::new().with_var(ENV_AZURE_TENANT_ID, "contoso.onmicrosoft.com"));

    let chain_cfg = AzureAuthChainConfig::new()
        .with_imds_enabled(true)
        .with_imds_endpoint_url(format!("http://{imds_addr}/metadata/identity/oauth2/token"))
        .with_azure_cli_enabled(true)
        .with_azure_cli_timeout_ms(3_000);
    let chain = AzureAuthChain::new(chain_cfg)
        .unwrap()
        .with_env_source(env)
        .with_cli_runner(cli_runner.clone())
        .with_clock(Arc::new(FixedClock::new(1_700_900_000_000)));

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let base_config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-cli").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    );

    let (resolved_config, lease) = chain
        .resolve_for_config(&broker, &base_config)
        .await
        .expect("Tier 4 Azure CLI fallback should succeed after IMDS 404");

    assert_eq!(lease.source, AzureCredentialSource::AzureCli);
    assert_eq!(lease.auth_kind, AzureAuthKind::EntraBearer);
    // 2099-12-25T05:30:00+02:00 == 2099-12-25T03:30:00Z == 4_101_852_600_000 ms
    assert_eq!(lease.expires_at_unix_ms, Some(4_101_852_600_000));
    assert!(!format!("{lease:?}").contains(cli_token));

    let calls = cli_runner.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "az");
    assert_eq!(
        calls[0].1,
        vec![
            "account",
            "get-access-token",
            "--resource",
            "https://cognitiveservices.azure.com",
            "--output",
            "json",
            "--tenant",
            "contoso.onmicrosoft.com",
        ]
    );
    assert_eq!(calls[0].2, Duration::from_millis(3_000));

    let provider = AzureOpenAiResponsesProvider::new(resolved_config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let _turn = provider
        .stream_turn(simple_plan("hello az cli"), tx)
        .await
        .expect("live turn using CLI bearer token must succeed");

    imds_srv.await.unwrap();
    api_server.await.unwrap();

    let api_reqs = captured_api.lock().unwrap();
    assert_eq!(
        api_reqs[0].headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {cli_token}").as_str())
    );
}

#[cfg(unix)]
#[tokio::test]
async fn real_azure_cli_subprocess_enforces_bounded_timeout_and_reaps_child() {
    use oms_provider_azure::TokioAzureCliRunner;

    let runner = TokioAzureCliRunner;
    let started = tokio::time::Instant::now();
    // Invoke `sleep` directly without `/bin/sh` so Ubuntu dash does not fork an orphaned grandchild.
    let err = runner
        .run("sleep", &["10".to_owned()], Duration::from_millis(150))
        .await
        .unwrap_err();
    let elapsed = started.elapsed();

    assert!(err.is_auth_error(), "{err:?}");
    assert!(err.to_string().contains("timed out"), "{err}");
    assert!(
        elapsed < Duration::from_secs(2),
        "timed-out CLI child must be killed promptly, elapsed={elapsed:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn real_azure_cli_subprocess_receives_only_the_explicit_environment_allowlist() {
    use oms_provider_azure::TokioAzureCliRunner;

    let is_allowed_key = |key: &str| {
        matches!(
            key,
            "PATH"
                | "HOME"
                | "USERPROFILE"
                | "SYSTEMROOT"
                | "WINDIR"
                | "PATHEXT"
                | "COMSPEC"
                | "TMPDIR"
                | "TEMP"
                | "TMP"
                | "AZURE_CONFIG_DIR"
                | "SSL_CERT_FILE"
                | "SSL_CERT_DIR"
                | "REQUESTS_CA_BUNDLE"
                | "AZURE_CORE_COLLECT_TELEMETRY"
        )
    };
    assert!(
        std::env::vars().any(|(key, _)| !is_allowed_key(&key)),
        "parent test environment must include at least one non-allowlisted variable to prove env_clear() strips ambient secrets"
    );

    let output = TokioAzureCliRunner
        .run("env", &[], Duration::from_secs(2))
        .await
        .unwrap();
    assert!(output.success);
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let key = line.split_once('=').map_or(line, |(key, _)| key);
        assert!(
            is_allowed_key(key),
            "unexpected ambient variable inherited by Azure CLI: {key}"
        );
    }
    assert!(
        stdout
            .lines()
            .any(|line| line == "AZURE_CORE_COLLECT_TELEMETRY=no")
    );
}

#[tokio::test]
async fn auth_chain_caches_fresh_lease_rotates_proactively_revokes_old_handle_and_redacts_secrets()
{
    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();
    let entra_calls = Arc::new(AtomicUsize::new(0));
    let entra_calls_srv = entra_calls.clone();

    let token_v1 = "eyJhbGciOiJSUzI1NiJ9.entra-rotation-token-v1.sig";
    let token_v2 = "eyJhbGciOiJSUzI1NiJ9.entra-rotation-token-v2.sig";

    let entra_srv = tokio::spawn(async move {
        for token in [token_v1, token_v2] {
            let (mut stream, _) = entra_listener.accept().await.unwrap();
            let _req = read_http_request(&mut stream).await;
            entra_calls_srv.fetch_add(1, Ordering::SeqCst);
            let body = json!({
                "token_type": "Bearer",
                "expires_in": 3600,
                "access_token": token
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
        }
    });

    // Local mock Azure endpoint serving both pre-rotation (v1) and post-rotation (v2) requests.
    let api_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_addr = api_listener.local_addr().unwrap();
    let captured_api = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_api_srv = captured_api.clone();
    let api_srv = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut stream, _) = api_listener.accept().await.unwrap();
            let req = read_http_request(&mut stream).await;
            captured_api_srv.lock().unwrap().push(req);
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                br#"{"ok":true}"#,
            )
            .await;
        }
    });

    // Anchor on live wall-clock time so v1 remains strictly unexpired on ScopedHttpCredentialBroker's
    // SystemClock throughout the test, proving denial comes solely from broker revocation.
    let start_now_ms = SystemClock.now_unix_ms();
    let clock = Arc::new(AtomicClock::new(start_now_ms));
    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_TENANT_ID, "tenant-rot")
            .with_var(ENV_AZURE_CLIENT_ID, "client-rot")
            .with_var(ENV_AZURE_CLIENT_SECRET, "secret-rot-value-001"),
    );

    let chain = AzureAuthChain::new(
        AzureAuthChainConfig::new()
            .with_entra_authority_url(format!("http://{entra_addr}"))
            .with_refresh_skew_ms(120_000),
    )
    .unwrap()
    .with_env_source(env)
    .with_clock(clock.clone());

    let shared_redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).unwrap();
    let redactor_probe = shared_redactor.clone();
    let epochs = LiveEpochFence::initial();
    let broker = ScopedHttpCredentialBroker::new(epochs.clone())
        .unwrap()
        .with_redactor(shared_redactor)
        .unwrap();
    let account = ProviderAccountAffinity::new("acct-rot").unwrap();
    let endpoint_url = format!("http://{api_addr}/openai/v1/responses");
    let target = AzureBrokerTarget::from_config(&AzureOpenAiResponsesConfig::from_base_url(
        format!("http://{api_addr}/openai/v1"),
        "gpt-5.4",
        account.clone(),
        SecretHandleId::new("placeholder").unwrap(),
    ))
    .unwrap();
    let matching_scope = CredentialScope {
        provider_instance: PROVIDER_MODULE_ID.to_owned(),
        account,
    };

    // 1. Initial resolution mints v1 and authorizes live broker requests pre-rotation.
    let lease_v1 = chain.resolve_and_register(&broker, &target).await.unwrap();
    assert_eq!(entra_calls.load(Ordering::SeqCst), 1);

    let snap_pre = epochs.current();
    let pre_resp = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: endpoint_url.clone(),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_v1.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(matching_scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap_pre.lease_epoch,
            policy_epoch: snap_pre.policy_epoch,
            capability_epoch: snap_pre.capability_epoch,
        })
        .await
        .expect("fresh v1 handle must authorize pre-rotation request");
    assert_eq!(pre_resp.status, 200);

    // 2. Second resolution before refresh skew hits cache without network call.
    clock.advance_ms(100_000);
    let lease_cached = chain.resolve_and_register(&broker, &target).await.unwrap();
    assert_eq!(lease_cached, lease_v1);
    assert_eq!(entra_calls.load(Ordering::SeqCst), 1);

    // 3. Advancing into proactive refresh window (expires_in=3600s, skew=120s -> refresh at +3480s)
    //    rotates to v2 and revokes v1 in ScopedHttpCredentialBroker while v1 is still unexpired on
    //    live wall-clock time.
    clock.advance_ms(3_400_000);
    let lease_v2 = chain.resolve_and_register(&broker, &target).await.unwrap();
    entra_srv.await.unwrap();
    assert_eq!(entra_calls.load(Ordering::SeqCst), 2);
    assert_ne!(lease_v2.secret_handle, lease_v1.secret_handle);
    assert!(lease_v2.generation > lease_v1.generation);

    // Revoked v1 handle must be rejected specifically as unknown/revoked even with the exact same
    // matching CredentialScope and an unexpired live-clock timestamp.
    let snap_post = epochs.current();
    let revoked_err = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: endpoint_url.clone(),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_v1.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(matching_scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap_post.lease_epoch,
            policy_epoch: snap_post.policy_epoch,
            capability_epoch: snap_post.capability_epoch,
        })
        .await
        .unwrap_err();
    match revoked_err {
        SdkError::CapabilityDenied(ref reason) => {
            assert!(
                reason.contains("unknown or revoked"),
                "expected unknown or revoked handle denial, got: {reason}"
            );
        }
        other => panic!("expected revoked handle CapabilityDenied, got {other:?}"),
    }

    // Rotated v2 handle succeeds post-rotation on the same authorized target and scope.
    let post_resp = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: endpoint_url,
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_v2.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(matching_scope),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap_post.lease_epoch,
            policy_epoch: snap_post.policy_epoch,
            capability_epoch: snap_post.capability_epoch,
        })
        .await
        .expect("rotated v2 handle must authorize post-rotation request");
    assert_eq!(post_resp.status, 200);
    api_srv.await.unwrap();

    let api_reqs = captured_api.lock().unwrap();
    assert_eq!(api_reqs.len(), 2);
    assert_eq!(
        api_reqs[0].headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {token_v1}").as_str())
    );
    assert_eq!(
        api_reqs[1].headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {token_v2}").as_str())
    );

    // Both v1 and v2 tokens are scrubbed by the broker's shared streaming redactor.
    let combined = format!("old={token_v1} new={token_v2}");
    assert_eq!(
        redactor_probe.redact_bytes(combined.as_bytes()),
        b"old=[REDACTED] new=[REDACTED]"
    );

    // ZeroizingSecret and AzureCliOutput always redact in Debug/Display.
    let secret = ZeroizingSecret::new("raw-sensitive-token-999").unwrap();
    assert_eq!(format!("{secret:?}"), "<redacted>");
    assert_eq!(format!("{secret}"), "<redacted>");
    let cli_out = AzureCliOutput {
        success: true,
        exit_code: Some(0),
        stdout: Zeroizing::new(b"{\"accessToken\":\"raw-sensitive-token-999\"}".to_vec()),
        stderr: Vec::new(),
    };
    assert!(!format!("{cli_out:?}").contains("raw-sensitive-token-999"));
}

#[tokio::test]
async fn auth_chain_cache_keys_on_full_normalized_broker_target_scope() {
    let api_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_addr = api_listener.local_addr().unwrap();
    let api_srv = tokio::spawn(async move {
        // Expect 4 authorized HTTP requests across deployment paths, methods, and redirect policy.
        for _ in 0..4 {
            let (mut stream, _) = api_listener.accept().await.unwrap();
            let _req = read_http_request(&mut stream).await;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                br#"{"ok":true}"#,
            )
            .await;
        }
    });

    let env = Arc::new(
        MapEnvSource::new().with_var(ENV_AZURE_OPENAI_API_KEY, "az-scope-cache-key-secret"),
    );
    let chain = AzureAuthChain::with_defaults()
        .unwrap()
        .with_env_source(env)
        .with_clock(Arc::new(FixedClock::new(SystemClock.now_unix_ms())));

    let epochs = LiveEpochFence::initial();
    let broker = ScopedHttpCredentialBroker::new(epochs.clone()).unwrap();
    let account = ProviderAccountAffinity::new("acct-scope-cache").unwrap();
    let scope = CredentialScope {
        provider_instance: PROVIDER_MODULE_ID.to_owned(),
        account: account.clone(),
    };

    // 1. Resolve for deployment A path.
    let target_deploy_a = AzureBrokerTarget {
        allowed_origin: format!("http://{api_addr}"),
        allowed_path_prefixes: vec!["/openai/deployments/deploy-alpha/responses".to_owned()],
        allowed_methods: vec!["POST".to_owned()],
        account_affinity: account.clone(),
        max_redirect_policy: RedirectPolicy::DenyAll,
    };
    let lease_a = chain
        .resolve_and_register(&broker, &target_deploy_a)
        .await
        .unwrap();
    assert_eq!(lease_a.target_origin, format!("http://{api_addr}"));

    let snap = epochs.current();
    let resp_a = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: format!("http://{api_addr}/openai/deployments/deploy-alpha/responses"),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_a.secret_handle.clone()),
            credential_header: Some("api-key".to_owned()),
            credential_prefix: None,
            credential_scope: Some(scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        })
        .await
        .expect("deploy-alpha lease must work on deploy-alpha path");
    assert_eq!(resp_a.status, 200);

    // 2. Equivalent uncanonicalized origin (trailing slash + uppercase scheme) and lowercase method
    //    must normalize identically and hit the existing cache entry.
    let target_deploy_a_uncanonical = AzureBrokerTarget {
        allowed_origin: format!("HTTP://{api_addr}/"),
        allowed_path_prefixes: vec!["/openai/deployments/deploy-alpha/responses".to_owned()],
        allowed_methods: vec!["post".to_owned()],
        account_affinity: account.clone(),
        max_redirect_policy: RedirectPolicy::DenyAll,
    };
    let lease_a_cached = chain
        .resolve_and_register(&broker, &target_deploy_a_uncanonical)
        .await
        .unwrap();
    assert_eq!(lease_a_cached, lease_a);

    // 3. Different deployment path on the SAME origin and account must miss cache and register
    //    a fresh handle authorized for deploy-beta (avoiding CapabilityDenied).
    let target_deploy_b = AzureBrokerTarget {
        allowed_origin: format!("http://{api_addr}"),
        allowed_path_prefixes: vec!["/openai/deployments/deploy-beta/responses".to_owned()],
        allowed_methods: vec!["POST".to_owned()],
        account_affinity: account.clone(),
        max_redirect_policy: RedirectPolicy::DenyAll,
    };
    let lease_b = chain
        .resolve_and_register(&broker, &target_deploy_b)
        .await
        .unwrap();
    assert_ne!(lease_b.secret_handle, lease_a.secret_handle);

    let snap = epochs.current();
    let resp_b = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: format!("http://{api_addr}/openai/deployments/deploy-beta/responses"),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_b.secret_handle.clone()),
            credential_header: Some("api-key".to_owned()),
            credential_prefix: None,
            credential_scope: Some(scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        })
        .await
        .expect("deploy-beta lease must succeed on deploy-beta path");
    assert_eq!(resp_b.status, 200);

    // 4. Different allowed_methods on the SAME path must miss cache and authorize GET.
    let target_with_get = target_deploy_b
        .clone()
        .with_allowed_methods(vec!["POST".to_owned(), "GET".to_owned()]);
    let lease_get = chain
        .resolve_and_register(&broker, &target_with_get)
        .await
        .unwrap();
    assert_ne!(lease_get.secret_handle, lease_b.secret_handle);

    let snap = epochs.current();
    let resp_get = broker
        .execute_http(HttpBrokerRequest {
            method: "GET".to_owned(),
            url: format!("http://{api_addr}/openai/deployments/deploy-beta/responses"),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: Some(lease_get.secret_handle.clone()),
            credential_header: Some("api-key".to_owned()),
            credential_prefix: None,
            credential_scope: Some(scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        })
        .await
        .expect("updated methods lease must authorize GET");
    assert_eq!(resp_get.status, 200);

    // 5. Different max_redirect_policy on the SAME path & methods must miss cache and allow SameOriginOnly.
    let target_same_origin =
        target_with_get.with_max_redirect_policy(RedirectPolicy::SameOriginOnly);
    let lease_redirect = chain
        .resolve_and_register(&broker, &target_same_origin)
        .await
        .unwrap();
    assert_ne!(lease_redirect.secret_handle, lease_get.secret_handle);

    let snap = epochs.current();
    let resp_redir = broker
        .execute_http(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: format!("http://{api_addr}/openai/deployments/deploy-beta/responses"),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(lease_redirect.secret_handle.clone()),
            credential_header: Some("api-key".to_owned()),
            credential_prefix: None,
            credential_scope: Some(scope),
            redirect_policy: RedirectPolicy::SameOriginOnly,
            timeout_ms: 5_000,
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        })
        .await
        .expect("updated redirect policy lease must authorize SameOriginOnly");
    assert_eq!(resp_redir.status, 200);

    api_srv.await.unwrap();

    // 6. Uncanonicalized HTTPS origin without default port canonicalizes to `:443` and hits cache.
    let target_https_bare = AzureBrokerTarget {
        allowed_origin: "https://CONTOSO.OPENAI.AZURE.COM".to_owned(),
        allowed_path_prefixes: vec!["/openai/v1/responses".to_owned()],
        allowed_methods: vec!["POST".to_owned()],
        account_affinity: account.clone(),
        max_redirect_policy: RedirectPolicy::DenyAll,
    };
    let target_https_explicit = AzureBrokerTarget {
        allowed_origin: "https://contoso.openai.azure.com:443/".to_owned(),
        allowed_path_prefixes: vec!["/openai/v1/responses".to_owned()],
        allowed_methods: vec!["POST".to_owned()],
        account_affinity: account,
        max_redirect_policy: RedirectPolicy::DenyAll,
    };
    let lease_https_first = chain
        .resolve_and_register(&broker, &target_https_bare)
        .await
        .unwrap();
    assert_eq!(
        lease_https_first.target_origin,
        "https://contoso.openai.azure.com:443"
    );
    let lease_https_second = chain
        .resolve_and_register(&broker, &target_https_explicit)
        .await
        .unwrap();
    assert_eq!(lease_https_second, lease_https_first);
}

#[tokio::test]
async fn service_principal_scrubs_raw_and_percent_encoded_client_secret_from_errors() {
    let client_secret = "Az+Secret/With=Special&Chars 123!";
    let form_encoded_upper: String =
        url::form_urlencoded::byte_serialize(client_secret.as_bytes()).collect();
    let form_encoded_lower = form_encoded_upper
        .replace("%2B", "%2b")
        .replace("%2F", "%2f")
        .replace("%3D", "%3d");
    let percent_space_encoded = form_encoded_upper.replace('+', "%20");

    let entra_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let entra_addr = entra_listener.local_addr().unwrap();

    let echo_upper = form_encoded_upper.clone();
    let echo_lower = form_encoded_lower.clone();
    let echo_space = percent_space_encoded.clone();
    let echo_raw = client_secret.to_owned();

    let entra_srv = tokio::spawn(async move {
        // Response 1: 401 echoing form-encoded secret (upper & lower hex) + %20 space + raw form.
        let (mut stream1, _) = entra_listener.accept().await.unwrap();
        let _req1 = read_http_request(&mut stream1).await;
        let body1 = json!({
            "error": "invalid_client",
            "error_description": format!(
                "rejected form client_secret={echo_upper} lower={echo_lower} space={echo_space} raw={echo_raw}"
            )
        })
        .to_string();
        write_http_response(
            &mut stream1,
            "401 Unauthorized",
            "application/json",
            &[],
            body1.as_bytes(),
        )
        .await;

        // Response 2: non-JSON 500 echoing raw form body containing percent-encoded secret.
        let (mut stream2, _) = entra_listener.accept().await.unwrap();
        let _req2 = read_http_request(&mut stream2).await;
        let body2 = format!("upstream echoed client_secret={echo_upper}&scope=x");
        write_http_response(
            &mut stream2,
            "500 Internal Server Error",
            "text/plain",
            &[],
            body2.as_bytes(),
        )
        .await;
    });

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap();
    let target = AzureBrokerTarget::from_config(&AzureOpenAiResponsesConfig::from_resource(
        "contoso-scrub",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-scrub").unwrap(),
        SecretHandleId::new("placeholder").unwrap(),
    ))
    .unwrap();
    let env = Arc::new(
        MapEnvSource::new()
            .with_var(ENV_AZURE_TENANT_ID, "tenant-scrub")
            .with_var(ENV_AZURE_CLIENT_ID, "client-scrub")
            .with_var(ENV_AZURE_CLIENT_SECRET, client_secret),
    );
    let chain = AzureAuthChain::new(
        AzureAuthChainConfig::new().with_entra_authority_url(format!("http://{entra_addr}")),
    )
    .unwrap()
    .with_env_source(env);

    for expected_status in ["HTTP 401", "HTTP 500"] {
        let err = chain
            .resolve_and_register(&broker, &target)
            .await
            .unwrap_err();
        assert!(err.is_auth_error(), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains(expected_status), "{msg}");
        for forbidden in [
            client_secret,
            form_encoded_upper.as_str(),
            form_encoded_lower.as_str(),
            percent_space_encoded.as_str(),
        ] {
            assert!(
                !msg.contains(forbidden),
                "client secret representation `{forbidden}` leaked into error: {msg}"
            );
        }
    }

    entra_srv.await.unwrap();
}

#[test]
fn entra_imds_and_azure_urls_reject_backslashes_control_chars_slashless_schemes_and_encoded_traversal()
 {
    let affinity = ProviderAccountAffinity::new("acct-url-sec").unwrap();
    let handle = SecretHandleId::new("azure-url-sec-key").unwrap();
    let base_resource_cfg = AzureOpenAiResponsesConfig::from_resource(
        "contoso-sec",
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    );

    // Endpoint base URL and compact override bypass vectors must all fail closed.
    for bad_endpoint in [
        "https://res.openai.azure.com\\openai\\v1\\..\\admin/responses",
        "https://res.openai.azure.com/openai/v1/.\t./admin/responses",
        "https://res.openai.azure.com/openai/v1/responses\r\n",
        "\thttps://res.openai.azure.com/openai/v1/responses",
        "https:res.openai.azure.com/openai/v1/../admin/responses",
        "https:\\\\res.openai.azure.com/openai/v1/../admin/responses",
        "https:///res.openai.azure.com/openai/v1/../admin/responses",
        "https://res.openai.azure.com/openai/v1/./responses",
        "https://res.openai.azure.com/openai/%2e%2e/responses",
        "https://res.openai.azure.com/openai/%2f/responses",
        "https://res.openai.azure.com/openai/%5c/responses",
    ] {
        let cfg = AzureOpenAiResponsesConfig::from_base_url(
            bad_endpoint,
            "gpt-5.4",
            affinity.clone(),
            handle.clone(),
        );
        assert!(
            matches!(cfg.resolve_endpoint(), Err(AzureError::InvalidConfig(_))),
            "resolve_endpoint must reject `{bad_endpoint:?}`"
        );
        assert!(
            matches!(
                resolve_azure_compact_endpoint(&base_resource_cfg, Some(bad_endpoint)),
                Err(AzureError::InvalidConfig(_))
            ),
            "resolve_azure_compact_endpoint must reject `{bad_endpoint:?}`"
        );
    }

    // Entra ID authority URL validation must reject raw & post-parse traversal, backslashes,
    // control characters, slashless schemes, userinfo, and fragments.
    for bad_entra in [
        "https://login.microsoftonline.com\\foo\\%2e%2e\\bar",
        "https:login.microsoftonline.com/tenant/../admin",
        "https:\\\\login.microsoftonline.com/tenant",
        "https:///login.microsoftonline.com/tenant",
        "https://login.microsoftonline.com/.\t./admin",
        "https://login.microsoftonline.com/tenant\r\n",
        "https://login.microsoftonline.com/tenant/%2e%2e/bar",
        "https://login.microsoftonline.com/tenant/%2f/bar",
        "https://login.microsoftonline.com/tenant/%5c/bar",
        "https://user:pass@login.microsoftonline.com",
        "https://login.microsoftonline.com#frag",
    ] {
        let err = AzureAuthChainConfig::new()
            .with_entra_authority_url(bad_entra)
            .validate()
            .unwrap_err();
        assert!(
            err.is_auth_error(),
            "Entra URL `{bad_entra:?}` must fail with AzureError::Auth, got {err:?}"
        );
    }

    // IMDS endpoint URL validation must reject raw & post-parse traversal, backslashes,
    // control characters, slashless schemes, userinfo, and fragments.
    for bad_imds in [
        "http:169.254.169.254/metadata/%2e%2e/instance",
        "http://169.254.169.254\\metadata\\..\\instance",
        "http:\\\\169.254.169.254/metadata/identity/oauth2/token",
        "http:///169.254.169.254/metadata/identity/oauth2/token",
        "http://169.254.169.254/metadata/.\t./instance",
        "http://169.254.169.254/metadata/identity/oauth2/token\r\n",
        "http://169.254.169.254/metadata/%2e%2e/instance",
        "http://169.254.169.254/metadata/%2f/instance",
        "http://169.254.169.254/metadata/%5c/instance",
        "http://user:pass@169.254.169.254/metadata/identity/oauth2/token",
        "http://169.254.169.254/metadata/identity/oauth2/token#frag",
    ] {
        let err = AzureAuthChainConfig::new()
            .with_imds_endpoint_url(bad_imds)
            .validate()
            .unwrap_err();
        assert!(
            err.is_auth_error(),
            "IMDS URL `{bad_imds:?}` must fail with AzureError::Auth, got {err:?}"
        );
    }
}

#[tokio::test]
async fn auth_chain_lease_cache_re_registers_on_broker_switch_and_external_revocation() {
    let api_key_secret = "az-broker-liveness-key-777766665555";
    let api_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_addr = api_listener.local_addr().unwrap();

    let api_srv = tokio::spawn(async move {
        for _ in 0..4 {
            let (mut stream, _) = api_listener.accept().await.unwrap();
            let req = read_http_request(&mut stream).await;
            assert_eq!(
                req.headers.get("api-key").map(String::as_str),
                Some(api_key_secret)
            );
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                br#"{"ok":true}"#,
            )
            .await;
        }
    });

    let env = Arc::new(MapEnvSource::new().with_var(ENV_AZURE_OPENAI_API_KEY, api_key_secret));
    let chain = AzureAuthChain::with_defaults()
        .unwrap()
        .with_env_source(env)
        .with_clock(Arc::new(FixedClock::new(SystemClock.now_unix_ms())));

    // Both brokers share the same initial LiveEpochFence so broker-instance binding alone must
    // distinguish them when the target is identical.
    let shared_epochs = LiveEpochFence::initial();
    let broker_a = ScopedHttpCredentialBroker::new(shared_epochs.clone()).unwrap();
    let broker_b = ScopedHttpCredentialBroker::new(shared_epochs.clone()).unwrap();

    let account = ProviderAccountAffinity::new("acct-broker-liveness").unwrap();
    let scope = CredentialScope {
        provider_instance: PROVIDER_MODULE_ID.to_owned(),
        account: account.clone(),
    };
    let target = AzureBrokerTarget {
        allowed_origin: format!("http://{api_addr}"),
        allowed_path_prefixes: vec!["/openai/v1/responses".to_owned()],
        allowed_methods: vec!["POST".to_owned()],
        account_affinity: account,
        max_redirect_policy: RedirectPolicy::DenyAll,
    };

    let make_req = |handle: SecretHandleId, epochs: &LiveEpochFence| {
        let snap = epochs.current();
        HttpBrokerRequest {
            method: "POST".to_owned(),
            url: format!("http://{api_addr}/openai/v1/responses"),
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            secret_handle: Some(handle),
            credential_header: Some("api-key".to_owned()),
            credential_prefix: None,
            credential_scope: Some(scope.clone()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        }
    };

    // 1. Resolve on broker_a and verify warm cache hit on broker_a.
    let first_broker_lease = chain
        .resolve_and_register(&broker_a, &target)
        .await
        .unwrap();
    let first_broker_cached = chain
        .resolve_and_register(&broker_a, &target)
        .await
        .unwrap();
    assert_eq!(first_broker_cached, first_broker_lease);
    let first_response = broker_a
        .execute_http(make_req(
            first_broker_lease.secret_handle.clone(),
            &shared_epochs,
        ))
        .await
        .expect("first_broker_lease must work on broker_a");
    assert_eq!(first_response.status, 200);

    // 2. Switching to broker_b with the exact same target MUST miss cache and register in broker_b.
    let second_broker_initial = chain
        .resolve_and_register(&broker_b, &target)
        .await
        .unwrap();
    assert_ne!(
        second_broker_initial.secret_handle,
        first_broker_lease.secret_handle
    );
    let second_initial_response = broker_b
        .execute_http(make_req(
            second_broker_initial.secret_handle.clone(),
            &shared_epochs,
        ))
        .await
        .expect("second_broker_initial must be registered and authorized on broker_b");
    assert_eq!(second_initial_response.status, 200);

    // 3. External revocation on broker_b invalidates the cache and triggers clean re-registration.
    assert!(broker_b.revoke_secret(&second_broker_initial.secret_handle));
    let revoked_err = broker_b
        .execute_http(make_req(
            second_broker_initial.secret_handle.clone(),
            &shared_epochs,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(revoked_err, SdkError::CapabilityDenied(_)),
        "revoked handle must be denied: {revoked_err:?}"
    );

    let re_registered_lease = chain
        .resolve_and_register(&broker_b, &target)
        .await
        .unwrap();
    assert_ne!(
        re_registered_lease.secret_handle,
        second_broker_initial.secret_handle
    );
    let re_registered_response = broker_b
        .execute_http(make_req(
            re_registered_lease.secret_handle.clone(),
            &shared_epochs,
        ))
        .await
        .expect("re_registered_lease must authorize on broker_b");
    assert_eq!(re_registered_response.status, 200);

    // 4. Subsequent resolution on broker_b hits cache again (self-rotation captured live epoch).
    let re_registered_cached = chain
        .resolve_and_register(&broker_b, &target)
        .await
        .unwrap();
    assert_eq!(re_registered_cached, re_registered_lease);

    // 5. Force-refresh on broker_b revokes old handle, captures post-revoke epoch, and keeps warm hit.
    let refreshed_lease = chain.force_refresh(&broker_b, &target).await.unwrap();
    assert_ne!(
        refreshed_lease.secret_handle,
        re_registered_lease.secret_handle
    );
    let refreshed_cached = chain
        .resolve_and_register(&broker_b, &target)
        .await
        .unwrap();
    assert_eq!(refreshed_cached, refreshed_lease);
    let refreshed_response = broker_b
        .execute_http(make_req(
            refreshed_lease.secret_handle.clone(),
            &shared_epochs,
        ))
        .await
        .expect("force-refreshed lease must authorize on broker_b");
    assert_eq!(refreshed_response.status, 200);

    api_srv.await.unwrap();
}
