//! Comprehensive integration & security test suite for `oms-provider-azure`
//! (RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    CapabilitySpec, ConnectionEpoch, ContentBlock, ContentDigest, ContractSlot, DeliveryState,
    EffectLifecycleState, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt,
    LogicalCallId, MessageRole, ModuleManifest, ModuleTransport, MountMode, NetworkProtocol,
    PromptCacheRoutingKey, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderItemId, ProviderRequestPlan, ProviderTurnResult, RedirectPolicy,
    ReplayAttachment, ReplayMode, RunId, SchedulingClass, SecretHandleId, SessionId,
    SpeculationClass, TokenUsage, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolOutput,
    ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_azure::{
    AzureAuthKind, AzureError, AzureOpenAiResponsesConfig, AzureOpenAiResponsesProvider,
    AzureReasoningEffort, AzureReasoningSummary, AzureServiceTier, EncodeOptions, FallbackReason,
    FixedClock, InMemoryContributionResolver, LogicalCallIdAllocator, MalformedCorrelationKind,
    PROVIDER_ID, PROVIDER_MODULE_ID, ParseContext, RequestReplayStrategy, RetryPolicy,
    encode_azure_responses_request, encode_azure_responses_request_with_options, is_sse_response,
    parse_azure_deployment_name_map, parse_responses_body, parse_responses_chunks,
    parse_responses_stream, resolve_azure_endpoint, resolve_deployment_name,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Pure-Tokio Local HTTP/1.1 Mock Server Utilities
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
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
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
) -> (
    SecretHandleId,
    BrokerSecretEntry,
    Arc<ScopedHttpCredentialBroker>,
) {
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
    broker
        .register_secret(entry.clone())
        .expect("register secret");

    (handle, entry, Arc::new(broker))
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a UTF-8 file through the brokered workspace handle".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_200_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("azure-cache-route").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-azure-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("azure-plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// TEST 1: Deployment Map + Endpoint Resolution + R19 `?api-key=` Rejection
// ============================================================================

#[test]
fn test_1_deployment_map_endpoint_builder_and_r19_api_key_query_rejection() {
    // 1. Deployment map parsing matches upstream `parseAzureDeploymentNameMap`.
    let parsed_map = parse_azure_deployment_name_map(
        " gpt-5.4 = prod-gpt54-eastus , o3-mini=dep-o3, , malformed_no_eq , =missing_key , missing_val= , extra=eq=bad , gpt-4.1 = dep-41 ",
    );
    assert_eq!(parsed_map.len(), 3);
    assert_eq!(
        parsed_map.get("gpt-5.4").map(String::as_str),
        Some("prod-gpt54-eastus")
    );
    assert_eq!(
        parsed_map.get("o3-mini").map(String::as_str),
        Some("dep-o3")
    );
    assert_eq!(
        parsed_map.get("gpt-4.1").map(String::as_str),
        Some("dep-41")
    );

    let affinity = ProviderAccountAffinity::new("acct-azure-ent").unwrap();
    let handle = SecretHandleId::new("azure-openai-api-key").unwrap();

    // 2. Resource-based v1 Responses endpoint (no query param).
    let cfg_v1 = AzureOpenAiResponsesConfig::from_resource(
        "contoso-ai-prod",
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    )
    .with_deployment_name_map(parsed_map.clone());
    let url_v1 = resolve_azure_endpoint(&cfg_v1).unwrap();
    assert_eq!(
        url_v1.as_str(),
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses"
    );
    assert_eq!(
        resolve_deployment_name(&cfg_v1, "gpt-5.4"),
        "prod-gpt54-eastus"
    );
    assert_eq!(
        resolve_deployment_name(&cfg_v1, "unmapped-model"),
        "unmapped-model"
    );

    // Explicit deployment override wins over map.
    let cfg_override = cfg_v1.clone().with_deployment_name("explicit-dep-override");
    assert_eq!(
        resolve_deployment_name(&cfg_override, "gpt-5.4"),
        "explicit-dep-override"
    );

    // 3. Legacy `?api-version=` query parameter support on both resource & explicit base URL.
    let cfg_legacy = cfg_v1.clone().with_api_version("2025-04-01-preview");
    let url_legacy = resolve_azure_endpoint(&cfg_legacy).unwrap();
    assert_eq!(
        url_legacy.as_str(),
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?api-version=2025-04-01-preview"
    );

    let cfg_base_norm = AzureOpenAiResponsesConfig::from_base_url(
        "https://contoso-ai-prod.openai.azure.com/openai/",
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    )
    .with_api_version("2025-03-01-preview");
    assert_eq!(
        resolve_azure_endpoint(&cfg_base_norm).unwrap().as_str(),
        "https://contoso-ai-prod.openai.azure.com/openai/responses?api-version=2025-03-01-preview"
    );

    let cfg_root_host = AzureOpenAiResponsesConfig::from_base_url(
        "https://contoso-ai-prod.openai.azure.com",
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    );
    assert_eq!(
        resolve_azure_endpoint(&cfg_root_host).unwrap().as_str(),
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses"
    );

    // 4. RFC-0001 R19 fail-closed rejections: embedded `?api-key=`, `?key=`, userinfo, traversal.
    for bad_url in [
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?api-key=secret123",
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?api-version=v1&API-KEY=secret123",
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?api_key=secret123",
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?key=secret123",
        "https://contoso-ai-prod.openai.azure.com/openai/v1/responses?access_token=bearer123",
        "https://user:pass@contoso-ai-prod.openai.azure.com/openai/v1/responses",
        "https://contoso-ai-prod.openai.azure.com/openai/../admin/responses",
        "https://contoso-ai-prod.openai.azure.com/openai/%2e%2e/responses",
        "ftp://contoso-ai-prod.openai.azure.com/openai/v1/responses",
    ] {
        let bad_cfg = AzureOpenAiResponsesConfig::from_base_url(
            bad_url,
            "gpt-5.4",
            affinity.clone(),
            handle.clone(),
        );
        let err = resolve_azure_endpoint(&bad_cfg).unwrap_err();
        assert!(
            matches!(err, AzureError::InvalidConfig(_)),
            "expected InvalidConfig for `{bad_url}`, got {err:?}"
        );
    }

    // Reject malformed resource names (host/path injection).
    for bad_res in [
        "",
        "-leading",
        "trailing-",
        "evil.com/path",
        "foo?api-key=x",
    ] {
        let bad_cfg = AzureOpenAiResponsesConfig::from_resource(
            bad_res,
            "gpt-5.4",
            affinity.clone(),
            handle.clone(),
        );
        assert!(matches!(
            resolve_azure_endpoint(&bad_cfg),
            Err(AzureError::InvalidConfig(_))
        ));
    }

    // Reject AllowListedOrigins redirect policy per B5.
    let bad_redirect = cfg_v1.with_redirect_policy(RedirectPolicy::AllowListedOrigins {
        origins: vec!["https://other.example.com".to_owned()],
    });
    assert!(matches!(
        bad_redirect.validate(),
        Err(AzureError::InvalidConfig(_))
    ));
}

// ============================================================================
// TEST 2: Live Tokio HTTP Server Testing `ApiKeyHeader` AND `EntraBearer`
//         Over Multi-Turn Streaming Text + Reasoning + Tool Calls
// ============================================================================

#[tokio::test]
async fn test_2_live_http_api_key_and_entra_bearer_multiturn_streaming() {
    let api_key_secret = "az-live-secret-key-9876543210-alpha";
    let entra_secret = "eyJhbGciOiJSUzI1NiIsImVudHJhIjoidG9rZW4ifQ.live-bearer-payload";

    let sse_turn1 = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"az_resp_t1\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.reasoning_summary_text.delta\n",
        "data: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"delta\":\"Planning file inspection.\"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_az_1\",\"output_index\":1,\"delta\":\"Reading Cargo.toml now.\"}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_az_1\",\"type\":\"function_call\",\"call_id\":\"call_az_001\",\"name\":\"read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_az_1\",\"output_index\":2,\"delta\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_az_1\",\"output_index\":2,\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"az_resp_t1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":120,\"output_tokens\":35,\"input_tokens_details\":{\"cached_tokens\":32},\"output_tokens_details\":{\"reasoning_tokens\":14}}}}\n\n",
        "data: [DONE]\n\n"
    );

    let sse_turn2 = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"az_resp_t2\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_az_2\",\"output_index\":0,\"delta\":\"Cargo.toml verified cleanly.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"az_resp_t2\",\"status\":\"completed\",\"usage\":{\"input_tokens\":160,\"output_tokens\":12}}}\n\n",
        "data: [DONE]\n\n"
    );

    // Run identical multi-turn exchange for BOTH auth kinds: ApiKeyHeader and EntraBearer!
    for (auth_kind, handle_name, secret_val) in [
        (
            AzureAuthKind::ApiKeyHeader,
            "azure-api-key-handle",
            api_key_secret,
        ),
        (
            AzureAuthKind::EntraBearer,
            "azure-entra-handle",
            entra_secret,
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
        let captured_srv = captured.clone();

        let server = tokio::spawn(async move {
            for body_str in [sse_turn1, sse_turn2] {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let req = read_http_request(&mut stream).await;
                captured_srv.lock().unwrap().push(req);
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "text/event-stream; charset=utf-8",
                    &[],
                    body_str.as_bytes(),
                )
                .await;
            }
        });

        let base_url = format!("http://{addr}/openai/v1");
        let resolved_url = format!("http://{addr}/openai/v1/responses");
        let (handle, _entry, broker) = build_scoped_broker(&resolved_url, handle_name, secret_val);

        let config = AzureOpenAiResponsesConfig::from_base_url(
            &base_url,
            "gpt-5.4",
            ProviderAccountAffinity::new("acct-azure-live").unwrap(),
            handle,
        )
        .with_auth_kind(auth_kind)
        .with_api_version("v1")
        .with_deployment_name_map_str("gpt-5.4=prod-gpt54-deployment")
        .with_reasoning_effort(AzureReasoningEffort::XHigh)
        .with_reasoning_summary(AzureReasoningSummary::Concise)
        .with_service_tier(AzureServiceTier::Priority)
        .with_instructions_override("Follow strict enterprise security rules.");

        let mut contrib_resolver = InMemoryContributionResolver::new();
        let contrib_ref = BlobRef::new(
            "blob:sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )
        .unwrap();
        contrib_resolver.insert(contrib_ref.clone(), "Frozen org compliance policy.");

        let clock = Arc::new(FixedClock::new(1_700_200_100_000));
        let provider = AzureOpenAiResponsesProvider::new(config, broker)
            .unwrap()
            .with_clock(clock)
            .with_contribution_resolver(Arc::new(contrib_resolver));

        assert_eq!(provider.provider_id(), PROVIDER_ID);
        assert_eq!(provider.provider_id(), "azure-openai-responses");

        // Turn 1: User prompt + frozen PromptContribution
        let mut plan1 = mk_plan(
            1,
            "gpt-5.4",
            vec![mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Inspect Cargo.toml".to_owned(),
                }],
            )],
            vec![sample_read_file_tool()],
        );
        plan1.rendered_contributions.push(InjectionReceipt {
            injection_id: "inj-policy-1".to_owned(),
            module_digest: oms_contracts::ArtifactDigest::sha256_of(b"mod"),
            config_digest: ContentDigest::sha256_of(b"cfg"),
            renderer_version: semver::Version::new(0, 1, 0),
            placement: PromptRegion::SystemInstructions,
            ordering_key: "01-policy".to_owned(),
            rendered_content_ref: contrib_ref,
            rendered_content_digest: ContentDigest::sha256_of(b"Frozen org compliance policy."),
            visibility_scope: oms_contracts::ExecutionContextScope::UserGlobal,
            delivery_state: DeliveryState::Frozen,
            delivered_at_unix_ms: None,
        });

        let (tx1, rx1) = mpsc::channel(64);
        let res1 = provider.stream_turn(plan1.clone(), tx1).await.unwrap();
        let events1 = drain_events(rx1).await;

        assert_eq!(res1.response_id.as_deref(), Some("az_resp_t1"));
        assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
        assert_eq!(res1.usage.input_tokens, 120);
        assert_eq!(res1.usage.output_tokens, 35);
        assert_eq!(res1.usage.cached_input_tokens, 32);
        assert_eq!(res1.usage.reasoning_tokens, 14);
        assert_eq!(res1.tool_calls.len(), 1);
        assert_eq!(res1.tool_calls[0].logical_call_id, LogicalCallId::new(1));
        assert_eq!(
            res1.tool_calls[0].provider_call_id,
            Some(ProviderCallId::new("call_az_001").unwrap())
        );
        assert_eq!(
            res1.tool_calls[0].provider_item_id,
            Some(ProviderItemId::new("fc_az_1").unwrap())
        );
        assert!(events1.iter().any(|event| matches!(
            event,
            ProviderEvent::ReasoningDelta { delta } if delta == "Planning file inspection."
        )));

        // Turn 2: Continuation with `previous_response_id` + tool result delta!
        let mut plan2 = mk_plan(
            2,
            "gpt-5.4",
            vec![
                plan1.messages[0].clone(),
                mk_msg(
                    2,
                    Some(1),
                    1,
                    MessageRole::Assistant,
                    res1.assistant_content,
                ),
                mk_msg(
                    3,
                    Some(2),
                    1,
                    MessageRole::Tool,
                    vec![ContentBlock::ToolResult(ToolResultBlock {
                        logical_call_id: res1.tool_calls[0].logical_call_id,
                        provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
                        provider_item_id: res1.tool_calls[0].provider_item_id.clone(),
                        tool_name: "read_file".to_owned(),
                        outcome: ToolOutcome::Completed {
                            output: ToolOutput {
                                content_blocks: vec![ContentBlock::Text {
                                    text: "[package]\nname = \"oms-provider-azure\"".to_owned(),
                                }],
                                details_json: Value::Null,
                                is_error: false,
                                artifacts: Vec::new(),
                            },
                        },
                    })],
                ),
            ],
            vec![sample_read_file_tool()],
        );
        plan2.rendered_contributions = plan1.rendered_contributions.clone();
        plan2.continuation = res1.continuation.clone();
        plan2.replay_attachments = res1.replay_attachments.clone();

        let (tx2, rx2) = mpsc::channel(64);
        let res2 = provider.stream_turn(plan2, tx2).await.unwrap();
        let _events2 = drain_events(rx2).await;
        assert_eq!(res2.response_id.as_deref(), Some("az_resp_t2"));
        assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);

        server.await.expect("server join");

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);

        // Verify exact transport-boundary credential injection per AzureAuthKind!
        for req in reqs.iter() {
            assert!(
                req.request_line
                    .starts_with("POST /openai/v1/responses?api-version=v1 HTTP/1.1"),
                "unexpected request line: {}",
                req.request_line
            );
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

        // Verify Turn 1 body: deployment name routing, reasoning effort, service_tier, frozen contribution.
        let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(body1["model"], "prod-gpt54-deployment");
        assert_eq!(body1["reasoning"]["effort"], "xhigh");
        assert_eq!(body1["reasoning"]["summary"], "concise");
        assert_eq!(body1["service_tier"], "priority");
        assert!(
            body1["instructions"]
                .as_str()
                .unwrap()
                .contains("Frozen org compliance policy.")
        );
        assert!(body1.get("previous_response_id").is_none());

        // Verify Turn 2 body used valid continuation (`previous_response_id` + delta function_call_output only).
        let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(body2["previous_response_id"], "az_resp_t1");
        let input2 = body2["input"].as_array().unwrap();
        assert_eq!(input2.len(), 1);
        assert_eq!(input2[0]["type"], "function_call_output");
        assert_eq!(input2[0]["call_id"], "call_az_001");
    }
}

// ============================================================================
// TEST 3: Scenario 12 Continuation Expiration (`404` / `previous_response_not_found`)
//         AND Local Expiry / Projection Digest Mismatch Clean Fallback
// ============================================================================

#[tokio::test]
async fn test_3_scenario_12_continuation_404_and_local_expiry_clean_fallback() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let sse_turn1 = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"az_resp_ephemeral_01\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_01\",\"type\":\"reasoning\",\"summary\":[{\"text\":\"Private thought\"}],\"encrypted_content\":\"ENC_OPAQUE_BLOB\"}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_01\",\"type\":\"function_call\",\"call_id\":\"call_s12_01\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"az_resp_ephemeral_01\",\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"output_tokens\":20}}}\n\n",
        "data: [DONE]\n\n"
    );

    let err_404 = json!({
        "error": {
            "code": "previous_response_not_found",
            "message": "Previous response az_resp_ephemeral_01 not found or expired"
        }
    });

    let sse_turn2_fallback_ok = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"az_resp_fallback_02\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_fb\",\"output_index\":0,\"delta\":\"Recovered seamlessly via canonical full history!\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"az_resp_fallback_02\",\"status\":\"completed\",\"usage\":{\"input_tokens\":140,\"output_tokens\":15}}}\n\n",
        "data: [DONE]\n\n"
    );

    let server = tokio::spawn(async move {
        // Request 1: Turn 1 succeeds and issues `az_resp_ephemeral_01`.
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let req1 = read_http_request(&mut s1).await;
        captured_srv.lock().unwrap().push(req1);
        write_http_response(
            &mut s1,
            "200 OK",
            "text/event-stream",
            &[],
            sse_turn1.as_bytes(),
        )
        .await;

        // Request 2: Turn 2 continuation attempt -> Azure returns 404 previous_response_not_found!
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let req2 = read_http_request(&mut s2).await;
        captured_srv.lock().unwrap().push(req2);
        let err_bytes = serde_json::to_vec(&err_404).unwrap();
        write_http_response(
            &mut s2,
            "404 Not Found",
            "application/json",
            &[],
            &err_bytes,
        )
        .await;

        // Request 3: Turn 2 clean fallback retry (no previous_response_id, full canonical history).
        let (mut s3, _) = listener.accept().await.expect("accept 3");
        let req3 = read_http_request(&mut s3).await;
        captured_srv.lock().unwrap().push(req3);
        write_http_response(
            &mut s3,
            "200 OK",
            "text/event-stream",
            &[],
            sse_turn2_fallback_ok.as_bytes(),
        )
        .await;
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, _entry, broker) = build_scoped_broker(&resolved_url, "az-s12-key", "secret-s12");

    let config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-s12").unwrap(),
        handle,
    )
    .with_continuation_ttl_ms(Some(60_000));

    let clock = Arc::new(FixedClock::new(1_700_300_000_000));
    let provider = AzureOpenAiResponsesProvider::new(config.clone(), broker)
        .unwrap()
        .with_clock(clock.clone());

    let plan1 = mk_plan(
        1,
        "gpt-5.4",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Read README.md".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    let (tx1, _rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan1.clone(), tx1).await.unwrap();
    assert!(res1.continuation.is_some());

    let mut plan2 = mk_plan(
        2,
        "gpt-5.4",
        vec![
            plan1.messages[0].clone(),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                res1.assistant_content,
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res1.tool_calls[0].logical_call_id,
                    provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
                    provider_item_id: res1.tool_calls[0].provider_item_id.clone(),
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "# OMS Azure Provider".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
        vec![sample_read_file_tool()],
    );
    plan2.continuation = res1.continuation.clone();
    plan2.replay_attachments = res1.replay_attachments.clone();

    let (tx2, rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn(plan2.clone(), tx2).await.unwrap();
    let events2 = drain_events(rx2).await;

    assert_eq!(res2.response_id.as_deref(), Some("az_resp_fallback_02"));
    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);
    assert!(events2.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta.contains("canonical full history")
    )));

    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(
        reqs.len(),
        3,
        "expected turn1 + 404 continuation + fallback retry"
    );

    // Attempt 2 carried `previous_response_id` + delta only.
    let attempt_cont: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(attempt_cont["previous_response_id"], "az_resp_ephemeral_01");
    assert_eq!(attempt_cont["input"].as_array().unwrap().len(), 1);

    // Attempt 3 cleanly dropped `previous_response_id` and sent exact full canonical history
    // (1 user message + 1 encrypted reasoning item + 1 function_call + 1 function_call_output
    // = 4 items, ZERO duplicates). The reasoning is only in its own item, never in a message.
    let attempt_fallback: Value = serde_json::from_slice(&reqs[2].body).unwrap();
    assert!(attempt_fallback.get("previous_response_id").is_none());
    let fb_input = attempt_fallback["input"].as_array().unwrap();
    assert_eq!(fb_input.len(), 4);
    assert_eq!(fb_input[0]["type"], "message");
    assert_eq!(fb_input[0]["role"], "user");
    assert_eq!(fb_input[2]["type"], "function_call");
    assert_eq!(fb_input[2]["call_id"], "call_s12_01");
    assert_eq!(fb_input[3]["type"], "function_call_output");
    assert_eq!(fb_input[3]["call_id"], "call_s12_01");

    let reasoning_item = r#"{"id":"rs_01","type":"reasoning","summary":[{"text":"Private thought"}],"encrypted_content":"ENC_OPAQUE_BLOB"}"#;
    let fb_body = String::from_utf8(reqs[2].body.clone()).unwrap();
    assert_eq!(fb_body.matches(reasoning_item).count(), 1);
    assert_eq!(fb_body.matches("ENC_OPAQUE_BLOB").count(), 1);
    assert_eq!(fb_body.matches("Private thought").count(), 1);

    // Also verify pre-flight Scenario 12 fallback when TTL expires OR projection_digest mismatches!
    let encoded_expired =
        encode_azure_responses_request(&config, &plan2, 1_700_300_060_000).unwrap();
    assert_eq!(
        encoded_expired.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::Expired
        }
    );
    assert!(encoded_expired.body.get("previous_response_id").is_none());

    let mut cfg_changed_tier = config.clone().with_service_tier(AzureServiceTier::Flex);
    cfg_changed_tier.continuation_ttl_ms = Some(60_000);
    let encoded_mismatch = encode_azure_responses_request_with_options(
        &cfg_changed_tier,
        &plan2,
        &EncodeOptions::new(1_700_300_005_000),
    )
    .unwrap();
    assert_eq!(
        encoded_mismatch.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::ProjectionDigestMismatch
        }
    );
    assert!(encoded_mismatch.body.get("previous_response_id").is_none());
}

// ============================================================================
// TEST 4: B4 Duplicate & Missing Native `call_id` Rejected Fail-Closed
// ============================================================================

#[tokio::test]
async fn test_4_b4_duplicate_and_missing_native_call_id_rejected_fail_closed() {
    let cfg = AzureOpenAiResponsesConfig::from_resource(
        "contoso-b4",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-b4").unwrap(),
        SecretHandleId::new("az-b4-handle").unwrap(),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"b4-plan"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_400_000_000,
        continuation_ttl_ms: Some(60_000),
    };

    // Case A: Duplicate native `call_id` across two host function calls in the same batch.
    let sse_duplicate = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_dup\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_a\",\"type\":\"function_call\",\"call_id\":\"call_COLLISION\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_b\",\"type\":\"function_call\",\"call_id\":\"call_COLLISION\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_dup\",\"status\":\"completed\"}}\n\n"
    );

    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = parse_responses_chunks(
        [sse_duplicate.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx_dup,
    )
    .await
    .unwrap_err();
    drop(tx_dup);
    let events_dup = drain_events(rx_dup).await;

    assert!(err_dup.is_malformed_native_correlation());
    match err_dup {
        AzureError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(
                logical_call_ids,
                vec![LogicalCallId::new(1), LogicalCallId::new(2)]
            );
            assert_eq!(native_call_id.as_deref(), Some("call_COLLISION"));
        }
        other => panic!("expected MalformedNativeCorrelation, got {other:?}"),
    }
    assert!(!events_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case B: Missing / whitespace native `call_id` rejected fail-closed without fabricating IDs.
    let sse_missing = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_missing\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_missing\",\"type\":\"function_call\",\"call_id\":\"   \",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_missing\",\"status\":\"completed\"}}\n\n"
    );

    let (tx_miss, rx_miss) = mpsc::channel(32);
    let err_miss = parse_responses_chunks(
        [sse_missing.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx_miss,
    )
    .await
    .unwrap_err();
    drop(tx_miss);
    let events_miss = drain_events(rx_miss).await;

    assert!(matches!(
        err_miss,
        AzureError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            ..
        }
    ));
    assert!(!events_miss.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case C: `response.failed` SSE event surfaces typed `ProviderResponseFailed`.
    let sse_failed = concat!(
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_fail\",\"status\":\"failed\",\"error\":{\"code\":\"content_filter\",\"message\":\"Azure policy blocked response\"}}}\n\n"
    );
    let (tx_fail, _rx_fail) = mpsc::channel(8);
    let err_fail = parse_responses_chunks(
        [sse_failed.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx_fail,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_fail,
        AzureError::ProviderResponseFailed {
            code: Some(ref found),
            ..
        } if found == "content_filter"
    ));
}

// ============================================================================
// TEST 5: B5 HTTP 302 Cross-Origin Redirect Rejected Fail-Closed With Zero
//         Leaked Credentials (`Debug` Redacted!)
// ============================================================================

#[tokio::test]
async fn test_5_b5_http_302_cross_origin_redirect_rejected_zero_leaked_credentials() {
    let secret_literal = "az-ultra-sensitive-secret-DO-NOT-LEAK-777";

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_contacted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let evil_flag = evil_contacted.clone();

    let evil_server = tokio::spawn(async move {
        if let Ok(Ok(_)) = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            evil_listener.accept(),
        )
        .await
        {
            evil_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });

    let redirect_target = format!("http://{evil_addr}/steal-credentials");
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", &redirect_target)],
            b"Redirecting to another origin",
        )
        .await;
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, secret_entry, broker) =
        build_scoped_broker(&resolved_url, "azure-b5-secret", secret_literal);

    let config = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-b5").unwrap(),
        handle,
    );
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = AzureOpenAiResponsesProvider::new(config.clone(), broker.clone()).unwrap();

    // Verify Debug representations NEVER leak raw secret bytes.
    let cfg_debug = format!("{config:?}");
    let prov_debug = format!("{provider:?}");
    let entry_debug = format!("{secret_entry:?}");
    let broker_debug = format!("{broker:?}");
    assert!(!cfg_debug.contains(secret_literal));
    assert!(!prov_debug.contains(secret_literal));
    assert!(!entry_debug.contains(secret_literal));
    assert!(entry_debug.contains("<REDACTED>"));
    assert!(!broker_debug.contains(secret_literal));

    let plan = mk_plan(
        1,
        "gpt-5.4",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Hello Azure".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, _rx) = mpsc::channel(16);
    let err = provider.stream_turn_typed(plan, tx).await.unwrap_err();
    match &err {
        AzureError::Broker(SdkError::CapabilityDenied(msg)) => {
            assert!(msg.contains("DenyAll") || msg.contains("redirect"));
        }
        other => panic!("expected Broker(CapabilityDenied) for 302 redirect, got {other:?}"),
    }

    let err_display = err.to_string();
    let err_debug = format!("{err:?}");
    assert!(!err_display.contains(secret_literal));
    assert!(!err_debug.contains(secret_literal));

    let scrubbed = broker.scrub_diagnostic(&format!("upstream leak {secret_literal} detected"));
    assert!(!scrubbed.contains(secret_literal));
    assert!(scrubbed.contains("[REDACTED]"));

    server.await.expect("server join");
    evil_server.await.expect("evil server join");
    assert!(
        !evil_contacted.load(std::sync::atomic::Ordering::SeqCst),
        "redirect target must NEVER be contacted under RedirectPolicy::DenyAll"
    );
}

// ============================================================================
// TEST 6: Multi-Byte UTF-8 Characters Split Across SSE Chunks Decode Losslessly
// ============================================================================

#[tokio::test]
async fn test_6_utf8_multibyte_split_across_sse_chunks_lossless() {
    let cfg = AzureOpenAiResponsesConfig::from_resource(
        "contoso-utf8",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-utf8").unwrap(),
        SecretHandleId::new("az-utf8-key").unwrap(),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"utf8-plan"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_500_000_000,
        continuation_ttl_ms: None,
    };

    let expected_reasoning = "思考中: café 🚀";
    let expected_text = "Hello 世界 🚀 résumé 🧪!";
    let sse_full = format!(
        concat!(
            "event: response.created\n",
            "data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"az_utf8_01\",\"status\":\"in_progress\"}}}}\n\n",
            "event: response.reasoning_summary_text.delta\n",
            "data: {{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"delta\":\"{reasoning}\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {{\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"output_index\":1,\"delta\":\"{text}\"}}\n\n",
            "event: response.completed\n",
            "data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"az_utf8_01\",\"status\":\"completed\",\"usage\":{{\"input_tokens\":10,\"output_tokens\":9}}}}}}\n\n",
            "data: [DONE]\n\n"
        ),
        reasoning = expected_reasoning,
        text = expected_text,
    );

    // 1. Feed 1-byte chunks directly into `parse_responses_chunks` — guaranteed to split
    //    EVERY 2-byte (`é`), 3-byte (`世`, `界`, `思`), and 4-byte (`🚀`, `🧪`) UTF-8 sequence!
    let one_byte_chunks: Vec<&[u8]> = sse_full.as_bytes().chunks(1).collect();
    let (tx, rx) = mpsc::channel(64);
    let result = parse_responses_chunks(
        one_byte_chunks,
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events = drain_events(rx).await;

    assert!(result.assistant_content.contains(&ContentBlock::Reasoning {
        text: expected_reasoning.to_owned(),
        signature: None,
    }));
    assert!(result.assistant_content.contains(&ContentBlock::Text {
        text: expected_text.to_owned(),
    }));
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == expected_text
    )));

    // 2. Also test live HTTP `Transfer-Encoding: chunked` splitting a 4-byte emoji mid-codepoint!
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let raw_bytes = sse_full.as_bytes().to_vec();
    let rocket_pos = raw_bytes
        .windows(4)
        .position(|w| w == "🚀".as_bytes())
        .expect("rocket utf-8 position");
    let split_mid_rocket = rocket_pos + 2; // Split right in the middle of 4-byte `🚀`!

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        stream.write_all(header.as_bytes()).await.unwrap();

        let part1 = &raw_bytes[..split_mid_rocket];
        let part2 = &raw_bytes[split_mid_rocket..];
        for part in [part1, part2] {
            stream
                .write_all(format!("{:x}\r\n", part.len()).as_bytes())
                .await
                .unwrap();
            stream.write_all(part).await.unwrap();
            stream.write_all(b"\r\n").await.unwrap();
            stream.flush().await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        stream.write_all(b"0\r\n\r\n").await.unwrap();
        stream.flush().await.unwrap();
    });

    let base_url = format!("http://{addr}/openai/v1");
    let resolved_url = format!("http://{addr}/openai/v1/responses");
    let (handle, _entry, broker) =
        build_scoped_broker(&resolved_url, "az-utf8-live", "secret-utf8");
    let live_cfg = AzureOpenAiResponsesConfig::from_base_url(
        &base_url,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-utf8-live").unwrap(),
        handle,
    );
    let provider = AzureOpenAiResponsesProvider::new(live_cfg, broker).unwrap();
    let plan = mk_plan(
        1,
        "gpt-5.4",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Send emoji".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx_live, _rx_live) = mpsc::channel(32);
    let live_res = provider.stream_turn(plan, tx_live).await.unwrap();
    server.await.expect("server join");

    assert!(live_res.assistant_content.contains(&ContentBlock::Text {
        text: expected_text.to_owned(),
    }));
}

// ============================================================================
// TEST 7: `oms-module.toml` Manifest Contract Validation
// ============================================================================

#[test]
fn test_7_oms_module_toml_manifest_contract_validation() {
    let manifest_str = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_str)
        .expect("oms-module.toml must validate against oms-contracts ModuleManifest");

    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.module_id.as_str(), "oms/provider-azure");
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(
        iface
            .negotiated_features
            .contains(&"streaming_sse".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"continuation_fallback".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"azure_deployment_routing".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"entra_bearer_auth".to_owned())
    );

    // Verify all declared NetworkConnect capabilities enforce RedirectPolicy::DenyAll (B5).
    let net_caps: Vec<_> = iface
        .capabilities
        .iter()
        .filter_map(|capability| match capability {
            CapabilitySpec::NetworkConnect {
                origin,
                protocol,
                redirect_policy,
            } => Some((origin.as_str(), *protocol, redirect_policy)),
            _ => None,
        })
        .collect();
    assert_ne!(
        net_caps,
        [] as [(&str, NetworkProtocol, &RedirectPolicy); 0]
    );
    for (_origin, proto, policy) in net_caps {
        assert_eq!(proto, NetworkProtocol::Https);
        assert_eq!(policy, &RedirectPolicy::DenyAll);
    }

    // Verify both API-key and Entra bearer SecretUse capabilities are declared cleanly.
    let secret_handles: Vec<(&str, &str)> = iface
        .capabilities
        .iter()
        .filter_map(|capability| match capability {
            CapabilitySpec::SecretUse {
                secret_handle,
                operation,
                ..
            } => Some((secret_handle.as_str(), operation.as_str())),
            _ => None,
        })
        .collect();
    assert!(secret_handles.contains(&("azure-openai-api-key", "http_header_auth")));
    assert!(secret_handles.contains(&("azure-entra-bearer", "http_bearer_auth")));
}

// ============================================================================
// TEST 8: Projection Constraints & 6-Identity Separation
// ============================================================================

#[tokio::test]
async fn test_8_projection_constraints_and_six_identity_separation() {
    let cfg = AzureOpenAiResponsesConfig::from_resource(
        "contoso-proj",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-proj").unwrap(),
        SecretHandleId::new("az-proj-key").unwrap(),
    );
    let (_handle, _entry, broker) = build_scoped_broker(
        "https://contoso-proj.openai.azure.com/openai/v1/responses",
        "az-proj-key",
        "secret-proj",
    );
    let provider = AzureOpenAiResponsesProvider::new(cfg.clone(), broker).unwrap();

    let call_spec = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_native_99").unwrap()),
        provider_item_id: Some(ProviderItemId::new("fc_item_99").unwrap()),
        execution_owner: ExecutionOwner::Host,
        tool_name: "read_file".to_owned(),
        arguments_json: json!({ "path": "src/lib.rs" }),
    };

    let plan = mk_plan(
        2,
        "gpt-5.4",
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::System,
                vec![ContentBlock::Text {
                    text: "System prompt".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Read src/lib.rs".to_owned(),
                }],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Assistant,
                vec![ContentBlock::ToolCall(call_spec.clone())],
            ),
            mk_msg(
                4,
                Some(3),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(ProviderCallId::new("call_native_99").unwrap()),
                    provider_item_id: Some(ProviderItemId::new("fc_item_99").unwrap()),
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::OutcomeUnknown {
                        reason: "timeout".to_owned(),
                        last_observed_state: EffectLifecycleState::DispatchCommitted,
                    },
                })],
            ),
        ],
        vec![sample_read_file_tool()],
    );

    let constraints = provider.projection_constraints(&plan).await.unwrap();
    assert_eq!(constraints.atomic_exchange_groups, vec![vec![3, 4]]);
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry == 1 && span.end_entry == 1)
    );
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry == 3 && span.end_entry == 4)
    );
    assert!(constraints.warm_prefix_boundaries.contains(&0));
    assert!(constraints.warm_prefix_boundaries.contains(&3));
    assert!(constraints.estimated_input_cost > 0);

    // Also verify provider-owned native tool calls (`web_search_call`) get `ExecutionOwner::Provider`.
    let sse_provider_call = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"az_prov_call\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"ws_01\",\"type\":\"web_search_call\",\"status\":\"completed\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m_01\",\"output_index\":1,\"delta\":\"Done.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"az_prov_call\",\"status\":\"completed\"}}\n\n"
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(2),
        covered_entries: vec![1, 2, 3, 4],
        base_projection_digest: ContentDigest::sha256_of(b"proj"),
        compatibility_key: cfg.compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_600_000_000,
        continuation_ttl_ms: Some(30_000),
    };
    let (tx, _rx) = mpsc::channel(32);
    let res = parse_responses_chunks(
        [sse_provider_call.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(res.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(res.tool_calls.len(), 1);
    assert_eq!(res.tool_calls[0].execution_owner, ExecutionOwner::Provider);
    assert_eq!(res.tool_calls[0].provider_call_id, None);
    assert_eq!(
        res.tool_calls[0].provider_item_id,
        Some(ProviderItemId::new("ws_01").unwrap())
    );
    assert!(
        res.replay_attachments
            .iter()
            .any(|attachment| attachment.replay_mode == ReplayMode::CorrelationMetadata)
    );
    assert!(res.continuation.is_some());
}

// ============================================================================
// Helpers for tests 9 to 13
// ============================================================================

/// Broker that returns the same canned response to every request.
struct CannedBroker(HttpBrokerResponse);

#[async_trait]
impl HttpCredentialBroker for CannedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Ok(self.0.clone())
    }
}

fn canned_config() -> AzureOpenAiResponsesConfig {
    AzureOpenAiResponsesConfig::from_resource(
        "contoso-canned",
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-canned").unwrap(),
        SecretHandleId::new("az-canned-key").unwrap(),
    )
}

async fn run_canned_turn(status: u16, body: &[u8]) -> Result<ProviderTurnResult, AzureError> {
    let broker = Arc::new(CannedBroker(HttpBrokerResponse {
        status,
        headers: BTreeMap::new(),
        body: body.to_vec(),
        final_url: "https://contoso-canned.openai.azure.com/openai/v1/responses".to_owned(),
        redirect_count: 0,
    }));
    let provider = AzureOpenAiResponsesProvider::new(canned_config(), broker)
        .unwrap()
        .with_retry_policy(RetryPolicy::no_retry());
    let plan = mk_plan(
        1,
        "gpt-5.4",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx, _rx) = mpsc::channel(64);
    provider.stream_turn_typed(plan, tx).await
}

fn canned_ctx() -> ParseContext {
    ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: canned_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_700_000_000,
        continuation_ttl_ms: Some(60_000),
    }
}

async fn parse_sse(sse: &str) -> (Result<ProviderTurnResult, AzureError>, Vec<ProviderEvent>) {
    let (tx, rx) = mpsc::channel(64);
    let result = parse_responses_stream(
        sse.as_bytes(),
        &canned_ctx(),
        &LogicalCallIdAllocator::default(),
        &tx,
    )
    .await;
    drop(tx);
    (result, drain_events(rx).await)
}

async fn parse_json(body: &Value) -> (Result<ProviderTurnResult, AzureError>, Vec<ProviderEvent>) {
    let (tx, rx) = mpsc::channel(64);
    let result = parse_responses_body(
        body.to_string().as_bytes(),
        &canned_ctx(),
        &LogicalCallIdAllocator::default(),
        &tx,
    )
    .await;
    drop(tx);
    (result, drain_events(rx).await)
}

fn sse_frame(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

// ============================================================================
// TEST 9: Refusal & `content_filter` Suppress Tool Calls
// ============================================================================

#[tokio::test]
async fn test_9_refusal_and_content_filter_suppress_tool_calls() {
    let call = json!({
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": "{\"path\":\"secret.txt\"}"
    });
    let added = sse_frame(&json!({
        "type": "response.output_item.added", "output_index": 0, "item": call
    }));
    let text = sse_frame(&json!({
        "type": "response.output_text.delta", "output_index": 1, "item_id": "msg_1",
        "delta": "partial"
    }));
    let refusal_delta = sse_frame(&json!({
        "type": "response.refusal.delta", "delta": "Refused due to safety policy."
    }));
    let refusal_done = sse_frame(&json!({
        "type": "response.refusal.done", "refusal": "Refused due to safety policy."
    }));
    let usage = json!({ "input_tokens": 10, "output_tokens": 8 });
    let refusal_message = json!({
        "id": "msg_ref", "type": "message", "role": "assistant",
        "content": [{ "type": "refusal", "refusal": "Refused due to safety policy." }]
    });
    let completed = sse_frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_ref", "status": "completed", "output": [call], "usage": usage
        }
    }));
    let completed_with_refusal = sse_frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_ref", "status": "completed",
            "output": [call, refusal_message], "usage": usage
        }
    }));
    let filtered = sse_frame(&json!({
        "type": "response.incomplete",
        "response": {
            "id": "resp_cf", "status": "incomplete",
            "incomplete_details": { "reason": "content_filter" },
            "output": [call], "usage": usage
        }
    }));
    let json_refusal = json!({
        "id": "resp_json", "status": "completed",
        "output": [refusal_message, call], "usage": usage
    });

    let cases = [
        (
            "refusal events",
            parse_sse(&format!(
                "{added}{text}{refusal_delta}{refusal_done}{completed}"
            ))
            .await,
            ProviderFinishReason::Refusal,
            "safety policy",
        ),
        (
            "refusal event and refusal content part",
            parse_sse(&format!(
                "{added}{refusal_delta}{refusal_done}{completed_with_refusal}"
            ))
            .await,
            ProviderFinishReason::Refusal,
            "safety policy",
        ),
        (
            "refusal delta without a done event",
            parse_sse(&format!("{added}{refusal_delta}{completed}")).await,
            ProviderFinishReason::Refusal,
            "safety policy",
        ),
        (
            "content filter",
            parse_sse(&format!("{added}{text}{filtered}")).await,
            ProviderFinishReason::ContentFilter,
            "content_filter",
        ),
        (
            "JSON refusal",
            parse_json(&json_refusal).await,
            ProviderFinishReason::Refusal,
            "safety policy",
        ),
    ];

    for (name, (result, events), finish_reason, diagnostic) in cases {
        let result = result.unwrap();
        assert_eq!(result.finish_reason, finish_reason, "{name}");
        assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0], "{name}");
        assert_eq!(result.assistant_content, [] as [ContentBlock; 0], "{name}");
        assert_eq!(
            result.replay_attachments,
            [] as [ReplayAttachment; 0],
            "{name}"
        );
        assert!(result.continuation.is_none(), "{name}");
        assert_eq!(
            result.usage,
            TokenUsage {
                input_tokens: 10,
                output_tokens: 8,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
            "{name}"
        );
        assert!(
            !events.iter().any(|event| matches!(
                event,
                ProviderEvent::ToolCallProposed(_)
                    | ProviderEvent::ReplayAttachmentProduced(_)
                    | ProviderEvent::ContinuationUpdated(_)
            )),
            "{name}"
        );
        let diagnostics: Vec<&String> = events
            .iter()
            .filter_map(|event| match event {
                ProviderEvent::RefusalDiagnostic { message, .. } => Some(message),
                _ => None,
            })
            .collect();
        assert_eq!(diagnostics.len(), 1, "{name}");
        assert!(diagnostics[0].contains(diagnostic), "{name}");
        assert!(
            matches!(events.last(), Some(ProviderEvent::Completed(_))),
            "{name}"
        );
    }
}

// ============================================================================
// TEST 10: Conflicting Native `call_id`s For One Output Item
// ============================================================================

#[tokio::test]
async fn test_10_conflicting_native_call_id_rejected_fail_closed() {
    let frame = |event_type: &str, call_id: &str| {
        sse_frame(&json!({
            "type": event_type,
            "output_index": 0,
            "item": {
                "id": "fc_1", "type": "function_call", "call_id": call_id,
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        }))
    };
    let completed = sse_frame(&json!({
        "type": "response.completed", "response": { "id": "resp_1", "status": "completed" }
    }));

    let added = frame("response.output_item.added", "call_a");
    let conflicting = frame("response.output_item.done", "call_b");
    let (result, events) = parse_sse(&format!("{added}{conflicting}{completed}")).await;
    match result.unwrap_err() {
        AzureError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            detail,
        } => {
            assert_eq!(kind, MalformedCorrelationKind::ConflictingCallId);
            assert_eq!(kind.to_string(), "conflicting_call_id");
            assert_eq!(logical_call_ids, vec![LogicalCallId::new(1)]);
            assert_eq!(native_call_id.as_deref(), Some("call_b"));
            assert!(detail.contains("call_a"));
        }
        other => panic!("expected MalformedNativeCorrelation, got {other:?}"),
    }
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // An empty id followed by a real one is not a conflict.
    let empty = frame("response.output_item.added", "");
    let (result, _) = parse_sse(&format!("{empty}{conflicting}{completed}")).await;
    assert_eq!(
        result.unwrap().tool_calls[0].provider_call_id,
        Some(ProviderCallId::new("call_b").unwrap())
    );
}

// ============================================================================
// TEST 11: Upstream Error Text Is Scrubbed And Size Limited
// ============================================================================

#[tokio::test]
async fn test_11_upstream_error_text_scrubbed_and_size_limited() {
    // A JSON 401 keeps its code and the text around the key.
    let json_401 = json!({
        "error": {
            "code": "invalid_api_key",
            "message": "Incorrect API key provided: sk-proj-supersecret987654321. Check your key."
        }
    });
    match run_canned_turn(401, json_401.to_string().as_bytes())
        .await
        .unwrap_err()
    {
        AzureError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 401);
            assert_eq!(provider_code.as_deref(), Some("invalid_api_key"));
            assert_eq!(
                body_excerpt,
                "Incorrect API key provided: [REDACTED]. Check your key."
            );
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // A raw 403 body with several credential forms.
    let raw_403 = b"Rejected Authorization: Bearer opaque.payload.sig999, api-key: raw_header_secret_11, api_key=my_query_secret_22&mode=fast, task-123";
    match run_canned_turn(403, raw_403).await.unwrap_err() {
        AzureError::HttpStatus { body_excerpt, .. } => assert_eq!(
            body_excerpt,
            "Rejected Authorization: Bearer [REDACTED], api-key: [REDACTED], api_key=[REDACTED]&mode=fast, task-123"
        ),
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // Every path, with every key form, also when the key crosses the size limit.
    let secrets = [
        "sk-proj-supersecret987654321".to_owned(),
        "0123456789abcdef0123456789abcdef".to_owned(),
        "Ab3".repeat(28),
        "eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ4In0.c2lnbmF0dXJl".to_owned(),
    ];
    // A key with no known shape is only removed when it would be cut in half.
    let opaque = format!("{}opaquecrossingthelimitsecretvalue tail", "a ".repeat(250));
    let opaque_body = json!({ "error": { "message": opaque } }).to_string();
    for body in [opaque_body.as_str(), opaque.as_str()] {
        match run_canned_turn(401, body.as_bytes()).await.unwrap_err() {
            AzureError::HttpStatus { body_excerpt, .. } => {
                assert_eq!(body_excerpt, format!("{}...", "a ".repeat(250)));
            }
            other => panic!("expected HttpStatus, got {other:?}"),
        }
    }

    for secret in &secrets {
        for padding in [0, 250, 1000] {
            let error = json!({
                "code": format!("bad {secret}"),
                "message": format!("{}{secret} rejected", "a ".repeat(padding))
            });
            let http_json = json!({ "error": error }).to_string();
            let http_raw = format!("{}{secret} rejected", "a ".repeat(padding));
            let failures = [
                run_canned_turn(401, http_json.as_bytes()).await,
                run_canned_turn(502, http_raw.as_bytes()).await,
                parse_json(&json!({ "error": error })).await.0,
                parse_json(&json!({ "status": "failed", "error": error, "output": [] }))
                    .await
                    .0,
                parse_sse(&sse_frame(&json!({
                    "type": "response.failed", "response": { "error": error }
                })))
                .await
                .0,
                parse_sse(&sse_frame(&json!({ "type": "error", "error": error })))
                    .await
                    .0,
            ];
            // No key form may leave even its first bytes behind.
            let (secret_start, _) = secret.split_at(8);
            for failure in failures {
                let (code, text) = match failure.unwrap_err() {
                    AzureError::HttpStatus {
                        provider_code,
                        body_excerpt,
                        ..
                    } => (provider_code, body_excerpt),
                    AzureError::ProviderResponseFailed { code, message } => (code, message),
                    other => panic!("expected an upstream error, got {other:?}"),
                };
                assert!(!text.contains(secret_start), "{text}");
                assert!(text.len() <= 515, "{}", text.len());
                if let Some(code) = code {
                    assert_eq!(code, "bad [REDACTED]");
                }
            }
        }
    }

    // Ids and tool names inside correlation and argument errors come from the body too.
    let call = |call_id: &str, name: &str, arguments: &str| {
        json!({
            "type": "function_call", "call_id": call_id, "name": name, "arguments": arguments
        })
    };
    let secret = "sk-proj-supersecret987654321";
    let long_name = "n".repeat(4000);
    for output in [
        json!([
            call(secret, "read_file", "{}"),
            call(secret, "read_file", "{}")
        ]),
        json!([call("", secret, "{}")]),
        json!([call("", &long_name, "{}")]),
        json!([call("call_1", secret, "{")]),
        json!([call("call_1", &long_name, "{")]),
        json!([call(&"c".repeat(4000), secret, "{}")]),
    ] {
        let (result, _) = parse_json(&json!({ "status": "completed", "output": output })).await;
        let error = result.unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("supersecret"), "{shown}");
        assert!(shown.len() < 2000, "{}", shown.len());
    }
}

// ============================================================================
// TEST 12: Items Streamed Without `item.id` Merge With The Completed Item
// ============================================================================

#[tokio::test]
async fn test_12_item_streamed_without_id_merges_with_completed_id() {
    let call = |item_id: Option<&str>, call_id: &str, arguments: &str| {
        let mut item = json!({
            "type": "function_call", "call_id": call_id, "name": "read_file",
            "arguments": arguments
        });
        if let Some(item_id) = item_id {
            item["id"] = json!(item_id);
        }
        item
    };
    let added = |output_index: u64, item: &Value| {
        sse_frame(&json!({
            "type": "response.output_item.added", "output_index": output_index, "item": item
        }))
    };
    let completed = |output: &Value| {
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_1", "status": "completed", "output": output }
        }))
    };
    let args_a = "{\"path\":\"a.rs\"}";
    let args_b = "{\"path\":\"b.rs\"}";

    // 12A: one call, streamed without an id and completed with one.
    let sse = format!(
        "{}{}",
        added(0, &call(None, "call_1", "")),
        completed(&json!([call(Some("fc_1"), "call_1", args_a)]))
    );
    let result = parse_sse(&sse).await.0.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].logical_call_id, LogicalCallId::new(1));
    assert_eq!(
        result.tool_calls[0].provider_item_id,
        Some(ProviderItemId::new("fc_1").unwrap())
    );
    assert_eq!(
        result.tool_calls[0].arguments_json,
        json!({ "path": "a.rs" })
    );

    // 12B: a real duplicate in the stream is still rejected.
    let sse = format!(
        "{}{}{}",
        added(0, &call(None, "call_dup", args_a)),
        added(1, &call(None, "call_dup", args_b)),
        completed(&json!([
            call(Some("fc_1"), "call_dup", args_a),
            call(Some("fc_2"), "call_dup", args_b)
        ]))
    );
    let streamed_duplicate = parse_sse(&sse).await.0;

    // 12C: a real duplicate in a JSON body is still rejected.
    let body = json!({
        "id": "resp_1", "status": "completed",
        "output": [call(None, "call_dup", args_a), call(None, "call_dup", args_b)]
    });
    let body_duplicate = parse_json(&body).await.0;

    for result in [streamed_duplicate, body_duplicate] {
        assert!(matches!(
            result,
            Err(AzureError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::DuplicateCallId,
                ..
            })
        ));
    }

    // 12D: text and reasoning are not stored twice.
    let sse = format!(
        "{}{}{}",
        sse_frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "Think"
        })),
        sse_frame(&json!({
            "type": "response.output_text.delta", "output_index": 1, "delta": "Hello"
        })),
        completed(&json!([
            { "id": "rs_1", "type": "reasoning", "summary": [{ "text": "Think" }] },
            {
                "id": "msg_1", "type": "message",
                "content": [{ "type": "output_text", "text": "Hello" }]
            }
        ]))
    );
    assert_eq!(
        parse_sse(&sse).await.0.unwrap().assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Think".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Hello".to_owned(),
            },
        ]
    );
}

#[tokio::test]
async fn test_12b_hosted_tool_streamed_without_id_is_stored_once() {
    let added = sse_frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": { "type": "web_search_call", "status": "in_progress" }
    }));
    let completed = |item: &Value| {
        sse_frame(&json!({
            "type": "response.completed",
            "response": { "id": "resp_1", "status": "completed", "output": [item] }
        }))
    };
    for item_id in [Some("ws_1"), None] {
        let mut item = json!({ "type": "web_search_call", "status": "completed" });
        if let Some(item_id) = item_id {
            item["id"] = json!(item_id);
        }
        let sse = format!("{added}{}", completed(&item));
        let calls = parse_sse(&sse).await.0.unwrap().tool_calls;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].execution_owner, ExecutionOwner::Provider);
        assert_eq!(
            calls[0]
                .provider_item_id
                .as_ref()
                .map(ProviderItemId::as_str),
            item_id
        );
        assert_eq!(calls[0].arguments_json, item);
    }

    // A different hosted tool at the same position is a separate call.
    let other = json!({ "type": "file_search_call", "id": "fs_1" });
    let sse = format!("{added}{}", completed(&other));
    assert_eq!(parse_sse(&sse).await.0.unwrap().tool_calls.len(), 2);
}

// ============================================================================
// TEST 13: SSE Detection With Invalid UTF-8
// ============================================================================

#[tokio::test]
async fn test_13_sse_body_with_invalid_utf8_detected_without_content_type() {
    let no_headers = BTreeMap::new();
    assert!(is_sse_response(&no_headers, b"data: {}\n\n\xff"));
    assert!(is_sse_response(&no_headers, b"\r\n event: ping\n\n\xff"));
    assert!(is_sse_response(&no_headers, b": keepalive\n\n\xff"));
    assert!(!is_sse_response(&no_headers, b" {\"id\":\"resp_1\"}\xff"));

    // Bytes after `[DONE]` are never read, so the turn succeeds.
    let mut body = sse_frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "delta": "Hello"
    }))
    .into_bytes();
    body.extend_from_slice(b"data: [DONE]\n\n\xff");
    let result = run_canned_turn(200, &body).await.unwrap();
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Hello".to_owned(),
        }]
    );
}
