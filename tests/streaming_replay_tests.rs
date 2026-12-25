//! Streaming, continuation fallback and replay of encrypted reasoning
//! (RFC-0001 §4.4 Slots 1 and 2, Scenario 12).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    ContentBlock, ContentDigest, Continuation, DeliveryState, ExecutionContextScope,
    ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LogicalCallId,
    MessageRole, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult, ReplayMode, RunId,
    SecretHandleId, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_azure::{
    AzureError, AzureOpenAiResponsesConfig, AzureOpenAiResponsesProvider, AzureReasoningEffort,
    FixedClock, InMemoryContributionResolver, InMemoryReplayPayloadStore, MalformedCorrelationKind,
    ReplayPayloadStore, RetryPolicy, model_family,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type Chunks = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

/// Broker that answers with queued responses, whose bodies arrive in chunks.
#[derive(Default)]
struct ChunkBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<(u16, Chunks)>>,
}

impl ChunkBroker {
    fn push(&self, status: u16, chunks: Chunks) {
        self.responses.lock().unwrap().push_back((status, chunks));
    }

    fn push_body(&self, status: u16, body: &str) {
        self.push(status, closed_chunks(&[body.as_bytes()]));
    }

    fn bodies(&self) -> Vec<Value> {
        self.raw_bodies()
            .iter()
            .map(|body| serde_json::from_str(body).unwrap())
            .collect()
    }

    fn raw_bodies(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| String::from_utf8(request.body.clone()).unwrap())
            .collect()
    }
}

#[async_trait]
impl HttpCredentialBroker for ChunkBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "the provider must stream the response".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        let (status, chunks) = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("a queued response");
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn closed_chunks(parts: &[&[u8]]) -> Chunks {
    let (sender, receiver) = mpsc::channel(parts.len().max(1));
    for part in parts {
        sender.try_send(Ok(part.to_vec())).unwrap();
    }
    receiver
}

fn frame(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

/// The spaces, the escape and the field order must survive the round trip.
const REASONING_ITEM: &str = r#"{"type":"reasoning", "id":"rs_1","summary":[{"type":"summary_text","text":"Plan"}],"encrypted_content":"enc-\u0041"}"#;

/// Stream with encrypted reasoning, text with multi-byte characters and a tool call.
fn tool_turn_sse(response_id: &str) -> String {
    let reasoning_done = format!(
        r#"data: {{"type":"response.output_item.done","output_index":0,"item":{REASONING_ITEM}}}"#
    );
    [
        frame(&json!({"type": "response.created", "response": {"id": response_id}})),
        // The content in this event is not complete yet.
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}
        })),
        format!("{reasoning_done}\r\n\r\n"),
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 1, "delta": "Straße 🦀"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 2,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {"id": response_id, "status": "completed", "usage": {"input_tokens": 3}}
        })),
    ]
    .concat()
}

fn text_turn_sse(response_id: &str) -> String {
    let delta = json!({"type": "response.output_text.delta", "output_index": 0, "delta": "Done"});
    let completed = json!({
        "type": "response.completed", "response": {"id": response_id, "status": "completed"}
    });
    frame(&delta) + &frame(&completed)
}

fn config() -> AzureOpenAiResponsesConfig {
    AzureOpenAiResponsesConfig::from_resource(
        "contoso",
        "gpt-5.4",
        ProviderAccountAffinity::new("account-a").unwrap(),
        SecretHandleId::new("key").unwrap(),
    )
    .with_reasoning_effort(AzureReasoningEffort::High)
}

fn provider(
    config: AzureOpenAiResponsesConfig,
    broker: &Arc<ChunkBroker>,
) -> AzureOpenAiResponsesProvider {
    let broker: Arc<dyn HttpCredentialBroker> = broker.clone();
    AzureOpenAiResponsesProvider::new(config, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_000)))
}

fn message(
    entry_id: u64,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: entry_id,
        injection_receipts: Vec::new(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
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
        authorization_domain: AuthorizationDomain::new("workspace").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn first_plan() -> ProviderRequestPlan {
    plan(
        1,
        vec![message(1, 1, MessageRole::User, vec![text("Read a.rs")])],
    )
}

fn tool_result(call: &ToolCallSpec) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: call.logical_call_id,
        provider_call_id: call.provider_call_id.clone(),
        provider_item_id: None,
        tool_name: call.tool_name.clone(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text("fn main() {}"),
        },
    })
}

/// The request after a tool turn, with the state that the turn returned.
fn second_plan(first: &ProviderTurnResult) -> ProviderRequestPlan {
    let mut messages = first_plan().messages;
    messages.push(message(
        2,
        1,
        MessageRole::Assistant,
        first.assistant_content.clone(),
    ));
    messages.push(message(
        3,
        1,
        MessageRole::Tool,
        vec![tool_result(&first.tool_calls[0])],
    ));
    let mut second = plan(2, messages);
    second.replay_attachments = first.replay_attachments.clone();
    second.continuation = first.continuation.clone();
    second
}

async fn run(
    provider: &AzureOpenAiResponsesProvider,
    plan: ProviderRequestPlan,
) -> (Result<ProviderTurnResult, AzureError>, Vec<ProviderEvent>) {
    let (sender, receiver) = mpsc::channel(64);
    let result = provider.stream_turn_typed(plan, sender).await;
    (result, drain(receiver))
}

/// Take the events that arrived. The time of the acknowledgement is set to 0, because it differs
/// between runs.
fn drain(mut receiver: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => {
                ProviderEvent::RequestAcknowledged {
                    response_id,
                    acknowledged_at_unix_ms: 0,
                }
            }
            event => event,
        })
        .collect()
}

/// Run the first turn. Its reasoning is in `store`.
async fn finish_first_turn(store: &Arc<InMemoryReplayPayloadStore>) -> ProviderTurnResult {
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, &tool_turn_sse("resp_1"));
    let store: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker).with_replay_store(store);
    run(&provider, first_plan()).await.0.unwrap()
}

/// `body` in two chunks for each position, and in chunks of one byte.
fn splits(body: &str) -> Vec<Chunks> {
    let bytes = body.as_bytes();
    let mut splits: Vec<Chunks> = (0..=bytes.len())
        .map(|position| {
            let (start, end) = bytes.split_at(position);
            closed_chunks(&[start, end])
        })
        .collect();
    splits.push(closed_chunks(&bytes.chunks(1).collect::<Vec<_>>()));
    splits
}

#[tokio::test]
async fn responses_events_do_not_depend_on_chunk_boundaries() {
    let body = tool_turn_sse("resp_1");
    let mut expected = None;
    for chunks in splits(&body) {
        let broker = Arc::new(ChunkBroker::default());
        broker.push(200, chunks);
        let (result, events) = run(&provider(config(), &broker), first_plan()).await;
        let actual = (result.unwrap(), events);
        assert_eq!(*expected.get_or_insert_with(|| actual.clone()), actual);
    }

    let (result, events) = expected.unwrap();
    assert_eq!(
        result.assistant_content[..2],
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: Some("enc-A".to_owned()),
            },
            text("Straße 🦀"),
        ]
    );
    assert_eq!(result.tool_calls.len(), 1);
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Straße 🦀".to_owned()
    }));
}

#[tokio::test]
async fn text_is_sent_before_the_response_ends() {
    let start = frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "delta": "Hello"
    }));
    let end = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));
    let broker = Arc::new(ChunkBroker::default());
    let (chunk_sender, chunks) = mpsc::channel(1);
    broker.push(200, chunks);
    let (event_sender, mut events) = mpsc::channel(64);
    let turn = tokio::spawn(async move {
        let provider = provider(config(), &broker);
        provider.stream_turn_typed(first_plan(), event_sender).await
    });

    chunk_sender.send(Ok(start.into_bytes())).await.unwrap();
    assert!(matches!(
        events.recv().await,
        Some(ProviderEvent::RequestAcknowledged { .. })
    ));
    assert_eq!(
        events.recv().await,
        Some(ProviderEvent::TextDelta {
            delta: "Hello".to_owned()
        })
    );

    // The connection stays open after the end of the response.
    chunk_sender.send(Ok(end.into_bytes())).await.unwrap();
    let result = turn.await.unwrap().unwrap();
    assert_eq!(result.assistant_content, [text("Hello")]);
}

#[tokio::test]
async fn a_failed_transfer_is_an_error_after_the_events_that_arrived() {
    let broker = Arc::new(ChunkBroker::default());
    let (chunk_sender, chunks) = mpsc::channel(2);
    let delta = json!({"type": "response.output_text.delta", "output_index": 0, "delta": "Hel"});
    chunk_sender
        .try_send(Ok(frame(&delta).into_bytes()))
        .unwrap();
    let reset = SdkError::Internal("connection reset".to_owned());
    chunk_sender.try_send(Err(reset.clone())).unwrap();
    broker.push(200, chunks);

    let (result, events) = run(&provider(config(), &broker), first_plan()).await;
    assert_eq!(result, Err(AzureError::Broker(reset)));
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Hel".to_owned()
    }));
}

#[tokio::test]
async fn a_lost_response_falls_back_to_the_full_history_once() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let lost = json!({"error": {
        "code": "previous_response_not_found",
        "message": "Previous response with id 'resp_1' not found."
    }});
    let http_error = lost.to_string();
    let stream_error = frame(&json!({"type": "error", "error": lost["error"]}));

    for (status, rejection) in [(400, &http_error), (404, &http_error), (200, &stream_error)] {
        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(status, rejection);
        broker.push_body(200, &text_turn_sse("resp_2"));
        let result = run(&provider(config(), &broker), second_plan(&first))
            .await
            .0;
        assert_eq!(result.unwrap().response_id.as_deref(), Some("resp_2"));

        let bodies = broker.bodies();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["previous_response_id"], "resp_1");
        assert_eq!(bodies[0]["input"].as_array().unwrap().len(), 1);
        assert_eq!(bodies[1].get("previous_response_id"), None);
        let history = bodies[1]["input"].to_string();
        for once in ["Read a.rs", "\"function_call\"", "fn main() {}"] {
            assert_eq!(history.matches(once).count(), 1, "{once} in {history}");
        }
    }

    // The full history is not sent a second time, and other errors do not cause it.
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(400, &http_error);
    broker.push_body(400, &http_error);
    let provider = provider(config(), &broker).with_retry_policy(RetryPolicy::no_retry());
    assert!(run(&provider, second_plan(&first)).await.0.is_err());
    assert_eq!(broker.bodies().len(), 2);

    broker.push_body(429, r#"{"error":{"message":"Rate limit reached"}}"#);
    assert!(run(&provider, second_plan(&first)).await.0.is_err());
    assert_eq!(broker.bodies().len(), 3);
    assert_eq!(broker.bodies()[2]["previous_response_id"], "resp_1");
}

#[tokio::test]
async fn a_response_that_was_not_stored_is_not_continued() {
    let broker = Arc::new(ChunkBroker::default());
    let body = json!({"id": "resp_1", "status": "completed", "store": false, "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}
    ]});
    broker.push_body(200, &body.to_string());
    let result = run(&provider(config(), &broker), first_plan()).await.0;
    assert_eq!(result.unwrap().continuation, None);
}

#[tokio::test]
async fn encrypted_reasoning_is_sent_back_verbatim_after_a_restart() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let signed: Vec<_> = first
        .replay_attachments
        .iter()
        .filter(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
        .collect();
    assert_eq!(signed.len(), 1);
    for attachment in &first.replay_attachments {
        assert!(store.contains(&attachment.payload_ref));
    }

    let mut second = second_plan(&first);
    second.continuation = None;
    let sent_body = |config: AzureOpenAiResponsesConfig, plan: ProviderRequestPlan| {
        let store: Arc<dyn ReplayPayloadStore> = store.clone();
        async move {
            let broker = Arc::new(ChunkBroker::default());
            broker.push_body(200, &text_turn_sse("resp_2"));
            let provider = provider(config, &broker).with_replay_store(store);
            run(&provider, plan).await.0.unwrap();
            broker.raw_bodies().remove(0)
        }
    };

    let body = sent_body(config(), second.clone()).await;
    assert_eq!(body.matches(REASONING_ITEM).count(), 1, "{body}");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    let kinds: Vec<&str> = parsed["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "reasoning",
            "message",
            "function_call",
            "function_call_output"
        ]
    );
    assert_eq!(parsed["include"], json!(["reasoning.encrypted_content"]));

    // A snapshot of the same model may read it. Another account, endpoint or deployment may not.
    let mut snapshot = second.clone();
    snapshot.model = "gpt-5.4-2026-03-05".to_owned();
    assert!(sent_body(config(), snapshot).await.contains(REASONING_ITEM));

    let mut other_account = config();
    other_account.account_affinity = ProviderAccountAffinity::new("account-b").unwrap();
    let mut other_endpoint = config();
    other_endpoint.azure_resource_name = Some("fabrikam".to_owned());
    let other_deployment = config().with_deployment_name("gpt-5.4-mini");
    for (config, plan) in [
        (other_account, second.clone()),
        (other_endpoint, second.clone()),
        (other_deployment, second.clone()),
    ] {
        let body = sent_body(config, plan).await;
        assert!(!body.contains("rs_1") && !body.contains("enc-"), "{body}");
        assert!(!body.contains("Plan"), "{body}");
    }

    // A payload that was changed in the store is not sent either.
    store.store_bytes(signed[0].payload_ref.clone(), b"{}".to_vec());
    assert!(!sent_body(config(), second).await.contains("rs_1"));
}

#[tokio::test]
async fn reasoning_without_the_output_that_followed_it_is_not_sent() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let hosted_call = ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(9),
        provider_call_id: None,
        provider_item_id: None,
        execution_owner: ExecutionOwner::Provider,
        tool_name: "web_search_call".to_owned(),
        arguments_json: json!({}),
    });
    let reasoning = first.assistant_content[0].clone();

    for (content, is_sent) in [
        (vec![reasoning.clone()], false),
        (vec![reasoning.clone(), hosted_call, text("Found")], false),
        (vec![reasoning, text("Found")], true),
    ] {
        let mut messages = first_plan().messages;
        messages.push(message(2, 1, MessageRole::Assistant, content));
        messages.push(message(3, 2, MessageRole::User, vec![text("Go on")]));
        let mut next = plan(2, messages);
        next.replay_attachments = first.replay_attachments.clone();

        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(200, &text_turn_sse("resp_2"));
        let store: Arc<dyn ReplayPayloadStore> = store.clone();
        let provider = provider(config(), &broker).with_replay_store(store);
        run(&provider, next).await.0.unwrap();
        assert_eq!(broker.raw_bodies()[0].contains(REASONING_ITEM), is_sent);
    }
}

#[tokio::test]
async fn refused_reasoning_is_left_out_of_a_second_request() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let mut second = second_plan(&first);
    second.continuation = None;

    let broker = Arc::new(ChunkBroker::default());
    let shared: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker).with_replay_store(shared);
    let refused = json!({"error": {
        "code": "invalid_encrypted_content",
        "message": "The content for item rs_1 could not be verified."
    }});
    broker.push_body(400, &refused.to_string());
    broker.push_body(200, &text_turn_sse("resp_2"));
    run(&provider, second.clone()).await.0.unwrap();
    let bodies = broker.raw_bodies();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].contains(REASONING_ITEM));
    assert!(!bodies[1].contains("rs_1") && !bodies[1].contains("\"include\""));

    // The refusal was about one item, so the next request asks for reasoning again.
    broker.push_body(200, &text_turn_sse("resp_3"));
    run(&provider, second).await.0.unwrap();
    assert!(broker.raw_bodies()[2].contains("\"include\""));

    // A model without support is asked only once.
    let unsupported =
        r#"{"error":{"message":"Encrypted content is not supported with this model."}}"#;
    broker.push_body(400, unsupported);
    broker.push_body(200, &text_turn_sse("resp_4"));
    broker.push_body(200, &text_turn_sse("resp_5"));
    run(&provider, first_plan()).await.0.unwrap();
    run(&provider, first_plan()).await.0.unwrap();
    let bodies = broker.raw_bodies();
    assert_eq!(bodies.len(), 6);
    assert!(bodies[3].contains("\"include\""));
    assert!(!bodies[4].contains("\"include\"") && !bodies[5].contains("\"include\""));
}

fn receipt(id: &str, placement: PromptRegion, delivery_state: DeliveryState) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(0, 1, 0),
        placement,
        ordering_key: id.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state,
        delivered_at_unix_ms: None,
    }
}

fn resolver(receipts: &[InjectionReceipt]) -> Arc<InMemoryContributionResolver> {
    let mut resolver = InMemoryContributionResolver::new();
    for receipt in receipts {
        resolver.insert(
            receipt.rendered_content_ref.clone(),
            format!("text of {}", receipt.injection_id),
        );
    }
    Arc::new(resolver)
}

/// Texts of the input items of a request, for messages with their role.
fn input_texts(body: &Value) -> Vec<String> {
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| match item["role"].as_str() {
            Some(role) => format!("{role}: {}", item["content"][0]["text"].as_str().unwrap()),
            None => item["type"].as_str().unwrap().to_owned(),
        })
        .collect()
}

#[tokio::test]
async fn a_repeated_recall_is_sent_unless_the_continued_responses_have_it() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let adopted = |id: &str, region| receipt(id, region, DeliveryState::CanonicallyAdopted);
    let all = [
        adopted("notes", PromptRegion::SessionStartMemory),
        adopted("recall a", PromptRegion::TurnLocalRecall),
        adopted("recall x", PromptRegion::TurnLocalRecall),
    ];
    let broker = Arc::new(ChunkBroker::default());
    let shared: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker)
        .with_replay_store(shared)
        .with_contribution_resolver(resolver(&all));

    // The full history of this run has no recall x, although an earlier run adopted it.
    broker.push_body(200, &tool_turn_sse("resp_1"));
    let mut first_request = first_plan();
    first_request.rendered_contributions = all[..2].to_vec();
    let first = run(&provider, first_request).await.0.unwrap();

    // The next request recalls x again, and the one after that repeats it.
    broker.push_body(200, &text_turn_sse("resp_2"));
    let mut second = second_plan(&first);
    second.rendered_contributions = all.to_vec();
    let result = run(&provider, second.clone()).await.0.unwrap();

    broker.push_body(200, &text_turn_sse("resp_3"));
    let mut third = second.clone();
    third.messages.push(message(
        4,
        2,
        MessageRole::Assistant,
        result.assistant_content,
    ));
    third
        .messages
        .push(message(5, 3, MessageRole::User, vec![text("Go on")]));
    third.continuation = result.continuation;
    run(&provider, third.clone()).await.0.unwrap();

    let bodies = broker.bodies();
    assert_eq!(
        input_texts(&bodies[0]),
        [
            "user: text of notes",
            "user: text of recall a",
            "user: Read a.rs"
        ]
    );
    assert_eq!(bodies[1]["previous_response_id"], "resp_1");
    assert_eq!(
        input_texts(&bodies[1]),
        ["function_call_output", "user: text of recall x"]
    );
    assert_eq!(bodies[2]["previous_response_id"], "resp_2");
    assert_eq!(input_texts(&bodies[2]), ["user: Go on"]);

    // An older version did not record what the server has, so the full history is sent. Recall
    // is next to the last user message, after the earlier exchanges.
    broker.push_body(200, &text_turn_sse("resp_4"));
    let continuation = third.continuation.as_mut().unwrap();
    continuation.delivered_injection_ids = None;
    let stored = serde_json::to_string(continuation).unwrap();
    assert_eq!(
        serde_json::from_str::<Continuation>(&stored).unwrap(),
        *continuation
    );
    run(&provider, third).await.0.unwrap();
    let body = broker.bodies().remove(3);
    assert_eq!(body.get("previous_response_id"), None);
    assert_eq!(
        input_texts(&body),
        [
            "user: text of notes",
            "user: Read a.rs",
            "reasoning",
            "assistant: Straße 🦀",
            "function_call",
            "function_call_output",
            "assistant: Done",
            "user: text of recall a",
            "user: text of recall x",
            "user: Go on",
        ]
    );
}

#[tokio::test]
async fn a_missing_contribution_text_stops_the_request() {
    let mut first = first_plan();
    first.rendered_contributions = vec![receipt(
        "lost",
        PromptRegion::TurnLocalRecall,
        DeliveryState::Frozen,
    )];
    let broker = Arc::new(ChunkBroker::default());
    let provider = provider(config(), &broker).with_contribution_resolver(resolver(&[]));
    let error = run(&provider, first).await.0.unwrap_err();
    assert!(matches!(error, AzureError::UnresolvedContribution(_)));
    assert_eq!(broker.bodies(), [] as [Value; 0]);
}

#[tokio::test]
async fn history_of_a_provider_without_call_ids_gets_derived_ids() {
    // Older versions stored an ID of their own for calls of Ollama.
    for stored_id in [None, Some("ollama-call-1")] {
        let call = ToolCallSpec {
            logical_call_id: LogicalCallId::new(7),
            provider_call_id: stored_id.map(|id| ProviderCallId::new(id).unwrap()),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "read_file".to_owned(),
            arguments_json: json!({"path": "a.rs"}),
        };
        let mut messages = first_plan().messages;
        messages.push(message(
            2,
            1,
            MessageRole::Assistant,
            vec![ContentBlock::ToolCall(call.clone())],
        ));
        messages.push(message(3, 1, MessageRole::Tool, vec![tool_result(&call)]));

        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(200, &text_turn_sse("resp_1"));
        let provider = provider(config(), &broker);
        run(&provider, plan(2, messages)).await.0.unwrap();

        let bodies = broker.bodies();
        assert_eq!(bodies[0]["input"][1]["call_id"], "oms_call_7");
        assert_eq!(bodies[0]["input"][2]["call_id"], "oms_call_7");
    }
}

#[tokio::test]
async fn stored_reasoning_does_not_keep_the_history_from_compaction() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let with_attachments = second_plan(&first);
    let mut without_attachments = with_attachments.clone();
    without_attachments.replay_attachments.clear();

    let provider = provider(config(), &Arc::new(ChunkBroker::default()));
    assert_eq!(
        provider.compute_projection_constraints(&with_attachments),
        provider.compute_projection_constraints(&without_attachments)
    );
}

#[test]
fn the_model_family_is_the_name_without_a_snapshot_date() {
    for (model, family) in [
        ("gpt-5.4", "gpt-5.4"),
        (" GPT-5.4-2026-03-05 ", "gpt-5.4"),
        ("gpt-5.4-mini", "gpt-5.4-mini"),
        ("gpt-5.4-2026-3-05", "gpt-5.4-2026-3-05"),
        ("-2026-03-05", "-2026-03-05"),
        ("ü-2026-03-05", "ü"),
        ("", ""),
    ] {
        assert_eq!(model_family(model), family, "{model}");
    }
}

fn malformed(result: Result<ProviderTurnResult, AzureError>) -> String {
    match result {
        Err(AzureError::MalformedResponse(message)) => message,
        other => panic!("expected a malformed response, got {other:?}"),
    }
}

fn has_finished(events: &[ProviderEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )
    })
}

async fn run_body(body: &str) -> (Result<ProviderTurnResult, AzureError>, Vec<ProviderEvent>) {
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, body);
    let provider = provider(config(), &broker).with_retry_policy(RetryPolicy::no_retry());
    run(&provider, first_plan()).await
}

#[tokio::test]
async fn a_stream_that_ends_too_early_is_an_error() {
    // The arguments of the call were still to come, so it must not run without any.
    let call = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
            "arguments": ""
        }
    }));
    let (result, events) = run_body(&call).await;
    assert!(malformed(result).contains("ended before"));
    assert!(!has_finished(&events));

    // The last frame counts without a blank line after it.
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    let (result, _) = run_body(&format!("data: {completed}")).await;
    assert_eq!(result.unwrap().response_id.as_deref(), Some("resp_1"));
}

#[tokio::test]
async fn a_call_that_the_token_limit_cut_off_does_not_run() {
    let run_call = |arguments: &str| {
        let response = json!({
            "id": "resp_1", "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": arguments
            }]
        });
        async move { run_body(&response.to_string()).await }
    };
    for arguments in ["", "{\"path\":"] {
        let (result, events) = run_call(arguments).await;
        assert!(malformed(result).contains("inside the arguments"));
        assert!(!has_finished(&events));
    }

    // The limit came after the last call was complete.
    let (result, _) = run_call("{\"n\":1}").await;
    assert_eq!(
        result.unwrap().tool_calls[0].arguments_json,
        json!({"n": 1})
    );
}

#[tokio::test]
async fn items_with_new_ids_in_the_complete_response_are_stored_once() {
    let call = |id: &str| {
        json!({
            "type": "function_call", "id": id, "call_id": "call_1", "name": "read_file",
            "arguments": "{\"path\":\"a.rs\"}"
        })
    };
    let body = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_a",
            "delta": "Hello"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 1, "item": call("fc_a")
        })),
        frame(&json!({"type": "response.completed", "response": {
            "id": "resp_1", "status": "completed", "output": [
                {"type": "message", "id": "msg_b",
                 "content": [{"type": "output_text", "text": "Hello"}]},
                call("fc_b")
            ]
        }})),
    ]
    .concat();
    let (result, _) = run_body(&body).await;
    let result = result.unwrap();
    assert_eq!(result.assistant_content.len(), 2);
    assert_eq!(result.assistant_content[0], text("Hello"));
    assert_eq!(result.tool_calls.len(), 1);
}

#[tokio::test]
async fn an_item_after_the_largest_index_is_an_error() {
    let body = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": u64::MAX, "delta": "a"
        })),
        frame(&json!({
            "type": "response.output_item.added",
            "item": {"type": "function_call", "call_id": "call_1", "name": "read_file"}
        })),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}})),
    ]
    .concat();
    malformed(run_body(&body).await.0);
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    let mut config = config();
    config.azure_base_url = Some("https://user:hunter/2@contoso.example.com".to_owned());
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("invalid azure_base_url"), "{message}");
    assert!(!message.contains("hunter"), "{message}");
}

#[tokio::test]
async fn a_call_does_not_run_without_arguments_that_the_last_event_leaves_out() {
    let call = json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
        "arguments": ""
    });
    let added = frame(&json!({
        "type": "response.output_item.added", "output_index": 0, "item": call
    }));
    let delta = frame(&json!({
        "type": "response.function_call_arguments.delta", "output_index": 0,
        "delta": "{\"path\":\"a.rs\"}"
    }));
    let arguments_done = frame(&json!({
        "type": "response.function_call_arguments.done", "output_index": 0, "arguments": ""
    }));
    let completed = frame(&json!({"type": "response.completed", "response": {
        "id": "resp_1", "status": "completed", "output": [call]
    }}));
    let body = [added.as_str(), &delta, &arguments_done, &completed].concat();
    let (result, _) = run_body(&body).await;
    assert_eq!(
        result.unwrap().tool_calls[0].arguments_json,
        json!({"path": "a.rs"})
    );

    // Only the name of the event says that the reply was cut off.
    let incomplete = frame(&json!({
        "type": "response.incomplete", "response": {"id": "resp_1"}
    }));
    let (result, events) = run_body(&[added, incomplete].concat()).await;
    assert!(malformed(result).contains("inside the arguments"));
    assert!(!has_finished(&events));
}

#[tokio::test]
async fn arguments_that_arrive_before_their_call_are_kept() {
    let arguments = "{\"path\":\"a.rs\"}";
    let completed = frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}}));
    for (key, value) in [("output_index", json!(0)), ("item_id", json!("fc_1"))] {
        let mut added = json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": ""
            }
        });
        let mut delta = json!({
            "type": "response.function_call_arguments.delta", "delta": arguments
        });
        let mut done = json!({
            "type": "response.function_call_arguments.done", "arguments": arguments
        });
        for event in [&mut added, &mut delta, &mut done] {
            event[key] = value.clone();
        }
        let added = frame(&added);
        for early in [frame(&delta), frame(&done)] {
            for body in [
                [early.as_str(), &added, &completed].concat(),
                [added.as_str(), &early, &completed].concat(),
            ] {
                let calls = run_body(&body).await.0.unwrap().tool_calls;
                assert_eq!(calls.len(), 1, "{body}");
                assert_eq!(calls[0].arguments_json, json!({"path": "a.rs"}), "{body}");
            }
        }
    }
}

#[tokio::test]
async fn a_done_marker_without_the_final_response_runs_only_complete_calls() {
    let call = |index: u64, arguments: &str| {
        frame(&json!({
            "type": "response.output_item.added", "output_index": index,
            "item": {
                "type": "function_call", "id": format!("fc_{index}"),
                "call_id": format!("call_{index}"), "name": "read_file", "arguments": arguments
            }
        }))
    };
    let marker = "data: [DONE]\n\n";
    for calls in [call(0, ""), [call(0, ""), call(1, "{}")].concat()] {
        let (result, events) = run_body(&[calls.as_str(), marker].concat()).await;
        assert!(malformed(result).contains("inside the arguments"));
        assert!(!has_finished(&events));
    }

    // A call without arguments is complete when the final response says so.
    let completed = frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}}));
    for body in [
        [call(0, "{}").as_str(), marker].concat(),
        [call(0, "").as_str(), &completed, marker].concat(),
    ] {
        let calls = run_body(&body).await.0.unwrap().tool_calls;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments_json, json!({}));
    }

    let hello = frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "delta": "Hello"
    }));
    let (result, _) = run_body(&[hello.as_str(), marker].concat()).await;
    assert_eq!(result.unwrap().assistant_content, [text("Hello")]);
}

#[tokio::test]
async fn reasoning_events_without_output_index_stay_on_their_item_and_keep_following_text() {
    let reasoning_added = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": []}
    }));
    let message_added = frame(&json!({
        "type": "response.output_item.added", "output_index": 1,
        "item": {"type": "message", "id": "msg_1", "content": []}
    }));
    let text_delta = frame(&json!({
        "type": "response.output_text.delta", "output_index": 1, "item_id": "msg_1",
        "delta": "Final answer"
    }));
    let completed = frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1", "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Step 1. Step 2."}]},
                {
                    "type": "message", "id": "msg_1",
                    "content": [{"type": "output_text", "text": "Final answer"}]
                }
            ]
        }
    }));

    // Deltas and done for reasoning without `output_index` must resolve via `item_id` and not
    // spill into `output_index: 1` where the assistant message belongs.
    let body = [
        reasoning_added.as_str(),
        &frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "Step 1. "
        })),
        &frame(&json!({
            "type": "response.reasoning_text.delta", "item_id": "rs_1", "delta": "Step 2."
        })),
        &frame(&json!({
            "type": "response.reasoning_summary_text.done", "item_id": "rs_1",
            "text": "Step 1. Step 2."
        })),
        &message_added,
        &text_delta,
        &completed,
    ]
    .concat();
    let (result, events) = run_body(&body).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Step 1. Step 2.".to_owned(),
                signature: None,
            },
            text("Final answer"),
        ]
    );
    assert!(events.contains(&ProviderEvent::ReasoningDelta {
        delta: "Step 1. ".to_owned()
    }));
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Final answer".to_owned()
    }));

    // `reasoning_summary_text.done` and `reasoning_text.done` without deltas or `output_index`
    // also stay on the reasoning item instead of occupying the next item's index.
    for done_event in [
        "response.reasoning_summary_text.done",
        "response.reasoning_text.done",
    ] {
        let done_only = [
            reasoning_added.as_str(),
            &frame(&json!({
                "type": done_event, "item_id": "rs_1", "text": "Summary"
            })),
            &message_added,
            &text_delta,
            &completed,
        ]
        .concat();
        let (result, _) = run_body(&done_only).await;
        assert_eq!(
            result.unwrap().assistant_content,
            [
                ContentBlock::Reasoning {
                    text: "Summary".to_owned(),
                    signature: None,
                },
                text("Final answer"),
            ],
            "{done_event}"
        );
    }

    // Reasoning deltas without `output_item.added` or `output_index` still stay grouped by
    // `item_id` and keep their signed item on `output_item.done`.
    let reasoning_done =
        format!("data: {{\"type\":\"response.output_item.done\",\"item\":{REASONING_ITEM}}}\n\n");
    let no_added = [
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "Pl"
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "an"
        })),
        reasoning_done,
        message_added.clone(),
        text_delta.clone(),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}})),
    ]
    .concat();
    let (result, _) = run_body(&no_added).await;
    let result = result.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: Some("enc-A".to_owned()),
            },
            text("Final answer"),
        ]
    );
    assert!(
        result
            .replay_attachments
            .iter()
            .any(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
    );

    // Events omitting both `output_index` and `item_id` fall back to the open item of their kind.
    let anonymous = [
        reasoning_added.as_str(),
        &frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "Think "})),
        &frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "more"})),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Think more"}]}
        })),
        &message_added,
        &frame(&json!({"type": "response.output_text.delta", "delta": "Hello "})),
        &frame(&json!({"type": "response.output_text.delta", "delta": "world"})),
        &frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}})),
    ]
    .concat();
    let (result, _) = run_body(&anonymous).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Think more".to_owned(),
                signature: None,
            },
            text("Hello world"),
        ]
    );
}

#[tokio::test]
async fn text_events_without_output_index_do_not_drop_text_after_earlier_items() {
    let reasoning_added = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]}
    }));
    let message_added = frame(&json!({
        "type": "response.output_item.added", "output_index": 1,
        "item": {"type": "message", "id": "msg_1", "content": []}
    }));
    let completed_minimal = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));

    // `output_text.delta` without `output_index` resolves `item_id` instead of defaulting to 0.
    let delta_after_reasoning = [
        reasoning_added.as_str(),
        &message_added,
        &frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hello "
        })),
        &frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "world"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&delta_after_reasoning).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Hello world"),
        ]
    );

    // `output_text.done` without `output_index` resolves `item_id` after a function call at 0.
    let call_added = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
            "arguments": "{\"path\":\"a.rs\"}"
        }
    }));
    let done_after_call = [
        call_added.as_str(),
        &message_added,
        &frame(&json!({
            "type": "response.output_text.done", "item_id": "msg_1", "text": "Done text"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&done_after_call).await;
    let result = result.unwrap();
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.assistant_content.len(), 2);
    assert_eq!(result.assistant_content[1], text("Done text"));

    // `output_text.delta` / `output_text.done` without prior `output_item.added` or
    // `output_index` allocates a fresh slot rather than colliding with reasoning at 0.
    let delta_without_added = [
        reasoning_added.as_str(),
        &frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hello"
        })),
        &frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "!"
        })),
        &frame(&json!({
            "type": "response.output_text.done", "item_id": "msg_1", "text": "Hello!"
        })),
        &frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]},
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "Hello!"}]
                    }
                ]
            }
        })),
    ]
    .concat();
    let (result, _) = run_body(&delta_without_added).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Hello!"),
        ]
    );

    // Distinct `item_id`s without `output_index` produce distinct text items instead of merging.
    let two_messages = [
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "First"
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_2", "delta": "Second"
        })),
        completed_minimal.clone(),
    ]
    .concat();
    let (result, _) = run_body(&two_messages).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [text("First"), text("Second")]
    );

    // An open message announced without an ID accepts the first unknown `item_id` without
    // duplicating itself, while a second distinct `item_id` starts a separate message.
    let anonymous_added_then_ids = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "message", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "First"
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_2", "delta": "Second"
        })),
        completed_minimal.clone(),
    ]
    .concat();
    let (result, _) = run_body(&anonymous_added_then_ids).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [text("First"), text("Second")]
    );

    // Deltas without `output_item.added`, `output_index`, or `item_id` merge cleanly with
    // `response.completed` without duplicating or dropping items.
    let fully_anonymous = [
        frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "Think "})),
        frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "hard"})),
        frame(&json!({"type": "response.output_text.delta", "delta": "Answer"})),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Think hard"}]},
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "Answer"}]
                    }
                ]
            }
        })),
    ]
    .concat();
    let (result, _) = run_body(&fully_anonymous).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Think hard".to_owned(),
                signature: None,
            },
            text("Answer"),
        ]
    );

    // Checked index allocation still rejects overflow after `u64::MAX`.
    let overflow = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": u64::MAX, "delta": "a"
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "b"
        })),
        completed_minimal,
    ]
    .concat();
    malformed(run_body(&overflow).await.0);
}

#[tokio::test]
async fn explicit_output_index_collision_with_another_kind_preserves_text_reasoning_and_items() {
    let reasoning_at_0 = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]}
    }));
    let completed_minimal = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));

    // 1. `output_text.delta` colliding on `output_index: 0` (occupied by reasoning) must emit
    // `TextDelta` and keep the text in an item of its own rather than silently dropping it.
    let colliding_text_deltas = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
            "delta": "Hello"
        })),
        &frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
            "delta": " world"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, events) = run_body(&colliding_text_deltas).await;
    let result = result.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Hello world"),
        ]
    );
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Hello".to_owned(),
    }));
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: " world".to_owned(),
    }));

    // 2. `output_text.done` colliding on `output_index: 0` without deltas preserves the text.
    let colliding_text_done = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.output_text.done", "output_index": 0, "item_id": "msg_1",
            "text": "Done text"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&colliding_text_done).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Done text"),
        ]
    );

    // 3. Reasoning delta and done colliding on `output_index: 0` (occupied by a message) emit
    // `ReasoningDelta` and preserve both items.
    let message_at_0 = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "message", "id": "msg_0", "content": [{"type": "output_text", "text": "Hi"}]}
    }));
    let colliding_reasoning_delta = [
        message_at_0.as_str(),
        &frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": "rs_1",
            "delta": "Thinking"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, events) = run_body(&colliding_reasoning_delta).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            text("Hi"),
            ContentBlock::Reasoning {
                text: "Thinking".to_owned(),
                signature: None,
            },
        ]
    );
    assert!(events.contains(&ProviderEvent::ReasoningDelta {
        delta: "Thinking".to_owned(),
    }));

    let colliding_reasoning_done = [
        message_at_0.as_str(),
        &frame(&json!({
            "type": "response.reasoning_summary_text.done", "output_index": 0, "item_id": "rs_1",
            "text": "Summary"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&colliding_reasoning_done).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            text("Hi"),
            ContentBlock::Reasoning {
                text: "Summary".to_owned(),
                signature: None,
            },
        ]
    );

    // 4. `output_item.done` for `message`, `reasoning`, `function_call`, and `web_search_call`
    // colliding on `output_index: 0` preserves every item without overwriting or dropping any.
    let colliding_items = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "message", "id": "msg_1",
                "content": [{"type": "output_text", "text": "Answer"}]
            }
        })),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "completed"}
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&colliding_items).await;
    let result = result.unwrap();
    assert_eq!(result.assistant_content.len(), 4);
    assert_eq!(
        result.assistant_content[0],
        ContentBlock::Reasoning {
            text: "Plan".to_owned(),
            signature: None,
        }
    );
    assert_eq!(result.assistant_content[1], text("Answer"));
    assert_eq!(result.tool_calls.len(), 2);
    assert_eq!(result.tool_calls[0].tool_name, "read_file");
    assert_eq!(result.tool_calls[1].tool_name, "web_search_call");

    // 5. An overlong `item_id` (>256 bytes) is ignored for non-call items and skipped item types,
    // while tool calls continue to fail closed on contract validation.
    let bad_id = "x".repeat(300);
    let overlong_non_call_stream = [
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": bad_id,
            "delta": "Think"
        })),
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 1, "item_id": bad_id,
            "delta": "Hello"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 2,
            "item": {"type": "mcp_list_tools", "id": bad_id}
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": bad_id, "summary": [{"text": "Think"}]},
                    {
                        "type": "message", "id": bad_id,
                        "content": [{"type": "output_text", "text": "Hello"}]
                    },
                    {"type": "mcp_list_tools", "id": bad_id}
                ]
            }
        })),
    ]
    .concat();
    let (result, _) = run_body(&overlong_non_call_stream).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Think".to_owned(),
                signature: None,
            },
            text("Hello"),
        ]
    );

    for invalid_call_frame in [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": bad_id, "call_id": "call_1",
                "name": "read_file", "arguments": "{}"
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "item_id": bad_id, "delta": "{}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"type": "web_search_call", "id": bad_id, "status": "completed"}
        })),
    ] {
        let invalid_call_stream = [invalid_call_frame, completed_minimal.clone()].concat();
        let (result, _) = run_body(&invalid_call_stream).await;
        assert!(matches!(result, Err(AzureError::Contract(_))));
    }
}

#[tokio::test]
async fn colliding_item_at_index_zero_does_not_displace_subsequent_calls_or_messages() {
    let reasoning_at_0 = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]}
    }));
    let colliding_text_at_0 = frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
        "delta": "First"
    }));
    let completed_minimal = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));

    // 1. Two function calls arriving via `output_item.done` at indices 1 and 2 after a colliding
    // message at index 0 must keep their own slots with zero `ConflictingCallId`.
    let calls_via_done = [
        reasoning_at_0.as_str(),
        &colliding_text_at_0,
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 1,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 2,
            "item": {
                "type": "function_call", "id": "fc_2", "call_id": "call_2",
                "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"
            }
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&calls_via_done).await;
    let result = result.unwrap();
    assert_eq!(
        result.assistant_content[..2],
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("First"),
        ]
    );
    assert_eq!(result.tool_calls.len(), 2);
    assert_eq!(
        result.tool_calls[0].provider_call_id,
        Some(ProviderCallId::new("call_1").unwrap())
    );
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
    assert_eq!(
        result.tool_calls[1].provider_call_id,
        Some(ProviderCallId::new("call_2").unwrap())
    );
    assert_eq!(result.tool_calls[1].arguments_json, json!({"path": "b.rs"}));

    // 2. When `function_call_arguments.done` for index 2 arrives before its `output_item.added`
    // (with or without `item_id`), arguments stay isolated from the call at index 1.
    for second_args_done in [
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 2,
            "item_id": "fc_2", "arguments": "{\"path\":\"b.rs\"}"
        })),
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 2,
            "arguments": "{\"path\":\"b.rs\"}"
        })),
    ] {
        let early_second_args = [
            reasoning_at_0.as_str(),
            &colliding_text_at_0,
            &frame(&json!({
                "type": "response.output_item.added", "output_index": 1,
                "item": {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
                }
            })),
            &second_args_done,
            &frame(&json!({
                "type": "response.output_item.added", "output_index": 2,
                "item": {
                    "type": "function_call", "id": "fc_2", "call_id": "call_2",
                    "name": "read_file", "arguments": ""
                }
            })),
            &completed_minimal,
        ]
        .concat();
        let (result, _) = run_body(&early_second_args).await;
        let result = result.unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(
            result.tool_calls[0].provider_call_id,
            Some(ProviderCallId::new("call_1").unwrap())
        );
        assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
        assert_eq!(
            result.tool_calls[1].provider_call_id,
            Some(ProviderCallId::new("call_2").unwrap())
        );
        assert_eq!(result.tool_calls[1].arguments_json, json!({"path": "b.rs"}));
    }

    // 3. A second message at index 1 stays distinct from the colliding message at `(0, 1)` and
    // is not duplicated when `response.completed` repeats the full output array.
    let second_message_at_1 = [
        reasoning_at_0.as_str(),
        &colliding_text_at_0,
        &frame(&json!({
            "type": "response.output_text.delta", "output_index": 1, "item_id": "msg_2",
            "delta": "Second"
        })),
        &frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]},
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "First"}]
                    },
                    {
                        "type": "message", "id": "msg_2",
                        "content": [{"type": "output_text", "text": "Second"}]
                    }
                ]
            }
        })),
    ]
    .concat();
    let (result, _) = run_body(&second_message_at_1).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("First"),
            text("Second"),
        ]
    );
}

#[tokio::test]
async fn function_call_colliding_with_reasoning_at_index_zero_receives_streamed_arguments() {
    let reasoning_at_0 = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]}
    }));
    let completed_minimal = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));

    // 1. `output_item.added` moves the colliding function call to `(0, 1)`; subsequent
    // `function_call_arguments.delta` (both with and without `item_id`) and
    // `function_call_arguments.done` at `output_index: 0` resolve to `(0, 1)`.
    let added_then_args = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "item_id": "fc_1", "delta": "{\"path\":"
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "delta": "\"a.rs\"}"
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 0,
            "item_id": "fc_1", "arguments": "{\"path\":\"a.rs\"}"
        })),
        &frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, events) = run_body(&added_then_args).await;
    let result = result.unwrap();
    assert_eq!(result.assistant_content.len(), 2);
    assert_eq!(
        result.assistant_content[0],
        ContentBlock::Reasoning {
            text: "Plan".to_owned(),
            signature: None,
        }
    );
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].tool_name, "read_file");
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } if delta_json == "{\"path\":"
    )));

    // 2. Argument deltas arriving before `output_item.added` on a colliding `output_index: 0`
    // allocate `(0, 1)` and merge cleanly when `output_item.added` arrives.
    let early_args_colliding = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "item_id": "fc_1", "delta": "{\"path\":\"b.rs\"}"
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 0,
            "item_id": "fc_1", "arguments": "{\"path\":\"b.rs\"}"
        })),
        &frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&early_args_colliding).await;
    let result = result.unwrap();
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "b.rs"}));

    // 3. A call at index 1 following a colliding text item at index 0 receives its arguments at
    // `(1, 0)` without colliding with the moved text item.
    let call_after_colliding_text = [
        reasoning_at_0.as_str(),
        &frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
            "delta": "Checking"
        })),
        &frame(&json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 1,
            "item_id": "fc_1", "delta": "{\"path\":\"c.rs\"}"
        })),
        &frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 1,
            "item_id": "fc_1", "arguments": "{\"path\":\"c.rs\"}"
        })),
        &completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&call_after_colliding_text).await;
    let result = result.unwrap();
    assert_eq!(
        result.assistant_content[..2],
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Checking"),
        ]
    );
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "c.rs"}));
}

#[tokio::test]
async fn streamed_deltas_without_output_index_merge_with_done_item_carrying_explicit_index() {
    let completed_minimal = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));
    let completed_with_output = frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1", "status": "completed",
            "output": [{
                "type": "message", "id": "msg_1",
                "content": [{"type": "output_text", "text": "Hello world"}]
            }]
        }
    }));

    for completed in [&completed_minimal, &completed_with_output] {
        let body = [
            frame(&json!({
                "type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hello "
            })),
            frame(&json!({
                "type": "response.output_text.delta", "item_id": "msg_1", "delta": "world"
            })),
            frame(&json!({
                "type": "response.output_item.done", "output_index": 1,
                "item": {
                    "type": "message", "id": "msg_1",
                    "content": [{"type": "output_text", "text": "Hello world"}]
                }
            })),
            completed.clone(),
        ]
        .concat();
        let (result, _) = run_body(&body).await;
        assert_eq!(result.unwrap().assistant_content, [text("Hello world")]);
    }

    // Reasoning deltas omitting `output_index` also merge with `output_item.done` carrying
    // `output_index: 1` and preserve the signed reasoning attachment without duplication.
    let reasoning_done = format!(
        "data: {{\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{REASONING_ITEM}}}\n\n"
    );
    let reasoning_body = [
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "Pl"
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "an"
        })),
        reasoning_done,
        completed_minimal,
    ]
    .concat();
    let (result, _) = run_body(&reasoning_body).await;
    let result = result.unwrap();
    assert_eq!(
        result.assistant_content,
        [ContentBlock::Reasoning {
            text: "Plan".to_owned(),
            signature: Some("enc-A".to_owned()),
        }]
    );
    assert!(
        result
            .replay_attachments
            .iter()
            .any(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
    );
}

#[tokio::test]
async fn repeated_function_call_with_different_output_index_and_arguments_is_rejected_as_duplicate()
{
    let call_first_done = frame(&json!({
        "type": "response.output_item.done", "output_index": 0,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
        }
    }));
    let call_second_done = frame(&json!({
        "type": "response.output_item.done", "output_index": 1,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"
        }
    }));

    // 1. Repeated `output_item.done` with same item_id + call_id at another output_index and
    // different arguments must fail with `DuplicateCallId` regardless of `response.completed.output`.
    for completed in [
        frame(
            &json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}}),
        ),
        frame(&json!({
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "output": []}
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [{
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"
                }]
            }
        })),
    ] {
        let body = [call_first_done.as_str(), &call_second_done, &completed].concat();
        let (result, events) = run_body(&body).await;
        assert!(
            matches!(
                result,
                Err(AzureError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateCallId,
                    ..
                })
            ),
            "expected DuplicateCallId for repeated call, got {result:?}"
        );
        assert!(!has_finished(&events));
    }

    // 2. Repeated `function_call_arguments.done` at another output_index with different arguments
    // also fails closed with `DuplicateCallId`.
    let repeated_args_done = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 0,
            "item_id": "fc_1", "arguments": "{\"path\":\"a.rs\"}"
        })),
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 1,
            "item_id": "fc_1", "arguments": "{\"path\":\"b.rs\"}"
        })),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}})),
    ]
    .concat();
    let (result, events) = run_body(&repeated_args_done).await;
    assert!(matches!(
        result,
        Err(AzureError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            ..
        })
    ));
    assert!(!has_finished(&events));

    // 3. Streaming argument deltas at another output_index after final arguments were recorded
    // also fails closed with `DuplicateCallId`.
    let repeated_args_delta = [
        call_first_done.as_str(),
        &frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 1,
            "item_id": "fc_1", "delta": "{\"path\":\"b.rs\"}"
        })),
        &frame(&json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}})),
    ]
    .concat();
    let (result, events) = run_body(&repeated_args_delta).await;
    assert!(matches!(
        result,
        Err(AzureError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            ..
        })
    ));
    assert!(!has_finished(&events));

    // 4. Legitimate index drift (e.g. announced at index 0, finished at index 1 with the same
    // arguments) remains accepted and executes once.
    let same_args_drifted_index = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 0,
            "item_id": "fc_1", "arguments": "{\"path\":\"a.rs\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 1,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{ \"path\": \"a.rs\" }"
            }
        })),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}})),
    ]
    .concat();
    let (result, _) = run_body(&same_args_drifted_index).await;
    let result = result.unwrap();
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
}

#[tokio::test]
async fn parallel_function_calls_reusing_same_output_index_preserve_both_when_ids_differ() {
    let completed = frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1", "status": "completed",
            "output": [
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
                },
                {
                    "type": "function_call", "id": "fc_2", "call_id": "call_2",
                    "name": "list_dir", "arguments": "{\"path\":\"src\"}"
                }
            ]
        }
    }));

    // Parallel calls sharing `output_index: 0` with distinct `(item_id, call_id)` get separate
    // collision slots and keep their streamed arguments isolated.
    let parallel_same_index = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "item_id": "fc_1", "delta": "{\"path\":\"a.rs\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_2", "call_id": "call_2",
                "name": "list_dir", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "item_id": "fc_2", "delta": "{\"path\":\"src\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_2", "call_id": "call_2",
                "name": "list_dir", "arguments": "{\"path\":\"src\"}"
            }
        })),
        completed,
    ]
    .concat();
    let (result, _) = run_body(&parallel_same_index).await;
    let result = result.unwrap();
    assert_eq!(result.tool_calls.len(), 2);
    assert_eq!(
        result.tool_calls[0].provider_call_id,
        Some(ProviderCallId::new("call_1").unwrap())
    );
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
    assert_eq!(
        result.tool_calls[1].provider_call_id,
        Some(ProviderCallId::new("call_2").unwrap())
    );
    assert_eq!(result.tool_calls[1].arguments_json, json!({"path": "src"}));

    // Reasoning deltas with rotating item_ids at the same output_index (LiteLLM behavior) still
    // coalesce into a single reasoning item rather than splitting into collision slots.
    let rotating_reasoning_ids = [
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": "rs_a",
            "delta": "Step 1. "
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": "rs_b",
            "delta": "Step 2."
        })),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}})),
    ]
    .concat();
    let (result, _) = run_body(&rotating_reasoning_ids).await;
    assert_eq!(
        result.unwrap().assistant_content,
        [ContentBlock::Reasoning {
            text: "Step 1. Step 2.".to_owned(),
            signature: None,
        }]
    );
}

#[tokio::test]
async fn real_server_omitted_and_colliding_output_index_streams_preserve_all_items() {
    // 1. llama.cpp (ggml-org/llama.cpp#30863): omits `output_index` on every stream event.
    let llama_cpp_stream = [
        frame(&json!({
            "type": "response.output_item.added",
            "item": {"type": "reasoning", "id": "rs_1", "summary": []}
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "Check file"
        })),
        frame(&json!({
            "type": "response.output_item.done",
            "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Check file"}]}
        })),
        frame(&json!({
            "type": "response.output_item.added",
            "item": {"type": "message", "id": "msg_1", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "Reading now."
        })),
        frame(&json!({
            "type": "response.output_item.done",
            "item": {
                "type": "message", "id": "msg_1",
                "content": [{"type": "output_text", "text": "Reading now."}]
            }
        })),
        frame(&json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.delta", "item_id": "fc_1",
            "delta": "{\"path\":\"Cargo.toml\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"
            }
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_llama", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Check file"}]},
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "Reading now."}]
                    },
                    {
                        "type": "function_call", "id": "fc_1", "call_id": "call_1",
                        "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"
                    }
                ]
            }
        })),
    ]
    .concat();
    let (llama_res, _) = run_body(&llama_cpp_stream).await;
    let llama_res = llama_res.unwrap();
    assert_eq!(llama_res.assistant_content.len(), 3);
    assert_eq!(llama_res.assistant_content[1], text("Reading now."));
    assert_eq!(llama_res.tool_calls.len(), 1);
    assert_eq!(
        llama_res.tool_calls[0].arguments_json,
        json!({"path": "Cargo.toml"})
    );

    // 2. Ollama (ollama/ollama#18798): reuses `output_index: 0` for text and the function call.
    let ollama_stream = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "message", "id": "msg_1", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
            "delta": "Let me inspect that."
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "message", "id": "msg_1",
                "content": [{"type": "output_text", "text": "Let me inspect that."}]
            }
        })),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_1",
            "delta": "{\"path\":\"src/lib.rs\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"
            }
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_ollama", "status": "completed",
                "output": [
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "Let me inspect that."}]
                    },
                    {
                        "type": "function_call", "id": "fc_1", "call_id": "call_1",
                        "name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"
                    }
                ]
            }
        })),
    ]
    .concat();
    let (ollama_res, _) = run_body(&ollama_stream).await;
    let ollama_res = ollama_res.unwrap();
    assert_eq!(ollama_res.assistant_content.len(), 2);
    assert_eq!(
        ollama_res.assistant_content[0],
        text("Let me inspect that.")
    );
    assert_eq!(ollama_res.tool_calls.len(), 1);
    assert_eq!(
        ollama_res.tool_calls[0].arguments_json,
        json!({"path": "src/lib.rs"})
    );

    // 3. 9Router (decolua/9router#2611): uses `output_index: 0` for reasoning, message, and first call.
    let nine_router_stream = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": []}
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": "rs_1",
            "delta": "Plan"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]}
        })),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "message", "id": "msg_1", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_1",
            "delta": "Working on it."
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "message", "id": "msg_1",
                "content": [{"type": "output_text", "text": "Working on it."}]
            }
        })),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": ""
            }
        })),
        frame(&json!({
            "type": "response.function_call_arguments.done", "output_index": 0, "item_id": "fc_1",
            "arguments": "{\"path\":\"README.md\"}"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"README.md\"}"
            }
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_9router", "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [{"text": "Plan"}]},
                    {
                        "type": "message", "id": "msg_1",
                        "content": [{"type": "output_text", "text": "Working on it."}]
                    },
                    {
                        "type": "function_call", "id": "fc_1", "call_id": "call_1",
                        "name": "read_file", "arguments": "{\"path\":\"README.md\"}"
                    }
                ]
            }
        })),
    ]
    .concat();
    let (nr_res, _) = run_body(&nine_router_stream).await;
    let nr_res = nr_res.unwrap();
    assert_eq!(nr_res.assistant_content.len(), 3);
    assert_eq!(
        nr_res.assistant_content[0],
        ContentBlock::Reasoning {
            text: "Plan".to_owned(),
            signature: None,
        }
    );
    assert_eq!(nr_res.assistant_content[1], text("Working on it."));
    assert_eq!(nr_res.tool_calls.len(), 1);
    assert_eq!(
        nr_res.tool_calls[0].arguments_json,
        json!({"path": "README.md"})
    );
}

#[tokio::test]
async fn cancelled_responses_suppress_host_tool_calls_and_continuations() {
    let has_proposed_tool = |events: &[ProviderEvent]| {
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    };

    let json_response = |status: &str, arguments: &str| {
        json!({
            "id": "resp_1",
            "status": status,
            "output": [{
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": arguments
            }]
        })
        .to_string()
    };

    // Control: a completed response proposes the host tool call.
    let (control, control_events) = run_body(&json_response("completed", "")).await;
    let control = control.unwrap();
    assert_eq!(control.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(control.tool_calls.len(), 1);
    assert!(has_proposed_tool(&control_events));

    // A cancelled response never proposes tool calls, replay attachments, or a continuation.
    for arguments in ["", "{\"force\":", "{\"force\":true}"] {
        let (result, events) = run_body(&json_response("cancelled", arguments)).await;
        let result = result.unwrap();
        assert_eq!(
            result.finish_reason,
            ProviderFinishReason::Cancelled,
            "args={arguments}"
        );
        assert!(result.tool_calls.is_empty(), "args={arguments}");
        assert_eq!(result.continuation, None);
        assert_eq!(
            result.replay_attachments,
            [] as [oms_contracts::ReplayAttachment; 0]
        );
        assert!(
            !result
                .assistant_content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolCall(_)))
        );
        assert!(!has_proposed_tool(&events));
    }

    // `status: "incomplete"` with `reason: "cancelled"` suppresses host tool calls cleanly.
    let incomplete_cancelled = json!({
        "id": "resp_inc",
        "status": "incomplete",
        "incomplete_details": {"reason": "cancelled"},
        "output": [{
            "id": "fc_1", "type": "function_call", "call_id": "call_1",
            "name": "cleanup", "arguments": "{\"force\":true}"
        }]
    })
    .to_string();
    let (result, events) = run_body(&incomplete_cancelled).await;
    let result = result.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
    assert_eq!(result.continuation, None);
    assert!(!has_proposed_tool(&events));

    // Defensive streaming `response.cancelled` (with or without trailing `[DONE]`) keeps partial
    // text, suppresses host tool calls, and drops continuation.
    for arguments in ["", "{\"force\":true}"] {
        let partial = frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "delta": "Partial"
        }));
        let added = frame(&json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": {
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": arguments
            }
        }));
        let cancelled = frame(&json!({
            "type": "response.cancelled",
            "response": {"id": "resp_1", "status": "cancelled"}
        }));
        for body in [
            [partial.as_str(), &added, &cancelled].concat(),
            [partial.as_str(), &added, &cancelled, "data: [DONE]\n\n"].concat(),
        ] {
            let (result, events) = run_body(&body).await;
            let result = result.unwrap();
            assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
            assert_eq!(result.assistant_content, [text("Partial")]);
            assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
            assert_eq!(result.continuation, None);
            assert!(!has_proposed_tool(&events));
        }
    }
}

#[tokio::test]
async fn documented_incomplete_limit_reasons_preserve_streamed_text_with_length_finish() {
    for reason in [
        "max_output_tokens",
        "max_messages",
        "reasoning_deadline_exceeded",
    ] {
        let body = [
            frame(&json!({
                "type": "response.output_text.delta", "output_index": 0, "delta": "Partial "
            })),
            frame(&json!({
                "type": "response.output_text.delta", "output_index": 0, "delta": "answer"
            })),
            frame(&json!({
                "type": "response.incomplete",
                "response": {
                    "id": "resp_limit",
                    "status": "incomplete",
                    "incomplete_details": {"reason": reason}
                }
            })),
        ]
        .concat();
        let (result, events) = run_body(&body).await;
        let result = result.unwrap_or_else(|err| panic!("reason={reason} failed: {err:?}"));
        assert_eq!(
            result.finish_reason,
            ProviderFinishReason::Length,
            "reason={reason}"
        );
        assert_eq!(
            result.assistant_content,
            [text("Partial answer")],
            "reason={reason}"
        );
        assert!(has_finished(&events), "reason={reason}");
    }
}

#[tokio::test]
async fn non_terminal_and_unknown_response_statuses_fail_closed() {
    let json_response = |status: &str, arguments: &str| {
        json!({
            "id": "resp_1",
            "status": status,
            "output": [{
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": arguments
            }]
        })
        .to_string()
    };

    for status in ["queued", "in_progress", "aborted"] {
        for arguments in ["", "{\"force\":", "{\"force\":true}"] {
            let (result, events) = run_body(&json_response(status, arguments)).await;
            let message = malformed(result);
            assert!(
                message.contains(status),
                "status={status} args={arguments} got={message}"
            );
            assert!(!has_finished(&events), "status={status} args={arguments}");
        }
    }
}

#[tokio::test]
async fn unexpected_incomplete_reasons_fail_closed_and_name_the_reason() {
    for (status, reason) in [
        ("incomplete", "upstream_error"),
        ("incomplete", "steered"),
        ("completed", "upstream_error"),
    ] {
        let body = json!({
            "id": "resp_inc",
            "status": status,
            "incomplete_details": {"reason": reason},
            "output": [{
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": "{\"force\":true}"
            }]
        })
        .to_string();
        let (result, events) = run_body(&body).await;
        let message = malformed(result);
        assert!(
            message.contains(reason),
            "status={status} reason={reason} got={message}"
        );
        assert!(!has_finished(&events), "status={status} reason={reason}");
    }
}

#[tokio::test]
async fn an_unexpected_ending_is_not_retried_as_a_transient_error() {
    for ending in [
        json!({"status": "incomplete", "incomplete_details": {"reason": "server_error"}}),
        json!({"status": "completed", "incomplete_details": {"reason": "rate_limit_exceeded"}}),
        json!({"status": "overloaded"}),
    ] {
        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(200, &ending.to_string());
        broker.push_body(200, &text_turn_sse("resp_retry"));

        let (result, events) = run(&provider(config(), &broker), first_plan()).await;
        malformed(result);
        assert_eq!(broker.bodies().len(), 1, "ending={ending}");
        assert!(!has_finished(&events), "ending={ending}");
    }
}

#[tokio::test]
async fn an_ending_of_the_wrong_type_does_not_run_tool_calls() {
    let call = json!([{
        "id": "fc_1", "type": "function_call", "call_id": "call_1",
        "name": "cleanup", "arguments": "{\"force\":true}"
    }]);
    let endings = [
        ("status", json!(7)),
        ("status", json!(["cancelled"])),
        ("incomplete_details", json!("cancelled")),
        ("incomplete_details", json!({"reason": ["cancelled"]})),
    ];
    for (field, value) in endings {
        let mut response = json!({"id": "resp_1", "status": "completed", "output": call});
        response[field] = value;
        let completed = json!({"type": "response.completed", "response": response});

        for body in [response.to_string(), frame(&completed)] {
            let (result, events) = run_body(&body).await;
            malformed(result);
            assert!(!has_finished(&events), "body={body}");
        }
    }
}

#[tokio::test]
async fn an_ending_without_a_value_counts_as_completed() {
    for ending in [
        json!({}),
        json!({"status": null, "incomplete_details": null}),
        json!({"status": "completed", "incomplete_details": {"reason": null}}),
    ] {
        let mut response = ending.clone();
        response["id"] = json!("resp_1");
        response["output"] = json!([{
            "id": "fc_1", "type": "function_call", "call_id": "call_1",
            "name": "cleanup", "arguments": "{\"force\":true}"
        }]);
        let (result, _) = run_body(&response.to_string()).await;
        let result = result.unwrap();
        assert_eq!(
            result.finish_reason,
            ProviderFinishReason::ToolCalls,
            "ending={ending}"
        );
    }
}

#[tokio::test]
async fn blank_response_status_preserves_valid_tool_calls() {
    for blank in ["", "   "] {
        let body = json!({
            "id": "resp_blank",
            "status": blank,
            "output": [{
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": "{\"force\":true}"
            }]
        })
        .to_string();
        let (result, events) = run_body(&body).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
        assert_eq!(result.tool_calls.len(), 1);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
        );
    }
}
