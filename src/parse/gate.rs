//! Event-gate forwarding helpers for streamed Azure `OpenAI` Responses turns (`R9`, `R13`,
//! `CS-85`).

use oms_contracts::ProviderEvent;
use oms_provider_support::retry::EventGate;

use super::{ParseContext, accumulator::StreamAccumulator};
use crate::error::AzureError;

pub(super) async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    sink: &mut EventGate<'_>,
) -> Result<(), AzureError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            sink,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

pub(super) async fn send_event(
    sink: &mut EventGate<'_>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    sink.send(event).await.map_err(AzureError::from)
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ProviderFinishReason, ProviderTurnResult, TokenUsage};
    use tokio::sync::mpsc;

    use super::*;

    #[tokio::test]
    async fn pre_delta_event_gate_fails_closed_when_receiver_is_closed() {
        let (event_tx, event_rx) = mpsc::channel(4);
        drop(event_rx);

        let mut gate = EventGate::pre_delta(&event_tx);
        let ack_err = send_event(
            &mut gate,
            ProviderEvent::RequestAcknowledged {
                response_id: Some("resp_closed".to_owned()),
                acknowledged_at_unix_ms: 1_700_800_000_000,
            },
        )
        .await
        .unwrap_err();
        assert_eq!(ack_err, AzureError::StreamReceiverClosed);

        let usage_err = send_event(&mut gate, ProviderEvent::UsageUpdate(TokenUsage::default()))
            .await
            .unwrap_err();
        assert_eq!(usage_err, AzureError::StreamReceiverClosed);

        let completed_err = send_event(
            &mut gate,
            ProviderEvent::Completed(ProviderTurnResult {
                response_id: Some("resp_closed".to_owned()),
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Stop,
                usage: TokenUsage::default(),
                replay_attachments: Vec::new(),
                continuation: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(completed_err, AzureError::StreamReceiverClosed);
    }
}
