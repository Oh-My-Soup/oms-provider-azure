//! Event-gate forwarding helpers and receiver-closure racing for streamed Azure `OpenAI`
//! Responses turns (`R9`, `R13`, `CS-85`).

use std::{
    future::{Future, poll_fn},
    pin::pin,
    task::Poll,
};

use oms_contracts::ProviderEvent;
use oms_provider_support::retry::EventGate;
use tokio::sync::mpsc;

use super::{ParseContext, accumulator::StreamAccumulator};
use crate::error::AzureError;

/// Race `future` against downstream [`ProviderEvent`] receiver closure, aborting immediately
/// with [`AzureError::StreamReceiverClosed`] if the caller drops the receiver.
pub(crate) async fn race_receiver_closed<T>(
    future: impl Future<Output = T>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<T, AzureError> {
    if event_tx.is_closed() {
        return Err(AzureError::StreamReceiverClosed);
    }
    let mut pinned_future = pin!(future);
    let mut closed_future = pin!(event_tx.closed());
    poll_fn(|context| {
        if closed_future.as_mut().poll(context).is_ready() {
            return Poll::Ready(Err(AzureError::StreamReceiverClosed));
        }
        if let Poll::Ready(output) = pinned_future.as_mut().poll(context) {
            return Poll::Ready(Ok(output));
        }
        Poll::Pending
    })
    .await
}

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
