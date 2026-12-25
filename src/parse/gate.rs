//! Pre-delta event gating, event sink routing, and receiver-closure racing for streamed
//! Azure `OpenAI` Responses turns (`R9`, `R13`).

use std::{
    future::{Future, poll_fn},
    pin::pin,
    task::Poll,
};

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use tokio::sync::mpsc;

use super::{ParseContext, accumulator::StreamAccumulator};
use crate::error::AzureError;

/// Completed gated response awaiting retry/empty-completion commit before flushing terminal events.
pub(crate) struct GatedTurnOutput {
    pub(crate) result: ProviderTurnResult,
    pub(crate) deferred_events: Vec<ProviderEvent>,
    pub(crate) emitted_any_delta: bool,
}

/// Failed gated response carrying whether any observable assistant delta was already forwarded.
pub(crate) struct GatedTurnError {
    pub(crate) error: AzureError,
    pub(crate) emitted_any_delta: bool,
}

/// Pre-delta event gate tracking live assistant deltas while buffering `RequestAcknowledged`
/// and terminal turn events until either a delta streams or the retry loop commits the attempt.
pub(super) struct PreDeltaEventGate<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    pending_ack: Option<ProviderEvent>,
    deferred_terminal: Vec<ProviderEvent>,
    emitted_any_delta: bool,
}

impl<'a> PreDeltaEventGate<'a> {
    pub(super) const fn new(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            pending_ack: None,
            deferred_terminal: Vec::new(),
            emitted_any_delta: false,
        }
    }

    async fn send(&mut self, event: ProviderEvent) -> Result<(), AzureError> {
        if self.event_tx.is_closed() {
            return Err(AzureError::StreamReceiverClosed);
        }
        match event {
            ProviderEvent::RequestAcknowledged { .. } => {
                if self.emitted_any_delta {
                    send_direct(self.event_tx, event).await?;
                } else {
                    self.pending_ack = Some(event);
                }
            }
            ProviderEvent::TextDelta { .. }
            | ProviderEvent::ReasoningDelta { .. }
            | ProviderEvent::ToolCallArgumentsDelta { .. }
            | ProviderEvent::RefusalDiagnostic { .. } => {
                if let Some(ack) = self.pending_ack.take() {
                    send_direct(self.event_tx, ack).await?;
                }
                send_direct(self.event_tx, event).await?;
                self.emitted_any_delta = true;
            }
            ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::UsageUpdate(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
            | ProviderEvent::Completed(_) => {
                if let Some(ack) = self.pending_ack.take() {
                    self.deferred_terminal.push(ack);
                }
                self.deferred_terminal.push(event);
            }
        }
        Ok(())
    }

    pub(super) fn into_parts(mut self) -> (bool, Vec<ProviderEvent>) {
        if let Some(ack) = self.pending_ack.take() {
            self.deferred_terminal.insert(0, ack);
        }
        (self.emitted_any_delta, self.deferred_terminal)
    }
}

/// Sink routing emitted [`ProviderEvent`]s either directly to `mpsc::Sender` or through
/// [`PreDeltaEventGate`].
pub(super) enum EventSink<'a, 'b> {
    Direct(&'a mpsc::Sender<ProviderEvent>),
    Gated(&'a mut PreDeltaEventGate<'b>),
}

impl EventSink<'_, '_> {
    pub(super) const fn event_tx(&self) -> &mpsc::Sender<ProviderEvent> {
        match self {
            Self::Direct(tx) => tx,
            Self::Gated(gate) => gate.event_tx,
        }
    }

    pub(super) fn is_closed(&self) -> bool {
        self.event_tx().is_closed()
    }

    async fn send(&mut self, event: ProviderEvent) -> Result<(), AzureError> {
        match self {
            Self::Direct(tx) => send_direct(tx, event).await,
            Self::Gated(gate) => gate.send(event).await,
        }
    }
}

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
    sink: &mut EventSink<'_, '_>,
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
    sink: &mut EventSink<'_, '_>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    sink.send(event).await
}

async fn send_direct(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AzureError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AzureError::StreamReceiverClosed)
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ProviderFinishReason, TokenUsage};

    use super::*;

    #[tokio::test]
    async fn pre_delta_event_gate_fails_closed_when_receiver_is_closed() {
        let (event_tx, event_rx) = mpsc::channel(4);
        drop(event_rx);

        let mut gate = PreDeltaEventGate::new(&event_tx);
        let ack_err = gate
            .send(ProviderEvent::RequestAcknowledged {
                response_id: Some("resp_closed".to_owned()),
                acknowledged_at_unix_ms: 1_700_800_000_000,
            })
            .await
            .unwrap_err();
        assert_eq!(ack_err, AzureError::StreamReceiverClosed);

        let usage_err = gate
            .send(ProviderEvent::UsageUpdate(TokenUsage::default()))
            .await
            .unwrap_err();
        assert_eq!(usage_err, AzureError::StreamReceiverClosed);

        let completed_err = gate
            .send(ProviderEvent::Completed(ProviderTurnResult {
                response_id: Some("resp_closed".to_owned()),
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Stop,
                usage: TokenUsage::default(),
                replay_attachments: Vec::new(),
                continuation: None,
            }))
            .await
            .unwrap_err();
        assert_eq!(completed_err, AzureError::StreamReceiverClosed);
    }
}
