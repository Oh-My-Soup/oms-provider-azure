//! Streaming guard hooks integrating [`ThinkingLoopDetector`] and [`StreamMarkupHealer`]
//! (`oms_provider_support`) into Azure `OpenAI` Responses SSE and JSON parsing
//! (`CS-35`, `CS-37`).

use std::{collections::HashSet, fmt, sync::Arc};

use oms_contracts::ProviderItemId;
use oms_provider_support::{
    DsmlHealMode, StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind, strip_dsml_argument_leak,
};
use serde_json::Value;

use crate::error::AzureError;

/// Maximum JSON nesting depth inspected when stripping leaked `DSML` tails from tool arguments
/// (`CS-37`).
const MAX_JSON_HEAL_DEPTH: usize = 64;

/// Callback invoked when [`ThinkingLoopDetector`] detects a degenerate reasoning loop.
pub type ThinkingLoopHook =
    Arc<dyn Fn(ThinkingLoopDetection, Option<ThinkingLoopKind>) + Send + Sync>;

/// Callback invoked whenever [`StreamMarkupHealer`] produces healed output or strips leaked markup.
pub type StreamHealHook = Arc<dyn Fn(&StreamHealChunk) + Send + Sync>;

/// Configurable streaming guard hooks attached to [`crate::AzureOpenAiResponsesProvider`] or
/// [`crate::AzureSseParser`].
///
/// Defaults to [`Self::disabled`] so existing callers remain backwards-compatible; call
/// [`Self::standard`] or attach explicit configs/hooks to enable thinking-loop interruption and
/// leaked-markup healing.
#[derive(Clone, Default)]
pub struct AzureStreamGuards {
    /// Optional [`ThinkingLoopConfig`] interrupting degenerate reasoning loops mid-stream.
    pub thinking_loop_config: Option<ThinkingLoopConfig>,
    /// Optional [`StreamHealConfig`] healing leaked `<think>`, Harmony, and `DSML` markup.
    pub stream_heal_config: Option<StreamHealConfig>,
    /// Optional observer invoked when a thinking loop is detected.
    pub on_thinking_loop: Option<ThinkingLoopHook>,
    /// Optional observer invoked on healed stream chunks.
    pub on_stream_heal: Option<StreamHealHook>,
}

impl fmt::Debug for AzureStreamGuards {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AzureStreamGuards")
            .field("thinking_loop_config", &self.thinking_loop_config)
            .field("stream_heal_config", &self.stream_heal_config)
            .field("has_thinking_loop_hook", &self.on_thinking_loop.is_some())
            .field("has_stream_heal_hook", &self.on_stream_heal.is_some())
            .finish()
    }
}

impl AzureStreamGuards {
    /// Disabled guards (zero rewriting, zero loop interruption — direct pass-through).
    pub const fn disabled() -> Self {
        Self {
            thinking_loop_config: None,
            stream_heal_config: None,
            on_thinking_loop: None,
            on_stream_heal: None,
        }
    }

    /// Standard guards enabling both [`ThinkingLoopConfig::default`] and
    /// [`StreamHealConfig::default`].
    pub const fn standard() -> Self {
        Self {
            thinking_loop_config: Some(ThinkingLoopConfig::new()),
            stream_heal_config: Some(StreamHealConfig::new()),
            on_thinking_loop: None,
            on_stream_heal: None,
        }
    }

    /// Enable or disable [`ThinkingLoopDetector`].
    pub const fn with_thinking_loop_config(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.thinking_loop_config = config;
        self
    }

    /// Enable or disable [`StreamMarkupHealer`].
    pub const fn with_stream_heal_config(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_heal_config = config;
        self
    }

    /// Register an observer hook fired when [`ThinkingLoopDetector`] trips.
    pub fn with_thinking_loop_hook(mut self, hook: ThinkingLoopHook) -> Self {
        self.on_thinking_loop = Some(hook);
        self
    }

    /// Register an observer hook fired whenever [`StreamMarkupHealer`] emits healed output or
    /// strips leaked tokens.
    pub fn with_stream_heal_hook(mut self, hook: StreamHealHook) -> Self {
        self.on_stream_heal = Some(hook);
        self
    }

    /// Returns `true` when either thinking-loop detection or stream markup healing is enabled.
    pub const fn is_active(&self) -> bool {
        self.thinking_loop_config.is_some() || self.stream_heal_config.is_some()
    }
}

/// Stateful per-stream runtime guard driver owned by [`crate::AzureSseParser`] and the JSON
/// fallback parser.
pub(super) struct ActiveStreamGuards {
    stream_heal_config: Option<StreamHealConfig>,
    healer: Option<StreamMarkupHealer>,
    active_healer_index: Option<usize>,
    detector: Option<ThinkingLoopDetector>,
    on_thinking_loop: Option<ThinkingLoopHook>,
    on_stream_heal: Option<StreamHealHook>,
    healed_text_indices: HashSet<usize>,
    streamed_reasoning_indices: HashSet<usize>,
}

impl fmt::Debug for ActiveStreamGuards {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ActiveStreamGuards")
            .field("stream_heal_enabled", &self.healer.is_some())
            .field("thinking_loop_enabled", &self.detector.is_some())
            .field("active_healer_index", &self.active_healer_index)
            .field("healed_text_count", &self.healed_text_indices.len())
            .finish_non_exhaustive()
    }
}

impl Default for ActiveStreamGuards {
    fn default() -> Self {
        Self::new(&AzureStreamGuards::disabled())
    }
}

impl ActiveStreamGuards {
    /// Construct a fresh stateful guard runner from `guards`.
    pub(super) fn new(guards: &AzureStreamGuards) -> Self {
        Self {
            stream_heal_config: guards.stream_heal_config,
            healer: guards
                .stream_heal_config
                .map(StreamMarkupHealer::with_config),
            active_healer_index: None,
            detector: guards.thinking_loop_config.map(ThinkingLoopDetector::new),
            on_thinking_loop: guards.on_thinking_loop.clone(),
            on_stream_heal: guards.on_stream_heal.clone(),
            healed_text_indices: HashSet::new(),
            streamed_reasoning_indices: HashSet::new(),
        }
    }

    /// Whether [`StreamMarkupHealer`] is active for this stream.
    pub(super) const fn has_healer(&self) -> bool {
        self.healer.is_some()
    }

    /// Whether `output_index` already had its text deltas routed through [`StreamMarkupHealer`].
    pub(super) fn was_text_item_healed(&self, output_index: usize) -> bool {
        self.healed_text_indices.contains(&output_index)
    }

    /// Whether `output_index` already fed streaming reasoning deltas into [`ThinkingLoopDetector`].
    pub(super) fn was_reasoning_item_streamed(&self, output_index: usize) -> bool {
        self.streamed_reasoning_indices.contains(&output_index)
    }

    /// Record that `output_index` streamed native reasoning deltas and inspect `delta` with
    /// [`ThinkingLoopDetector`].
    pub(super) fn on_native_reasoning_delta(
        &mut self,
        output_index: usize,
        delta: &str,
    ) -> Result<(), AzureError> {
        self.streamed_reasoning_indices.insert(output_index);
        self.inspect_reasoning(delta)
    }

    /// Inspect reasoning text with [`ThinkingLoopDetector`], firing `on_thinking_loop` and
    /// returning [`AzureError::ThinkingLoopDetected`] immediately if a loop is recognized.
    fn inspect_reasoning(&mut self, delta: &str) -> Result<(), AzureError> {
        if delta.is_empty() {
            return Ok(());
        }
        let Some(ref mut detector) = self.detector else {
            return Ok(());
        };
        if let Some(detection) = detector.push(delta) {
            let kind = detector.detection_kind();
            if let Some(ref hook) = self.on_thinking_loop {
                hook(detection, kind);
            }
            return Err(AzureError::ThinkingLoopDetected { detection, kind });
        }
        Ok(())
    }

    /// Feed a streamed text delta belonging to `output_index` through [`StreamMarkupHealer`].
    ///
    /// If a different text item was previously active in the healer, returns its flushed tail
    /// alongside the current item's healed chunk so held-back bytes are never mixed across items.
    pub(super) fn on_text_delta(
        &mut self,
        output_index: usize,
        delta: &str,
    ) -> Result<(Option<(usize, StreamHealChunk)>, StreamHealChunk), AzureError> {
        if delta.is_empty() {
            return Ok((None, StreamHealChunk::default()));
        }
        if self.healer.is_none() {
            return Ok((
                None,
                StreamHealChunk {
                    text_delta: delta.to_owned(),
                    ..StreamHealChunk::default()
                },
            ));
        }

        let switched_tail = match self.active_healer_index {
            Some(prev_index) if prev_index != output_index => self.flush_active_healer()?,
            _ => None,
        };

        self.active_healer_index = Some(output_index);
        self.healed_text_indices.insert(output_index);

        let chunk = self
            .healer
            .as_mut()
            .map_or_else(StreamHealChunk::default, |healer| healer.push(delta));
        self.notify_and_check_healed_chunk(&chunk)?;
        Ok((switched_tail, chunk))
    }

    /// Flush any bytes held back in [`StreamMarkupHealer`] for the currently active text item and
    /// reset the healer cleanly for any subsequent text item.
    pub(super) fn flush_active_healer(
        &mut self,
    ) -> Result<Option<(usize, StreamHealChunk)>, AzureError> {
        let Some(active_index) = self.active_healer_index.take() else {
            return Ok(None);
        };
        let Some(ref mut healer) = self.healer else {
            return Ok(None);
        };
        let tail = healer.flush();
        healer.reset();
        self.notify_and_check_healed_chunk(&tail)?;
        if tail.thinking_delta.is_empty()
            && tail.text_delta.is_empty()
            && tail.stripped_tokens == 0
            && !tail.saw_stray_thinking_close
        {
            Ok(None)
        } else {
            Ok(Some((active_index, tail)))
        }
    }

    /// Discard any bytes held back in [`StreamMarkupHealer`] without emitting deltas or triggering
    /// thinking-loop checks (used when a turn transitions into refusal, content-filter, or
    /// cancellation isolation).
    pub(super) fn discard_active_healer(&mut self) {
        self.active_healer_index = None;
        if let Some(ref mut healer) = self.healer {
            healer.reset();
        }
    }

    /// Flush [`StreamMarkupHealer`] strictly if it is currently tracking `output_index`.
    pub(super) fn flush_healer_for_item(
        &mut self,
        output_index: usize,
    ) -> Result<Option<StreamHealChunk>, AzureError> {
        if self.active_healer_index != Some(output_index) {
            return Ok(None);
        }
        Ok(self.flush_active_healer()?.map(|(_, chunk)| chunk))
    }

    /// Heal a complete text item that arrived without prior `output_text.delta` frames (e.g.,
    /// non-streaming JSON body or `output_item.done`-only stream).
    pub(super) fn heal_complete_text(
        &mut self,
        output_index: usize,
        raw_text: &str,
    ) -> Result<StreamHealChunk, AzureError> {
        let Some(cfg) = self.stream_heal_config else {
            return Ok(StreamHealChunk {
                text_delta: raw_text.to_owned(),
                ..StreamHealChunk::default()
            });
        };
        self.healed_text_indices.insert(output_index);
        let mut one_shot = StreamMarkupHealer::with_config(cfg);
        let mut combined = one_shot.push(raw_text);
        let tail = one_shot.flush();
        combined.thinking_delta.push_str(&tail.thinking_delta);
        combined.text_delta.push_str(&tail.text_delta);
        combined.stripped_tokens = combined
            .stripped_tokens
            .saturating_add(tail.stripped_tokens);
        combined.saw_stray_thinking_close |= tail.saw_stray_thinking_close;
        self.notify_and_check_healed_chunk(&combined)?;
        Ok(combined)
    }

    /// Run a final EOF scan on [`ThinkingLoopDetector`].
    pub(super) fn flush_detector(&mut self) -> Result<(), AzureError> {
        let Some(ref mut detector) = self.detector else {
            return Ok(());
        };
        if let Some(detection) = detector.flush() {
            let kind = detector.detection_kind();
            if let Some(ref hook) = self.on_thinking_loop {
                hook(detection, kind);
            }
            return Err(AzureError::ThinkingLoopDetected { detection, kind });
        }
        Ok(())
    }

    /// Inspect or heal an already-ingested complete response item (message or reasoning) when it
    /// did not arrive via incremental stream deltas.
    pub(super) async fn finalize_ingested_item(
        &mut self,
        acc: &mut super::accumulator::StreamAccumulator,
        item_type: &str,
        output_index: usize,
        emit_healed_reasoning: bool,
        sink: &mut super::gate::EventSink<'_, '_>,
    ) -> Result<(), AzureError> {
        if item_type == "message" && self.has_healer() {
            let raw_text = match acc.items.get(&output_index) {
                Some(super::accumulator::OutputItemState::Text { text, .. })
                    if !text.is_empty() =>
                {
                    Some(text.clone())
                }
                _ => None,
            };
            if let Some(raw_text) = raw_text {
                let healed = self.heal_complete_text(output_index, &raw_text)?;
                if !healed.thinking_delta.is_empty() {
                    acc.push_healed_reasoning(output_index, &healed.thinking_delta);
                    if emit_healed_reasoning {
                        super::gate::send_event(
                            sink,
                            oms_contracts::ProviderEvent::ReasoningDelta {
                                delta: healed.thinking_delta,
                            },
                        )
                        .await?;
                    }
                }
                if let Some(super::accumulator::OutputItemState::Text { text, .. }) =
                    acc.items.get_mut(&output_index)
                {
                    *text = healed.text_delta;
                }
            }
        } else if item_type == "reasoning" && !self.was_reasoning_item_streamed(output_index) {
            let reasoning_text = match acc.items.get(&output_index) {
                Some(super::accumulator::OutputItemState::Reasoning { text, .. })
                    if !text.is_empty() =>
                {
                    Some(text.clone())
                }
                _ => None,
            };
            if let Some(reasoning_text) = reasoning_text {
                self.on_native_reasoning_delta(output_index, &reasoning_text)?;
            }
        }
        Ok(())
    }

    /// Flush any held-back healer bytes for `output_index` directly into `acc` and `sink`.
    pub(super) async fn flush_healed_item_into_sink(
        &mut self,
        acc: &mut super::accumulator::StreamAccumulator,
        output_index: usize,
        item_id: Option<&ProviderItemId>,
        sink: &mut super::gate::EventSink<'_, '_>,
    ) -> Result<(), AzureError> {
        if let Some(tail) = self.flush_healer_for_item(output_index)? {
            if !tail.thinking_delta.is_empty() {
                acc.push_healed_reasoning(output_index, &tail.thinking_delta);
                super::gate::send_event(
                    sink,
                    oms_contracts::ProviderEvent::ReasoningDelta {
                        delta: tail.thinking_delta,
                    },
                )
                .await?;
            }
            if !tail.text_delta.is_empty()
                && acc.push_healed_text_delta(output_index, item_id, &tail.text_delta)
            {
                super::gate::send_event(
                    sink,
                    oms_contracts::ProviderEvent::TextDelta {
                        delta: tail.text_delta,
                    },
                )
                .await?;
            }
        }
        Ok(())
    }

    /// Strip leaked `DSML` parameter tails from parsed tool-call JSON arguments when `DSML`
    /// healing is enabled (`DsmlHealMode::TagsOnly` or `DsmlHealMode::TagsAndEnvelopes`).
    pub(super) fn sanitize_tool_arguments(&self, args: &mut Value) {
        let Some(cfg) = self.stream_heal_config else {
            return;
        };
        if cfg.dsml_mode == DsmlHealMode::Disabled {
            return;
        }
        strip_dsml_leaks_in_value(args, 0);
    }

    fn notify_and_check_healed_chunk(&mut self, chunk: &StreamHealChunk) -> Result<(), AzureError> {
        let non_trivial = !chunk.thinking_delta.is_empty()
            || !chunk.text_delta.is_empty()
            || chunk.stripped_tokens > 0
            || chunk.saw_stray_thinking_close;
        if non_trivial {
            if let Some(ref hook) = self.on_stream_heal {
                hook(chunk);
            }
        }
        if !chunk.thinking_delta.is_empty() {
            self.inspect_reasoning(&chunk.thinking_delta)?;
        }
        Ok(())
    }
}

fn strip_dsml_leaks_in_value(value: &mut Value, depth: usize) {
    if depth >= MAX_JSON_HEAL_DEPTH {
        return;
    }
    match value {
        Value::String(text) => {
            if let Some(cleaned) = strip_dsml_argument_leak(text) {
                let owned = cleaned.to_owned();
                *text = owned;
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_dsml_leaks_in_value(item, depth.saturating_add(1));
            }
        }
        Value::Object(map) => {
            for entry in map.values_mut() {
                strip_dsml_leaks_in_value(entry, depth.saturating_add(1));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}
