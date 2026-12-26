//! Image encoding, aggregate request budgeting, and continuation image-digest tracking.

use std::collections::{BTreeMap, VecDeque};

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, Continuation, MessageRole, ToolOutcome,
    ToolResultBlock,
};
use oms_provider_support::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadResolver,
    resolve_and_encode_image_ref_with_limit,
};
use serde_json::{Value, json};

use super::{EncodeOptions, compute_request_digest, input_items::ImageSet};
use crate::{
    config::{AzureOpenAiResponsesConfig, AzureServiceTier},
    error::AzureError,
};

type ImageKey = (BlobRef, String);

/// Pre-resolved image occurrences for one request.
///
/// Images are resolved newest-first under one aggregate raw-byte budget, then consumed in
/// canonical encoding order. This bounds both resolver allocation and base64 wire memory.
pub(super) struct ImageEncodeContext {
    encoded: BTreeMap<ImageKey, VecDeque<Option<EncodedImageBlock>>>,
}

impl ImageEncodeContext {
    pub(super) fn new(
        messages: &[CanonicalMessage],
        resolver: Option<&dyn ImagePayloadResolver>,
        detail: Option<ImageDetail>,
        max_request_bytes: usize,
    ) -> Result<Self, AzureError> {
        let mut encoded: BTreeMap<ImageKey, VecDeque<Option<EncodedImageBlock>>> = BTreeMap::new();
        let Some(resolver) = resolver else {
            return Ok(Self { encoded });
        };

        let refs = request_image_refs(messages);
        let mut remaining = max_request_bytes;
        for (blob_ref, media_type) in refs.into_iter().rev() {
            let image = encode_image_ref(blob_ref, media_type, resolver, detail, remaining)?;
            if let Some(image) = &image {
                remaining = remaining.saturating_sub(image.raw_byte_len());
            }
            encoded
                .entry((blob_ref.clone(), media_type.to_owned()))
                .or_default()
                .push_front(image);
        }
        Ok(Self { encoded })
    }

    fn take(&mut self, blob_ref: &BlobRef, media_type: &str) -> Option<EncodedImageBlock> {
        self.encoded
            .iter_mut()
            .find(|((stored_ref, stored_type), _)| {
                stored_ref == blob_ref && stored_type == media_type
            })
            .and_then(|(_, occurrences)| occurrences.pop_front())
            .flatten()
    }

    fn native_images(&self) -> ImageSet {
        self.encoded
            .iter()
            .filter(|(_, occurrences)| occurrences.iter().any(Option::is_some))
            .map(|((blob_ref, media_type), _)| (blob_ref.clone(), media_type.clone()))
            .collect()
    }
}

/// Images that the server has as data from the acknowledged messages of `continuation`.
///
/// Returns `None` when a request with these messages would now differ from what the server has,
/// for example because an image is available that was sent as placeholder text.
pub(super) fn continued_images(
    config: &AzureOpenAiResponsesConfig,
    plan: &oms_contracts::ProviderRequestPlan,
    continuation: &Continuation,
    service_tier: Option<AzureServiceTier>,
    options: &EncodeOptions<'_>,
) -> Option<ImageSet> {
    let acknowledged = plan.messages.get(..continuation.acknowledged_input.len())?;
    let is_unchanged = |native_images: &ImageSet| {
        let digest = compute_request_digest(
            config,
            plan,
            &continuation.acknowledged_input,
            service_tier,
            native_images,
            config.image_detail,
        );
        digest == continuation.projection_digest
    };

    // Most continuations sent every eligible image. Avoid resolver work in that common case.
    let all_images: ImageSet = request_image_refs(acknowledged)
        .into_iter()
        .map(|(blob_ref, media_type)| (blob_ref.clone(), media_type.to_owned()))
        .collect();
    if is_unchanged(&all_images) {
        return Some(all_images);
    }

    let selected = ImageEncodeContext::new(
        acknowledged,
        options.image_resolver,
        config.image_detail,
        config.max_request_image_bytes,
    )
    .ok()?
    .native_images();
    is_unchanged(&selected).then_some(selected)
}

/// Encode an image as data when selected by the request budget, or as placeholder text.
pub(super) fn encode_image_part(
    blob_ref: &BlobRef,
    media_type: &str,
    media_ctx: &mut ImageEncodeContext,
    native_images: &mut ImageSet,
) -> Value {
    let Some(encoded) = media_ctx.take(blob_ref, media_type) else {
        return json!({
            "type": "input_text",
            "text": format!("[image_ref: {media_type} {blob_ref}]"),
        });
    };
    native_images.insert((blob_ref.clone(), media_type.to_owned()));
    encoded.to_openai_responses_input_image_block()
}

fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    detail: Option<ImageDetail>,
    max_bytes: usize,
) -> Result<Option<EncodedImageBlock>, AzureError> {
    match resolve_and_encode_image_ref_with_limit(blob_ref, media_type, resolver, max_bytes, detail)
    {
        Ok(encoded) => Ok(Some(encoded)),
        Err(ImageEncodeError::DigestMismatch(mismatch)) => Err(AzureError::ImageEncode(
            ImageEncodeError::DigestMismatch(mismatch),
        )),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}

fn request_image_refs(messages: &[CanonicalMessage]) -> Vec<(&BlobRef, &str)> {
    let mut refs = Vec::new();
    for message in messages {
        if message.role == MessageRole::Assistant {
            continue;
        }
        append_block_image_refs(&message.content, &mut refs);
    }
    refs
}

fn append_block_image_refs<'a>(blocks: &'a [ContentBlock], refs: &mut Vec<(&'a BlobRef, &'a str)>) {
    for block in blocks {
        match block {
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => refs.push((blob_ref, media_type)),
            ContentBlock::ToolResult(ToolResultBlock {
                outcome: ToolOutcome::Completed { output },
                ..
            }) => append_block_image_refs(&output.content_blocks, refs),
            ContentBlock::Text { .. }
            | ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_)
            | ContentBlock::ArtifactRef { .. }
            | ContentBlock::Redacted { .. } => {}
        }
    }
}
