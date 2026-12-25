//! Image encoding and continuation image-digest tracking for Azure `OpenAI` Responses requests.

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, Continuation, MessageRole, ToolOutcome,
    ToolResultBlock,
};
use oms_provider_support::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadResolver,
    resolve_and_encode_image_ref,
};
use serde_json::{Value, json};

use super::{EncodeOptions, compute_request_digest, input_items::ImageSet};
use crate::{
    config::{AzureOpenAiResponsesConfig, AzureServiceTier},
    error::AzureError,
};

#[derive(Clone, Copy)]
pub(super) struct ImageEncodeContext<'a> {
    pub(super) resolver: Option<&'a dyn ImagePayloadResolver>,
    pub(super) detail: Option<ImageDetail>,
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
    let is_unchanged = |native_images: &ImageSet| {
        let digest = compute_request_digest(
            config,
            plan,
            &continuation.acknowledged_input,
            service_tier,
            native_images,
            options.image_detail,
        );
        digest == continuation.projection_digest
    };
    let mut native_images = match options.image_resolver {
        Some(_) => sent_images(plan.messages.get(..continuation.acknowledged_input.len())?),
        None => ImageSet::new(),
    };
    if is_unchanged(&native_images) {
        return Some(native_images);
    }

    // Loading all earlier images is slow, so it is only done when the server lacks one of them.
    let media_ctx = ImageEncodeContext {
        resolver: options.image_resolver,
        detail: options.image_detail,
    };
    let image_count = native_images.len();
    native_images.retain(|(blob_ref, media_type)| {
        matches!(
            encode_image_ref(blob_ref, media_type, media_ctx),
            Ok(Some(_))
        )
    });
    (native_images.len() < image_count && is_unchanged(&native_images)).then_some(native_images)
}

/// The images that a request with `messages` has, as data or as placeholder text.
fn sent_images(messages: &[CanonicalMessage]) -> ImageSet {
    messages
        .iter()
        .filter(|message| message.role != MessageRole::Assistant)
        .flat_map(|message| &message.content)
        .flat_map(|block| match block {
            ContentBlock::ToolResult(ToolResultBlock {
                outcome: ToolOutcome::Completed { output },
                ..
            }) => output.content_blocks.as_slice(),
            block => std::slice::from_ref(block),
        })
        .filter_map(|block| match block {
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => Some((blob_ref.clone(), media_type.clone())),
            _ => None,
        })
        .collect()
}

/// Encode an image as data and note it in `native_images`, or else as placeholder text.
pub(super) fn encode_image_part(
    blob_ref: &BlobRef,
    media_type: &str,
    media_ctx: ImageEncodeContext<'_>,
    native_images: &mut ImageSet,
) -> Result<Value, AzureError> {
    let Some(encoded) = encode_image_ref(blob_ref, media_type, media_ctx)? else {
        return Ok(json!({
            "type": "input_text",
            "text": format!("[image_ref: {media_type} {blob_ref}]"),
        }));
    };
    native_images.insert((blob_ref.clone(), media_type.to_owned()));
    Ok(encoded.to_openai_responses_input_image_block())
}

fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    media_ctx: ImageEncodeContext<'_>,
) -> Result<Option<EncodedImageBlock>, AzureError> {
    let Some(resolver) = media_ctx.resolver else {
        return Ok(None);
    };
    match resolve_and_encode_image_ref(blob_ref, media_type, resolver, media_ctx.detail) {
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
