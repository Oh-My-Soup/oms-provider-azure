//! Credential scrubbing and size limits for upstream error text.
//!
//! This file is the same in every provider crate. Rules for one provider only belong in that
//! crate's `error` module.

const REDACTED_CREDENTIAL: &str = "[REDACTED]";
const MAX_ERROR_MESSAGE_BYTES: usize = 512;
const MAX_ERROR_LABEL_BYTES: usize = 128;
const MAX_ERROR_SCAN_BYTES: usize = 8 * 1024;

/// Token prefixes, each with the number of token bytes that must follow it. `eyJ` and `xai-`
/// also start ordinary text, such as `xai-grok`, so they need a plausible token length.
const SECRET_TOKEN_PREFIXES: &[(&[u8], usize)] = &[
    (b"sk-", 1),
    (b"AIza", 1),
    (b"ya29.", 1),
    (b"eyJ", 16),
    (b"xai-", 16),
];

fn is_secret_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'-' | b'_' | b'.' | b'+' | b'/' | b'=' | b'~' | b'*' | b':'
        )
}

fn scan_secret_token_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while bytes
        .get(end)
        .is_some_and(|&byte| is_secret_token_byte(byte))
    {
        end += 1;
    }
    while end > start && matches!(bytes.get(end - 1), Some(b'.' | b',' | b';' | b':')) {
        end -= 1;
    }
    end
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .get(..needle.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(needle))
}

fn skip_blanks(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while matches!(bytes.get(pos), Some(b' ' | b'\t')) {
        pos += 1;
    }
    pos
}

/// Skip one optional quote. In JSON inside JSON, backslashes come before it.
fn skip_quote(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while bytes.get(pos) == Some(&b'\\') {
        pos += 1;
    }
    if matches!(bytes.get(pos), Some(b'"' | b'\'')) {
        pos + 1
    } else {
        start
    }
}

/// Match `Bearer <tok>` at `start` and return the range of `<tok>`.
fn match_bearer_token(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const SCHEME: &[u8] = b"bearer";
    if !starts_with_ignore_ascii_case(bytes.get(start..)?, SCHEME) {
        return None;
    }
    let scheme_end = start + SCHEME.len();
    let token_start = skip_blanks(bytes, scheme_end);
    let token_end = scan_secret_token_end(bytes, token_start);
    (token_start > scheme_end && token_end > token_start).then_some((token_start, token_end))
}

/// Match a named parameter such as `x-api-key: <tok>` at `start` and return the range of `<tok>`.
fn match_named_secret_param(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const COLON_OR_EQ_KEYS: &[&[u8]] = &[
        b"x-goog-api-key",
        b"x-api-key",
        b"api_key",
        b"api-key",
        b"apikey",
    ];
    let rest = bytes.get(start..)?;

    let (key_len, allow_colon) = if let Some(key) = COLON_OR_EQ_KEYS
        .iter()
        .find(|key| starts_with_ignore_ascii_case(rest, key))
    {
        (key.len(), true)
    } else if starts_with_ignore_ascii_case(rest, b"key") {
        (3, false)
    } else {
        return None;
    };

    let sep_pos = skip_blanks(bytes, skip_quote(bytes, start + key_len));
    let sep = *bytes.get(sep_pos)?;
    if sep != b'=' && !(allow_colon && sep == b':') {
        return None;
    }
    let value_start = skip_quote(bytes, skip_blanks(bytes, sep_pos + 1));
    // If the value is itself `Bearer <tok>`, keep `Bearer ` and scrub `<tok>`.
    if let Some(token) = match_bearer_token(bytes, value_start) {
        return Some(token);
    }
    let value_end = scan_secret_token_end(bytes, value_start);
    (value_end > value_start).then_some((value_start, value_end))
}

/// Match a token with a known prefix at `start` and return its end.
fn match_prefixed_token(bytes: &[u8], start: usize) -> Option<usize> {
    let rest = bytes.get(start..)?;
    let (prefix, min_len) = SECRET_TOKEN_PREFIXES
        .iter()
        .find(|(prefix, _)| rest.starts_with(prefix))?;
    let value_start = start + prefix.len();
    let value_end = scan_secret_token_end(bytes, value_start);
    (value_end - value_start >= *min_len).then_some(value_end)
}

/// Scrub credential patterns: `Bearer <tok>`, the token prefixes in [`SECRET_TOKEN_PREFIXES`],
/// and named parameters (`x-api-key: <tok>`, `x-goog-api-key: <tok>`, `api_key=<tok>`,
/// `key=<tok>`).
fn scrub_credentials(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0;

    // `pos` only advances by whole chars or past ASCII bytes, so it is always a char boundary.
    while let Some(ch) = input.get(pos..).and_then(|rest| rest.chars().next()) {
        let prev = pos
            .checked_sub(1)
            .and_then(|before| bytes.get(before))
            .copied();
        let at_prefix_boundary = prev.is_none_or(|byte| !byte.is_ascii_alphanumeric());
        let at_word_boundary = at_prefix_boundary && !matches!(prev, Some(b'_' | b'-'));

        let mut secret = None;
        if at_word_boundary {
            secret =
                match_named_secret_param(bytes, pos).or_else(|| match_bearer_token(bytes, pos));
        }
        if secret.is_none() && at_prefix_boundary {
            secret = match_prefixed_token(bytes, pos).map(|end| (pos, end));
        }

        if let Some((secret_start, secret_end)) = secret {
            out.push_str(input.get(pos..secret_start).unwrap_or_default());
            out.push_str(REDACTED_CREDENTIAL);
            pos = secret_end;
        } else {
            out.push(ch);
            pos += ch.len_utf8();
        }
    }

    out
}

/// Largest cut at or below `max_bytes` that splits neither a character nor a token.
///
/// Dropping a cut token whole keeps part of a secret from surviving where a caller
/// that replaces complete secret values cannot recognize it.
fn excerpt_end(text: &str, max_bytes: usize) -> usize {
    if text.len() <= max_bytes {
        return text.len();
    }
    let bytes = text.as_bytes();
    let is_token_byte = |pos: usize| {
        bytes
            .get(pos)
            .is_some_and(|&byte| is_secret_token_byte(byte))
    };
    let mut end = text.floor_char_boundary(max_bytes);
    if is_token_byte(end) {
        while end > 0 && is_token_byte(end - 1) {
            end -= 1;
        }
    }
    end
}

/// Scrub a bounded prefix of `raw` and truncate it to `max_bytes`, plus `...` when text was cut.
fn scrub_and_truncate(raw: &str, max_bytes: usize) -> String {
    let scan_end = excerpt_end(raw, MAX_ERROR_SCAN_BYTES);
    let mut out = scrub_credentials(raw.get(..scan_end).unwrap_or_default());
    let out_end = excerpt_end(&out, max_bytes);
    if scan_end < raw.len() || out_end < out.len() {
        out.truncate(out_end);
        out.push_str("...");
    }
    out
}

/// Scrub and bound an upstream error message.
pub(crate) fn scrub_error_message(raw: &str) -> String {
    scrub_and_truncate(raw, MAX_ERROR_MESSAGE_BYTES)
}

/// Scrub and bound a short upstream value (error code, tool name or native ID) for error text.
pub(crate) fn scrub_error_label(raw: &str) -> String {
    scrub_and_truncate(raw, MAX_ERROR_LABEL_BYTES)
}

/// Scrub and bound an error body that carried no usable error message.
pub(crate) fn scrub_raw_body_excerpt(body: &[u8]) -> String {
    let body = body.trim_ascii_start();
    // One byte past the scan limit, so that the cut is seen and handled there.
    let head = body.get(..=MAX_ERROR_SCAN_BYTES).unwrap_or(body);
    scrub_error_message(String::from_utf8_lossy(head).trim())
}

#[cfg(test)]
mod tests {
    use super::{scrub_error_label, scrub_error_message, scrub_raw_body_excerpt};

    #[test]
    fn credential_patterns_are_scrubbed() {
        for (raw, expected) in [
            ("bad sk-a1.", "bad [REDACTED]."),
            ("bad AIzaSyA1, ok", "bad [REDACTED], ok"),
            ("bad ya29.a0Af_1 ok", "bad [REDACTED] ok"),
            ("bad eyJhbGciOiJSUzI1NiJ9.eyJh.c2ln ok", "bad [REDACTED] ok"),
            ("bad xai-0123456789abcdef ok", "bad [REDACTED] ok"),
            ("BEARER  tok_1, ok", "BEARER  [REDACTED], ok"),
            ("x-api-key: tok_1 ok", "x-api-key: [REDACTED] ok"),
            ("?key=tok_1&mode=fast", "?key=[REDACTED]&mode=fast"),
            ("api_key='Bearer tok_1'", "api_key='Bearer [REDACTED]'"),
            (
                r#"{"x-api-key": "tok_1"}"#,
                r#"{"x-api-key": "[REDACTED]"}"#,
            ),
            (
                r#"{\"x-api-key\": \"tok_1\"}"#,
                r#"{\"x-api-key\": \"[REDACTED]\"}"#,
            ),
            (
                r#"\\\"api_key\\\":\\\"Bearer tok_1\\\""#,
                r#"\\\"api_key\\\":\\\"Bearer [REDACTED]\\\""#,
            ),
        ] {
            assert_eq!(scrub_error_message(raw), expected);
        }
    }

    #[test]
    fn ordinary_text_is_kept() {
        for text in [
            "model xai-grok is not available",
            "unexpected eyJ at line 1",
            "task-123 failed: the key \"model\" is missing",
            "the API key is invalid \u{1f511}",
        ] {
            assert_eq!(scrub_error_message(text), text);
        }
    }

    #[test]
    fn a_token_at_the_limit_is_dropped_whole() {
        let opaque = "0pa9ue".repeat(20);

        let message = format!("{}{opaque}", "x ".repeat(250));
        assert_eq!(
            scrub_error_message(&message),
            format!("{}...", "x ".repeat(250))
        );
        let label = format!("{}{opaque}", "x ".repeat(60));
        assert_eq!(scrub_error_label(&label), format!("{}...", "x ".repeat(60)));

        // The scan limit cuts the last token, and scrubbing shrinks the text below the size limit.
        let body = format!("Bearer {} {opaque}", "s".repeat(8_100));
        assert_eq!(
            scrub_raw_body_excerpt(body.as_bytes()),
            "Bearer [REDACTED] ..."
        );
    }
}
