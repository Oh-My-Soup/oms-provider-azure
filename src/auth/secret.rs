//! Zeroizing secret wrappers, token-expiry parsing, and identifier validation for Azure auth
//! (`R19`, `CS-34`, `CS-36`, `CS-37`, `CS-54`, `CS-56`).

use std::fmt;

use serde_json::Value;
use zeroize::{Zeroize, Zeroizing};

use crate::error::{AzureError, scrub_error_message_with_literals};

/// Hard upper bound on any single Azure API key, client secret, or Entra bearer token (`CS-37`).
pub const MAX_AZURE_SECRET_BYTES: usize = 16 * 1024;

/// Maximum accepted token TTL derived from `expires_in` (24 hours, `CS-37`).
pub(super) const HARD_MAX_TOKEN_TTL_SECS: u64 = 24 * 60 * 60;

/// Maximum response body size read from Entra ID or `IMDS` token endpoints (256 KiB, `CS-37`).
pub(super) const MAX_AUTH_RESPONSE_BYTES: usize = 256 * 1024;

/// Heap-allocated Azure secret string that redacts itself in [`fmt::Debug`] and [`fmt::Display`]
/// and automatically zeroizes its memory on [`Drop`] (`R19`, `CS-54`, `CS-56`).
#[derive(Clone, PartialEq, Eq)]
pub struct ZeroizingSecret {
    inner: Zeroizing<String>,
}

impl ZeroizingSecret {
    /// Validate and wrap `raw` in a [`ZeroizingSecret`].
    ///
    /// Rejects empty strings, strings exceeding [`MAX_AZURE_SECRET_BYTES`], and values containing
    /// `CR`, `LF`, or `NUL` bytes (zeroizing rejected buffers immediately).
    pub fn new(raw: impl Into<String>) -> Result<Self, AzureError> {
        let mut inner = Zeroizing::new(raw.into());
        if inner.is_empty() {
            inner.zeroize();
            return Err(AzureError::Auth(
                "Azure credential value must not be empty".to_owned(),
            ));
        }
        if inner.len() > MAX_AZURE_SECRET_BYTES {
            inner.zeroize();
            return Err(AzureError::Auth(format!(
                "Azure credential value exceeds maximum allowed length of {MAX_AZURE_SECRET_BYTES} bytes"
            )));
        }
        if inner.bytes().any(|byte| matches!(byte, 0 | b'\r' | b'\n')) {
            inner.zeroize();
            return Err(AzureError::Auth(
                "Azure credential value must not contain NUL, CR, or LF bytes".to_owned(),
            ));
        }
        Ok(Self { inner })
    }

    /// Borrow the secret slice strictly at the host credential-broker registration boundary.
    pub(super) fn expose_secret(&self) -> &str {
        self.inner.as_str()
    }

    /// Byte length of the wrapped secret.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when empty (unreachable for validated instances).
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl fmt::Debug for ZeroizingSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

impl fmt::Display for ZeroizingSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

/// Scrub an auth error string of both standard credential patterns and explicit secret literals.
pub(super) fn scrub_auth_text(raw: &str, literals: &[&str]) -> String {
    scrub_error_message_with_literals(raw, literals)
}

/// Zeroize a JSON string field in place before dropping a parsed token response document (`CS-56`).
pub(super) fn zeroize_json_string_field(doc: &mut Value, field: &str) {
    if let Some(Value::String(secret_val)) = doc.get_mut(field) {
        secret_val.zeroize();
    }
}

/// Validate an Azure Entra ID tenant ID or verified tenant domain name (`CS-34`).
///
/// Prevents URL path traversal, query injection, and control-character smuggling when embedding
/// `tenant_id` into `https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token`.
pub(super) fn validate_tenant_id(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(AzureError::Auth(
            "AZURE_TENANT_ID must be 1..=128 characters".to_owned(),
        ));
    }
    if trimmed.starts_with('.')
        || trimmed.ends_with('.')
        || trimmed.starts_with('-')
        || trimmed.ends_with('-')
        || trimmed.contains("..")
    {
        return Err(AzureError::Auth(
            "AZURE_TENANT_ID contains invalid leading, trailing, or traversal characters"
                .to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.'))
    {
        return Err(AzureError::Auth(
            "AZURE_TENANT_ID may only contain ASCII letters, digits, '-', and '.'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate a bounded non-secret identifier (such as `client_id`, `object_id`, or `msi_res_id`).
pub(super) fn validate_identifier<'a>(
    field: &str,
    raw: &'a str,
    max_len: usize,
) -> Result<&'a str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_len {
        return Err(AzureError::Auth(format!(
            "{field} must be 1..={max_len} characters"
        )));
    }
    if trimmed
        .bytes()
        .any(|byte| byte <= 0x20 || byte == 0x7F || !byte.is_ascii())
    {
        return Err(AzureError::Auth(format!(
            "{field} must contain only printable non-whitespace ASCII characters"
        )));
    }
    Ok(trimmed)
}

/// Parse an access-token expiration timestamp in Unix epoch milliseconds from Entra `OAuth2`,
/// Azure `IMDS`, or Azure CLI JSON fields (`expires_on`, `expires_in`, or ISO-8601 `expiresOn`).
pub(super) fn parse_token_expiry_unix_ms(
    doc: &Value,
    now_unix_ms: u64,
) -> Result<Option<u64>, AzureError> {
    if let Some(raw_expires_on) = doc.get("expires_on").and_then(parse_u64_field) {
        let millis = raw_expires_on.checked_mul(1_000).ok_or_else(|| {
            AzureError::Auth("Azure token `expires_on` timestamp overflowed u64".to_owned())
        })?;
        return Ok(Some(millis));
    }

    if let Some(raw_expires_in) = doc.get("expires_in").and_then(parse_u64_field) {
        let bounded_secs = raw_expires_in.min(HARD_MAX_TOKEN_TTL_SECS);
        let ttl_ms = bounded_secs.saturating_mul(1_000);
        return Ok(Some(now_unix_ms.saturating_add(ttl_ms)));
    }

    if let Some(raw_iso) = doc.get("expiresOn").and_then(Value::as_str) {
        return Ok(parse_iso8601_utc_or_offset_ms(raw_iso));
    }

    Ok(None)
}

fn parse_u64_field(value: &Value) -> Option<u64> {
    if let Some(num) = value.as_u64() {
        return Some(num);
    }
    value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .and_then(|text| text.parse::<u64>().ok())
}

/// Parse an ISO-8601 timestamp carrying an explicit UTC (`Z`) or numeric offset (`+HH:MM`/`-HH:MM`)
/// into Unix epoch milliseconds. Timestamps without an explicit timezone offset return `None`
/// rather than guessing host local time.
pub(super) fn parse_iso8601_utc_or_offset_ms(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.len() < 20 {
        return None;
    }

    let bytes = trimmed.as_bytes();
    if bytes.get(4) != Some(&b'-')
        || bytes.get(7) != Some(&b'-')
        || !matches!(bytes.get(10), Some(b'T' | b't' | b' '))
        || bytes.get(13) != Some(&b':')
        || bytes.get(16) != Some(&b':')
    {
        return None;
    }

    let year: i32 = trimmed.get(0..4)?.parse().ok()?;
    let month: u32 = trimmed.get(5..7)?.parse().ok()?;
    let day: u32 = trimmed.get(8..10)?.parse().ok()?;
    let hour: u32 = trimmed.get(11..13)?.parse().ok()?;
    let minute: u32 = trimmed.get(14..16)?.parse().ok()?;
    let second: u32 = trimmed.get(17..19)?.parse().ok()?;

    if !(1970..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }

    let rest = trimmed.get(19..)?;
    let (frac_ms, tz_part) = if let Some(after_dot) = rest.strip_prefix('.') {
        let digits_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if digits_len == 0 {
            return None;
        }
        let frac_str = after_dot.get(..digits_len)?;
        let millis = parse_fractional_millis(frac_str)?;
        (millis, after_dot.get(digits_len..)?)
    } else {
        (0_u64, rest)
    };

    let offset_secs: i64 = if tz_part.eq_ignore_ascii_case("z") {
        0
    } else {
        let sign_byte = tz_part.as_bytes().first().copied()?;
        let sign: i64 = match sign_byte {
            b'+' => 1,
            b'-' => -1,
            _ => return None,
        };
        let tz_digits = tz_part.get(1..)?;
        let (tz_hours_str, tz_minutes_str) =
            if tz_digits.len() == 5 && tz_digits.as_bytes().get(2) == Some(&b':') {
                (tz_digits.get(0..2)?, tz_digits.get(3..5)?)
            } else if tz_digits.len() == 4 {
                (tz_digits.get(0..2)?, tz_digits.get(2..4)?)
            } else {
                return None;
            };
        let tz_hours: i64 = tz_hours_str.parse().ok()?;
        let tz_minutes: i64 = tz_minutes_str.parse().ok()?;
        if !(0..=23).contains(&tz_hours) || !(0..=59).contains(&tz_minutes) {
            return None;
        }
        sign.checked_mul(
            tz_hours
                .checked_mul(3600)?
                .checked_add(tz_minutes.checked_mul(60)?)?,
        )?
    };

    let days = days_from_civil(year, month, day)?;
    let clamped_sec = second.min(59);
    let secs_of_day = i64::from(hour)
        .checked_mul(3600)?
        .checked_add(i64::from(minute).checked_mul(60)?)?
        .checked_add(i64::from(clamped_sec))?;
    let utc_secs = days
        .checked_mul(86_400)?
        .checked_add(secs_of_day)?
        .checked_sub(offset_secs)?;
    let utc_secs_u64 = u64::try_from(utc_secs).ok()?;
    utc_secs_u64.checked_mul(1_000)?.checked_add(frac_ms)
}

fn parse_fractional_millis(digits: &str) -> Option<u64> {
    let mut padded = [b'0'; 3];
    for (slot, byte) in padded.iter_mut().zip(digits.bytes()) {
        if !byte.is_ascii_digit() {
            return None;
        }
        *slot = byte;
    }
    std::str::from_utf8(&padded).ok()?.parse::<u64>().ok()
}

const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

const fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-Unix-days conversion (days since `1970-01-01`).
fn days_from_civil(year: i32, month: u32, day: u32) -> Option<i64> {
    let adj_year = i64::from(year).checked_sub(i64::from(month <= 2))?;
    let era = adj_year.div_euclid(400);
    let yoe = adj_year.rem_euclid(400);
    let shifted_month = i64::from(month).checked_add(if month > 2 { -3 } else { 9 })?;
    let doy = shifted_month
        .checked_mul(153)?
        .checked_add(2)?
        .checked_div(5)?
        .checked_add(i64::from(day))?
        .checked_sub(1)?;
    let doe = yoe
        .checked_mul(365)?
        .checked_add(yoe.checked_div(4)?)?
        .checked_sub(yoe.checked_div(100)?)?
        .checked_add(doy)?;
    era.checked_mul(146_097)?
        .checked_add(doe)?
        .checked_sub(719_468)
}

/// Returns `true` when `url`'s host is an explicit local loopback host (`127.0.0.1`, `::1`,
/// or `localhost`), used solely to allow mock HTTP servers in local tests while keeping production
/// non-loopback authorities strictly HTTPS.
pub(super) fn is_loopback_host(url: &url::Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    normalized
        .parse::<std::net::IpAddr>()
        .is_ok_and(|addr| addr.is_loopback())
}
