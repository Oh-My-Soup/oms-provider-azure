//! DNS resolution, address classification, and socket pinning for Azure authentication endpoints.

use std::{
    collections::BTreeSet,
    future::Future,
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    time::Duration,
};

use url::Url;

use crate::error::AzureError;

const MAX_RESOLVED_ADDRESSES: usize = 32;
const AZURE_IMDS_ADDRESS: Ipv4Addr = Ipv4Addr::new(169, 254, 169, 254);

#[derive(Clone, Copy)]
pub(super) enum TargetPolicy {
    PublicOrLoopback,
    PublicLoopbackOrAzureImds,
}

pub(super) async fn resolve_pinned_addrs(
    url: &Url,
    policy: TargetPolicy,
    timeout_ms: u64,
) -> Result<Vec<SocketAddr>, AzureError> {
    let host = url
        .host_str()
        .ok_or_else(|| AzureError::Auth("authentication URL is missing a host".to_owned()))?;
    let port = url.port_or_known_default().ok_or_else(|| {
        AzureError::Auth("authentication URL is missing a resolvable port".to_owned())
    })?;

    let addrs = if let Ok(ip) = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
    {
        vec![SocketAddr::new(ip, port)]
    } else {
        resolve_host_with_timeout(host, timeout_ms, tokio::net::lookup_host((host, port))).await?
    };

    validate_resolved_addrs(host, policy, addrs)
}

async fn resolve_host_with_timeout<F, I>(
    host: &str,
    timeout_ms: u64,
    lookup: F,
) -> Result<Vec<SocketAddr>, AzureError>
where
    F: Future<Output = io::Result<I>>,
    I: IntoIterator<Item = SocketAddr>,
{
    let lookup_timeout = Duration::from_millis(timeout_ms.max(100));
    let resolved = tokio::time::timeout(lookup_timeout, lookup)
        .await
        .map_err(|_| {
            AzureError::Auth(format!(
                "timed out resolving authentication endpoint `{host}` after {}ms",
                lookup_timeout.as_millis()
            ))
        })?
        .map_err(|error| {
            AzureError::Auth(format!(
                "failed resolving authentication endpoint `{host}`: {error}"
            ))
        })?;
    Ok(resolved
        .into_iter()
        .take(MAX_RESOLVED_ADDRESSES + 1)
        .collect())
}

fn validate_resolved_addrs(
    host: &str,
    policy: TargetPolicy,
    addrs: Vec<SocketAddr>,
) -> Result<Vec<SocketAddr>, AzureError> {
    let explicit_loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    let explicit_imds = matches!(policy, TargetPolicy::PublicLoopbackOrAzureImds)
        && host
            .parse::<Ipv4Addr>()
            .is_ok_and(|ip| ip == AZURE_IMDS_ADDRESS);

    let unique: BTreeSet<_> = addrs.into_iter().collect();
    if unique.is_empty() {
        return Err(AzureError::Auth(format!(
            "authentication endpoint `{host}` resolved to no addresses"
        )));
    }
    if unique.len() > MAX_RESOLVED_ADDRESSES {
        return Err(AzureError::Auth(format!(
            "authentication endpoint `{host}` resolved to more than {MAX_RESOLVED_ADDRESSES} addresses"
        )));
    }

    for addr in &unique {
        let allowed = if explicit_loopback {
            addr.ip().is_loopback()
        } else if explicit_imds {
            addr.ip() == IpAddr::V4(AZURE_IMDS_ADDRESS)
        } else {
            is_public_ip(addr.ip())
        };
        if !allowed {
            return Err(AzureError::Auth(format!(
                "authentication endpoint `{host}` resolved to disallowed address {}",
                addr.ip()
            )));
        }
    }

    Ok(unique.into_iter().collect())
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_ipv4(ip),
        IpAddr::V6(ip) => is_public_ipv6(ip),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [first, second, third, _] = ip.octets();
    !(first == 0
        || first == 10
        || first == 127
        || (first == 100 && (64..=127).contains(&second))
        || (first == 169 && second == 254)
        || (first == 172 && (16..=31).contains(&second))
        || (first == 192 && second == 0 && third == 0)
        || (first == 192 && second == 0 && third == 2)
        || (first == 192 && second == 168)
        || (first == 198 && (second == 18 || second == 19))
        || (first == 198 && second == 51 && third == 100)
        || (first == 203 && second == 0 && third == 113)
        || first >= 224)
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_public_ipv4(mapped);
    }
    let [seg0, seg1, ..] = ip.segments();
    if !(0x2000..=0x3fff).contains(&seg0) {
        return false;
    }
    // Reject 6to4 (`2002::/16`), Teredo (`2001:0000::/32`), RFC 9637 documentation (`3fff::/20`),
    // RFC 3849 documentation (`2001:db8::/32`), benchmarking (`2001:2::/48`), and ORCHID
    // (`2001:10::/28`, `2001:20::/28`) prefixes.
    let is_6to4 = seg0 == 0x2002;
    let is_teredo = seg0 == 0x2001 && seg1 == 0x0000;
    let is_rfc9637_doc = seg0 == 0x3fff && (seg1 & 0xf000) == 0;
    let is_reserved_2001 =
        seg0 == 0x2001 && (seg1 == 0x0db8 || seg1 == 0x0002 || (0x0010..=0x002f).contains(&seg1));
    !(is_6to4 || is_teredo || is_rfc9637_doc || is_reserved_2001)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_validation_rejects_mixed_public_and_private_dns_answers() {
        let result = validate_resolved_addrs(
            "login.example.test",
            TargetPolicy::PublicOrLoopback,
            vec![
                "93.184.216.34:443".parse().unwrap(),
                "10.0.0.7:443".parse().unwrap(),
            ],
        );
        assert!(result.is_err());
    }

    #[test]
    fn address_validation_allows_only_explicit_loopback_and_imds_targets() {
        assert!(
            validate_resolved_addrs(
                "127.0.0.1",
                TargetPolicy::PublicOrLoopback,
                vec!["127.0.0.1:8080".parse().unwrap()],
            )
            .is_ok()
        );
        assert!(
            validate_resolved_addrs(
                "169.254.169.254",
                TargetPolicy::PublicLoopbackOrAzureImds,
                vec!["169.254.169.254:80".parse().unwrap()],
            )
            .is_ok()
        );
        assert!(
            validate_resolved_addrs(
                "metadata.example.test",
                TargetPolicy::PublicLoopbackOrAzureImds,
                vec!["169.254.169.254:443".parse().unwrap()],
            )
            .is_err()
        );
    }

    #[test]
    fn ipv6_classification_rejects_6to4_teredo_and_rfc9637_documentation_prefixes() {
        let blocked = [
            "2002:7f00:0001::1",
            "2002:a9fe:a9fe::1",
            "2002:5db8:d822::1",
            "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
            "2001::1",
            "3fff::1",
            "3fff:0fff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:db8::1",
            "::ffff:169.254.169.254",
            "::ffff:127.0.0.1",
        ];
        for raw in blocked {
            let ip: Ipv6Addr = raw.parse().unwrap();
            assert!(!is_public_ipv6(ip), "expected `{raw}` to be blocked");
            let result = validate_resolved_addrs(
                "login.example.test",
                TargetPolicy::PublicOrLoopback,
                vec![SocketAddr::new(ip.into(), 443)],
            );
            assert!(result.is_err(), "expected `{raw}` to fail validation");
        }

        let allowed = [
            "2603:1030:20e:3::23c",
            "2606:2800:220:1:248:1893:25c8:1946",
            "3fff:1000::1",
            "::ffff:93.184.216.34",
        ];
        for raw in allowed {
            let ip: Ipv6Addr = raw.parse().unwrap();
            assert!(is_public_ipv6(ip), "expected `{raw}` to be allowed");
            let result = validate_resolved_addrs(
                "login.example.test",
                TargetPolicy::PublicOrLoopback,
                vec![SocketAddr::new(ip.into(), 443)],
            );
            assert!(result.is_ok(), "expected `{raw}` to pass validation");
        }
    }

    #[tokio::test]
    async fn dns_resolution_enforces_bounded_timeout_and_caps_returned_addresses() {
        let err = resolve_host_with_timeout(
            "stalled.example.test",
            100,
            std::future::pending::<io::Result<Vec<SocketAddr>>>(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("timed out resolving"),
            "unexpected timeout error: {err}"
        );

        let mut octet: u8 = 1;
        let unbounded_iter = std::iter::repeat_with(move || {
            let addr = SocketAddr::new(Ipv4Addr::new(93, 184, 216, octet).into(), 443);
            octet = octet.wrapping_add(1);
            addr
        });
        let bounded = resolve_host_with_timeout(
            "many.example.test",
            100,
            std::future::ready(Ok(unbounded_iter)),
        )
        .await
        .unwrap();
        assert_eq!(bounded.len(), MAX_RESOLVED_ADDRESSES + 1);
        assert!(
            validate_resolved_addrs("many.example.test", TargetPolicy::PublicOrLoopback, bounded)
                .is_err()
        );
    }
}
