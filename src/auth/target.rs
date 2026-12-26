//! DNS resolution, address classification, and socket pinning for Azure authentication endpoints.

use std::{
    collections::BTreeSet,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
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
        tokio::net::lookup_host((host, port))
            .await
            .map_err(|error| {
                AzureError::Auth(format!(
                    "failed resolving authentication endpoint `{host}`: {error}"
                ))
            })?
            .collect()
    };

    validate_resolved_addrs(host, policy, addrs)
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
    let segments = ip.segments();
    if !(0x2000..=0x3fff).contains(&segments[0]) {
        return false;
    }
    // Documentation, benchmarking, ORCHID, and discard-only prefixes are not public targets.
    !(segments[0] == 0x2001
        && (segments[1] == 0x0db8
            || segments[1] == 0x0002
            || (0x0010..=0x002f).contains(&segments[1])))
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
}
