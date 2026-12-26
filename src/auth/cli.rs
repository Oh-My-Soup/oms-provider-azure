//! Tier 4: Opt-in Azure CLI (`az account get-access-token --resource ... --output json`)
//! fallback executed directly without a shell under bounded timeout and bounded stdout/stderr
//! capture (`R19`, `CS-34`, `CS-37`, `CS-54`, `CS-56`).

use std::{fmt, process::Stdio, time::Duration};

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use zeroize::Zeroizing;

use super::{
    AzureAuthChainConfig, AzureCredentialSource, ResolvedRawCredential,
    imds::validate_token_resource,
    secret::{
        ZeroizingSecret, parse_token_expiry_unix_ms, scrub_auth_text, validate_tenant_id,
        zeroize_json_string_field,
    },
};
use crate::{config::AzureAuthKind, error::AzureError};

/// Default executable name for the Azure CLI fallback.
pub const DEFAULT_AZURE_CLI_PROGRAM: &str = "az";

/// Default bounded timeout in milliseconds for Azure CLI token acquisition.
pub const DEFAULT_AZURE_CLI_TIMEOUT_MS: u64 = 10_000;

/// Hard upper bound on Azure CLI timeout in milliseconds (`CS-37`).
pub const HARD_MAX_AZURE_CLI_TIMEOUT_MS: u64 = 30_000;

/// Maximum bytes read from either stdout or stderr of the Azure CLI subprocess (`CS-37`).
pub const MAX_CLI_OUTPUT_BYTES: u64 = 256 * 1024;

/// Captured subprocess output from [`AzureCliRunner`].
///
/// Wraps `stdout` in [`Zeroizing`] and redacts it in [`fmt::Debug`] so raw Entra bearer tokens
/// emitted by `az account get-access-token` are zeroized on drop and never printed.
pub struct AzureCliOutput {
    pub success: bool,
    pub exit_code: Option<i32>,
    pub stdout: Zeroizing<Vec<u8>>,
    pub stderr: Vec<u8>,
}

impl fmt::Debug for AzureCliOutput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AzureCliOutput")
            .field("success", &self.success)
            .field("exit_code", &self.exit_code)
            .field("stdout", &"<redacted>")
            .field("stdout_len", &self.stdout.len())
            .field("stderr_len", &self.stderr.len())
            .finish()
    }
}

/// Pluggable runner for Tier 4 Azure CLI fallback so tests can verify precedence, parsing,
/// timeout enforcement, and secret redaction deterministically offline.
#[async_trait]
pub trait AzureCliRunner: Send + Sync {
    async fn run(
        &self,
        program: &str,
        args: &[String],
        timeout: Duration,
    ) -> Result<AzureCliOutput, AzureError>;
}

/// Production [`AzureCliRunner`] using `tokio::process::Command` directly (no shell), bounded
/// output pipes, and explicit kill-and-reap on timeout.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioAzureCliRunner;

#[async_trait]
impl AzureCliRunner for TokioAzureCliRunner {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "killing and reaping a timed-out or failed child process is best-effort cleanup while returning the primary error"
    )]
    async fn run(
        &self,
        program: &str,
        args: &[String],
        timeout: Duration,
    ) -> Result<AzureCliOutput, AzureError> {
        let mut child = spawn_direct_cli(program, args)?;
        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();

        let wait_fut = async {
            let (status, stdout, stderr) = tokio::try_join!(
                child.wait(),
                read_bounded_pipe(stdout_pipe.as_mut()),
                read_bounded_pipe(stderr_pipe.as_mut()),
            )?;
            Ok::<
                (
                    std::process::ExitStatus,
                    Zeroizing<Vec<u8>>,
                    Zeroizing<Vec<u8>>,
                ),
                std::io::Error,
            >((status, stdout, stderr))
        };

        let (status, stdout, stderr) = match tokio::time::timeout(timeout, wait_fut).await {
            Ok(Ok(tuple)) => tuple,
            Ok(Err(error)) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(AzureError::Auth(format!(
                    "Azure CLI `{program}` failed while reading output: {error}"
                )));
            }
            Err(_) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(AzureError::Auth(format!(
                    "Azure CLI `{program}` timed out after {}ms",
                    timeout.as_millis()
                )));
            }
        };

        Ok(AzureCliOutput {
            success: status.success(),
            exit_code: status.code(),
            stdout,
            stderr: stderr.as_slice().to_vec(),
        })
    }
}

const SAFE_CLI_ENV_VARS: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "WINDIR",
    "PATHEXT",
    "COMSPEC",
    "TMPDIR",
    "TEMP",
    "TMP",
    "AZURE_CONFIG_DIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
];

fn configure_cli_environment(cmd: &mut tokio::process::Command) {
    cmd.env_clear();
    for key in SAFE_CLI_ENV_VARS {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    cmd.env("AZURE_CORE_COLLECT_TELEMETRY", "no");
}

fn spawn_direct_cli(program: &str, args: &[String]) -> Result<tokio::process::Child, AzureError> {
    let mut cmd = tokio::process::Command::new(program);
    configure_cli_environment(&mut cmd);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    match cmd.spawn() {
        Ok(child) => Ok(child),
        #[cfg(windows)]
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && program == "az" => {
            let mut fallback = tokio::process::Command::new("az.cmd");
            configure_cli_environment(&mut fallback);
            fallback
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            fallback.spawn().map_err(|fallback_err| {
                AzureError::Auth(format!(
                    "failed spawning Azure CLI (`az` / `az.cmd`): {fallback_err}"
                ))
            })
        }
        Err(err) => Err(AzureError::Auth(format!(
            "failed spawning Azure CLI `{program}`: {err}"
        ))),
    }
}

async fn read_bounded_pipe(
    pipe: Option<&mut (impl AsyncRead + Unpin)>,
) -> std::io::Result<Zeroizing<Vec<u8>>> {
    let mut out = Zeroizing::new(Vec::new());
    if let Some(reader) = pipe {
        reader
            .take(MAX_CLI_OUTPUT_BYTES.saturating_add(1))
            .read_to_end(&mut out)
            .await?;
    }
    if !u64::try_from(out.len()).is_ok_and(|len| len <= MAX_CLI_OUTPUT_BYTES) {
        return Err(std::io::Error::other(format!(
            "Azure CLI output exceeded {MAX_CLI_OUTPUT_BYTES} bytes"
        )));
    }
    Ok(out)
}

/// Validate the Azure CLI program path/name fail-closed.
pub(super) fn validate_cli_program(raw: &str) -> Result<&str, AzureError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 512 {
        return Err(AzureError::Auth(
            "azure_cli_program must be 1..=512 characters".to_owned(),
        ));
    }
    if trimmed
        .bytes()
        .any(|byte| matches!(byte, 0 | b'\r' | b'\n'))
    {
        return Err(AzureError::Auth(
            "azure_cli_program must not contain NUL, CR, or LF bytes".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Execute opt-in Tier 4 Azure CLI (`az account get-access-token --resource ... --output json`)
/// and parse the returned Entra bearer token into a zeroizing secret.
pub(super) async fn fetch_azure_cli_token(
    runner: &dyn AzureCliRunner,
    config: &AzureAuthChainConfig,
    env_tenant_id: Option<&str>,
    now_unix_ms: u64,
) -> Result<ResolvedRawCredential, AzureError> {
    let program = validate_cli_program(&config.azure_cli_program)?;
    let resource = validate_token_resource(&config.token_resource)?;

    let mut args = vec![
        "account".to_owned(),
        "get-access-token".to_owned(),
        "--resource".to_owned(),
        resource.to_owned(),
        "--output".to_owned(),
        "json".to_owned(),
    ];

    let effective_tenant = config
        .azure_cli_tenant_id
        .as_deref()
        .or(env_tenant_id)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if let Some(raw_tenant) = effective_tenant {
        let tenant = validate_tenant_id(raw_tenant)?;
        args.push("--tenant".to_owned());
        args.push(tenant.to_owned());
    }

    let timeout = Duration::from_millis(config.azure_cli_timeout_ms);
    let output = runner.run(program, &args, timeout).await?;

    if !output.success {
        let stderr = scrub_auth_text(&String::from_utf8_lossy(&output.stderr), &[]);
        return Err(AzureError::Auth(format!(
            "Azure CLI `{program} account get-access-token` failed (exit={:?}): {}",
            output.exit_code,
            stderr.trim()
        )));
    }

    let mut doc: Value = serde_json::from_slice(&output.stdout).map_err(|err| {
        AzureError::Auth(format!(
            "Azure CLI returned malformed JSON: {}",
            scrub_auth_text(&err.to_string(), &[])
        ))
    })?;
    if !doc.is_object() {
        return Err(AzureError::Auth(
            "Azure CLI returned non-object JSON payload".to_owned(),
        ));
    }

    let raw_token = doc
        .get("accessToken")
        .or_else(|| doc.get("access_token"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            AzureError::Auth(
                "Azure CLI JSON output missing non-empty `accessToken` field".to_owned(),
            )
        })?;
    let secret = ZeroizingSecret::new(raw_token);
    zeroize_json_string_field(&mut doc, "accessToken");
    zeroize_json_string_field(&mut doc, "access_token");
    let secret = secret?;
    let expires_at_unix_ms = parse_token_expiry_unix_ms(&doc, now_unix_ms)?;

    Ok(ResolvedRawCredential {
        secret,
        auth_kind: AzureAuthKind::EntraBearer,
        source: AzureCredentialSource::AzureCli,
        expires_at_unix_ms,
    })
}
