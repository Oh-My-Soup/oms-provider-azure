# oms-provider-azure

Azure OpenAI Responses API provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It streams replies and tool calls from your Azure deployments.

## Use

```bash
oms-next module enable azure --apply
```

Select it with `--provider azure`. The default model is `gpt-5.4`.

Set one credential and one target.

| Variable | Purpose |
| --- | --- |
| `AZURE_OPENAI_API_KEY` | API key. Used first if both credentials are set |
| `AZURE_OPENAI_ENTRA_TOKEN` | Microsoft Entra ID bearer token |
| `AZURE_OPENAI_ENDPOINT` or `AZURE_OPENAI_BASE_URL` | Endpoint URL |
| `AZURE_OPENAI_RESOURCE_NAME` | Resource name, used when no endpoint URL is set |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Optional. Deployment to call, whatever the model name |
| `AZURE_OPENAI_DEPLOYMENT_NAME_MAP` | Optional. Per-model deployments, as `model=deployment,model=deployment` |
| `AZURE_OPENAI_API_VERSION` | Optional. Adds an `api-version` query parameter |

Without a deployment setting, the model name is used as the deployment name.

## Requests

- Replies are shown as they arrive. The timeout applies to the start of the reply and to each pause in it, not to the whole reply.
- A request continues the last response, so only new messages and new memory are sent. If the server no longer has that response, or if an earlier image can now be sent instead of its placeholder text, the full history is sent once instead.
- Images share one request byte budget: newest images are sent first, while older images beyond
  the budget, unsupported image types, missing payloads, and oversized payloads become text
  placeholders. A content-digest mismatch rejects the request.
- With a reasoning effort set, the API returns encrypted reasoning. It is kept with the session and sent back unchanged, but only to the same endpoint, account and deployment. If the server refuses it, the request is sent once more without it.
- Memory and other context from modules is sent in the user role. Only system instructions get the system role.
- History from a provider without tool call IDs gets derived IDs (`oms_call_<number>`), only in the request.

## Permissions

- Network: `https://openai.azure.com`, `https://models.inference.ai.azure.com`
- Secret: `azure-openai-api-key`, for `https://openai.azure.com`
- Secret: `azure-entra-bearer`, for `https://openai.azure.com`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
