# OpenCode Setup — ZAI Gateway

This gateway is OpenAI- and Anthropic-compatible. Point OpenCode at it as a
custom provider. The gateway listens on port **12006** by default
(`SERVER_PORT`), and clients authenticate with the `PROXY_API_KEY` from `.env`.

## 1. Prerequisites

- Gateway running and healthy:
  ```sh
  curl -f http://localhost:12006/health    # -> {"status":"healthy"}
  ```
- The `PROXY_API_KEY` value from your `.env` (clients send it as a Bearer token).

## 2. OpenCode config

OpenCode reads `opencode.json` (project root) or `~/.config/opencode/opencode.json`.
The gateway speaks the OpenAI Chat Completions API, so use an `openai`-compatible
provider with a custom `baseURL`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "zai-gateway": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "ZAI Gateway",
      "options": {
        "baseURL": "http://localhost:12006/v1",
        "apiKey": "{env:ZAI_GATEWAY_KEY}"
      },
      "models": {
        "glm-4.6": { "name": "GLM-4.6" },
        "glm-4.5": { "name": "GLM-4.5" },
        "glm-4.5-air": { "name": "GLM-4.5 Air" }
      }
    }
  }
}
```

Then export the key (matches `PROXY_API_KEY` in the gateway `.env`):

```sh
export ZAI_GATEWAY_KEY="my-super-secret-password-123"
```

> Do not hardcode the key in `opencode.json`. Use the `{env:VAR}` indirection
> and keep the secret in your shell/secret manager.

## 3. Anthropic-compatible endpoint (optional)

The gateway also exposes `/v1/messages` (Anthropic-native). To use the
Anthropic protocol instead:

```json
{
  "provider": {
    "zai-gateway-anthropic": {
      "npm": "@ai-sdk/anthropic",
      "name": "ZAI Gateway (Anthropic)",
      "options": {
        "baseURL": "http://localhost:12006",
        "apiKey": "{env:ZAI_GATEWAY_KEY}"
      },
      "models": {
        "glm-4.6": { "name": "GLM-4.6" }
      }
    }
  }
}
```

The gateway accepts the key on either `Authorization: Bearer <key>` or the
Anthropic-style `x-api-key` header.

## 4. Behind the nginx TLS proxy

If you run the optional `--proxy` profile, point `baseURL` at the proxy instead
and use HTTPS:

```
baseURL: https://localhost/v1          # OpenAI-compatible
baseURL: https://localhost             # Anthropic-compatible
```

Health probes are allowed over plain HTTP at `http://localhost/health`.

## 5. Verify end-to-end

```sh
curl http://localhost:12006/v1/models \
  -H "Authorization: Bearer $ZAI_GATEWAY_KEY"
```

A `200` with a model list confirms OpenCode will connect.