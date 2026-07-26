# Zai Gateway

**OpenAI- & Anthropic-Compatible Proxy for the Z.AI (GLM) Coding Plan**

![CI](../../actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-397%20passing-brightgreen)
![Lint](https://img.shields.io/badge/lint-ruff-261230)
![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey)

Zai Gateway is a self-hosted FastAPI proxy that puts a standard **OpenAI Chat
Completions** and native **Anthropic Messages** API in front of your Z.AI
(GLM) **Coding Plan** account(s). Point any OpenAI- or Anthropic-compatible
client — OpenCode, IDE plugins, custom SDKs — at it, and it handles
multi-account rotation, quota tracking, and failover for you.

## Features

- **Dual API compatibility** — full OpenAI Chat Completions (`/v1/chat/completions`,
  `/v1/models`) *and* native Anthropic Messages (`/v1/messages`) endpoints, so
  it's a drop-in backend for either ecosystem. The proxy key is accepted as
  `Authorization: Bearer <key>` or the Anthropic-style `x-api-key` header.
- **Multi-account rotation** — sequential failover across any number of Z.AI
  Coding Plan accounts, with a circuit breaker (exponential backoff +
  probabilistic retry) that benches a failing account and auto-recovers it.
- **Quota-aware switching** — polls each account's per-model quota in the
  background and switches away at a configurable usage threshold (default
  95%), auto-recovering accounts whose daily quota has reset.
- **Vision routing** — automatically routes vision-capable models (`glm-*v*`)
  to Z.AI's General API while text/code models use the dedicated Coding API.
- **Sticky sessions** — pins a chat session to one account (via
  `X-Session-Id`) for warm-context continuity, while new chats are spread
  least-loaded across the fleet.
- **Live web dashboard** — a built-in, real-time (Server-Sent Events)
  dashboard at `/dashboard` showing every account's status, circuit state,
  and quota, served with Jinja2 + htmx — no separate frontend build.
- **Desktop GUI manager** — an optional standalone PySide6 app (`gui/`) with a
  system-tray icon for start/stop/restart, quota monitoring, and log tailing.
- **Docker-ready** — a multi-stage `Dockerfile` (non-root runtime user, health
  check) plus `docker-compose.yml` with an optional nginx TLS-termination
  profile.
- **CI-tested** — GitHub Actions runs `ruff check`, `mypy`, and the full
  `pytest` suite (397 tests) on every push/PR, then builds the Docker image
  (and publishes it to GHCR on tagged releases).
- **Account onboarding** — import the currently logged-in ZCode desktop
  account, or add a new one through a browser OAuth flow; both register into
  the same rotation pool via the admin API or the desktop GUI.

## Quick Start

```bash
git clone <this-repo-url> zai-gateway
cd zai-gateway
pip install -r requirements.txt

cp accounts.example.json accounts.json
cp .env.example .env
```

Edit `accounts.json` with your real Z.AI / ZCode account credentials, and
generate a strong proxy key:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Paste that value into `PROXY_API_KEY=` in `.env` — the gateway refuses to
start with an empty or placeholder key.

Run it:

```bash
python main.py
# or:  uvicorn main:app --port 12006
# or:  python main.py --host 127.0.0.1 --port 9000
```

Verify:

```bash
curl http://127.0.0.1:12006/health
curl http://127.0.0.1:12006/v1/models -H "Authorization: Bearer $PROXY_API_KEY"
```

## Configuration

### `accounts.json`

```json
[
  { "id": "primary", "api_key": "<your Z.AI / ZCode token>", "priority": 0, "enabled": true },
  { "id": "backup",  "api_key": "<another token>",           "priority": 1, "enabled": true }
]
```

Never commit this file with real tokens — it's already covered by
`.gitignore` (see [Security](#security)).

### `.env`

| Variable | Purpose | Default |
|---|---|---|
| `PROXY_API_KEY` | **Required.** Clients authenticate with `Authorization: Bearer <key>`. | *(none — startup fails if unset/placeholder)* |
| `SERVER_HOST` / `SERVER_PORT` | Bind address. | `127.0.0.1` / `12006` |
| `CORS_ORIGINS` | Comma-separated allowed origins (empty = disabled). | *(empty)* |
| `LOG_LEVEL` | Loguru log level. | `INFO` |
| `ACCOUNTS_CONFIG_FILE` / `ACCOUNTS_STATE_FILE` | Paths to the account list / runtime state. | `accounts.json` / `accounts_state.json` |
| `QUOTA_SWITCH_THRESHOLD` | Usage % at which an account is benched. | `95.0` |
| `ACCOUNT_RECOVERY_TIMEOUT` | Circuit-breaker base backoff (seconds). | `60` |
| `VPN_PROXY_URL` | Optional outbound HTTP/SOCKS5 proxy for reaching Z.AI. | *(unset)* |

The full list (model aliases, per-model context limits, retry/timeout tuning,
Cloudflare WARP egress self-healing, OAuth flow limits, etc.) is documented
inline in `config.py` and `.env.example`.

## Architecture

```
main.py         FastAPI app assembly + lifespan (HTTP client, AccountManager, background tasks)
config.py       Centralized settings/env loading, model routing table, feature flags
routes/         openai.py, anthropic.py, admin.py, dashboard.py -- HTTP route handlers
models/         openai.py, anthropic.py -- Pydantic request/response schemas
zai/            account_manager.py, client.py, model_router.py, converters_*.py,
                usage_monitor.py, account_errors.py, captcha.py, warp_control.py,
                zcode_*.py -- core proxy / rotation / payload-conversion logic
gui/            Standalone PySide6 desktop manager (optional)
static/         Dashboard CSS/JS (htmx)
templates/      Jinja2 dashboard templates
tests/          397 unit + integration tests (pytest, respx-mocked upstream)
scripts/        Captcha-solver Node script, deploy/backup/entrypoint shell scripts
```

**Endpoints at a glance:**

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/v1/models` | OpenAI-style model list |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (streaming + non-streaming) |
| `POST` | `/v1/messages` | Anthropic-compatible Messages API |
| `GET` | `/admin/accounts` | List accounts, quotas, circuit state |
| `POST` | `/admin/accounts/refresh` | Force a quota refresh |
| `POST` | `/admin/accounts/import` | Import the locally logged-in ZCode account |
| `POST` | `/admin/accounts/connect` | Start a browser OAuth "add account" flow |
| `GET` | `/dashboard` | Live web dashboard |

## Docker

```bash
cp accounts.example.json accounts.json   # fill in real credentials first
cp .env.example .env
docker compose up -d
```

Optional TLS-terminating nginx reverse proxy:

```bash
docker compose --profile proxy up -d
```

Local development with hot-reload (mounts the source tree):

```bash
cp docker-compose.override.yml.example docker-compose.override.yml
docker compose up
```

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
ruff check .
```

The GitHub Actions CI pipeline (`.github/workflows/ci.yml`) runs lint
(`ruff` + `mypy`) and the full test suite on every push/PR, then builds the
Docker image.

## Security

- `accounts.json`, `accounts.json.bak`, `accounts_state.json`, and `.env` are
  all excluded via `.gitignore` — **never commit real credentials**. Use
  `accounts.example.json` / `.env.example` as templates.
- The gateway binds to `127.0.0.1` by default (not exposed externally) and
  requires a `PROXY_API_KEY` Bearer token on every generation/admin call; it
  refuses to start with an empty or placeholder key.
- Account tokens are masked in API responses and logs, never printed or
  echoed back in errors. `AUDIT_ROUND10.md` and `AUDIT_ROUND12.md` document a
  12-round internal security audit history, including constant-time auth
  comparisons and internal-error detail redaction (no stack traces or secrets
  leak to clients).
- If you fork or self-host this: generate your own `PROXY_API_KEY`, keep
  `accounts.json` / `.env` out of version control, and rotate any credential
  that was ever committed by mistake.

## License

Licensed under **CC BY-NC 4.0** — free for personal and non-commercial use.
See [`LICENSE`](LICENSE). For commercial use, see
[`COMMERCIAL-LICENSING.md`](COMMERCIAL-LICENSING.md).

---

**Keywords:** Z.AI proxy, GLM Coding Plan, OpenAI-compatible API gateway,
Anthropic-compatible API gateway, Claude API proxy, GLM-4.6, GLM-5.2,
multi-account rotation, FastAPI proxy gateway, OpenCode provider, LLM API
gateway, self-hosted AI gateway, Python, Docker