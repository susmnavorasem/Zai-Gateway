# Round 12 — Full re-audit + close-out of Round 10 NITs (2026-06-24)

Scope: complete re-read of `zai/`, `routes/`, `models/`, `main.py`, `config.py`
(~7300 LoC) plus a decision on the three NITs left open at the end of Round 10.
Baseline before fixes: **182 tests passing**, ruff clean.

## Verdict
No new correctness, resource, secret-leak, or concurrency defects found. All
fixes from Rounds 1–11 (defects A–L, BUG-1, the dashboard constant-time /
500-leak / extract_text_content work) are verified in place. The only change in
this round closes the last Round-10 housekeeping item (NIT-2): the three inline
`import json as _json` statements in `converters_anthropic.py` are hoisted to a
single module-level `import json`. Behaviour is unchanged; 7 new tests pin the
(de)serialization that those imports backed.

## Re-audit coverage (all verified clean)
- `zai/converters_anthropic.py` — request + response converters, the
  `tool_index_map` streaming fix (BUG-1), `extract_text_content` edge cases.
- `zai/converters_core.py`, `zai/converters_openai.py` — passthrough
  normalization, schema/tool sanitization.
- `zai/client.py` — single-account retry, defect-G buffered-response rebuild.
- `zai/account_manager.py` — sequential selection, circuit breaker, persistence,
  idempotent register (NIT-3 re-evaluated, see below).
- `zai/usage_monitor.py`, `zai/account_errors.py` — IP-rate-limit-aware balance
  polling, quota/rate-limit classification.
- `zai/model_router.py`, `zai/captcha.py`, `zai/zcode_plan.py`,
  `zai/zcode_generation.py`, `zai/zcode_connect.py`, `zai/zcode_credentials.py`
  — captcha lifecycle (defects C/D/J/K), zcode-plan body mutation, OAuth flow
  (defect-L `_json_or_raise`), enc:v1 decryption.
- `routes/openai.py`, `routes/anthropic.py`, `routes/admin.py`,
  `routes/dashboard.py` — B023, F/G/H/I, dashboard constant-time auth,
  internal-error 500-leak on all three generation routes, fixed admin messages.
- `main.py`, `config.py`, `models/` — lifespan teardown, CORS, fail-fast on
  placeholder proxy key, permissive pydantic schemas.

## Round 10 NITs — disposition
- **NIT-2 (low): inline `import json` ×3 → FIXED.** Hoisted to
  `import json` at the top of `zai/converters_anthropic.py`; the three call
  sites (`openai_messages_to_anthropic`, `openai_response_to_anthropic`,
  `anthropic_message_to_openai`) now use the module-level name. Harmless before
  (cached in `sys.modules`), but inconsistent with the rest of the codebase.
- **NIT-3 (low): `get_next_account` holds the lock across a quota refresh —
  HELD.** `account_manager.py:432-437` still awaits `self._refresh_quota(account)`
  while holding `self._lock`. Re-evaluated: the balance cache (60s TTL) makes the
  refresh a no-op in the common case, and the UsageMonitor already serializes
  balance calls through its own module-level `_balance_lock`, so the AccountManager
  lock is not the real serialization choke point. A fix that re-checks
  `quota_exhausted` outside the lock would add a second read path and a subtle
  revalidation race for a rarely-hit cold-cache stall. The risk of introducing a
  selection race outweighs the benefit; left as documented.
- **NIT-4 (low): zcode-plan retry-stream asymmetry — HELD.** On the captcha-retry
  arm a streaming non-200 is returned as an open stream with `owner_client`,
  whereas the non-retry arm buffers + rebuilds + closes in place. Re-evaluated:
  the route (`routes/openai.py:320-325`) reliably closes `owner` after
  `_read_error`, so there is no leak — only stylistic asymmetry. Rewriting the
  well-tested retry arm purely for symmetry risks regression for no functional
  gain; left as documented.

## Implemented fix (NIT-2)
`zai/converters_anthropic.py`: removed three `import json as _json` function-body
imports, replaced with a single module-level `import json`. The argument
(de)serialization these backed is unchanged:
- OpenAI `assistant.tool_calls[].function.arguments` (JSON string) → Anthropic
  `tool_use.input` (parsed dict; malformed → `{}`).
- Z.AI response `tool_calls[].function.arguments` → `tool_use.input` (same).
- Anthropic `tool_use.input` (dict) → OpenAI `arguments` (JSON string;
  non-serializable → `{}`).

## Test/lint status
- `pytest`: 182 → **189 passing** (+7 `tests/test_converters_json.py`).
- `ruff check .`: clean.
- `import json` hoist verified via module-source inspection (no stale inline
  imports; module-level import present).
