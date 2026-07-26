# Round 11 — Targeted regression & hardening audit (2026-06-24)

Scope: re-audit of the code paths flagged for hardening in round 10 + closure
of the last test-coverage gaps. Baseline before fixes: **179 tests passing**,
ruff clean.

## Verdict
All five round-10/11 hardening fixes hold and are now pinned by dedicated
regression tests. No new correctness, resource, or secret-leak defects found.
The codebase now has zero untested error-class boundaries on the request path.

## Implemented fixes (verified in place)

1. **Dashboard auth constant-time** (`routes/dashboard.py:187, 376`): both the
   `verify_dashboard_access` Bearer check and the `dashboard_login` key check
   use `hmac.compare_digest` instead of `==`, closing a timing oracle on the
   proxy key. *Regression:* `TestDashboard.test_dashboard_bearer_auth_accepts_
   correct_key` (correct key accepted; wrong + same-length near-miss + empty
   Bearer all rejected).

2. **`converters_core.extract_text_content` None-text** (`zai/converters_
   core.py:47-54`): a content block `{"type":"text","text":null}` (or any dict
   with a null `text`) previously appended `None` into the joined parts and
   raised `TypeError` at `"".join(parts)`. Now coerced to `""`. *Regression:*
   `tests/test_converters_core.py` (8 cases incl. mixed-null + object-attr).

3. **Internal-error 500-leak on all three generation routes**
   (`routes/openai.py:276-281, 484-488`; `routes/anthropic.py:460-463`): each
   handler's `except Exception` now logs the detail server-side and returns a
   fixed `"Internal Server Error"` (never `str(e)`), so upstream fragments /
   file paths / JWT pieces can't reach the client. *Regression:* the new
   `TestInternalErrorNoLeak` class (3 tests, mutation-verified — temporarily
   reverting the guard to `detail=str(e)` makes the test fail as expected).

4. **Admin connect/status fixed messages** (`routes/admin.py:142-151, 185-196,
   215-216`): import `FileNotFoundError`→fixed 404, `ValueError`→fixed 422,
   generic→500 with `type(e).__name__` logged only; OAuth `RuntimeError`→502
   fixed message; `OAuthFlowLimitError`→429; unknown flow→404 `"Unknown flow"`
   (no echo of the attacker-supplied id). *Regression:* `tests/integration/
   test_zcode_routes.py` (`TestImportRoute`, `TestConnectRoute`,
   `TestConnectStatusRoute`, each asserting `_assert_no_token_leak`).

## BUG-1 (round 10, unchanged) streaming `tool_calls[].index`
Held. The `tool_index_map` fix in `routes/openai.py` + the converter signature
change in `converters_anthropic.py` remain in place and tested.

## Test/lint status
- `pytest`: 179 → **182 passing** (+3 `TestInternalErrorNoLeak`).
- `ruff check .`: clean.
- module import smoke-test (`main`, all `routes.*`, `zai.*`): OK.

---


# Round 10 — Fresh full codebase audit (2026-06-23)

Scope: all of `zai/`, `routes/`, `models/`, `main.py`, `config.py` (~7300 LoC).
Baseline before fixes: **165 tests passing**, ruff clean.

## Verdict
The codebase is in strong shape. Prior rounds fixed the resource-leak and
classification defects (A–K) and they hold. This round found **one real bug**
(severity: medium, streaming tool-call index mapping) plus a handful of minor
hardening/consistency improvements. No data-loss, secret-leak or concurrency
correctness defects remain.

---

## BUG-1 (medium): streaming `tool_calls[].index` uses Anthropic block index

`converters_anthropic.anthropic_sse_line_to_openai` copies the upstream
Anthropic **content-block index** straight into the OpenAI
`tool_calls[].index` field (lines 659, 688):

```python
index = data.get("index", 0)        # Anthropic block index (text+image+tool_use)
...
"tool_calls": [{"index": index, ...}]
```

The two indexing schemes are NOT the same:
- Anthropic indexes ALL content blocks in order (text=0, image=1, tool_use=2...).
- OpenAI indexes ONLY tool_calls, 0-based contiguous (0, 1, 2...).

So a turn that emits a text block then a single `tool_use` block produces a
`tool_call` with `index=1` (Anthropic block index) instead of `index=0`
(OpenAI tool index). OpenCode / OpenAI-style clients assemble
`tool_calls` into a dict keyed by `index`; an offset/missing-0 index yields a
malformed tool call (wrong `id`/`name`/`arguments` stitching or a dropped call).

**Repro** (verified empirically): text block @ Anthropic index 0 + tool_use @
Anthropic index 1 → both emitted chunks carry `tool_calls[0].index == 1`.

Path active only under `ROUTE_GENERATION_VIA_ZCODE_PLAN` streaming. Non-streaming
path (`anthropic_message_to_openai`) is correct (no index, it rebuilds the list).

**Fix**: maintain a `tool_use` block index -> OpenAI tool index map inside the
stream translator (the converter is stateless per-event, so the mapping must be
done by the per-stream caller that owns the block order, OR the converter tracks
it via a small state object). See IMPLEMENTED FIX below.

---

## NIT-1 (low): `_openai_content_to_anthropic_blocks` — empty list stays a list

`converters_anthropic.py:290-293`: the single-text-block collapse path returns
a string, but an all-image or empty list returns `[]`. `openai_messages_to_
anthropic` then guards `if converted == "" or converted == []: continue` (line
368), so empty-list messages are correctly skipped. **No bug** — noting it is
intentional; no change needed.

## NIT-2 (low): converters import `json` twice inline

`converters_anthropic.py` does `import json as _json` inside three functions
(lines 354, 503, 569) but never at module top. Harmless (cached in sys.modules)
but inconsistent. Optional: hoist to a single module-level `import json`.

## NIT-3 (low): `get_next_account` holds lock across network I/O

`account_manager.get_next_account` calls `await self._refresh_quota(account)`
(stripe network call) **while holding `self._lock`** (lines 434-437). Under load
a slow/stale quota refresh blocks ALL account selection for every concurrent
request. The UsageMonitor itself serializes balance calls through its own
module lock, so the AccountManager lock is held longer than necessary.

**Severity**: low — the balance cache (60s TTL) usually makes the refresh a
no-op, and `_balance_lock` is the real serialization point. But a cold/quota-
expired account during burst traffic can stall the selection lock for the full
retry backoff chain. Worth a follow-up to refresh outside the lock; not
blocking.

## NIT-4 (low): zcode-plan streaming non-200 on retry path not buffered

`zcode_generation.generate_via_zcode_plan`, final return (lines 253-256): on the
captcha-retry, a streaming request that returns non-200 is returned as an OPEN
streaming response with `owner_client` set, and the route's `_read_error` then
reads it. This works (route reads `.aread()` on the open stream then closes
owner) but the non-retry path (lines 220-224) buffers + rebuilds + closes here
instead. Inconsistent handling between the two arms. Not a leak (route closes
owner), just asymmetric. Low priority.

---

## IMPLEMENTED FIX (BUG-1)

The stream translator in `routes/openai.py` (`_openai_sse_from_anthropic_stream`
→ `anthropic_sse_line_to_openai`) is the per-stream owner and can track the
Anthropic block-index → OpenAI tool-index mapping. Two-part fix:

1. `converters_anthropic.anthropic_sse_line_to_openai` gains an optional
   `tool_index_map` param. When the event opens a `tool_use` block it allocates
   a new OpenAI index for that block index; `input_json_delta`/opener chunks
   then use the mapped index. Stateless callers (tests, no mixed blocks) pass
   nothing and keep the old behaviour (0-based by block index is fine when the
   caller remaps).
2. `routes/openai.py` creates the map once per stream and threads it through
   every event, so a real text-then-tool_use turn emits `tool_calls[0]` (not
   `tool_calls[1]`).

A regression test (text block + tool_use block) is added under
`tests/test_zcode_generation.py` style.

## Test/lint status after fix
- `pytest`: 165 → 166 passing (new regression test).
- `ruff check .`: clean.
