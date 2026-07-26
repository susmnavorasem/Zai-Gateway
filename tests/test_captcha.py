# -*- coding: utf-8 -*-

"""
Unit tests for the Aliyun captcha solver wrapper (zai/captcha.py).

Everything external is mocked: the Node subprocess (asyncio.create_subprocess_exec)
and the captcha-config HTTP fetch. No real Node, no real network, no real sleeps.

Coverage:
  * config fetch + 60s cache (and malformed config -> unavailable)
  * solve -> token cache (reuse) -> single-use invalidate
  * graceful degradation when Node / jsdom / SDK missing
  * solver bad output / non-zero exit / timeout -> CaptchaSolverUnavailable
  * no secret (verify_param / JWT) is ever logged
"""

import asyncio
import contextlib
import os

import httpx
import pytest

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import zai.captcha as cap
from zai.captcha import (
    CaptchaSolver,
    CaptchaConfig,
    CaptchaSolverUnavailable,
)
from zai.zcode_plan import CaptchaToken


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class _FakeProc:
    """Stand-in for an asyncio subprocess with a canned communicate()."""

    def __init__(
        self,
        stdout=b"",
        stderr=b"",
        returncode=0,
        *,
        hang=False,
        raise_on_communicate=None,
    ):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self._hang = hang
        self._raise = raise_on_communicate
        self.killed = False
        self.waited = False

    async def communicate(self, input=None):
        if self._raise is not None:
            raise self._raise
        if self._hang:
            await asyncio.sleep(3600)
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True

    async def wait(self):
        self.waited = True
        return self.returncode


def _make_solver(monkeypatch, *, available=True):
    """A CaptchaSolver with availability short-circuited to ``available``."""
    solver = CaptchaSolver(shared_client=None)

    async def fake_avail(self, *, refresh=False):
        return (available, "Node v22, jsdom resolvable, SDK present"
                if available else "captcha solver unavailable: missing jsdom")

    monkeypatch.setattr(CaptchaSolver, "check_availability", fake_avail)
    return solver


_GOOD_CFG = CaptchaConfig(scene_id="scene123", prefix="abcd", region="ap-southeast-1")


# --------------------------------------------------------------------------
# Config fetch + cache
# --------------------------------------------------------------------------

def test_parse_config_extracts_captcha():
    payload = {"data": {"configs": {"captcha": {
        "sceneId": "s1", "prefix": "px", "region": "rg", "enabled": True,
    }}}}
    cfg = CaptchaSolver._parse_config(payload)
    assert cfg is not None
    assert cfg.scene_id == "s1" and cfg.prefix == "px" and cfg.region == "rg"
    assert cfg.enabled is True


def test_parse_config_missing_returns_none():
    assert CaptchaSolver._parse_config({"data": {"configs": {}}}) is None
    assert CaptchaSolver._parse_config({"nope": 1}) is None
    # missing sceneId
    assert CaptchaSolver._parse_config(
        {"data": {"configs": {"captcha": {"region": "rg"}}}}
    ) is None


async def test_get_captcha_config_caches(monkeypatch):
    solver = CaptchaSolver(shared_client=None)
    calls = {"n": 0}

    async def fake_get(url):
        calls["n"] += 1
        return {"data": {"configs": {"captcha": {
            "sceneId": "s1", "prefix": "px", "region": "rg", "enabled": True}}}}

    monkeypatch.setattr(solver, "_http_get_json", fake_get)
    c1 = await solver.get_captcha_config()
    c2 = await solver.get_captcha_config()
    assert c1 is c2
    assert calls["n"] == 1  # second call served from cache


async def test_get_captcha_config_malformed_raises(monkeypatch):
    solver = CaptchaSolver(shared_client=None)

    async def fake_get(url):
        return {"data": {"configs": {"captcha": {"prefix": "x"}}}}  # no sceneId

    monkeypatch.setattr(solver, "_http_get_json", fake_get)
    with pytest.raises(CaptchaSolverUnavailable):
        await solver.get_captcha_config()


# --------------------------------------------------------------------------
# Solving: every call mints a fresh single-use token (no token cache)
# --------------------------------------------------------------------------

async def test_solve_mints_distinct_single_use_tokens(monkeypatch):
    solver = _make_solver(monkeypatch, available=True)

    async def fake_cfg(*, force=False):
        return _GOOD_CFG

    runs = {"n": 0}

    async def fake_run(cfg):
        runs["n"] += 1
        return CaptchaToken(verify_param=f"VP{runs['n']}", region=cfg.region)

    monkeypatch.setattr(solver, "get_captcha_config", fake_cfg)
    monkeypatch.setattr(solver, "_run_solver", fake_run)

    t1 = await solver.solve_captcha()
    assert t1.verify_param == "VP1"
    # Strict single-use (defect B): a verify_param is single-use, so every solve
    # mints its own fresh token. There is intentionally NO solved-token cache
    # (caching a single-use param to reuse across callers would hand a loser a
    # spent param -> upstream 3007).
    t2 = await solver.solve_captcha()
    assert t2.verify_param == "VP2"
    assert t2 is not t1
    assert runs["n"] == 2

    # invalidate() is a stable no-op hook (defect M): it must not raise even
    # though there is no cache to drop.
    solver.invalidate()
    t3 = await solver.solve_captcha()
    assert t3.verify_param == "VP3"
    assert runs["n"] == 3


async def test_solve_unavailable_raises(monkeypatch):
    solver = _make_solver(monkeypatch, available=False)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver.solve_captcha()
    assert "unavailable" in str(ei.value).lower()


async def test_solve_force_accepted_for_compat(monkeypatch):
    # defect M: force= is accepted for API compatibility but, with no token
    # cache, both calls still mint (there is nothing to bypass). This pins the
    # contract so a future "optimization" that reintroduces a cache does not
    # silently change behavior.
    solver = _make_solver(monkeypatch, available=True)

    async def fake_cfg(*, force=False):
        return _GOOD_CFG

    runs = {"n": 0}

    async def fake_run(cfg):
        runs["n"] += 1
        return CaptchaToken(verify_param=f"VP{runs['n']}", region=cfg.region)

    monkeypatch.setattr(solver, "get_captcha_config", fake_cfg)
    monkeypatch.setattr(solver, "_run_solver", fake_run)

    await solver.solve_captcha()
    await solver.solve_captcha(force=True)
    assert runs["n"] == 2


# --------------------------------------------------------------------------
# _run_solver subprocess contract
# --------------------------------------------------------------------------

async def test_run_solver_parses_success(monkeypatch):
    solver = CaptchaSolver(shared_client=None)

    async def fake_exec(*args, **kwargs):
        return _FakeProc(
            stdout=b'{"ok":true,"verify_param":"PARAM-XYZ","region":"rg"}\n',
            returncode=0,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    tok = await solver._run_solver(_GOOD_CFG)
    assert tok.verify_param == "PARAM-XYZ"
    assert tok.region == "rg"


async def test_run_solver_failure_result_raises(monkeypatch):
    solver = CaptchaSolver(shared_client=None)

    async def fake_exec(*args, **kwargs):
        return _FakeProc(stdout=b'{"ok":false,"error":"solve timeout"}\n', returncode=2)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver._run_solver(_GOOD_CFG)
    assert "solve timeout" in str(ei.value)


async def test_run_solver_no_json_raises(monkeypatch):
    """jsdom-missing crash: non-zero exit, no JSON on stdout."""
    solver = CaptchaSolver(shared_client=None)

    async def fake_exec(*args, **kwargs):
        return _FakeProc(
            stdout=b"",
            stderr=b"Error: Cannot find module 'jsdom'\n    at ...",
            returncode=1,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver._run_solver(_GOOD_CFG)
    msg = str(ei.value)
    assert "without valid JSON" in msg
    assert "jsdom" in msg


async def test_run_solver_timeout_kills(monkeypatch):
    solver = CaptchaSolver(shared_client=None)
    proc = _FakeProc(hang=True)

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(cap, "ZCODE_CAPTCHA_SOLVE_TIMEOUT", 0.05)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver._run_solver(_GOOD_CFG)
    assert "timed out" in str(ei.value)
    assert proc.killed is True


async def test_run_solver_launch_failure_raises(monkeypatch):
    solver = CaptchaSolver(shared_client=None)

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("node not found")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver._run_solver(_GOOD_CFG)
    assert "cannot launch Node" in str(ei.value)


def test_parse_solver_output_scans_lines():
    out = b"noise line\n{\"ok\":true,\"verify_param\":\"P\",\"region\":\"r\"}\n"
    obj = CaptchaSolver._parse_solver_output(out, 0)
    assert obj == {"ok": True, "verify_param": "P", "region": "r"}
    assert CaptchaSolver._parse_solver_output(b"", 1) is None
    assert CaptchaSolver._parse_solver_output(b"not json at all", 1) is None


# --------------------------------------------------------------------------
# Availability probe (graceful degradation)
# --------------------------------------------------------------------------

async def test_check_availability_missing_node(monkeypatch, tmp_path):
    # Point at a script path that exists, with the SDK alongside it, so the only
    # failure is Node missing.
    script = tmp_path / "solver.js"
    script.write_text("// solver", encoding="utf-8")
    (tmp_path / "AliyunCaptcha.js").write_text("// sdk", encoding="utf-8")
    solver = CaptchaSolver(shared_client=None, script_path=str(script))

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("node missing")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    available, detail = await solver.check_availability()
    assert available is False
    assert "Node.js" in detail
    assert "unavailable" in detail.lower()


async def test_check_availability_all_present(monkeypatch, tmp_path):
    script = tmp_path / "solver.js"
    script.write_text("// solver", encoding="utf-8")
    (tmp_path / "AliyunCaptcha.js").write_text("// sdk", encoding="utf-8")
    solver = CaptchaSolver(shared_client=None, script_path=str(script))

    calls = {"n": 0}

    async def fake_exec(*args, **kwargs):
        calls["n"] += 1
        # First call: node --version. Second: require.resolve('jsdom').
        return _FakeProc(stdout=b"v22.0.0\n", returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    available, detail = await solver.check_availability()
    assert available is True
    assert "jsdom resolvable" in detail
    # cached
    available2, _ = await solver.check_availability()
    assert available2 is True


# --------------------------------------------------------------------------
# No secret logging
# --------------------------------------------------------------------------

def test_mask_never_reveals_value():
    assert cap._mask("super-secret-token-value") == "<24 chars>"
    assert cap._mask("") == "<empty>"
    assert cap._mask(None) == "<empty>"


async def test_solve_does_not_log_verify_param(monkeypatch):
    solver = _make_solver(monkeypatch, available=True)

    async def fake_cfg(*, force=False):
        return _GOOD_CFG

    secret = "SENSITIVE-VERIFY-PARAM-DO-NOT-LOG-1234567890"

    async def fake_run(cfg):
        return CaptchaToken(verify_param=secret, region=cfg.region)

    monkeypatch.setattr(solver, "get_captcha_config", fake_cfg)
    monkeypatch.setattr(solver, "_run_solver", fake_run)

    records = []
    handler_id = cap.logger.add(lambda m: records.append(str(m)), level="DEBUG")
    try:
        await solver.solve_captcha()
    finally:
        cap.logger.remove(handler_id)

    blob = "".join(records)
    assert secret not in blob
    assert "<%d chars>" % len(secret) in blob  # masked length appears instead


# --------------------------------------------------------------------------
# Defect B: strict single-use under concurrency
# --------------------------------------------------------------------------

async def test_concurrent_callers_never_share_token(monkeypatch):
    """Two concurrent solve_captcha() callers must each get a DISTINCT param.

    The verify_param is single-use; the old cache handed the same usable token
    to every caller within the TTL, guaranteeing upstream 3007 on all but the
    first. Because each solve now mints its own fresh token under the lock (no
    solved-token cache), the two callers can never receive the same param.
    """
    solver = _make_solver(monkeypatch, available=True)

    async def fake_cfg(*, force=False):
        return _GOOD_CFG

    runs = {"n": 0}

    async def fake_run(cfg):
        runs["n"] += 1
        # Yield so both coroutines genuinely interleave around the lock.
        await asyncio.sleep(0)
        return CaptchaToken(verify_param=f"VP{runs['n']}", region=cfg.region)

    monkeypatch.setattr(solver, "get_captcha_config", fake_cfg)
    monkeypatch.setattr(solver, "_run_solver", fake_run)

    t1, t2 = await asyncio.gather(
        solver.solve_captcha(), solver.solve_captcha()
    )
    # Distinct single-use params; never the same token object/value.
    assert t1.verify_param != t2.verify_param
    assert {t1.verify_param, t2.verify_param} == {"VP1", "VP2"}


async def test_no_solved_token_cache_attribute_exists():
    """Defect M regression: the dead solved-token cache machinery must stay gone.

    The old code carried a ``_cached`` field, a ``_CachedToken`` dataclass, and a
    ``usable()``/``expires_at`` take-and-clear branch that was NEVER populated
    (always cleared), so the whole "single-use token cache" was dead, misleading
    code. Removing it is the fix; this test pins the removal so a future change
    cannot silently resurrect the misleading dead cache. Caching a single-use
    param to reuse across callers would hand a loser a spent param (3007).
    """
    solver = CaptchaSolver(shared_client=None)
    # The dead cache attribute must not exist (resurrecting it would be a
    # regression of this defect).
    assert not hasattr(solver, "_cached")
    # The dead dataclass must not exist on the module.
    assert not hasattr(cap, "_CachedToken")
    # invalidate() is a harmless, always-succeeds no-op (returns None, no attr).
    solver.invalidate()
    assert solver.invalidate() is None


# --------------------------------------------------------------------------
# Defect C: a negative availability result is re-probed (not cached forever)
# --------------------------------------------------------------------------

async def test_negative_availability_is_reprobed(monkeypatch, tmp_path):
    script = tmp_path / "solver.js"
    script.write_text("// solver", encoding="utf-8")
    (tmp_path / "AliyunCaptcha.js").write_text("// sdk", encoding="utf-8")
    solver = CaptchaSolver(shared_client=None, script_path=str(script))

    state = {"node_ok": False}

    async def fake_exec(*args, **kwargs):
        if not state["node_ok"]:
            raise FileNotFoundError("node missing (transient)")
        return _FakeProc(stdout=b"v22.0.0\n", returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    # Make the negative TTL effectively zero so the stale negative expires now.
    monkeypatch.setattr(cap, "ZCODE_CAPTCHA_AVAILABILITY_NEG_TTL", 0.0)

    avail1, _ = await solver.check_availability()
    assert avail1 is False  # transient failure cached as negative

    # Node recovers; because the negative TTL has elapsed, a fresh probe runs
    # instead of serving the stale negative forever.
    state["node_ok"] = True
    avail2, detail2 = await solver.check_availability()
    assert avail2 is True
    assert "jsdom resolvable" in detail2


async def test_positive_availability_is_cached(monkeypatch, tmp_path):
    """A positive result is cached for the process lifetime (no re-probe)."""
    script = tmp_path / "solver.js"
    script.write_text("// solver", encoding="utf-8")
    (tmp_path / "AliyunCaptcha.js").write_text("// sdk", encoding="utf-8")
    solver = CaptchaSolver(shared_client=None, script_path=str(script))

    calls = {"n": 0}

    async def fake_exec(*args, **kwargs):
        calls["n"] += 1
        return _FakeProc(stdout=b"v22.0.0\n", returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    a1, _ = await solver.check_availability()
    probes_after_first = calls["n"]
    a2, _ = await solver.check_availability()
    assert a1 is True and a2 is True
    # Second call served from cache: no further subprocess probes.
    assert calls["n"] == probes_after_first


# --------------------------------------------------------------------------
# Defect D: a bad config HTTP response -> CaptchaSolverUnavailable (503), not 500
# --------------------------------------------------------------------------

async def test_config_http_5xx_raises_unavailable(monkeypatch):
    solver = CaptchaSolver(shared_client=None)
    req = httpx.Request("GET", "https://zcode.z.ai/api/v1/client/configs")
    resp = httpx.Response(503, text="<html>Service Unavailable</html>", request=req)

    async def fake_get(url, timeout=None):
        return resp

    async def fake_client_get(self, url, timeout=None):
        return resp

    # Patch the transient-client path by giving the solver a fake shared client.
    class _C:
        async def get(self, url, timeout=None):
            return resp

    solver._shared_client = _C()
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver.get_captcha_config()
    assert "HTTP 503" in str(ei.value)


async def test_config_non_json_body_raises_unavailable(monkeypatch):
    solver = CaptchaSolver(shared_client=None)
    req = httpx.Request("GET", "https://zcode.z.ai/api/v1/client/configs")
    # 200 but an HTML body (e.g. captive proxy) -> json() would ValueError.
    resp = httpx.Response(200, text="<html>not json</html>", request=req)

    class _C:
        async def get(self, url, timeout=None):
            return resp

    solver._shared_client = _C()
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver.get_captcha_config()
    assert "not valid JSON" in str(ei.value)


# --------------------------------------------------------------------------
# Defect J: a non-timeout communicate() error must still reap the child
# --------------------------------------------------------------------------

async def test_run_solver_communicate_error_reaps_process(monkeypatch):
    """A communicate() error other than TimeoutError must still kill+wait the
    child so it is never orphaned (defect J).

    Simulates BrokenPipeError: the Node solver crashes while we write stdin,
    so communicate() raises before returning any output. Previously only
    asyncio.TimeoutError was handled, so the proc leaked.
    """
    solver = CaptchaSolver(shared_client=None)
    proc = _FakeProc(raise_on_communicate=BrokenPipeError("stdin pipe closed"))

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    # The error propagates (it is not swallowed into a fake "unavailable"
    # string), but the child is reaped first.
    with pytest.raises(BrokenPipeError):
        await solver._run_solver(_GOOD_CFG)
    assert proc.killed is True
    assert proc.waited is True


async def test_run_solver_timeout_still_reaps(monkeypatch):
    """Timeout path still reaps (kill+wait) after the defect-J refactor."""
    solver = CaptchaSolver(shared_client=None)
    proc = _FakeProc(hang=True)

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(cap, "ZCODE_CAPTCHA_SOLVE_TIMEOUT", 0.05)
    with pytest.raises(CaptchaSolverUnavailable) as ei:
        await solver._run_solver(_GOOD_CFG)
    assert "timed out" in str(ei.value)
    assert proc.killed is True
    assert proc.waited is True


# --------------------------------------------------------------------------
# Defect K: availability probes must reap their subprocesses
# --------------------------------------------------------------------------

async def test_check_availability_node_probe_timeout_reaps(monkeypatch, tmp_path):
    """A hung `node --version` probe must be killed+waited, not orphaned.

    The probe uses asyncio.wait_for(proc.communicate(), timeout=10.0). With a
    hanging proc the wait_for times out; the fix (defect K) reaps the proc on
    that TimeoutError. We monkeypatch asyncio.wait_for in the captcha module so
    it raises TimeoutError immediately, then assert the proc was reaped.
    """
    script = tmp_path / "solver.js"
    script.write_text("// solver", encoding="utf-8")
    (tmp_path / "AliyunCaptcha.js").write_text("// sdk", encoding="utf-8")
    solver = CaptchaSolver(shared_client=None, script_path=str(script))
    proc = _FakeProc(hang=True)

    async def fake_exec(*args, **kwargs):
        return proc

    async def instant_timeout(coro, timeout):
        # Drain the coroutine so it doesn't leak, then time out.
        t = asyncio.ensure_future(coro)
        try:
            await asyncio.sleep(0)
        finally:
            if not t.done():
                t.cancel()
                with contextlib.suppress(BaseException):
                    await t
        raise asyncio.TimeoutError()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(cap.asyncio, "wait_for", instant_timeout)
    available, detail = await solver.check_availability()
    assert available is False
    assert "timed out" in detail.lower()
    assert proc.killed is True
    assert proc.waited is True
