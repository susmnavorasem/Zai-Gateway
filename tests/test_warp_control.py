# -*- coding: utf-8 -*-

"""
Unit tests for the Cloudflare WARP control helper (zai/warp_control.py).

Everything external is mocked: the warp-cli subprocess
(asyncio.create_subprocess_exec) and the TCP port probe. No real warp-cli, no
real network, no real sleeps, no generation.

Coverage:
  * warp_status parses Connected / Disconnected / unknown / unavailable from
    canned outputs and NEVER raises on a missing binary / timeout.
  * warp_ensure_connected: short-circuits when already Connected; issues
    mode-proxy + connect and returns True when status flips to Connected;
    returns False gracefully when warp-cli is unavailable.
  * warp_reconnect: issues disconnect + connect; True on Connected, best-effort.
  * Every warp-cli spawn requests CREATE_NO_WINDOW on Windows (hidden).
  * A hung warp-cli is killed + reaped (never orphaned) and times out cleanly.
"""

import asyncio
import os
import subprocess


os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import zai.warp_control as wc  # noqa: E402


class _FakeProc:
    """Stand-in for an asyncio subprocess with a canned communicate()."""

    def __init__(self, stdout=b"", stderr=b"", returncode=0, *, hang=False, raise_on_communicate=None):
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


def _patch_spawn(monkeypatch, proc, captured=None):
    """Patch asyncio.create_subprocess_exec to return proc and record kwargs."""

    async def fake_exec(*args, **kwargs):
        if captured is not None:
            captured.append((args, kwargs))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)


def _no_real_sleep(monkeypatch):
    """Make asyncio.sleep within warp_control a no-op so loops are instant."""

    async def fake_sleep(_secs):
        return None

    monkeypatch.setattr(wc.asyncio, "sleep", fake_sleep)


def test_parse_status_connected():
    assert wc._parse_status("Status update: Connected\nNetwork: healthy") == "Connected"


def test_parse_status_disconnected_not_misread_as_connected():
    assert wc._parse_status("Status update: Disconnected") == "Disconnected"
    assert wc._parse_status("Status update: Disconnecting") == "Disconnected"


def test_parse_status_unknown_and_unavailable():
    assert wc._parse_status("something weird") == "unknown"
    assert wc._parse_status(None) == "unavailable"


async def test_warp_status_connected(monkeypatch):
    cap = []
    _patch_spawn(monkeypatch, _FakeProc(stdout=b"Status update: Connected\n"), cap)
    assert await wc.warp_status() == "Connected"
    _args, kwargs = cap[0]
    expected = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    assert kwargs.get("creationflags") == expected
    assert _args[0] == wc.WARP_CLI_PATH


async def test_warp_status_disconnected(monkeypatch):
    _patch_spawn(monkeypatch, _FakeProc(stdout=b"Status update: Disconnected\n"))
    assert await wc.warp_status() == "Disconnected"


async def test_warp_status_missing_binary_returns_unavailable(monkeypatch):
    async def boom(*args, **kwargs):
        raise FileNotFoundError("warp-cli not found")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    assert await wc.warp_status() == "unavailable"


async def test_warp_status_nonzero_exit_returns_unavailable(monkeypatch):
    _patch_spawn(monkeypatch, _FakeProc(stdout=b"", stderr=b"boom", returncode=1))
    assert await wc.warp_status() == "unavailable"


async def test_warp_status_timeout_is_reaped(monkeypatch):
    proc = _FakeProc(hang=True)
    _patch_spawn(monkeypatch, proc)
    real_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout):
        return await real_wait_for(coro, 0.01)

    monkeypatch.setattr(wc.asyncio, "wait_for", fast_wait_for)
    assert await wc.warp_status() == "unavailable"
    assert proc.killed is True
    assert proc.waited is True


async def test_ensure_connected_short_circuits_when_already_connected(monkeypatch):
    calls = []

    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        calls.append(args)
        return "Status update: Connected"

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: True)

    assert await wc.warp_ensure_connected() is True
    assert calls == [("status",)]


async def test_ensure_connected_issues_connect_then_succeeds(monkeypatch):
    _no_real_sleep(monkeypatch)
    states = iter(["Disconnected", "Connected"])
    issued = []

    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        issued.append(args)
        if args == ("status",):
            try:
                return f"Status update: {next(states)}"
            except StopIteration:
                return "Status update: Connected"
        return ""

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: True)

    assert await wc.warp_ensure_connected() is True
    assert ("mode", "proxy") in issued
    assert ("connect",) in issued


async def test_ensure_connected_unavailable_returns_false(monkeypatch):
    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        return None

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: False)
    assert await wc.warp_ensure_connected() is False


async def test_ensure_connected_times_out_to_false(monkeypatch):
    _no_real_sleep(monkeypatch)

    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        if args == ("status",):
            return "Status update: Disconnected"
        return ""

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: False)
    monkeypatch.setattr(wc, "_CONNECT_WAIT", 0.0)
    assert await wc.warp_ensure_connected() is False


async def test_reconnect_issues_disconnect_then_connect(monkeypatch):
    _no_real_sleep(monkeypatch)
    issued = []

    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        issued.append(args)
        if args == ("status",):
            return "Status update: Connected"
        return ""

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: True)

    assert await wc.warp_reconnect() is True
    assert issued[0] == ("disconnect",)
    assert issued[1] == ("connect",)


async def test_reconnect_best_effort_false_on_timeout(monkeypatch):
    _no_real_sleep(monkeypatch)
    monkeypatch.setattr(wc, "_CONNECT_WAIT", 0.0)

    async def fake_run(*args, timeout=wc._CLI_TIMEOUT):
        if args == ("status",):
            return "Status update: Disconnected"
        return ""

    monkeypatch.setattr(wc, "_run_warp", fake_run)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: False)
    assert await wc.warp_reconnect() is False


async def test_reconnect_never_raises_on_spawn_error(monkeypatch):
    _no_real_sleep(monkeypatch)
    monkeypatch.setattr(wc, "_CONNECT_WAIT", 0.0)

    async def boom(*args, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    monkeypatch.setattr(wc, "_port_listening", lambda *a, **k: False)
    assert await wc.warp_reconnect() is False


async def test_run_warp_requests_no_window(monkeypatch):
    cap = []
    _patch_spawn(monkeypatch, _FakeProc(stdout=b"ok"), cap)
    await wc._run_warp("status")
    _args, kwargs = cap[0]
    expected = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    assert kwargs.get("creationflags") == expected
    assert "stdout" in kwargs and "stderr" in kwargs