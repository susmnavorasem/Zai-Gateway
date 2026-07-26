# -*- coding: utf-8 -*-

"""
Integration test for the WARP startup-readiness hook in main.lifespan.

Pins:
  * When the deployment is WARP-managed, lifespan startup calls
    warp_ensure_connected exactly once (egress brought up before serving).
  * The gateway STILL starts (health 200) even when warp_ensure_connected
    returns False -- a WARP that can't come up must not crash boot.
  * When NOT WARP-managed, warp_ensure_connected is never called (passthrough).

Upstream/warp-cli are fully mocked: warp_ensure_connected is replaced with an
async stub. No real warp-cli, no network, no generation.
"""

import os

import pytest

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config  # noqa: E402

pytestmark = [pytest.mark.integration]


def test_startup_calls_warp_ensure_connected_when_managed(gateway, monkeypatch):
    from fastapi.testclient import TestClient

    calls = {"n": 0}

    async def fake_ensure():
        calls["n"] += 1
        return True

    monkeypatch.setattr(config, "is_warp_managed", lambda: True)
    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_ensure_connected", fake_ensure)

    with TestClient(gateway.app) as c:
        assert c.get("/health").status_code == 200
    assert calls["n"] == 1


def test_startup_survives_warp_unavailable(gateway, monkeypatch):
    from fastapi.testclient import TestClient

    async def fake_ensure():
        return False  # WARP could not come up

    monkeypatch.setattr(config, "is_warp_managed", lambda: True)
    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_ensure_connected", fake_ensure)

    # Gateway must still start and serve health despite WARP being down.
    with TestClient(gateway.app) as c:
        assert c.get("/health").status_code == 200


def test_startup_skips_warp_when_not_managed(gateway, monkeypatch):
    from fastapi.testclient import TestClient

    calls = {"n": 0}

    async def fake_ensure():
        calls["n"] += 1
        return True

    monkeypatch.setattr(config, "is_warp_managed", lambda: False)
    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_ensure_connected", fake_ensure)

    with TestClient(gateway.app) as c:
        assert c.get("/health").status_code == 200
    assert calls["n"] == 0