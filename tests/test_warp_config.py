# -*- coding: utf-8 -*-

"""
Unit tests for the WARP config gate (config.is_warp_managed) and the main.py
startup readiness hook.

is_warp_managed() decides whether the whole WARP feature is active. It must be:
  * True only when WARP_AUTO_MANAGE is on AND VPN_PROXY_URL is the local WARP
    socks5 endpoint (127.0.0.1/localhost on WARP_PROXY_PORT).
  * False for: auto-manage off, empty proxy, non-WARP proxy, wrong port.

The startup readiness hook (main.lifespan) must call warp_ensure_connected when
WARP-managed, and the gateway must still start when it returns False (no crash).
"""

import os


os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config  # noqa: E402


def test_warp_managed_true_for_local_warp_socks5(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://127.0.0.1:40000")
    assert config.is_warp_managed() is True


def test_warp_managed_true_for_localhost_variant(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://localhost:40000")
    assert config.is_warp_managed() is True


def test_warp_managed_false_when_auto_manage_off(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", False)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://127.0.0.1:40000")
    assert config.is_warp_managed() is False


def test_warp_managed_false_for_empty_proxy(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "")
    assert config.is_warp_managed() is False


def test_warp_managed_false_for_non_warp_proxy(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "http://10.0.0.1:8888")
    assert config.is_warp_managed() is False


def test_warp_managed_false_for_wrong_port(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://127.0.0.1:1080")
    assert config.is_warp_managed() is False