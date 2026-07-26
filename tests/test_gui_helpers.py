# -*- coding: utf-8 -*-

"""
Unit tests for the GUI's PURE logic helpers (no Qt event loop / display needed).

These cover the wishlist's testable helpers:
  * compute_next_in_line  -> rotation "next in line" selection
  * humanize_updated_ago  -> quota_checked_at -> "N ago"
  * humanize_resets_in    -> expires_at_ms (daily reset) -> "in Xh"
  * connect_status_label  -> OAuth status token -> human label
  * Account.from_dict / AccountsSnapshot rich-field parsing + next_in_line

They import only gui.models, which has no PySide6 import at module load, so the
suite runs headless under the default interpreter.
"""

from gui.models import (
    QUOTA_STATE_EXHAUSTED,
    QUOTA_STATE_OK,
    Account,
    AccountsSnapshot,
    Quota,
    account_quota_state,
    compute_next_in_line,
    connect_status_label,
    humanize_cooldown,
    humanize_resets_in,
    humanize_updated_ago,
)


def _acc(name, *, account_id="", priority=0, enabled=True, exhausted=False, current=False):
    return Account(
        name=name,
        account_id=account_id or name,
        priority=priority,
        enabled=enabled,
        quota_exhausted=exhausted,
        is_current=current,
    )


# --------------------------------------------------------------------------- #
# compute_next_in_line
# --------------------------------------------------------------------------- #
class TestNextInLine:
    def test_advances_to_following_account(self):
        accts = [_acc("a", priority=0), _acc("b", priority=1), _acc("c", priority=2)]
        nxt = compute_next_in_line(accts, "a")
        assert nxt is not None and nxt.name == "b"

    def test_wraps_around_to_first(self):
        accts = [_acc("a", priority=0), _acc("b", priority=1), _acc("c", priority=2)]
        nxt = compute_next_in_line(accts, "c")
        assert nxt is not None and nxt.name == "a"

    def test_skips_disabled_and_exhausted(self):
        accts = [
            _acc("a", priority=0),
            _acc("b", priority=1, enabled=False),
            _acc("c", priority=2, exhausted=True),
            _acc("d", priority=3),
        ]
        nxt = compute_next_in_line(accts, "a")
        assert nxt is not None and nxt.name == "d"

    def test_skips_then_wraps_to_first_eligible(self):
        accts = [
            _acc("a", priority=0),
            _acc("b", priority=1),
            _acc("c", priority=2, enabled=False),
        ]
        # After b, c is disabled -> wrap to a.
        nxt = compute_next_in_line(accts, "b")
        assert nxt is not None and nxt.name == "a"

    def test_single_eligible_account_returns_none(self):
        accts = [_acc("a", priority=0), _acc("b", priority=1, enabled=False)]
        # Only 'a' is eligible and it is current -> nobody else to advance to.
        assert compute_next_in_line(accts, "a") is None

    def test_no_eligible_accounts_returns_none(self):
        accts = [_acc("a", exhausted=True), _acc("b", enabled=False)]
        assert compute_next_in_line(accts, "a") is None

    def test_unknown_current_picks_first_eligible(self):
        accts = [_acc("a", priority=0, exhausted=True), _acc("b", priority=1)]
        nxt = compute_next_in_line(accts, "does-not-exist")
        assert nxt is not None and nxt.name == "b"

    def test_none_current_picks_first_eligible(self):
        accts = [_acc("a", priority=0), _acc("b", priority=1)]
        nxt = compute_next_in_line(accts, None)
        assert nxt is not None and nxt.name == "a"

    def test_matches_current_by_id_not_name(self):
        accts = [
            _acc("Alpha", account_id="id-a", priority=0),
            _acc("Beta", account_id="id-b", priority=1),
        ]
        nxt = compute_next_in_line(accts, "id-a")
        assert nxt is not None and nxt.account_id == "id-b"


# --------------------------------------------------------------------------- #
# humanize_updated_ago
# --------------------------------------------------------------------------- #
class TestUpdatedAgo:
    NOW = 1_000_000.0

    def test_never_when_zero_or_missing(self):
        assert humanize_updated_ago(0, now=self.NOW) == "never"
        assert humanize_updated_ago(None, now=self.NOW) == "never"

    def test_just_now(self):
        assert humanize_updated_ago(self.NOW - 1, now=self.NOW) == "just now"

    def test_seconds(self):
        assert humanize_updated_ago(self.NOW - 30, now=self.NOW) == "30s ago"

    def test_minutes(self):
        assert humanize_updated_ago(self.NOW - 125, now=self.NOW) == "2m ago"

    def test_hours(self):
        assert humanize_updated_ago(self.NOW - 7200, now=self.NOW) == "2h ago"

    def test_days(self):
        assert humanize_updated_ago(self.NOW - 172800, now=self.NOW) == "2d ago"

    def test_future_clamps_to_just_now(self):
        assert humanize_updated_ago(self.NOW + 50, now=self.NOW) == "just now"

    def test_milliseconds_tolerated(self):
        # A realistic epoch-ms value (> 1e12) is divided down to seconds.
        now = 1_700_000_000.0
        assert humanize_updated_ago((now - 30) * 1000.0, now=now) == "30s ago"


# --------------------------------------------------------------------------- #
# humanize_resets_in
# --------------------------------------------------------------------------- #
class TestResetsIn:
    NOW = 1_000_000.0

    def test_unknown(self):
        assert humanize_resets_in(None, now=self.NOW) == "—"
        assert humanize_resets_in(0, now=self.NOW) == "—"

    def test_due_when_passed(self):
        assert humanize_resets_in((self.NOW - 10) * 1000.0, now=self.NOW) == "due"

    def test_minutes(self):
        assert humanize_resets_in((self.NOW + 600) * 1000.0, now=self.NOW) == "in 10m"

    def test_hours_only(self):
        assert humanize_resets_in((self.NOW + 7200) * 1000.0, now=self.NOW) == "in 2h"

    def test_hours_and_minutes(self):
        target = (self.NOW + 2 * 3600 + 30 * 60) * 1000.0
        assert humanize_resets_in(target, now=self.NOW) == "in 2h 30m"

    def test_days(self):
        assert humanize_resets_in((self.NOW + 86400) * 1000.0, now=self.NOW) == "in 1d"

    def test_sub_minute(self):
        assert humanize_resets_in((self.NOW + 30) * 1000.0, now=self.NOW) == "<1m"


# --------------------------------------------------------------------------- #
# connect_status_label
# --------------------------------------------------------------------------- #
class TestConnectStatusLabel:
    def test_known_tokens(self):
        assert connect_status_label("pending") == "Waiting for browser login\u2026"
        assert connect_status_label("completed") == "Login completed"
        assert connect_status_label("expired") == "Login expired"
        assert connect_status_label("STARTED") == "Starting login\u2026"

    def test_unknown_token_titlecased(self):
        assert connect_status_label("weird_state") == "Weird state"

    def test_empty(self):
        assert connect_status_label("") == "Unknown"
        assert connect_status_label(None) == "Unknown"


# --------------------------------------------------------------------------- #
# humanize_cooldown
# --------------------------------------------------------------------------- #
class TestCooldown:
    def test_zero_is_empty(self):
        assert humanize_cooldown(0) == ""
        assert humanize_cooldown(-5) == ""

    def test_seconds(self):
        assert humanize_cooldown(45) == "45s"

    def test_minutes_seconds(self):
        assert humanize_cooldown(90) == "1m 30s"

    def test_hours_minutes(self):
        assert humanize_cooldown(3700) == "1h 1m"


# --------------------------------------------------------------------------- #
# Account / AccountsSnapshot rich parsing (backend shape from list_accounts)
# --------------------------------------------------------------------------- #
class TestAccountParsing:
    def _payload(self):
        return {
            "current_account_id": "id-a",
            "count": 2,
            "accounts": [
                {
                    "id": "id-a",
                    "api_key": "za****",
                    "priority": 0,
                    "enabled": True,
                    "email": "a@example.com",
                    "name": "Alpha",
                    "user_id": "u-a",
                    "source": "import",
                    "is_current": True,
                    "circuit_state": "closed",
                    "failures": 0,
                    "cooldown_remaining_seconds": 0.0,
                    "quota_exhausted": False,
                    "quota_checked_at": 1234.0,
                    "quota": {
                        "models": [
                            {
                                "model": "GLM-5.2",
                                "total": 1000,
                                "used": 200,
                                "remaining": 800,
                                "usage_pct": 20.0,
                                "expires_at_ms": 5000,
                            }
                        ]
                    },
                    "stats": {
                        "total_requests": 10,
                        "successful_requests": 8,
                        "failed_requests": 2,
                    },
                },
                {
                    "id": "id-b",
                    "api_key": "zb****",
                    "priority": 1,
                    "enabled": True,
                    "email": "b@example.com",
                    "name": "Beta",
                    "user_id": "u-b",
                    "source": "oauth",
                    "is_current": False,
                    "circuit_state": "open",
                    "failures": 3,
                    "cooldown_remaining_seconds": 42.0,
                    "quota_exhausted": False,
                    "quota_checked_at": 0.0,
                    "quota": {"models": []},
                    "stats": {
                        "total_requests": 0,
                        "successful_requests": 0,
                        "failed_requests": 0,
                    },
                },
            ],
        }

    def test_rich_fields_parsed(self):
        snap = AccountsSnapshot.from_payload(self._payload(), source="api")
        a = next(x for x in snap.accounts if x.account_id == "id-a")
        b = next(x for x in snap.accounts if x.account_id == "id-b")

        assert a.is_current is True
        assert a.email == "a@example.com"
        assert a.source == "import"
        assert a.total_requests == 10 and a.successful_requests == 8
        assert a.quota_checked_at == 1234.0
        mb = a.quota.model_for("GLM-5.2")
        assert mb is not None and mb.expires_at_ms == 5000

        assert b.circuit_state == "open"
        assert b.failures == 3
        assert b.in_cooldown is True
        assert b.cooldown_remaining_seconds == 42.0

    def test_current_resolved_by_id(self):
        snap = AccountsSnapshot.from_payload(self._payload(), source="api")
        assert snap.current is not None and snap.current.account_id == "id-a"

    def test_next_in_line_property(self):
        snap = AccountsSnapshot.from_payload(self._payload(), source="api")
        nxt = snap.next_in_line
        assert nxt is not None and nxt.account_id == "id-b"

    def test_masked_key_never_full(self):
        snap = AccountsSnapshot.from_payload(self._payload(), source="api")
        for a in snap.accounts:
            assert "*" in a.masked_key

# --------------------------------------------------------------------------- #
# account_quota_state + Quota.exhausted parsing
# --------------------------------------------------------------------------- #
class TestQuotaState:
    def test_exhausted_flag_true_yields_exhausted_label(self):
        acc = Account(name="x", quota=Quota(exhausted=True))
        assert account_quota_state(acc) == QUOTA_STATE_EXHAUSTED

    def test_top_level_quota_exhausted_yields_exhausted_label(self):
        acc = Account(name="x", quota_exhausted=True)
        assert account_quota_state(acc) == QUOTA_STATE_EXHAUSTED

    def test_healthy_with_models_yields_ok(self):
        q = Quota.from_dict(
            {"exhausted": False, "models": [
                {"model": "GLM-5.2", "total": 3000000, "used": 30941,
                 "remaining": 2969059, "usage_pct": 1.03}]}
        )
        acc = Account(name="y", quota=q)
        assert account_quota_state(acc) == QUOTA_STATE_OK

    def test_missing_quota_defaults_to_ok(self):
        acc = Account(name="z")
        assert acc.quota.exhausted is False
        assert account_quota_state(acc) == QUOTA_STATE_OK

    def test_quota_from_dict_parses_exhausted_true_false_missing(self):
        assert Quota.from_dict({"exhausted": True, "models": []}).exhausted is True
        assert Quota.from_dict({"exhausted": False, "models": []}).exhausted is False
        # Absent field -> backward-compatible default of False.
        assert Quota.from_dict({"models": []}).exhausted is False
        assert Quota.from_dict(None).exhausted is False


class TestExhaustedPayloadParsing:
    PAYLOAD = {
        "accounts": [
            {"id": "x", "quota_exhausted": True,
             "quota": {"plan": "coding", "ok": True, "exhausted": True, "models": []}},
            {"id": "y", "quota_exhausted": False,
             "quota": {"plan": "coding", "ok": True, "exhausted": False, "models": [
                 {"model": "GLM-5.2", "total": 3000000, "used": 30941,
                  "remaining": 2969059, "usage_pct": 1.03}]}},
        ]
    }

    def test_exhausted_read_from_admin_accounts_payload(self):
        snap = AccountsSnapshot.from_payload(self.PAYLOAD, source="api")
        x = next(a for a in snap.accounts if a.account_id == "x")
        y = next(a for a in snap.accounts if a.account_id == "y")

        assert x.quota.exhausted is True
        assert x.quota_exhausted is True
        assert x.quota.models == []
        assert account_quota_state(x) == QUOTA_STATE_EXHAUSTED

        assert y.quota.exhausted is False
        assert y.quota_exhausted is False
        assert y.quota.model_for("GLM-5.2") is not None
        assert account_quota_state(y) == QUOTA_STATE_OK
