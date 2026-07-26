# -*- coding: utf-8 -*-

"""
Root pytest conftest: test-environment hygiene.

The operator's ``.env`` may enable ``ROUTE_GENERATION_VIA_ZCODE_PLAN=1`` for the
live gateway. ``config.py`` calls ``load_dotenv()`` (override=False) at import,
which would otherwise leak that operator setting into the test process and flip
the default-path tests onto the zcode-plan path.

Pin the flag OFF for the whole test session BEFORE ``config`` is first imported.
Because ``load_dotenv`` does not override an already-set environment variable,
this wins over ``.env``. Tests that exercise the zcode-plan path enable it
explicitly via monkeypatch (see tests/integration/test_zcode_plan_route.py),
so this only restores the intended hermetic default and weakens nothing.
"""

import os

os.environ["ROUTE_GENERATION_VIA_ZCODE_PLAN"] = "0"
