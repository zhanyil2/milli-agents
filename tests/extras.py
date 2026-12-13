"""Skip a test, with the reason, where an optional extra it needs is not installed.

Where the environment variable MILLI_EXTRAS is "required" (CI's job with the extras), a missing
or broken extra fails the test instead, so that job cannot pass by skipping every trainer test.
"""

from __future__ import annotations

import importlib
import os

import pytest


def need(extra: str, *modules: str) -> None:
    for name in modules:
        if os.environ.get("MILLI_EXTRAS") == "required":
            importlib.import_module(name)
        else:
            pytest.importorskip(name, reason=f"this test needs the {extra} extra ({name} is not installed)")
