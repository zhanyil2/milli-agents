"""Skip a test, with the reason, where an optional extra it needs is not installed.

Where the environment variable MILLI_EXTRAS names the extra, a missing or broken one fails the
test instead, so that a CI job that installs an extra cannot pass by skipping every test that
needs it. MILLI_EXTRAS is a list of extras separated by commas (CI's runtime job:
"run-onnx,run-llm"), or "required" for every extra (CI's rl job, which installs them all).
"""

from __future__ import annotations

import importlib
import os

import pytest


def need(extra: str, *modules: str, also: str = "") -> None:
    """Import `modules`, which `extra` brings (`also`: what else the test needs, for the reason)."""
    named = os.environ.get("MILLI_EXTRAS", "")
    required = named == "required" or extra in {part.strip() for part in named.split(",")}
    for name in modules:
        if required:
            importlib.import_module(name)
        else:
            pytest.importorskip(name, reason=f"this test needs the {extra} extra{also} ({name} is not installed)")
