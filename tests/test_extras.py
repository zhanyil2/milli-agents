"""MILLI_EXTRAS: a test that needs an extra skips without it, unless the extra is named."""

from __future__ import annotations

import extras
import pytest

pytestmark = pytest.mark.portability

MISSING = "milli_no_such_module"


def test_an_extra_not_named_skips_with_the_reason(monkeypatch):
    for named in (None, "", "run-llm", "run", "run-onnx-x"):
        if named is None:
            monkeypatch.delenv("MILLI_EXTRAS", raising=False)
        else:
            monkeypatch.setenv("MILLI_EXTRAS", named)
        with pytest.raises(pytest.skip.Exception, match=f"needs the run-onnx extra \\({MISSING} is not installed"):
            extras.need("run-onnx", "json", MISSING)


def test_a_named_extra_or_every_one_under_required_fails_instead(monkeypatch):
    for named in ("run-onnx", "run-onnx,run-llm", " run-llm , run-onnx ", "required"):
        monkeypatch.setenv("MILLI_EXTRAS", named)
        try:
            extras.need("run-onnx", "json", MISSING)
        except pytest.skip.Exception:  # a skip would only skip this test, and pass the run
            pytest.fail(f"MILLI_EXTRAS={named!r} skipped instead of failing")
        except ModuleNotFoundError as error:
            assert MISSING in str(error)
        else:
            pytest.fail(f"MILLI_EXTRAS={named!r}: no error")
    monkeypatch.setenv("MILLI_EXTRAS", "run-onnx")
    extras.need("run-onnx", "json")  # installed: nothing happens


def test_the_reason_says_what_else_the_test_needs(monkeypatch):
    monkeypatch.delenv("MILLI_EXTRAS", raising=False)
    with pytest.raises(pytest.skip.Exception, match=rf"needs the run-onnx extra and onnx \({MISSING} is not installed"):
        extras.need("run-onnx", MISSING, also=" and onnx")
