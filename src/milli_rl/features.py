"""The numbers a policy (PPO, SAC, an ONNX file) is shown for one decision.

A policy learns on these numbers and runs on them, so the trainer and the runtime both take
them from here. They are built from a state (`View.state`: what was known at the moment) and
the position held, and from nothing else: the move of each of the latest closes from the one
before it (`close / previous - 1`), oldest first and padded with zeros at the front while
fewer bars are known, then the position. The arithmetic is division and subtraction only,
which give the same bits on every system.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def size(bars: int) -> int:
    """How many numbers `vector` gives for a state of `bars` bars: the moves between them, and the position."""
    if bars < 1:
        raise ValueError("a state shows at least one bar")
    return bars


def vector(state: Mapping[str, Any], position: float | None, bars: int) -> list[float]:
    """The numbers of one decision: the latest `bars` closes of `state` as moves, then `position`
    (the share of the worth held before; none held is 0)."""
    closes = [float(bar["close"]) for bar in state["bars"]][-size(bars) :]
    moves = [closes[n] / closes[n - 1] - 1.0 for n in range(1, len(closes))]
    return [0.0] * (bars - 1 - len(moves)) + moves + [0.0 if position is None else float(position)]
