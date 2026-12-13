"""The numbers a policy (PPO, SAC, an ONNX file) is shown for one decision.

A policy learns on these numbers and runs on them, so the trainer and the runtime both take
them from here. They are built from a state (`View.state`: what was known at the moment) and
the position held, and from nothing else: the move of each of the latest closes from the one
before it (`close / previous - 1`), oldest first and padded with zeros at the front while
fewer bars are known, then the position, clipped to -10 to 10 (an account worth almost nothing
holds a share without bound). The arithmetic is division, subtraction and comparison only,
which give the same bits on every system.

`VERSION` names this definition, for a saved policy to record the one it learned on so that one
learned on another is refused rather than run on numbers it never saw: the trainers write it into
`policy.json` and refuse to load a policy without it or with another (step RL-6), and an ONNX
policy carries it in its metadata (`features_version`), which the runtime checks the same way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

VERSION = 1  # the moves of the closes as fractions, then the position clipped to -10 to 10
MOST_HELD = 10.0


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
    held = 0.0 if position is None else max(-MOST_HELD, min(MOST_HELD, float(position)))
    return [0.0] * (bars - 1 - len(moves)) + moves + [held]
