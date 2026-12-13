"""The gate: whether a round's candidate is better than its parent, said honestly.

It takes the improvement-loop plan's rules 5 to 8 over to trading slots:

- **Blocks** (rule 5). Parent and candidate are compared on the same blocks of time of the
  scoring window, each at least a horizon long and with every asset of it together
  (`milli_rl.scoring.blocks_of`, `block_scores`). A slot that trades is scored by sequential
  replay on one paper account through the window, cut into blocks, so its own turnover, fees and
  drawdown count; one that does not trade is scored by the mean reward of its single states in
  each block.
- **A paired bootstrap** of the blocks' differences, 10,000 resamples, gives the mean gain and
  an interval.
- **Looks** (rule 6). Every comparison on a window uses one of its ten looks, and every look's
  interval is at 0.05/10. The looks are counted per slot, base model and scoring window
  (`Looks`), in one file for every series of a configuration; an eleventh is refused.
- **Verdicts** (rule 8): `better` when the interval's lower bound is above 0 and the mean gain
  reaches the slot's `smallest_gain`; `worse` when its upper bound is below 0; `not_comparable`
  when the two were not scored on the same blocks, there are fewer than two, or the window's
  looks are used; `no_clear_difference` otherwise. A candidate identical to its parent differs
  by 0 in every block, so it is never `better`.
- **What a window can prove, before training** (rule 7). The smallest gain the window could
  show at 80% power, if the two versions disagreed on `disagreement` of their decisions (8%, as
  in rule 7). It needs only the market, not the model (`provable`). A round whose window cannot
  prove the slot's `smallest_gain` is not run: collect more data first.

Numbers are added in a fixed order and the bootstrap is seeded, so that the same verdict comes
out on every system.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from milli_rl.scoring import add, mean

from .market import MarketError

VERDICTS = ("better", "no_clear_difference", "worse", "not_comparable")
ALPHA = 0.05  # spread over the looks of a window
LOOKS = 10
RESAMPLES = 10_000
POWER = 0.8
DISAGREEMENT = 0.08  # rule 7's share of decisions on which two versions differ
LOOKS_FORMAT = "milli-agents looks, version 1"


@dataclass(frozen=True)
class Verdict:
    """What the gate said, and why."""

    verdict: str
    why: str
    blocks: int  # compared
    mean: float | None  # the candidate's mean gain a block
    low: float | None  # the interval's bounds
    high: float | None
    level: float  # of the interval: 1 - 0.05/10
    smallest_gain: float
    look: int | None  # which of the window's looks this was

    def as_data(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "why": self.why,
            "blocks": self.blocks,
            "mean": self.mean,
            "low": self.low,
            "high": self.high,
            "level": self.level,
            "smallest_gain": self.smallest_gain,
            "look": self.look,
        }


def level(looks: int = LOOKS) -> float:
    """The level of every look's interval: 1 - 0.05 / looks."""
    return 1 - ALPHA / looks


def compare(
    parent: Sequence[float | None],
    candidate: Sequence[float | None],
    smallest_gain: float,
    *,
    look: int | None = 1,
    looks: int = LOOKS,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> Verdict:
    """The verdict on `candidate`'s block scores against `parent`'s, block by block. A block that
    either side has no score for (None) must be missing on both: the two were then scored on the
    same blocks. `look` is which of the window's `looks` this comparison uses; None when they are
    used up, and the verdict is `not_comparable`."""
    at = level(looks)

    def said(verdict: str, why: str, n: int = 0, m=None, low=None, high=None) -> Verdict:
        return Verdict(verdict, why, n, m, low, high, at, smallest_gain, look)

    if look is None:
        return said("not_comparable", f"the window's {looks} looks are used: compare on a new scoring window")
    if len(parent) != len(candidate):
        return said("not_comparable", f"scored on {len(parent)} and {len(candidate)} blocks, not the same ones")
    if any((p is None) != (c is None) for p, c in zip(parent, candidate, strict=True)):
        return said("not_comparable", "a block has a score on one side only: they were not scored on the same blocks")
    diffs = [c - p for p, c in zip(parent, candidate, strict=True) if p is not None and c is not None]
    if not all(math.isfinite(d) for d in diffs):
        return said("not_comparable", "a block's score is not a finite number")
    if len(diffs) < 2:
        return said("not_comparable", f"{len(diffs)} block with a score on both sides: too few to compare")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(add([diffs[rng.randrange(n)] for _ in range(n)]) / n for _ in range(resamples))
    tail = int(resamples * (1 - at) / 2)
    low, high, gain = means[tail], means[resamples - 1 - tail], mean(diffs)
    if low > 0 and gain >= smallest_gain:
        return said("better", f"gains {gain:.6g} a block, at least {low:.6g} at {at:.1%}", n, gain, low, high)
    if high < 0:
        return said("worse", f"loses {-gain:.6g} a block, at least {-high:.6g} at {at:.1%}", n, gain, low, high)
    if low > 0:
        why = (
            f"gains {gain:.6g} a block, shown at {at:.1%}, but less than the smallest gain asked for, {smallest_gain:g}"
        )
    else:
        why = f"the gain {gain:.6g} a block could be {low:.6g} at {at:.1%}: not shown above 0"
    return said("no_clear_difference", why, n, gain, low, high)


def provable(spread: float, blocks: int, *, looks: int = LOOKS) -> float:
    """The smallest gain a block that a window of `blocks` blocks can show at 80% power, at
    each look's level, when the blocks' differences spread by `spread` (their standard
    deviation). Inf for fewer than two blocks."""
    if blocks < 2:
        return math.inf
    z = NormalDist().inv_cdf
    return (z(1 - ALPHA / looks / 2) + z(POWER)) * spread / math.sqrt(blocks)


def trading_spread(long_scores: Sequence[float | None], disagreement: float = DISAGREEMENT) -> float:
    """How a slot that trades would spread block by block between two versions that disagree on
    `disagreement` of their decisions by a whole share: that share's square root times the spread
    of the blocks' scores when holding a full long. (A difference of a whole share on one step
    moves the block's score by that step's return; on a share d of the steps, by about sqrt(d)
    times the block's own spread.)"""
    values = [v for v in long_scores if v is not None]
    if len(values) < 2:
        return math.inf
    middle = mean(values)
    deviation = math.sqrt(add([(v - middle) * (v - middle) for v in values]) / (len(values) - 1))
    return math.sqrt(disagreement) * deviation


def answers_spread(ranges: Sequence[Sequence[float]], disagreement: float = DISAGREEMENT) -> float:
    """How a slot that does not trade would spread block by block between two versions that
    disagree on `disagreement` of their episodes: for each block, the ranges (best answer's
    reward less the worst's) of its episodes. A disagreement moves an episode's reward by up to
    its range, so a block's mean moves by sqrt(d times the mean squared range over its
    episodes); the blocks' typical value is taken."""
    per_block = []
    for block in ranges:
        if block:
            per_block.append(math.sqrt(disagreement * add([r * r for r in block]) / len(block) / len(block)))
    if len(per_block) < 2:
        return math.inf
    return math.sqrt(add([v * v for v in per_block]) / len(per_block))


class Looks:
    """The looks used per slot, base model and scoring window, kept in a file of the
    configuration's (`series/looks.json`). A look is used by each comparison on a window; a
    window has `looks` of them. Taking one holds a lock file beside it, so that rounds of two
    slots run at once do not lose a look."""

    def __init__(self, path: Path, looks: int = LOOKS):
        self.path = Path(path)
        self.looks = looks

    def _read(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("format") != LOOKS_FORMAT:
            raise ValueError(f"{self.path} is not a file of looks ({LOOKS_FORMAT})")
        return dict(data["used"])

    @staticmethod
    def key(slot: str, base: str, start: str, end: str) -> str:
        return json.dumps([slot, base, start, end])

    def used(self, slot: str, base: str, start: str, end: str) -> int:
        if not self.path.exists():
            return 0
        with _locked(self._lock):  # never read while another process replaces it (Windows refuses that)
            return self._read().get(self.key(slot, base, start, end), 0)

    @property
    def _lock(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def take(self, slot: str, base: str, start: str, end: str) -> int | None:
        """Use the next look on the window, and say which it is; None when all are used."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self._lock):
            used = self._read()
            key = self.key(slot, base, start, end)
            if used.get(key, 0) >= self.looks:
                return None
            used[key] = used.get(key, 0) + 1
            data = {"format": LOOKS_FORMAT, "used": dict(sorted(used.items()))}
            writing = self.path.with_name(f"{self.path.name}.{os.getpid()}.writing")  # a crash leaves it whole
            writing.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            writing.replace(self.path)
            return used[key]


@contextmanager
def _locked(lock: Path, wait: float = 120.0):
    """Hold `lock`, a file made only if it is not there, while the block runs. One older than
    `wait` seconds is taken to be left by a process that died, and removed."""
    ends = time.monotonic() + wait
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > wait:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > ends:
                raise MarketError(f"{lock} has been held for {wait:g} seconds: is another rounds running?") from None
            time.sleep(0.05)
    try:
        os.write(handle, str(os.getpid()).encode())
        os.close(handle)
        yield
    finally:
        lock.unlink(missing_ok=True)
