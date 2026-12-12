"""The pattern report: where a policy loses, so that the next round practises there more.

Scored decisions (from episodes or from the journal) are sliced by the market's regime at
each decision, by asset, by the hour and the day of the week (UTC), and by whether the agents
disagreed. A slice is listed as losing when its mean reward is below 0 and below the rest's
by `z` standard errors or more (Welch's test), with at least `least` decisions in it. The
next round samples the decisions in losing slices more often (`Report.weights`).

The regime at a decision is read from what was known then, and nothing later. Its trend is
the move over the last `lookback` bars: up, down or flat. Its volatility is the root of the
mean squared move from bar to bar over them, calm or volatile by whether it is at most the
median of the volatilities of the report's earlier decisions on the asset, or above it. The
first `history` decisions on an asset have no such median yet, so no volatility.

The decisions of one series overlap in time, so they are not independent, and a z of 3 is
less rare than the normal table says. `overlap` widens the standard errors for that; even so
the report is a pointer to where to look, not a proof.
"""

from __future__ import annotations

import math
from bisect import insort
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from milli_agents.config import KEEP
from milli_agents.journal import canon
from milli_agents.market import Market, MarketError, count_of, finite, moment_of

from .rewards import Meaning, Scored, meaning_of

DIMENSIONS = ("trend", "volatility", "regime", "asset", "hour", "weekday", "disagreement")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass(frozen=True)
class Row:
    """One scored decision: when, about what, by whom, and the reward it earned. `disagree`
    says whether another agent's answer about the same asset at the same moment meant
    otherwise; None when no other agent answered."""

    at: datetime
    asset: str
    agent: str
    reward: float
    disagree: bool | None = None

    def __post_init__(self):
        object.__setattr__(self, "at", moment_of(self.at, "a scored decision"))  # in UTC, as it is sliced


def rows_from_journal(scored: Iterable[Scored], journal: Any, means: Mapping[str, Meaning] | None = None) -> list[Row]:
    """Rows from `score_journal`'s result, with the agents' disagreement read from the journal:
    two answers disagree when their meanings point different ways (above, at or below 0;
    `keep`, the way of the position held before)."""
    said: dict[tuple[str, datetime], list[tuple[str, int | None]]] = {}
    for decision in journal.decisions():
        meaning = meaning_of(decision.answer, means)
        if meaning == KEEP:
            meaning = decision.position or 0.0
        way = None if meaning is None else (meaning > 0) - (meaning < 0)
        said.setdefault((decision.asset, decision.at), []).append((decision.agent, way))
    rows = []
    for one in scored:
        d = one.decision
        here = said.get((d.asset, d.at), [])
        if not any(agent == d.agent for agent, _ in here):
            raise MarketError(f"the scored decision of {d} is not in the journal given: score that journal")
        mine = next(way for agent, way in here if agent == d.agent)
        others = [way for agent, way in here if agent != d.agent]
        rows.append(Row(d.at, d.asset, d.agent, one.reward, any(way != mine for way in others) if others else None))
    return rows


@dataclass(frozen=True)
class Slice:
    dimension: str
    value: str
    rows: int
    mean: float
    rest_mean: float | None
    z: float | None  # None when it cannot be worked out: too few rows on one side, or no spread at all
    losing: bool

    def as_data(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "value": self.value,
            "rows": self.rows,
            "mean": self.mean,
            "rest_mean": self.rest_mean,
            "z": self.z,
            "losing": self.losing,
        }


@dataclass(frozen=True)
class Report:
    rows: int
    mean: float
    slices: list[Slice]
    labels: list[dict[str, str]] = field(repr=False)  # each row's value in each dimension
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def losing(self) -> list[Slice]:
        """The losing slices, the most clearly losing first."""
        listed = [s for s in self.slices if s.losing]
        return sorted(listed, key=lambda s: (s.z if s.z is not None else -math.inf, s.dimension, s.value))

    def weights(self, boost: float = 2.0) -> list[float]:
        """For each row, in the order given, how much more often the next round should sample
        it: `boost` for a row in a losing slice, 1 for the others."""
        boost = finite(boost, "boost")
        if boost < 1:
            raise MarketError("boost must be 1 or more: losing slices are sampled more often, not less")
        losing = {(s.dimension, s.value) for s in self.losing}
        return [boost if any((d, v) in losing for d, v in labels.items()) else 1.0 for labels in self.labels]

    def as_data(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "mean": self.mean,
            "settings": self.settings,
            "losing": [[s.dimension, s.value] for s in self.losing],
            "slices": [s.as_data() for s in self.slices],
        }

    def lines(self) -> str:
        """The report as one line of JSON, written one way."""
        return canon(self.as_data()) + "\n"

    def text(self) -> str:
        """The report for a person: the losing slices, then every slice."""
        out = [f"{self.rows} decisions, mean reward {self.mean:.6g}."]
        if self.losing:
            out.append("Losing slices (mean below 0, and below the rest's by the z given):")
            out += [
                f"  {s.dimension} = {s.value}: {s.rows} decisions, mean {s.mean:.6g}, z {_z(s)}" for s in self.losing
            ]
        else:
            out.append("No losing slice.")
        out.append("Every slice:")
        out += [f"  {s.dimension} = {s.value}: {s.rows} decisions, mean {s.mean:.6g}, z {_z(s)}" for s in self.slices]
        return "\n".join(out) + "\n"


def _z(s: Slice) -> str:
    return "-" if s.z is None else f"{s.z:.3g}"


def regime(market: Market, asset: str, at: datetime, lookback: int) -> tuple[str, float] | None:
    """The trend at `at` and the volatility, from the last `lookback` bars known then (and the
    bar before them). None when fewer than two bars are known."""
    bars = market.view(at).bars(asset, last=lookback + 1)
    if len(bars) < 2:
        return None
    first, last = bars[0].close, bars[-1].close
    trend = "up" if last > first else "down" if last < first else "flat"
    squares, before = 0.0, first
    for bar in bars[1:]:
        move = bar.close / before - 1
        squares = squares + move * move
        before = bar.close
    return trend, math.sqrt(squares / (len(bars) - 1))


def report(
    rows: Sequence[Row],
    market: Market,
    lookback: int = 24,
    z: float = 3.0,
    least: int = 30,
    overlap: float = 1.0,
    history: int = 10,
) -> Report:
    """The pattern report of `rows`, with each decision's regime read from `market`.

    `overlap` is how many decisions' rewards run at once: a reward runs from the price known
    at its decision to the price known a horizon later, so it is the horizon over the step
    between decisions. Rewards that run at once share prices, so each carries less news than
    one alone: the standard errors are widened by its square root."""
    overlap = finite(overlap, "overlap")
    if overlap < 1:
        raise MarketError("overlap must be 1 or more: it is how many decisions' rewards run at once")
    lookback = count_of(lookback, "lookback", 1)
    history = count_of(history, "history", 1)
    least = count_of(least, "least", 2)
    z = finite(z, "z")
    if z <= 0:
        raise MarketError("z must be above 0: it is how many standard errors below the rest a losing slice is")
    if not rows:
        raise MarketError("a report needs at least one scored decision")
    rewards = [finite(row.reward, "a reward") for row in rows]
    regimes = [regime(market, row.asset, row.at, lookback) for row in rows]
    volatilities = _against_earlier(rows, regimes, history)
    labels: list[dict[str, str]] = []
    for row, found, volatility in zip(rows, regimes, volatilities, strict=True):
        hour = row.at.hour // 6 * 6
        mine = {"asset": row.asset, "hour": f"{hour:02d}-{hour + 5:02d}h", "weekday": WEEKDAYS[row.at.weekday()]}
        if found is not None:
            mine["trend"] = found[0]
        if volatility is not None:
            mine.update({"volatility": volatility, "regime": f"{found[0]}, {volatility}"})
        if row.disagree is not None:
            mine["disagreement"] = "agents disagree" if row.disagree else "agents agree"
        labels.append(mine)
    slices = []
    for dimension in DIMENSIONS:
        for value in sorted({labels_[dimension] for labels_ in labels if dimension in labels_}):
            inside = [r for r, labels_ in zip(rewards, labels, strict=True) if labels_.get(dimension) == value]
            rest = [r for r, labels_ in zip(rewards, labels, strict=True) if labels_.get(dimension) != value]
            slices.append(_slice(dimension, value, inside, rest, z, least, overlap))
    settings = {"lookback": lookback, "z": z, "least": least, "overlap": overlap, "history": history}
    return Report(len(rows), _mean(rewards), slices, labels, settings)


def _against_earlier(rows: Sequence[Row], regimes: list, history: int) -> list[str | None]:
    """Each decision's volatility, calm or volatile, against the median (the lower middle one)
    of the volatilities of the decisions on its asset made before it; None until `history` of
    them are known."""
    earlier: dict[str, list[float]] = {}
    out: list[str | None] = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda n: (rows[n].at, n))
    start = 0
    while start < len(order):  # decisions at one moment do not see each other
        stop = start
        while stop < len(order) and rows[order[stop]].at == rows[order[start]].at:
            stop += 1
        for n in order[start:stop]:
            seen = earlier.get(rows[n].asset, [])
            if regimes[n] is not None and len(seen) >= history:
                out[n] = "calm" if regimes[n][1] <= seen[(len(seen) - 1) // 2] else "volatile"
        for n in order[start:stop]:
            if regimes[n] is not None:
                insort(earlier.setdefault(rows[n].asset, []), regimes[n][1])
        start = stop
    return out


def _mean(values: Sequence[float]) -> float:
    added = 0.0
    for value in values:
        added = added + value
    return added / len(values)


def _variance(values: Sequence[float], mean: float) -> float:
    added = 0.0
    for value in values:
        added = added + (value - mean) * (value - mean)
    return added / (len(values) - 1)


def _slice(
    dimension: str, value: str, inside: list[float], rest: list[float], z: float, least: int, overlap: float
) -> Slice:
    mean = _mean(inside)
    if len(inside) < 2 or len(rest) < 2:
        return Slice(dimension, value, len(inside), mean, _mean(rest) if rest else None, None, False)
    rest_mean = _mean(rest)
    spread = math.sqrt(overlap * (_variance(inside, mean) / len(inside) + _variance(rest, rest_mean) / len(rest)))
    score = (mean - rest_mean) / spread if spread > 0 else None
    losing = len(inside) >= least and mean < 0 and (score <= -z if score is not None else mean < rest_mean)
    return Slice(dimension, value, len(inside), mean, rest_mean, score, losing)
