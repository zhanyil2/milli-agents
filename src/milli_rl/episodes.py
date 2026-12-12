"""One-decision episodes from the replayed market, for slots whose agent answers once.

An episode is a moment `t`, the state known at `t` (what the prompt is built from) and the
position held before the decision. Beside them, in `later`, it carries what the reward
functions read (`milli_rl.rewards`): the horizon it was made with, the price the decision is
sized by, the bar an order placed at `t` fills at, every close and every item about the asset
known up to a horizon after `t`, and, for judging an alert that comes late, the closes and
items of the horizon before `t`. Nothing in the state depends on `later`. A moment is made only
when the data goes on past the horizon: a bar opened at or after `t` plus the horizon.

Episodes are written as lines of JSON, one way, with a first line that says how they were
made, so that the same market and settings give the same bytes on every system.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from milli_agents.config import HOLDING_REWARDS, Env, Reward, seconds
from milli_agents.journal import canon, digest_of, stamp, utc
from milli_agents.market import Market, MarketError, count_of, finite, moment_of

FORMAT = "milli-agents one-decision episodes, version 2"
MOST = 1_000_000  # moments one call goes through


@dataclass(frozen=True)
class Episode:
    at: datetime
    asset: str
    position: float  # the share of the account's worth held before the decision, from -1 to 1
    state: dict[str, Any]  # what was known at `at`
    later: dict[str, Any]  # what happened after `at`: for reward functions only

    @property
    def id(self) -> str:
        return f"{self.asset}@{stamp(self.at)}"

    def as_data(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "at": stamp(self.at),
            "asset": self.asset,
            "position": self.position,
            "state": self.state,
            "later": self.later,
        }


@dataclass(frozen=True)
class Episodes:
    """The episodes made, and the moments left out with the reason for each."""

    rows: list[Episode]
    left_out: list[tuple[datetime, str]]
    header: dict[str, Any]

    def lines(self) -> str:
        """The header and the episodes, a line of JSON each, written one way."""
        return "".join(f"{canon(line)}\n" for line in [self.header, *(row.as_data() for row in self.rows)])

    def write(self, path: Path) -> str:
        """Write the episodes to `path` and return their digest."""
        text = self.lines()
        Path(path).write_text(text, encoding="ascii", newline="")
        return digest_of(text)


def build(
    market: Market,
    asset: str,
    start: Any,
    end: Any,
    settings: Env | None = None,
    positions: Sequence[float] = (0.0,),
    seed: int = 0,
    rewards: Sequence[Reward] = (Reward(fn="pnl_net"),),
) -> Episodes:
    """An episode for each `settings.step` from `start` up to but not at `end`, for a slot
    rewarded by `rewards`.

    The position before each decision is drawn from `positions` by the seed and the moment,
    the same way on every system. A moment is left out when no price of the asset is known
    at it yet, when the data has no bar to fill an order at `t` or at `t` plus the horizon,
    or, for a reward that values the position taken (`HOLDING_REWARDS`), when no price is
    known after the order's fill and within the horizon, so that every answer would earn
    only its costs.
    """
    settings = settings or Env()
    if isinstance(rewards, (str, bytes)) or not isinstance(rewards, Sequence) or not rewards:
        raise MarketError("rewards must be a list of at least one Reward, such as [Reward(fn='pnl_net')]")
    for reward in rewards:
        if not isinstance(reward, Reward):
            raise MarketError(f"each reward must be a Reward, such as Reward(fn='pnl_net'): not {reward!r}")
    holding = any(reward.fn in HOLDING_REWARDS for reward in rewards)
    start, end = moment_of(start, "the episodes' start"), moment_of(end, "the episodes' end")
    if end <= start:
        raise MarketError(f"the episodes end at {stamp(end)}, no later than they start")
    if asset not in market.assets:
        raise MarketError(f"there are no prices of {asset} in the market")
    seed = count_of(seed, "the seed", 0)
    if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence):
        raise MarketError("positions must be a list of shares of the account, from -1 to 1")
    if not positions:
        raise MarketError("positions must name at least one position")
    held = [finite(p, "a position") for p in positions]
    for p in held:
        if not -1 <= p <= 1:
            raise MarketError(f"a position is a share of the account, from -1 to 1: not {p}")
    step = timedelta(seconds=seconds(settings.step))
    horizon = timedelta(seconds=seconds(settings.horizon))
    moments = -(-(end - start) // step)
    if moments > MOST:
        raise MarketError(
            f"from {stamp(start)} to {stamp(end)} every {settings.step} is {moments} moments, "
            f"and at most {MOST:,} are made at once"
        )
    rows: list[Episode] = []
    left_out: list[tuple[datetime, str]] = []
    for n in range(moments):
        t = start + n * step
        later, why = later_of(market, asset, t, settings)
        if later is not None and holding:  # the closes stop at the horizon: the last is enough
            last = [utc(later["closes"][-1][0])] if later["closes"] else []
            why = why_unpriced(t, utc(later["entry"]["at"]), last, horizon)
            later = None if why else later
        if later is None:
            left_out.append((t, why))
            continue
        position = held[_draw(seed, asset, t) % len(held)]
        state = market.view(t).state(asset, bars=settings.bars_shown, items=settings.items_shown)
        rows.append(Episode(t, asset, position, state, later))
    header = {
        "format": FORMAT,
        "asset": asset,
        "start": stamp(start),
        "end": stamp(end),
        "settings": json.loads(settings.model_dump_json()),
        "rewards": [reward.fn for reward in rewards],
        "positions": held,
        "seed": seed,
        "market": market.digest(),
        "episodes": len(rows),
    }
    return Episodes(rows, left_out, header)


def later_of(market: Market, asset: str, t: datetime, settings: Env) -> tuple[dict[str, Any] | None, str]:
    """What the reward functions read about a decision on `asset` at `t`, or None and why
    the data cannot give it. The episodes carry it, and a decision in the journal is judged
    from it too, so that the same rewards come out of both."""
    horizon = timedelta(seconds=seconds(settings.horizon))
    price = market.view(t).price(asset)
    if price is None:
        return None, "no price is known yet"
    try:
        leave = market.fill(asset, t + horizon)
    except OverflowError:  # a horizon past the year 9999
        leave = None
    entry = market.fill(asset, t)
    if entry is None or leave is None:
        return None, "the data ends before an order placed then, or a horizon later, could fill"
    try:
        before = t - horizon
    except OverflowError:  # a horizon before the year 1
        before = datetime.min.replace(tzinfo=t.tzinfo)
    then = market.view(before).price(asset)
    end = t + horizon
    return {
        "horizon": settings.horizon,
        "price": _point(price),
        "entry": _point(entry),
        "closes": [[stamp(bar.at), bar.close] for bar in market.between(asset, t, end)],
        "items": [[stamp(item.at), item.source, item.id] for item in market.items_between(asset, t, end)],
        "earlier": {
            "price": None if then is None else _point(then),
            "closes": [[stamp(bar.at), bar.close] for bar in market.between(asset, before, t)],
            "items": [[stamp(item.at), item.source, item.id] for item in market.items_between(asset, before, t)],
        },
    }, ""


def why_unpriced(at: datetime, filled: datetime, closes: Iterable[datetime], horizon: timedelta) -> str:
    """Why a position taken at `at` earns no move of the price within the horizon: no close
    is known after the order's fill at `filled` and up to `at` plus the horizon. '' if one is."""
    end = at + horizon
    if any(filled < when <= end for when in closes):
        return ""
    return (
        f"an order placed then fills at {stamp(filled)}, and no price is known after that up to {stamp(end)}: "
        f"{', '.join(HOLDING_REWARDS[:-1])} and {HOLDING_REWARDS[-1]} need a horizon longer than the wait for a fill"
    )


def _point(bar) -> dict[str, Any]:
    return {"at": stamp(bar.at), "close": bar.close}


def _draw(seed: int, asset: str, at: datetime) -> int:
    text = f"{seed}\x1f{asset}\x1f{stamp(at)}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
