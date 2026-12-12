"""One-decision episodes from the replayed market, for slots whose agent answers once.

An episode is a moment `t`, the state known at `t` (what the prompt is built from) and the
position held before the decision. Beside them, in `later`, it carries what happened after
`t`: the bar an order placed at `t` fills at, the bar an order placed at `t` plus the horizon
fills at (where the position is closed), and every close known in between. Only a reward
function reads `later`; nothing in the state depends on it.

Episodes are written as lines of JSON, one way, with a first line that says how they were
made, so that the same market and settings give the same bytes on every system.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from milli_agents.config import Env, seconds
from milli_agents.journal import canon, digest_of, stamp
from milli_agents.market import Market, MarketError, count_of, finite, moment_of

FORMAT = "milli-agents one-decision episodes, version 1"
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
) -> Episodes:
    """An episode for each `settings.step` from `start` up to but not at `end`.

    The position before each decision is drawn from `positions` by the seed and the moment,
    the same way on every system. A moment is left out when no price of the asset is known
    at it yet, or when the data has no bar to fill an order at `t` or at `t` plus the horizon.
    """
    settings = settings or Env()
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
    step, horizon = timedelta(seconds=seconds(settings.step)), timedelta(seconds=seconds(settings.horizon))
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
        view = market.view(t)
        try:
            leave = market.fill(asset, t + horizon)
        except OverflowError:  # a horizon past the year 9999
            leave = None
        entry = market.fill(asset, t)
        if view.price(asset) is None:
            left_out.append((t, "no price is known yet"))
        elif entry is None or leave is None:
            left_out.append((t, "the data ends before an order placed then, or a horizon later, could fill"))
        else:
            later = {
                "entry": {"at": stamp(entry.at), "close": entry.close},
                "exit": {"at": stamp(leave.at), "close": leave.close},
                "closes": [[stamp(bar.at), bar.close] for bar in market.between(asset, t, leave.at)],
            }
            position = held[_draw(seed, asset, t) % len(held)]
            state = view.state(asset, bars=settings.bars_shown, items=settings.items_shown)
            rows.append(Episode(t, asset, position, state, later))
    header = {
        "format": FORMAT,
        "asset": asset,
        "start": stamp(start),
        "end": stamp(end),
        "settings": json.loads(settings.model_dump_json()),
        "positions": held,
        "seed": seed,
        "market": market.digest(),
        "episodes": len(rows),
    }
    return Episodes(rows, left_out, header)


def _draw(seed: int, asset: str, at: datetime) -> int:
    text = f"{seed}\x1f{asset}\x1f{stamp(at)}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
