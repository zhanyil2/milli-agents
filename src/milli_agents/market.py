"""The market as it is replayed: every bar and news item from the moment it became known.

A bar is known from its close, plus the source's delay; an item from its publication, plus
the feed's delay. The sources stamp each record with that moment (its `at`), and a view at a
moment shows only the records stamped at or before it. A prompt or an observation is built
from a view's state, so nothing that became known later can reach it.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from datetime import datetime
from itertools import pairwise
from typing import Any

from .journal import digest_of, stamp, utc
from .sources import Bar, NewsItem, Source, written


class MarketError(ValueError):
    """What the market, the paper broker or the environment cannot do, said in words."""


def moment_of(value: Any, what: str) -> datetime:
    """`value` as a moment in UTC, or a MarketError that says which moment was wrong."""
    try:
        return utc(value)
    except ValueError as error:
        raise MarketError(f"the moment of {what} {error}") from None


def count_of(value: Any, what: str, least: int) -> int:
    """`value` as a whole number of at least `least`, or a MarketError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise MarketError(f"{what} must be a whole number of {least} or more, not {value!r}")
    return value


def finite(value: Any, what: str) -> float:
    """`value` as a finite float, or a MarketError that says what it is instead."""
    if isinstance(value, bool):
        raise MarketError(f"{what} must be a number, not true or false")
    if isinstance(value, str):
        raise MarketError(f"{what} must be a number, not text")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MarketError(f"{what} must be a number, not {type(value).__name__}") from None
    if not math.isfinite(number):
        raise MarketError(f"{what} must be a finite number")
    return number


class Market:
    """Bars and news items, each kept from the moment it became known.

    The same record handed over twice, by two pulls that overlap, counts once; two records
    that claim the same moment and differ are refused. So are bars of one asset that do not
    open one after another, since then the bar an order fills at could not be told.
    """

    def __init__(self, bars: Iterable[Bar] = (), items: Iterable[NewsItem] = ()):
        kept: dict[tuple[str, datetime], Bar] = {}
        for bar in bars:
            seen = kept.setdefault((bar.asset, bar.at), bar)
            if seen != bar:
                raise MarketError(f"two bars of {bar.asset} became known at {stamp(bar.at)}, and they differ")
        told: dict[tuple[str, str, datetime], NewsItem] = {}
        for item in items:
            seen = told.setdefault((item.source, item.id, item.at), item)
            if seen != item:
                raise MarketError(
                    f"two items {item.id} from {item.source} became known at {stamp(item.at)}, and they differ"
                )
        self._bars: dict[str, list[Bar]] = {}
        for bar in sorted(kept.values(), key=lambda bar: (bar.asset, bar.at)):
            self._bars.setdefault(bar.asset, []).append(bar)
        for asset, its in self._bars.items():
            _one_after_another(asset, its)
        self._at = {asset: [bar.at for bar in its] for asset, its in self._bars.items()}
        self._starts = {
            asset: [bar.start for bar in its] for asset, its in self._bars.items() if its[0].start is not None
        }
        self._items = sorted(told.values(), key=lambda item: (item.at, item.asset, item.id, item.source))
        self._item_at = [item.at for item in self._items]

    @classmethod
    def pull(cls, sources: Mapping[str, Source], start: Any = None, end: Any = None) -> Market:
        """The market that `sources` give from `start` to `end`, both included. An asset's
        bars come from one source, so that two sources' prices are never mixed."""
        bars: list[Bar] = []
        items: list[NewsItem] = []
        giver: dict[str, str] = {}
        for name, source in sources.items():
            got = source.bars(start, end)
            for asset in sorted({bar.asset for bar in got}):
                if giver.setdefault(asset, name) != name:
                    raise MarketError(
                        f"{giver[asset]} and {name} both give bars of {asset}: "
                        "a market takes an asset's prices from one source"
                    )
            bars += got
            items += source.items(start, end)
        return cls(bars, items)

    @property
    def assets(self) -> tuple[str, ...]:
        """The assets the market has bars of, in order."""
        return tuple(sorted(self._bars))

    def view(self, at: Any) -> View:
        """The market as it was known at `at`."""
        return View(self, moment_of(at, "a view"))

    def fill(self, asset: str, at: Any) -> Bar | None:
        """The bar whose close fills a market order placed at `at`, or None if the data has none.

        Where bars say when they opened, it is the first bar that opened at or after the
        order: the bar the order was decided on has closed by then, so its close is never
        the price. Where they do not, it is the first bar that became known after the order.
        """
        at = moment_of(at, "an order")
        its = self._of(asset)
        starts = self._starts.get(asset)
        n = bisect_left(starts, at) if starts is not None else bisect_right(self._at[asset], at)
        return its[n] if n < len(its) else None

    def between(self, asset: str, after: Any, until: Any) -> list[Bar]:
        """The bars of `asset` that became known after `after`, up to `until` included."""
        its, ats = self._of(asset), self._at.get(asset, [])
        a = bisect_right(ats, moment_of(after, "a stretch's start"))
        b = bisect_right(ats, moment_of(until, "a stretch's end"))
        return its[a:b] if b > a else []

    def digest(self) -> str:
        """`sha256:` and the hash of every bar and item, written one way."""
        bars = sorted((bar for its in self._bars.values() for bar in its), key=lambda bar: (bar.at, bar.asset))
        return digest_of(written(bars, self._items))

    def _of(self, asset: str) -> list[Bar]:
        if asset not in self._bars:
            raise MarketError(f"there are no prices of {asset} in the market")
        return self._bars[asset]


def _one_after_another(asset: str, bars: list[Bar]) -> None:
    """Refuse bars, in the order they became known, that do not each open after the one before."""
    if len({bar.start is None for bar in bars}) > 1:
        raise MarketError(f"some bars of {asset} say when they opened and some do not")
    for before, bar in pairwise(bars):
        if bar.start is not None and bar.start <= before.start:
            raise MarketError(
                f"the bar of {asset} known at {stamp(bar.at)} opened at {stamp(bar.start)}, no later than the one "
                "known before it: which bar an order fills at could not be told"
            )


class View:
    """The market as it was known at one moment: the records stamped at or before it."""

    def __init__(self, market: Market, at: datetime):
        self.market, self.at = market, at

    def bars(self, asset: str, last: int | None = None) -> list[Bar]:
        """The bars of `asset` known by now, oldest first; with `last`, only that many of the latest."""
        ats = self.market._at.get(asset, [])
        known = self.market._bars.get(asset, [])[: bisect_right(ats, self.at)]
        return known if last is None else known[max(len(known) - count_of(last, "last", 1), 0) :]

    def price(self, asset: str) -> Bar | None:
        """The latest bar of `asset` known by now: its close is the price now. None before any."""
        known = self.bars(asset, last=1)
        return known[0] if known else None

    def items(self, asset: str | None = None, last: int | None = None) -> list[NewsItem]:
        """The items known by now, oldest first: about `asset` or about no one asset, when an
        asset is named. With `last`, only that many of the latest."""
        known = self.market._items[: bisect_right(self.market._item_at, self.at)]
        if asset is not None:
            known = [item for item in known if item.asset in (asset, "")]
        if last is None:
            return known
        last = count_of(last, "last", 0)
        return known[len(known) - last :] if last else []

    def state(self, asset: str, bars: int = 24, items: int = 10) -> dict[str, Any]:
        """What was known now about `asset`, as data written one way: the moment, the latest
        `bars` bars and the latest `items` news items about it or about no one asset. A
        prompt or an observation is built from this and from nothing else of the market."""
        return {
            "at": stamp(self.at),
            "asset": asset,
            "bars": [bar.as_data() for bar in self.bars(asset, last=count_of(bars, "the bars a state shows", 1))],
            "items": [item.as_data() for item in self.items(asset, last=count_of(items, "the items a state shows", 0))],
        }
