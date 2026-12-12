"""Made-up data: price paths from a seed, and notes that come before a move.

Nothing here is market data. It is what the sample runs on, and something to test a system
against: with `notes`, the price is pushed the way a note said in a known share of cases,
so there is something to learn and it is known how much.

Every number is worked with whole numbers, a price in millionths of a millionth of a unit,
and chance comes from SHA-256 of the seed and of what is drawn. So the same settings give the same bytes on every
system, an asset's path does not depend on the other assets or on how long the data runs,
and nothing known at a moment depends on anything drawn for a later one.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from fractions import Fraction
from typing import Any

from ..config import seconds
from ..journal import utc
from . import Bar, NewsItem, Source, Terms, adapter, known

_MILLIONTHS = 1_000_000
_FINE = 10**12  # a price is carried in millionths of a millionth, so that a small one still moves


def _draw(seed: int, *what: Any) -> int:
    """A whole number from 0 to 2^32 - 1 that depends on the seed and on `what`, and on nothing else."""
    text = "\x1f".join(str(part) for part in (seed, *what))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def _whole(value: float, times: int) -> int:
    """`value` times `times` as a whole number, worked on the number as it is written."""
    return int(Fraction(repr(value)) * times)


def _moved(price: int, move: int) -> int:
    """`price` after a move of `move` millionths, to the nearest whole number. Down undoes
    up: up by a tenth is times 1.1 and down by a tenth is divided by 1.1. So a price that is
    moved up as often and as far as down is, over many bars, as likely to end above where it
    began as below; taking a tenth off instead would pull it down a little with every pair
    of moves. No move is as much as a half, so a price of 1 or more stays 1 or more."""
    if move >= 0:
        times, by = _MILLIONTHS + move, _MILLIONTHS
    else:
        times, by = _MILLIONTHS, _MILLIONTHS - move
    return (2 * price * times + by) // (2 * by)


@adapter("synthetic")
class Synthetic(Source):
    at_hand = True
    terms = Terms(
        of="no one",
        relies_on=(
            "The data is made up by this package from the seed you give. "
            "It is not market data, and no one else's data is in it."
        ),
    )

    _made: tuple[list[Bar], list[NewsItem]] | None = None

    def bars(self, start: Any = None, end: Any = None) -> list[Bar]:
        return known(self._make()[0], start, end)

    def items(self, start: Any = None, end: Any = None) -> list[NewsItem]:
        return known(self._make()[1], start, end)

    def _make(self) -> tuple[list[Bar], list[NewsItem]]:
        if self._made is not None:
            return self._made
        s = self.settings
        begins, bar = utc(s.start), timedelta(seconds=seconds(s.bar))
        swing = _whole(s.swing_bps, 100)  # in millionths: a hundredth of a basis point
        notes = s.notes
        if notes is not None:
            every, lasts = seconds(notes.every) // seconds(s.bar), seconds(notes.lasts) // seconds(s.bar)
            push = _whole(notes.move_bps, 100) // lasts  # a bar's share of the whole push
            right = _whole(notes.right, _MILLIONTHS)
        bars: list[Bar] = []
        items: list[NewsItem] = []
        for asset, first in s.assets.items():
            price = _whole(first, _FINE)
            for n in range(s.bars):
                move = _draw(s.seed, asset, n, "move") % (2 * swing + 1) - swing
                if notes is not None:
                    note, since = divmod(n, every)
                    up = _draw(s.seed, asset, note, "says") % 2 == 1
                    if since == 0:
                        says = "up" if up else "down"
                        items.append(
                            NewsItem(
                                id=f"note-{asset}-{note}",
                                at=begins + n * bar,
                                source="made_up_notes",
                                asset=asset,
                                title=f"{asset} looks {says}",
                                text=(
                                    "A made-up note for testing, not news: "
                                    f"{asset} looks {says} over the next {notes.lasts}."
                                ),
                                published=begins + n * bar,
                            )
                        )
                    if since < lasts:
                        comes_true = _draw(s.seed, asset, note, "right") % _MILLIONTHS < right
                        move += push if up == comes_true else -push
                closed = _moved(price, move)
                top, bottom = max(price, closed), min(price, closed)
                high = top + top * (_draw(s.seed, asset, n, "high") % (swing // 2 + 1)) // _MILLIONTHS
                low = bottom - bottom * (_draw(s.seed, asset, n, "low") % (swing // 2 + 1)) // _MILLIONTHS
                bars.append(
                    Bar(
                        asset=asset,
                        at=begins + (n + 1) * bar,
                        close=closed / _FINE,
                        start=begins + n * bar,
                        open=price / _FINE,
                        high=high / _FINE,
                        low=low / _FINE,
                        volume=float(100 + _draw(s.seed, asset, n, "volume") % 900),
                    )
                )
                price = closed
        self._made = (bars, items)
        return self._made
