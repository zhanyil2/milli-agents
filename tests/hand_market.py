"""A market small enough to work by hand: one asset, five hourly bars, three news items.

bar   opened  closed (known)  close
A     09:00   10:00           100
B     10:00   11:00           110
C     11:00   12:00           105
D     12:00   13:00           120
E     13:00   14:00            90
"""

from __future__ import annotations

from datetime import datetime, timedelta

from milli_agents.journal import utc
from milli_agents.market import Market
from milli_agents.sources import Bar, NewsItem

HOUR = timedelta(hours=1)
CLOSES = {"10:00": 100.0, "11:00": 110.0, "12:00": 105.0, "13:00": 120.0, "14:00": 90.0}


def t(clock: str) -> datetime:
    """A moment of the hand-worked day, 2 March 2026, by its clock: `t("10:30")`."""
    return utc(f"2026-03-02T{clock}:00Z")


def bars(asset: str = "BTC", starts: bool = True, closes: dict[str, float] = CLOSES) -> list[Bar]:
    """The day's bars, each known at its close; with `starts`, each says when it opened."""
    return [Bar(asset, t(clock), close, start=t(clock) - HOUR if starts else None) for clock, close in closes.items()]


ITEMS = [
    NewsItem("n1", t("10:30"), "wire", "BTC", title="BTC up"),
    NewsItem("n2", t("11:15"), "wire", "", title="Markets quiet"),  # about no one asset
    NewsItem("n3", t("12:00"), "wire", "ETH", title="ETH down"),  # about another
]


def market(**changed) -> Market:
    return Market(bars(**changed), ITEMS)
