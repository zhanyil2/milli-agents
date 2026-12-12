"""Where a system's data comes from.

An adapter reads one kind of source: made-up data, your own files, your own API. Whatever
it reads, it hands over the same two things, each with the time it became known:

    Bar       what an asset traded at over a stretch of time, known at its close
    NewsItem  what a source published, known at its publication plus the feed's delay

Three rules hold for every adapter:

  - Nothing from the future. `at` is when a value became known, and a pull up to a moment
    gives what was known by then and nothing else. A bar is known at its close, never at
    its opening time.
  - Nothing bundled. This package holds no market data. An adapter reads what is yours.
  - Its terms are stated. Each adapter says whose data it reads and what it relies on, in
    `terms`. One that states none cannot be registered, and a test looks at every one.

    sources = open_sources(load_config("milli-agents.yaml"), folder)
    bars = sources["market"].bars(start, end)       # known from start to end, both included
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

from ..journal import Refused, canon, line, moment, number, stamp, utc
from ..outcomes import Item, Price, _above_zero

_MOST_TEXT = 100_000  # characters of one item's text
_DAY = re.compile(r"20[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])")
_FEWEST = 40  # characters in which no terms can be said


def _is_a_day(written: str) -> bool:
    try:
        date.fromisoformat(written)
    except ValueError:  # the 31st of a month that has 30 days
        return False
    return True


class DataError(Exception):
    """Why a source could not hand over its data. It names the source as the configuration does."""

    def __init__(self, source: str, message: str, problems: Iterable[Any] = ()):
        # What a server or a file said may be in the words: none of it may steer a terminal.
        self.source, self.message = source, _plain(message)
        self.problems = [type(p)(_plain(p.field), _plain(p.message)) for p in problems]
        lines = [f"data.{source}: {self.message}"]
        lines += [f"  {p.field}: {p.message}" if p.field else f"  {p.message}" for p in self.problems]
        super().__init__("\n".join(lines))


def _plain(text: str) -> str:
    """`text` with each character that cannot be printed written out, as `\\x1b` for an escape."""
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


# ------------------------------------------------------------- what is handed over


@dataclass(frozen=True)
class Bar:
    """What `asset` traded at over a stretch of time. `at` is when the bar became known:
    its close, plus the source's delay. `close` is the price known then. The rest is there
    when the source has it: when the stretch began, and its open, high, low and volume."""

    asset: str
    at: datetime
    close: float
    start: datetime | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    volume: float | None = None

    def __post_init__(self):
        put = object.__setattr__
        line(self.asset, "asset", 64)
        put(self, "at", moment(self.at, "at"))
        put(self, "close", _above_zero(self.close, "close"))
        for name in ("open", "high", "low"):
            if getattr(self, name) is not None:
                put(self, name, _above_zero(getattr(self, name), name))
        traded = {"close": self.close} if self.open is None else {"open": self.open, "close": self.close}
        top, bottom = max(traded, key=traded.get), min(traded, key=traded.get)
        if self.high is not None and self.high < traded[top]:
            raise Refused("high", f"is below the {top}")
        if self.low is not None and self.low > traded[bottom]:
            raise Refused("low", f"is above the {bottom}")
        if self.volume is not None:
            put(self, "volume", number(self.volume, "volume"))
            if self.volume < 0:
                raise Refused("volume", "is below 0")
        if self.start is not None:
            put(self, "start", moment(self.start, "start"))
            if self.start >= self.at:
                raise Refused("start", "must be before the time the bar became known")

    def price(self) -> Price:
        """The price that became known with this bar, as the joiners of outcomes take it."""
        return Price(self.asset, self.at, self.close)

    def as_data(self) -> dict[str, Any]:
        said: dict[str, Any] = {"asset": self.asset, "at": stamp(self.at), "close": self.close}
        if self.start is not None:
            said["start"] = stamp(self.start)
        said.update(
            {name: getattr(self, name) for name in ("open", "high", "low", "volume") if getattr(self, name) is not None}
        )
        return said


@dataclass(frozen=True)
class NewsItem(Item):
    """An item and what it said. `at` is when it became known to you; `published`, when its
    source published it, which is never later."""

    title: str = ""
    text: str = ""
    published: datetime | None = None

    def __post_init__(self):
        super().__post_init__()
        line(self.title, "title", 500, empty=True)
        if not isinstance(self.text, str):
            raise Refused("text", f"must be text, not {type(self.text).__name__}")
        if len(self.text) > _MOST_TEXT:
            raise Refused("text", f"is {len(self.text)} characters long, and may be at most {_MOST_TEXT}")
        try:
            self.text.encode("utf-8")
        except UnicodeEncodeError:
            raise Refused("text", "holds half of a character pair, which UTF-8 cannot write") from None
        if self.published is not None:
            object.__setattr__(self, "published", moment(self.published, "published"))
            if self.published > self.at:
                raise Refused("published", "is after the time the item became known")

    def as_data(self) -> dict[str, Any]:
        said: dict[str, Any] = {"id": self.id, "at": stamp(self.at), "source": self.source}
        said.update({name: getattr(self, name) for name in ("asset", "title", "text") if getattr(self, name)})
        if self.published is not None:
            said["published"] = stamp(self.published)
        return said


def written(bars: Iterable[Bar], items: Iterable[NewsItem]) -> str:
    """What a source handed over, written one way: a line of JSON for each bar, then one for
    each item. The same data gives the same bytes on every system."""
    lines = [canon({"bar": bar.as_data()}) for bar in bars]
    lines += [canon({"item": item.as_data()}) for item in items]
    return "".join(f"{text}\n" for text in lines)


# -------------------------------------------------------------------------- terms


@dataclass(frozen=True)
class Terms:
    """The terms an adapter relies on, for you to read before you use it.

    `of` says whose data the adapter reads: `"you"` for your own, `"no one"` for made-up
    data, else the provider's name. `relies_on` says, in whole sentences, what the adapter
    takes to be allowed and what is left for you to confirm. For a provider's data, `url`
    is where its terms are published and `read` is the day they were read for this adapter."""

    of: str
    relies_on: str
    url: str = ""
    read: str = ""

    def __post_init__(self):
        if not isinstance(self.of, str) or not self.of.strip():
            raise ValueError("terms must say whose data it is: `of`")
        said = self.relies_on.strip() if isinstance(self.relies_on, str) else ""
        if len(said) < _FEWEST or not said.endswith("."):
            raise ValueError("terms must say what the adapter relies on, in whole sentences: `relies_on`")
        if self.url and not (isinstance(self.url, str) and self.url.startswith("https://")):
            raise ValueError("the `url` of terms must start with https://")
        if self.url and "." not in (urlsplit(self.url).hostname or ""):
            raise ValueError("the `url` of terms must be the address of a page")
        if self.of not in ("you", "no one"):
            if not self.url:
                raise ValueError("terms of someone else's data must say where they are published: `url`")
            if not (isinstance(self.read, str) and _DAY.fullmatch(self.read) and _is_a_day(self.read)):
                raise ValueError("terms of someone else's data must say the day they were read, as 2026-12-11: `read`")

    def line(self) -> str:
        """The terms in one line, as a command prints them."""
        whose = {"you": "Your own data", "no one": "No one's data"}.get(self.of)
        if whose is None:
            whose = f"{self.of}'s data, under its terms at {self.url} (read {self.read})"
        return f"{whose}. {self.relies_on}"


# ----------------------------------------------------------------------- adapters

ADAPTERS: dict[str, type[Source]] = {}  # by the name a configuration gives under `adapter:`


def adapter(name: str) -> Callable[[type], type]:
    """Register a source class as the adapter that a configuration calls `name`. The class
    must state its own terms: another adapter's terms, inherited or handed on, are not its own."""

    def register(source: type) -> type:
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
            raise TypeError(f"an adapter's name is small letters, digits and _, and starts with a letter: not {name!r}")
        if not (isinstance(source, type) and issubclass(source, Source)):
            raise TypeError(f"the {name} adapter must be a class that is a Source")
        terms = vars(source).get("terms")
        if type(terms) is not Terms:
            raise TypeError(
                f"the {name} adapter states no terms: give its class `terms = Terms(of=..., relies_on=...)`, "
                "which says whose data it reads and what it relies on"
            )
        try:  # checked once more: there are ways to make one that pass by the checks
            Terms(terms.of, terms.relies_on, terms.url, terms.read)
        except (AttributeError, ValueError) as error:
            raise TypeError(f"the {name} adapter states no terms that can be read ({error})") from None
        if any(terms is other.terms for other in ADAPTERS.values()):
            raise TypeError(f"the {name} adapter states no terms of its own: these are another adapter's")
        if name in ADAPTERS:
            raise TypeError(f"an adapter named {name} is already registered")
        ADAPTERS[name] = source
        return source

    return register


class Source:
    """One source of a system's data, as the configuration names it. An adapter is a
    subclass that is registered with `@adapter` and gives `bars`, `items` or both.

    `start` and `end` are moments, or text such as `2026-01-05T00:00:00Z`. A pull gives
    what became known from `start` to `end`, both included, in the order it became known;
    without one of them, from the first or to the last that the source has."""

    terms: ClassVar[Terms]
    # Whether all of its data is at hand, so that a pull with no start is cheap: a file, made-up
    # data. A source asked for a stretch over the network (an API, an exchange) is not.
    at_hand: ClassVar[bool] = False

    def __init__(self, name: str, settings: Any, folder: Path | None = None, *, fetch=None, now=None, sleep=None):
        self.name, self.settings, self.folder = name, settings, folder
        self.adapter = getattr(settings, "adapter", "")  # as the configuration calls it
        self._fetch, self._now, self._sleep = fetch, now, sleep

    def bars(self, start: Any = None, end: Any = None) -> list[Bar]:
        return []

    def items(self, start: Any = None, end: Any = None) -> list[NewsItem]:
        return []


def known(records: Iterable[Any], start: Any, end: Any) -> list[Any]:
    """Those of `records` that became known from `start` to `end`, both included, in the
    order they became known: bars by asset within a moment, items by id."""
    first = None if start is None else utc(start)
    last = None if end is None else utc(end)
    kept = [r for r in records if (first is None or r.at >= first) and (last is None or r.at <= last)]
    return sorted(kept, key=lambda r: (r.at, r.asset, getattr(r, "id", "")))


def open_sources(config: Any, folder: Path | None = None, *, fetch=None, now=None, sleep=None) -> dict[str, Source]:
    """The sources of a configuration, by name. `folder` is what relative paths start from.
    Nothing is read yet: a source reads when it is asked for bars or items."""
    return {
        name: ADAPTERS[settings.adapter](name, settings, folder, fetch=fetch, now=now, sleep=sleep)
        for name, settings in config.data.items()
    }


from . import api, exchanges, files, synthetic  # noqa: E402,F401  each module registers its adapter
