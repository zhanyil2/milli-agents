"""The outcome joiners: what became known after each decision, added to the journal.

Four of them, one for each kind of outcome:

- `join_returns`: the market's move from the decision to a horizon
- `join_fills`: what a broker executed for the decision
- `join_labels`: what a decision was later labelled as
- `join_events`: whether an event was confirmed within a horizon, by the user's own rule

An outcome is a fact about what happened after a decision. It does not depend on what the
agent answered, so a reward can be worked out from it for every answer the agent could
have given.

Every value has the time it became known. A joiner uses a value only from that time on:
the price at a decision is the last one known at or before it, never one a microsecond
later. A joiner does not guess either. An outcome that later data could still change is
left `waiting`, and one that the data cannot give is listed in `without` with the reason.
So a joiner run early and again later writes the same journal as one run at the end.

The arithmetic is the four basic operations on doubles, which give the same bits on every
system. Nothing here calls a logarithm or a power, which do not. Whether a price has moved
by a stated size is worked exactly, on the numbers as they are written.

A joiner judges a decision from the data it is given, whatever that data leaves out. When
the data covers only some of what the journal holds (one day of a week, say), name the
decisions it covers with `decisions`.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from typing import Any

from .config import AGENT_NAME, AGENT_NAME_RULE, seconds
from .journal import (
    Decision,
    Journal,
    JournalError,
    Outcome,
    Refused,
    canon,
    data,
    from_micro,
    line,
    micro,
    moment,
    number,
    stamp,
    utc,
)


@dataclass(frozen=True)
class Price:
    """What one unit of `asset` cost, and when that became known: a bar at its close."""

    asset: str
    at: datetime
    price: float

    def __post_init__(self):
        line(self.asset, "asset", 64)
        object.__setattr__(self, "at", moment(self.at, "at"))
        object.__setattr__(self, "price", _above_zero(self.price, "price"))


@dataclass(frozen=True)
class Item:
    """A news item: where it came from, and when it became known (its publication, plus the
    feed's delay). `asset` is what it is about."""

    id: str
    at: datetime
    source: str
    asset: str = ""

    def __post_init__(self):
        line(self.id, "id", 200)
        object.__setattr__(self, "at", moment(self.at, "at"))
        line(self.source, "source", 200)
        line(self.asset, "asset", 64, empty=True)


@dataclass(frozen=True)
class Fill:
    """One execution of the order that a decision caused. `decision` is the id that the
    order carried. `quantity` is above zero for a buy and below for a sell; `fee` is below
    zero for a rebate. A fill names no account."""

    id: str
    decision: str
    at: datetime
    quantity: float
    price: float
    fee: float = 0.0

    def __post_init__(self):
        put = object.__setattr__
        line(self.id, "id", 200)
        line(self.decision, "decision", 64)
        put(self, "at", moment(self.at, "at"))
        put(self, "quantity", number(self.quantity, "quantity"))
        if self.quantity == 0:
            raise Refused("quantity", "is 0: a fill buys or sells something")
        put(self, "price", _above_zero(self.price, "price"))
        put(self, "fee", number(self.fee, "fee"))


@dataclass(frozen=True)
class Label:
    """What a decision was later labelled as, and when that became known.

    It is for one decision, named by `decision`, or for every decision about `asset` made
    from `start` up to but not at `end`, by `agent` when one is named."""

    name: str
    value: Any
    at: datetime
    decision: str = ""
    asset: str = ""
    start: datetime | None = None
    end: datetime | None = None
    agent: str = ""

    def __post_init__(self):
        put = object.__setattr__
        line(self.name, "name", 200)
        data(self.value, "value", required=True)
        put(self, "at", moment(self.at, "at"))
        line(self.decision, "decision", 64, empty=True)
        line(self.asset, "asset", 64, empty=True)
        if not isinstance(self.agent, str) or (self.agent and not AGENT_NAME.fullmatch(self.agent)):
            raise Refused("agent", AGENT_NAME_RULE)
        if self.decision and self.asset:
            raise Refused("decision", "a label is for one decision or for an asset and a time, not both")
        if not self.decision and not self.asset:
            raise Refused("decision", "is required, or an asset with a start and an end")
        if self.decision:
            for field in ("start", "end", "agent"):
                if getattr(self, field) not in (None, ""):
                    raise Refused(field, "is for a label that names an asset, not a decision")
            return
        for field in ("start", "end"):
            if getattr(self, field) is None:
                raise Refused(field, "is required with an asset")
            put(self, field, moment(getattr(self, field), field))
        if self.end <= self.start:
            raise Refused("end", "must be after start")


@dataclass(frozen=True)
class EventRule:
    """What counts as a confirmed event, which is for the user to say: within `horizon`
    after a decision, an item about the same asset from one of `sources`, or a price that
    has moved by `move` or more (0.03 is 3%) from the price at the decision. At least one
    of the two; with both, the first to happen confirms."""

    name: str
    horizon: str
    sources: tuple[str, ...] = ()
    move: float | None = None

    def __post_init__(self):
        put = object.__setattr__
        line(self.name, "name", 200)
        _span(self.horizon, "horizon")
        if isinstance(self.sources, str) or not isinstance(self.sources, Iterable):
            raise Refused("sources", "must be a list of sources")
        put(self, "sources", tuple(self.sources))
        for source in self.sources:
            line(source, "sources", 200)
        if self.move is not None:
            put(self, "move", _above_zero(self.move, "move"))
        if not self.sources and self.move is None:
            raise Refused("sources", "a rule needs sources or a move")


@dataclass(frozen=True)
class Joined:
    """What one call of a joiner did.

    `added` outcomes are new in the journal. `already` were there, and the data given does
    not say otherwise: it gives the same, or it cannot give one. `waiting` decisions have
    no outcome yet because the data does not reach far enough. `without`
    says, line by line, what could not be joined and why. `differs` lists recorded outcomes
    that the data given now contradicts: the journal keeps what it recorded."""

    added: int = 0
    already: int = 0
    waiting: int = 0
    without: tuple[str, ...] = ()
    differs: tuple[str, ...] = ()

    def __add__(self, other: Joined) -> Joined:
        return Joined(
            self.added + other.added,
            self.already + other.already,
            self.waiting + other.waiting,
            self.without + other.without,
            self.differs + other.differs,
        )


# ------------------------------------------------------------------ helpers


def _above_zero(value: Any, field: str) -> float:
    value = number(value, field)
    if value <= 0:
        raise Refused(field, "must be above 0")
    return value


def _span(duration: Any, field: str | None = None) -> int:
    """A duration such as `4h`, in microseconds."""
    try:
        if not isinstance(duration, str):
            raise ValueError("must be a whole number and a unit, like 30m, 4h, 7d or 2w")
        return seconds(duration) * 1_000_000
    except ValueError as error:
        if field is None:
            raise
        raise Refused(field, str(error)) from None


@lru_cache(maxsize=4096)
def _as_written(value: float) -> Fraction:
    """A number as the decimal that it prints as, which is the one a person wrote: 0.07 is
    7/100 here, and not the double nearest to it."""
    return Fraction(repr(value))


class _Prices:
    """Prices by asset, in order of the time they became known."""

    def __init__(self, prices: Iterable[Price], until: int | None = None):
        known: dict[str, dict[int, float]] = {}
        for price in prices:
            at = micro(price.at)
            if until is not None and at > until:
                continue
            first = known.setdefault(price.asset, {}).setdefault(at, price.price)
            if first != price.price:
                raise ValueError(f"two prices for {price.asset} at {stamp(price.at)}: {first} and {price.price}")
        self._times = {asset: sorted(points) for asset, points in known.items()}
        self._known = known

    def reach(self, asset: str) -> int | None:
        """The time of the asset's latest price."""
        times = self._times.get(asset)
        return times[-1] if times else None

    def last(self, asset: str, at: int) -> tuple[int, float] | None:
        """The latest price known at or before `at`, with its time."""
        times = self._times.get(asset, [])
        index = bisect.bisect_right(times, at)
        return (times[index - 1], self._known[asset][times[index - 1]]) if index else None

    def between(self, asset: str, after: int, up_to: int) -> Iterator[tuple[int, float]]:
        """The prices that became known after `after` and no later than `up_to`, in order."""
        times = self._times.get(asset, [])
        for index in range(bisect.bisect_right(times, after), bisect.bisect_right(times, up_to)):
            yield times[index], self._known[asset][times[index]]


def _is_span(name: str, span: int) -> bool:
    try:
        return _span(name) == span
    except ValueError:
        return False


class _Tally:
    """Counts what a joiner finds, and holds the new outcomes until all of them can be added."""

    def __init__(self):
        self.new: list[Outcome] = []
        self.already = self.waiting = 0
        self.without: list[str] = []
        self.differs: list[str] = []

    def found(self, outcome: Outcome, held: Outcome | None, about: str) -> None:
        if held is None:
            self.new.append(outcome)
        elif (held.decision, held.at, canon(held.value)) == (outcome.decision, outcome.at, canon(outcome.value)):
            self.already += 1
        else:
            self.differs.append(
                f"{about}: {outcome.kind} {outcome.name} is recorded as {canon(held.value)} at {stamp(held.at)}, "
                f"and the data now gives {canon(outcome.value)} at {stamp(outcome.at)}"
            )

    def not_found(self, held: Outcome | None, why: str | None = None) -> None:
        """Nothing could be worked out this time: for want of later data, or for the reason `why`."""
        if held is not None:
            self.already += 1
        elif why is None:
            self.waiting += 1
        else:
            self.without.append(why)

    def done(self, journal: Journal) -> Joined:
        added = journal.add(self.new) if self.new else 0
        return Joined(added, self.already, self.waiting, tuple(self.without), tuple(self.differs))


def _first_known(record: Fill | Label) -> tuple:
    """Puts records in the order they became known. Two that became known at the same moment
    come in an order that does not depend on the order they were given in, so that the one
    of two disagreeing records that is kept does not depend on it either."""
    if isinstance(record, Fill):
        return (micro(record.at), record.id, record.decision, record.quantity, record.price, record.fee)
    window = tuple(micro(edge) for edge in (record.start, record.end) if edge is not None)
    return (micro(record.at), record.name, canon(record.value), record.decision, record.asset, record.agent, window)


def _to_judge(journal: Journal, agents: Iterable[str] | None, decisions: Iterable[str] | None) -> list[Decision]:
    """The decisions about an asset, narrowed to the agents named and to the decisions named."""

    def named(names: Iterable[str] | None) -> set[str] | None:
        return None if names is None else {names} if isinstance(names, str) else set(names)

    by, ids = named(agents), named(decisions)
    about = [d for d in journal.decisions() if d.asset and (by is None or d.agent in by)]
    return about if ids is None else [d for d in about if d.id in ids]


# ------------------------------------------------------------------ joiners


def one_name_for(journal: Journal, horizon: str) -> None:
    """Raise `JournalError` when the journal holds returns at this horizon under another
    name, such as `4h` for `240m`: the returns at one horizon go by one name."""
    span = _span(horizon)
    for name in journal.names("return"):
        if name != horizon and _is_span(name, span):
            raise JournalError(
                f"{journal.name} holds returns at this horizon under the name {name!r}, and {horizon!r} "
                f"would be a second name for them: write the horizon as {name!r}"
            )


def join_returns(
    journal: Journal,
    prices: Iterable[Price],
    horizon: str,
    *,
    until: datetime | str | None = None,
    agents: Iterable[str] | None = None,
    decisions: Iterable[str] | None = None,
    fresh: str | None = None,
) -> Joined:
    """Join each decision's return at `horizon` (such as `4h`): the price at the horizon over
    the price at the decision, less one. Each of the two is the last price known by then.

    The prices are taken as complete up to `until`. Without it, each asset's prices are
    taken as complete up to its own latest one. A price is not used once it is as old as
    `fresh`, which is the horizon unless given: without that, an asset that stopped trading
    would show a return of 0. `agents` narrows the decisions to those agents, and
    `decisions` to those ids."""
    span = _span(horizon)
    limit, named = (_span(fresh), fresh) if fresh is not None else (span, horizon)
    one_name_for(journal, horizon)
    complete = None if until is None else micro(utc(until))
    series = _Prices(prices, complete)
    held = {outcome.decision: outcome for outcome in journal.outcomes(kind="return", name=horizon)}
    tally = _Tally()
    for decision in _to_judge(journal, agents, decisions):
        start = micro(decision.at)
        end = start + span
        reach = complete if complete is not None else series.reach(decision.asset)
        if reach is None or end > reach:
            tally.not_found(held.get(decision.id))
            continue
        entry, leave = series.last(decision.asset, start), series.last(decision.asset, end)
        if entry is None or start - entry[0] >= limit:
            tally.not_found(held.get(decision.id), f"{decision}: no price newer than {named} at the decision")
        elif end - leave[0] >= limit:
            tally.not_found(held.get(decision.id), f"{decision}: no price newer than {named} at the horizon")
        elif not math.isfinite(gain := leave[1] / entry[1] - 1.0):
            why = f"{decision}: the return from {entry[1]!r} to {leave[1]!r} is too large to keep as a number"
            tally.not_found(held.get(decision.id), why)
        else:
            value = {
                "entry": entry[1],
                "entry_at": stamp(from_micro(entry[0])),
                "exit": leave[1],
                "exit_at": stamp(from_micro(leave[0])),
                "return": gain,
            }
            found = Outcome(decision.id, "return", horizon, from_micro(end), value)
            tally.found(found, held.get(decision.id), str(decision))
    return tally.done(journal)


def join_fills(journal: Journal, fills: Iterable[Fill]) -> Joined:
    """Join each fill to the decision whose id it carries. A fill whose decision is not in
    the journal, or that is dated before its decision, is left out and listed."""
    held = {outcome.name: outcome for outcome in journal.outcomes(kind="fill")}
    tally = _Tally()
    for fill in sorted(fills, key=_first_known):
        decision = journal.get(fill.decision)
        if decision is None:
            tally.without.append(f"fill {fill.id}: no decision {fill.decision} in the journal")
        elif fill.at < decision.at:
            tally.without.append(f"fill {fill.id}: dated {stamp(fill.at)}, before its decision ({decision})")
        else:
            value = {"quantity": fill.quantity, "price": fill.price, "fee": fill.fee}
            found = Outcome(decision.id, "fill", fill.id, fill.at, value)
            was = held.setdefault(fill.id, found)
            if was.decision != decision.id:
                tally.differs.append(f"fill {fill.id}: recorded for another decision than {decision}")
            else:
                tally.found(found, None if was is found else was, str(decision))
    return tally.done(journal)


def join_labels(journal: Journal, labels: Iterable[Label]) -> Joined:
    """Join each label to its decision, or to the decisions about its asset in its time.
    A label that was already known when a decision was made is not an outcome of it, and is
    left out and listed."""
    decisions = journal.decisions()
    by_id = {decision.id: decision for decision in decisions}
    held = {(outcome.decision, outcome.name): outcome for outcome in journal.outcomes(kind="label")}
    tally = _Tally()
    for label in sorted(labels, key=_first_known):
        if label.decision:
            labelled = [by_id[label.decision]] if label.decision in by_id else []
            if not labelled:
                tally.without.append(f"label {label.name}: no decision {label.decision} in the journal")
        else:
            labelled = [
                decision
                for decision in decisions
                if decision.asset == label.asset
                and label.start <= decision.at < label.end
                and label.agent in ("", decision.agent)
            ]
        for decision in labelled:
            if label.at < decision.at:
                tally.without.append(f"label {label.name} for {decision}: was known before the decision")
                continue
            found = Outcome(decision.id, "label", label.name, label.at, label.value)
            was = held.setdefault((decision.id, label.name), found)
            tally.found(found, None if was is found else was, str(decision))
    return tally.done(journal)


def join_events(
    journal: Journal,
    rule: EventRule,
    *,
    until: datetime | str,
    items: Iterable[Item] = (),
    prices: Iterable[Price] = (),
    agents: Iterable[str] | None = None,
    decisions: Iterable[str] | None = None,
) -> Joined:
    """Join, to each decision, whether the event that `rule` describes was confirmed within
    the rule's horizon after it, and by what.

    `until` says how far the items and prices are complete, and nothing after it is looked
    at. A confirmation counts as soon as it is seen, since nothing later can come before
    it. That no event happened is said only once `until` has reached the end of the horizon.

    An item that is not given counts as an item that did not come. So the items and prices
    must cover every decision that is judged: `agents` narrows those to some agents, and
    `decisions` to some ids."""
    span = _span(rule.horizon)
    complete = micro(utc(until))
    series = _Prices(prices, complete)
    news: dict[str, list[tuple[int, str]]] = {}
    for item in items:
        if item.source in rule.sources and micro(item.at) <= complete:
            news.setdefault(item.asset, []).append((micro(item.at), item.id))
    for about in news.values():
        about.sort()
    held = {outcome.decision: outcome for outcome in journal.outcomes(kind="event", name=rule.name)}
    tally = _Tally()
    for decision in _to_judge(journal, agents, decisions):
        start = micro(decision.at)
        end = start + span
        # The earliest confirmation, as (when, 0 for an item and 1 for a move, what is recorded).
        first: tuple[int, int, dict] | None = None
        unkept: str | None = None
        for at, name in news.get(decision.asset, ()):
            if start < at <= end:
                first = (at, 0, {"confirmed": True, "by": "item", "item": name})
                break
        if rule.move is not None:
            entry = series.last(decision.asset, start)
            if entry is None or start - entry[0] >= span:
                why = f"{decision}: no price newer than {rule.horizon} at the decision, so no move can be measured"
                tally.not_found(held.get(decision.id), why)
                continue
            # Worked exactly: in doubles, a move from 10 to 12 is 0.19999999999999996, and not 0.2.
            needed = _as_written(rule.move) * _as_written(entry[1])
            for at, price in series.between(decision.asset, start, end):
                if abs(_as_written(price) - _as_written(entry[1])) >= needed:
                    if first is None or (at, 1) < first[:2]:
                        first = (at, 1, {"confirmed": True, "by": "move", "move": price / entry[1] - 1.0})
                        if not math.isfinite(first[2]["move"]):
                            unkept = f"the move from {entry[1]!r} to {price!r} is too large to keep as a number"
                    break
        if unkept is not None:
            tally.not_found(held.get(decision.id), f"{decision}: {unkept}")
            continue
        if first is not None:
            found = Outcome(decision.id, "event", rule.name, from_micro(first[0]), first[2])
        elif complete >= end:
            found = Outcome(decision.id, "event", rule.name, from_micro(end), {"confirmed": False})
        else:
            tally.not_found(held.get(decision.id))
            continue
        tally.found(found, held.get(decision.id), str(decision))
    return tally.done(journal)
