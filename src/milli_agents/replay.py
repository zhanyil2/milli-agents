"""A recorded day, replayed into a journal.

A recorded day is a folder: `day.yaml` says when the day starts and ends and which
outcomes to join, and beside it lie the decisions that were made (`decisions.jsonl`) and
what became known (`prices.csv`, `items.jsonl`, `fills.jsonl`, `labels.jsonl`, each one
optional).

`replay` moves a clock through the day. At each look it records the decisions made by
then and joins the outcomes that can be known by then, from nothing but what was known by
then. The journal comes out the same however often the clock is looked at, and on every
system, which `digest()` shows in one line.

This is a check of the journal and its joiners. Running agents against a market is the
simulator's work, in a later step.
"""

from __future__ import annotations

import csv
import dataclasses
import difflib
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .config import (
    AGENT_NAME_RULE,
    AgentName,
    ConfigError,
    Duration,
    Number,
    Problem,
    Text,
    _At,
    _problem,
    _Settings,
    file_text,
    read_settings,
    seconds,
)
from .journal import Decision, Journal, Refused, stamp, utc
from .outcomes import (
    EventRule,
    Fill,
    Item,
    Joined,
    Label,
    Price,
    join_events,
    join_fills,
    join_labels,
    join_returns,
    one_name_for,
)

_FILES = ("day.yaml", "decisions.jsonl", "prices.csv", "items.jsonl", "fills.jsonl", "labels.jsonl")
_STEMS = {name.rpartition(".")[0]: name for name in _FILES}
_LOOKS_LIKE_DATA = (".yaml", ".yml", ".csv", ".jsonl", ".json")
_LEFT_BESIDE = (".", "~$")  # how the names start that systems and editors leave beside a file: ._x, .#x, ~$x
_COPY = re.compile(r"( \([0-9]+\)|[ _-]copy|[ _-][0-9]+)$")  # what a second copy of a file gets after its name
_MOST_PROBLEMS = 20  # of one file that are listed; the rest are counted
_MOST_LOOKS = 100_000  # at the clock, in one replay
_LONGEST = "5200w"  # a step or a horizon: a hundred years
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _moment(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("must be a time written as text, like 2026-01-05T00:00:00Z")
    return utc(value)


def _not_endless(duration: str) -> str:
    if seconds(duration) > seconds(_LONGEST):
        raise ValueError(f"is longer than {_LONGEST}, which is a hundred years")
    return duration


Moment = Annotated[datetime, BeforeValidator(_moment)]
Span = Annotated[Duration, AfterValidator(_not_endless)]
Agents = Annotated[list[AgentName], Field(min_length=1)]


class Returns(_Settings):
    """Join the return at `horizon`, for every agent or for those named."""

    horizon: Span
    agents: Agents | None = None


class Events(_Settings):
    """Join whether an event was confirmed, by this rule, for every agent or for those named."""

    name: Text
    horizon: Span
    sources: list[Text] = Field(default_factory=list)
    move: Number | None = Field(None, gt=0)
    agents: Agents | None = None

    @model_validator(mode="after")
    def _is_a_rule(self) -> Events:
        try:
            self.rule()
        except Refused as refused:
            raise ValueError(f"{refused.field}: {refused.message}") from None
        return self

    def rule(self) -> EventRule:
        return EventRule(self.name, self.horizon, tuple(self.sources), self.move)


class Day(_Settings):
    """`day.yaml`: when the recorded day starts and ends, and which outcomes are joined."""

    start: Moment
    end: Moment
    step: Span = Field("1h", validate_default=True)  # how often the replay looks at the clock
    returns: list[Returns] = Field(default_factory=list)
    events: list[Events] = Field(default_factory=list)

    @field_validator("end")
    @classmethod
    def _after_start(cls, end: datetime, info: ValidationInfo) -> datetime:
        if "start" in info.data and end <= info.data["start"]:
            raise ValueError("must be after start")
        return end

    @field_validator("step")
    @classmethod
    def _few_enough_looks(cls, step: str, info: ValidationInfo) -> str:
        if "start" in info.data and "end" in info.data:
            looks = (info.data["end"] - info.data["start"]) // timedelta(seconds=seconds(step)) + 1
            if looks > _MOST_LOOKS:
                raise ValueError(
                    f"makes {looks} looks at the clock from start to end, and at most {_MOST_LOOKS} are made: "
                    "use a longer step"
                )
        return step

    @field_validator("returns")
    @classmethod
    def _each_horizon_one_way(cls, returns: list[Returns]) -> list[Returns]:
        # The returns at one horizon go by one name in a journal: 4h and 240m would be two.
        first: dict[int, tuple[int, str]] = {}
        for place, entry in enumerate(returns):
            was = first.setdefault(seconds(entry.horizon), (place, entry.horizon))
            if was[1] != entry.horizon:
                raise _At(
                    (str(place), "horizon"),
                    f"is the same stretch of time as {was[1]}, in returns.{was[0]}: write it the same way",
                )
        return returns

    @field_validator("events")
    @classmethod
    def _each_named_once(cls, events: list[Events]) -> list[Events]:
        names = [event.name for event in events]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"the name {name!r} is used twice: each rule's outcomes go by its name")
        return events


@dataclass(frozen=True)
class Recorded:
    """A recorded day, read and checked."""

    name: str
    day: Day
    decisions: tuple[Decision, ...]
    prices: tuple[Price, ...] = ()
    items: tuple[Item, ...] = ()
    fills: tuple[Fill, ...] = ()
    labels: tuple[Label, ...] = ()


@dataclass(frozen=True)
class Replayed:
    """What a replay did: how many `decisions` and `outcomes` were new in the journal, how
    many outcomes are still `waiting` for data from after the day's end, what could not be
    joined (`without`), and which recorded outcomes the day's data contradicts (`differs`)."""

    decisions: int
    outcomes: int
    waiting: int
    without: tuple[str, ...]
    differs: tuple[str, ...]


# ------------------------------------------------------------------ reading


def load_day(folder: str | Path, name: str | None = None) -> Recorded:
    """Read the recorded day in `folder`. Raises `ConfigError`, which names the file, the
    line and the field of everything that is wrong in the first file that is wrong."""
    folder = folder if hasattr(folder, "read_bytes") else Path(folder)
    _refuse_strays(folder)
    source = folder / "day.yaml"
    try:
        day = Day.model_validate(read_settings(source))
    except ValidationError as error:
        raise ConfigError(source, [_day_problem(e) for e in error.errors()]) from None

    decisions = _lines(folder / "decisions.jsonl", Decision, required=True)
    seen: dict[str, int] = {}
    problems = []
    for number, decision in decisions:
        if decision.at < day.start:
            problems.append(Problem(f"line {number}: at", f"is before the day's start, {stamp(day.start)}"))
        elif decision.at > day.end:
            problems.append(Problem(f"line {number}: at", f"is after the day's end, {stamp(day.end)}"))
        if decision.id in seen:
            first = seen[decision.id]
            problems.append(
                Problem(f"line {number}", f"is a second decision by {decision}: the first is on line {first}")
            )
        seen.setdefault(decision.id, number)
    _refuse(folder / "decisions.jsonl", problems)

    items = _lines(folder / "items.jsonl", Item)
    _refuse(folder / "items.jsonl", _twice(items, "item", lambda item: item.id))
    fills = _lines(folder / "fills.jsonl", Fill)
    _refuse(folder / "fills.jsonl", _twice(fills, "fill", lambda fill: fill.id))
    labels = _lines(folder / "labels.jsonl", Label)
    prices = _prices(folder / "prices.csv")
    _refuse(folder / "prices.csv", _twice(prices, "price", lambda price: (price.asset, price.at), column=""))

    def just(records: list) -> tuple:
        return tuple(record for _, record in records)

    return Recorded(
        name=name or getattr(folder, "name", "") or str(folder),
        day=day,
        decisions=tuple(sorted(just(decisions), key=lambda d: (d.at, d.agent, d.asset))),
        prices=just(prices),
        items=just(items),
        fills=just(fills),
        labels=just(labels),
    )


def sample_day() -> Recorded:
    """The recorded day that comes with the package: three agents, two made-up price paths."""
    return load_day(resources.files("milli_agents") / "templates" / "sample_day", name="the sample day")


def _refuse_strays(folder) -> None:
    """Refuse a file whose name is nearly that of one of a day's files, or that looks like one
    of them. Left alone, `Prices.csv` would be read on a disk that takes it for `prices.csv`
    (macOS, Windows) and left out without a word on one that does not (Linux).

    What systems and editors leave beside a file is not refused (`._prices.csv` from a Mac's
    tar, `.#prices.csv`, `~$prices.csv`), nor is a folder inside the folder."""
    try:
        entries = sorted(folder.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return  # not a folder that can be listed: the day.yaml that is not found says so
    is_a_day = any(entry.name == "day.yaml" for entry in entries)
    for entry in entries:
        name = entry.name
        if name in _FILES or name.startswith(_LEFT_BESIDE) or not name.casefold().endswith(_LOOKS_LIKE_DATA):
            continue
        meant = _meant(name)
        if not is_a_day and meant != "day.yaml":
            continue  # not a recorded day at all: the day.yaml that is not found says so
        if meant is not None:
            raise ConfigError(folder / name, [Problem("", f"is not a file of a recorded day: did you mean {meant}?")])
        if not entry.is_dir():
            those = ", ".join(_FILES)
            said = f"is not a file of a recorded day (those are {those}): move it out of the folder"
            raise ConfigError(folder / name, [Problem("", said)])


def _meant(name: str) -> str | None:
    """The one of a day's files that `name` is nearly the name of, if there is one:
    `Prices.csv`, `fill.jsonl`, `labels.json`, `decisions (1).jsonl`."""
    stem = _COPY.sub("", name.casefold().rpartition(".")[0])
    close = difflib.get_close_matches(stem, list(_STEMS), n=1, cutoff=0.8)
    return _STEMS[close[0]] if close else None


def _there(source) -> bool:
    """Whether one of a day's files is there to be read. A name that is there and is not a
    file is refused: left out, the day would be replayed without it, and what a replay
    writes is kept for good."""
    if source.is_file():
        return True
    if source.is_dir():
        raise ConfigError(source, [Problem("", "is a folder, not a file")])
    if getattr(source, "is_symlink", lambda: False)():
        raise ConfigError(source, [Problem("", "is a link to a file that is not there")])
    if getattr(source, "exists", lambda: False)():
        raise ConfigError(source, [Problem("", "is not a file")])
    return False


_SECTIONS = {(): Day, ("returns",): Returns, ("events",): Events}


def _day_problem(error: dict) -> Problem:
    """A problem in `day.yaml`, in the words that a configuration's problems are said in."""
    problem = _problem(error)
    if error["type"] == "string_pattern_mismatch":
        return Problem(problem.field, AGENT_NAME_RULE)
    if error["type"] == "extra_forbidden":
        *parents, name = error["loc"]
        model = _SECTIONS.get(tuple(part for part in parents if isinstance(part, str)))
        close = difflib.get_close_matches(str(name), list(model.model_fields), n=1) if model else []
        return Problem(problem.field, "unknown setting" + (f": did you mean {close[0]!r}?" if close else ""))
    return problem


def _refuse(source, problems: list[Problem]) -> None:
    if problems:
        more = len(problems) - _MOST_PROBLEMS
        cut = [*problems[:_MOST_PROBLEMS], Problem("", f"and {more} more")] if more > 0 else problems
        raise ConfigError(source, cut)


def _twice(records: list, what: str, key, column: str = ": id") -> list[Problem]:
    """A problem for each record whose key an earlier line of the file already has."""
    first: dict[Any, int] = {}
    problems = []
    for number, record in records:
        if key(record) in first:
            said = record.id if column else f"for {record.asset} at {stamp(record.at)}"
            problems.append(
                Problem(
                    f"line {number}{column}", f"is a second {what} {said}: the first is on line {first[key(record)]}"
                )
            )
        first.setdefault(key(record), number)
    return problems


class _Twice(ValueError):
    pass


def _no_name_twice(pairs: list[tuple[str, Any]]) -> dict:
    record = dict(pairs)
    if len(record) < len(pairs):
        seen: set[str] = set()
        for name, _ in pairs:
            if name in seen:
                raise _Twice(name)
            seen.add(name)
    return record


def _lines(source, make, required: bool = False) -> list[tuple[int, Any]]:
    """The records of a file of JSON lines, each with the number of its line. A file that is
    not there has none, unless it is required."""
    if not _there(source) and not required:
        return []
    fields = {field.name: field for field in dataclasses.fields(make)}
    needed = [name for name, field in fields.items() if field.default is dataclasses.MISSING]
    records: list[tuple[int, Any]] = []
    problems: list[Problem] = []
    # A line ends at a line feed, at a carriage return, or at the two together. Not
    # `splitlines()`: it also ends one at U+2028, U+2029 and U+0085, which JSON takes inside
    # text as they are. (It takes neither a line feed nor a carriage return there.)
    for number, text in enumerate(re.split(r"\r\n|\r|\n", file_text(source)), start=1):
        if not text.strip():
            continue
        where = f"line {number}"
        try:
            record = json.loads(text, object_pairs_hook=_no_name_twice)
        except _Twice as twice:
            problems.append(Problem(f"{where}: {twice}", "is given twice"))
            continue
        except RecursionError:
            problems.append(Problem(where, "is not valid JSON: it is nested too deeply"))
            continue
        except ValueError as error:
            said = (
                f"{error.msg} at character {error.pos + 1}" if isinstance(error, json.JSONDecodeError) else str(error)
            )
            problems.append(Problem(where, f"is not valid JSON ({said})"))
            continue
        if not isinstance(record, dict):
            problems.append(Problem(where, 'must be one {...} with names and values, such as {"at": ...}'))
            continue
        wrong = [Problem(f"{where}: {name}", "unknown field") for name in record if name not in fields]
        wrong += [Problem(f"{where}: {name}", "is required") for name in needed if name not in record]
        if not wrong:
            try:
                records.append((number, make(**record)))
            except Refused as refused:
                wrong.append(Problem(f"{where}: {refused.field}", refused.message))
        problems += wrong
    _refuse(source, problems)
    return records


def _prices(source) -> list[tuple[int, Price]]:
    """The prices in a CSV file with the columns asset, at and price, in any order."""
    if not _there(source):
        return []
    reader = csv.reader(io.StringIO(file_text(source), newline=""))
    columns: list[str] | None = None
    records: list[tuple[int, Price]] = []
    problems: list[Problem] = []
    while True:
        number = reader.line_num + 1  # the line that the row starts on: a quoted cell may run over several
        where = f"line {number}"
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as error:
            problems.append(Problem(where, f"is not valid CSV ({error})"))
            break
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if columns is None:
            if sorted(cells) != ["asset", "at", "price"]:
                has = ", ".join(cells)
                _refuse(source, [Problem(where, f"must name the columns asset, at and price, and has: {has}")])
            columns = cells
            continue
        if len(cells) != 3:
            problems.append(Problem(where, f"has {len(cells)} values, and there are 3 columns"))
            continue
        values = dict(zip(columns, cells, strict=True))
        if not _NUMBER.fullmatch(values["price"]):
            problems.append(Problem(f"{where}: price", f"must be a number, not {values['price']!r}"))
            continue
        digits = values["price"].lstrip("+-").lstrip("0")
        if digits.isdigit() and (len(digits) > 16 or int(digits) > 2**53):  # as in a file of JSON lines
            said = "cannot be kept exactly: a whole number may be at most 2^53 either way"
            problems.append(Problem(f"{where}: price", said))
            continue
        try:
            records.append((number, Price(values["asset"], values["at"], float(values["price"]))))
        except Refused as refused:
            problems.append(Problem(f"{where}: {refused.field}", refused.message))
    _refuse(source, problems)
    return records


# ----------------------------------------------------------------- replaying


def replay(recorded: Recorded, journal: Journal, at_once: bool = False) -> Replayed:
    """Replay a recorded day into a journal: look at the clock every `step` from the day's
    start to its end, or once at its end with `at_once`, and each time record and join
    what is known by then. Replaying into a journal that already holds the day adds nothing.

    A journal can take one day after another. Returns and events are judged for the day's
    own decisions only: its prices and items say nothing about a decision of another day.
    A day whose decisions the journal holds differently is refused before anything is written."""
    day = recorded.day
    for decision in recorded.decisions:
        journal.holds(decision)
    for returns in day.returns:
        one_name_for(journal, returns.horizon)
    own = [decision.id for decision in recorded.decisions]
    looks = [day.end]
    if not at_once:
        step = timedelta(seconds=seconds(day.step))
        looks = [day.start + n * step for n in range((day.end - day.start) // step + 1)]
        if looks[-1] != day.end:
            looks.append(day.end)
    decisions = outcomes = recorded_so_far = 0
    differs: dict[str, None] = {}  # in the order they were found, each once
    last = Joined()
    for now in looks:
        while recorded_so_far < len(recorded.decisions) and recorded.decisions[recorded_so_far].at <= now:
            decisions += journal.record(recorded.decisions[recorded_so_far])
            recorded_so_far += 1
        prices = [price for price in recorded.prices if price.at <= now]
        items = [item for item in recorded.items if item.at <= now]
        last = join_fills(journal, [fill for fill in recorded.fills if fill.at <= now])
        last += join_labels(journal, [label for label in recorded.labels if label.at <= now])
        for returns in day.returns:
            last += join_returns(journal, prices, returns.horizon, until=now, agents=returns.agents, decisions=own)
        for event in day.events:
            last += join_events(
                journal, event.rule(), until=now, items=items, prices=prices, agents=event.agents, decisions=own
            )
        outcomes += last.added
        differs.update(dict.fromkeys(last.differs))
    return Replayed(decisions, outcomes, last.waiting, last.without, tuple(differs))
