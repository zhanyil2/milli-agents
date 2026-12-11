"""The decision journal: what each agent decided, and what became known afterwards.

One journal is one sequence of decisions, such as a paper account or one backtest. A
candidate that is tried beside its parent gets a journal of its own.

A journal is never rewritten. A decision is recorded once, under an id made from who
decided, about what, and when. An outcome (a return at a horizon, a fill, a label, a
confirmed event) is added once and is dated when it became known, never before its
decision. Recording the same thing again changes nothing; recording something else in
its place is refused.

`export()` writes the journal one way only, so two machines that hold the same journal
print the same `digest()`. Times are UTC. Numbers are kept exactly: as whole microseconds
for times, and as the shortest text that reads back to the same number for everything else.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import AGENT_NAME, AGENT_NAME_RULE, _agent_name, _At, _plain

KINDS = ("return", "fill", "label", "event")
_FORMAT = 1  # of the file; a later one will know how to read this one
_APPLICATION_ID = 0x4D4C4A31  # "MLJ1": how a journal is told from another SQLite file
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_NEW = (frozenset(), 0, 0)  # the state of a file that holds nothing yet
# A time is read by this pattern and not by `datetime.fromisoformat`, which reads some
# spellings differently from one version of Python to the next.
_TIME = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]+))?)?(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?)?"
)
_SCHEMA = """
CREATE TABLE decisions (
    id TEXT PRIMARY KEY, at INTEGER NOT NULL, agent TEXT NOT NULL, asset TEXT NOT NULL,
    version TEXT NOT NULL, answer TEXT NOT NULL, position TEXT, seen TEXT
) WITHOUT ROWID;
CREATE TABLE outcomes (
    decision TEXT NOT NULL REFERENCES decisions (id), kind TEXT NOT NULL, name TEXT NOT NULL,
    at INTEGER NOT NULL, value TEXT NOT NULL, PRIMARY KEY (decision, kind, name)
) WITHOUT ROWID;
CREATE INDEX outcomes_by_name ON outcomes (kind, name);
"""


class JournalError(Exception):
    """A journal that cannot be opened, or something that it will not take."""


class Refused(ValueError):
    """A record that is not what it must be. `field` is the part that is wrong."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field, self.message = field, message


# -------------------------------------------------------------------- times


def utc(value: Any) -> datetime:
    """A moment as UTC, from a time that carries its zone or from text such as
    `2026-01-05T04:00:00Z`. Raises ValueError for anything else."""
    if isinstance(value, str):
        value = _written_time(value)
    if not isinstance(value, datetime):
        raise ValueError("is not a time: write it like 2026-01-05T04:00:00Z")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("has no time zone: end it with Z, or with an offset such as +00:00")
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError("is not a time: in UTC it falls outside the years 1 to 9999") from None


def _written_time(text: str) -> datetime | None:
    """The time that `text` writes, with its zone if it gives one, or None when it writes none."""
    match = _TIME.fullmatch(text)
    if not match:
        return None
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    if fraction is not None and fraction[6:].strip("0"):
        # Cut short, two moments could become one, and two decisions with them.
        raise ValueError("has more than 6 digits after the seconds: a journal keeps times to the microsecond")
    if zone in (None, "Z"):
        offset = UTC if zone else None
    else:
        # +05:30, +0530 as `date +%z` writes it, or +05 as PostgreSQL does
        hours, minutes = int(zone[1:3]), int(zone[-2:]) if len(zone) > 3 else 0
        if hours > 23 or minutes > 59:
            return None
        offset = timezone(timedelta(hours=hours, minutes=minutes) * (-1 if zone[0] == "-" else 1))
    try:
        micros = int((fraction or "")[:6].ljust(6, "0"))
        return datetime(
            int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0), micros, offset
        )
    except ValueError:
        return None


def stamp(moment: datetime) -> str:
    """A moment as text, written one way: `2026-01-05T04:00:00Z`, with a fraction only when there is one."""
    m = utc(moment)
    # Not strftime: on Linux it writes the year 999 as "999", and elsewhere as "0999".
    text = f"{m.year:04d}-{m.month:02d}-{m.day:02d}T{m.hour:02d}:{m.minute:02d}:{m.second:02d}"
    return f"{text}.{m.microsecond:06d}Z" if m.microsecond else f"{text}Z"


def micro(moment: datetime) -> int:
    """Whole microseconds since 1970, by arithmetic: the clock calls of Windows refuse a time before 1970."""
    return (moment - _EPOCH) // _MICROSECOND


def from_micro(microseconds: int) -> datetime:
    return _EPOCH + microseconds * _MICROSECOND


def canon(value: Any) -> str:
    """A value as text, written one way: names in order, no spaces, ASCII only."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest_of(lines: str) -> str:
    """`sha256:` and the hash of a journal's export."""
    return "sha256:" + hashlib.sha256(lines.encode("ascii")).hexdigest()


def decision_id(agent: str, asset: str, at: datetime | str) -> str:
    """The id of the decision that `agent` made about `asset` at `at`. It depends on nothing
    else, so a broker can carry it out with an order and bring it back with the fills."""
    key = f"{agent}\x1f{asset}\x1f{micro(utc(at))}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


# ------------------------------------------------------------------ records


def moment(value: Any, field: str) -> datetime:
    try:
        return utc(value)
    except ValueError as error:
        raise Refused(field, str(error)) from None


def line(value: Any, field: str, longest: int, empty: bool = False) -> str:
    """Text that names something: one line, no spaces at its ends, and a file can hold it."""
    if not isinstance(value, str):
        raise Refused(field, f"must be text, not {type(value).__name__}")
    if not value and not empty:
        raise Refused(field, "is empty")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise Refused(field, "must be one line of text, with no control characters")
    if value != value.strip():
        raise Refused(field, "has a space at its start or its end")
    if len(value) > longest:
        raise Refused(field, f"is {len(value)} characters long, and may be at most {longest}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise Refused(field, "holds half of a character pair, which UTF-8 cannot write") from None
    return value


def data(value: Any, field: str, required: bool = False) -> Any:
    """Plain data: text, finite numbers, true or false, lists, and settings with text for names."""
    if value is None and required:
        raise Refused(field, "is required")
    try:
        _plain(value)
    except _At as wrong:
        raise Refused(".".join((field, *wrong.path)), wrong.message) from None
    try:
        canon(value)
    except ValueError:  # Python writes no whole number of more than 4300 digits
        raise Refused(field, "holds a whole number too long to write") from None
    return value


def number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise Refused(field, f"must be a number, not {type(value).__name__}")
    if isinstance(value, int) and abs(value) > 2**53:
        raise Refused(field, "cannot be kept exactly: a whole number may be at most 2^53 either way")
    if not math.isfinite(value):
        raise Refused(field, "must be a finite number")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """What one agent decided at one moment.

    `asset` is what the decision is about ("" when it is about no single one), `version`
    the model that answered, `position` what was held before the decision, and `seen`
    what the agent was shown. An agent decides once about an asset at a moment."""

    at: datetime
    agent: str
    answer: Any
    asset: str = ""
    version: str = ""
    position: float | None = None
    seen: Any = None

    def __post_init__(self):
        put = object.__setattr__
        put(self, "at", moment(self.at, "at"))
        if not isinstance(self.agent, str) or not AGENT_NAME.fullmatch(self.agent):
            raise Refused("agent", AGENT_NAME_RULE)
        try:
            _agent_name(self.agent)  # the configuration refuses the same names
        except ValueError as error:
            raise Refused("agent", str(error)) from None
        line(self.asset, "asset", 64, empty=True)
        line(self.version, "version", 200, empty=True)
        data(self.answer, "answer", required=True)
        if self.position is not None:
            put(self, "position", number(self.position, "position"))
        data(self.seen, "seen")

    @property
    def id(self) -> str:
        return decision_id(self.agent, self.asset, self.at)

    def __str__(self) -> str:
        about = f" on {self.asset}" if self.asset else ""
        return f"{self.agent}{about} at {stamp(self.at)}"


@dataclass(frozen=True)
class Outcome:
    """Something that became known at `at` about a decision: a `return`, a `fill`, a `label`
    or an `event`. `name` tells outcomes of one kind apart: the horizon, the fill's id, the
    label's name, the rule's name."""

    decision: str
    kind: str
    name: str
    at: datetime
    value: Any

    def __post_init__(self):
        line(self.decision, "decision", 64)
        if self.kind not in KINDS:
            raise Refused("kind", f"must be return, fill, label or event, not {self.kind!r}")
        line(self.name, "name", 200)
        object.__setattr__(self, "at", moment(self.at, "at"))
        data(self.value, "value", required=True)


# ------------------------------------------------------------------ journal


class Journal:
    """A journal in one SQLite file, or in memory when no path is given.

    A file that does not exist is created, unless `create` is false. `wait` is how many
    seconds to wait for another program that is writing the same file. Use it in a `with`
    block, or call `close()`: Windows keeps a file locked while it is open.

    Every refusal is a `JournalError` that names the file: a file that is not a journal,
    one that cannot be read or written, one that another program changed."""

    def __init__(self, path: str | Path | None = None, create: bool = True, wait: float = 5.0):
        self.path = Path(path) if path is not None else None
        self._name = name = str(self.path) if self.path is not None else "The journal"
        try:
            if self.path is not None and not create and not self.path.is_file():
                raise JournalError(f"{name}: the file was not found")
            # By its whole path: SQLite takes some names, such as ":memory:", to mean no file at all.
            where = str(self.path.absolute()) if self.path is not None else ":memory:"
            self._db = sqlite3.connect(where, isolation_level=None, timeout=wait)
        except OSError as error:
            raise JournalError(f"{name} cannot be opened ({error.strerror or type(error).__name__})") from None
        except (sqlite3.Error, ValueError) as error:
            raise JournalError(f"{name} cannot be opened ({error})") from None
        try:
            if self._state() == _NEW:
                if self.path is not None and not create:
                    raise JournalError(f"{name} is not a milli-agents journal: the file is empty")
                with self._writing():
                    if self._state() == _NEW:  # and no other program has made it meanwhile
                        for statement in _SCHEMA.split(";"):
                            self._db.execute(statement)
                        self._db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
                        self._db.execute(f"PRAGMA user_version = {_FORMAT}")
            tables, application, written_as = self._state()
            if application != _APPLICATION_ID or not {"decisions", "outcomes"} <= tables:
                raise JournalError(f"{name} is not a milli-agents journal")
            if written_as > _FORMAT:
                raise JournalError(
                    f"{name} was written by a newer milli-agents "
                    f"(journal format {written_as}, and this one reads up to {_FORMAT})"
                )
        except sqlite3.OperationalError as error:
            self._db.close()
            raise JournalError(f"{name} cannot be opened ({error})") from None
        except sqlite3.DatabaseError:
            self._db.close()
            raise JournalError(f"{name} is not a milli-agents journal") from None
        except JournalError:
            self._db.close()
            raise

    @property
    def name(self) -> str:
        """What a refusal calls this journal: its file, or `The journal` when it is kept in memory."""
        return self._name

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def _state(self) -> tuple[frozenset[str], int, int]:
        """The file's tables, the mark that says whose file it is, and the format it was written in."""
        tables = frozenset(row[0] for row in self._db.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
        application = self._db.execute("PRAGMA application_id").fetchone()[0]
        return tables, application, self._db.execute("PRAGMA user_version").fetchone()[0]

    @contextmanager
    def _reading(self) -> Iterator[None]:
        """What SQLite cannot read inside is refused under the journal's name."""
        try:
            yield
        except sqlite3.Error as error:
            raise JournalError(f"{self._name} cannot be read ({error})") from None

    @contextmanager
    def _writing(self) -> Iterator[None]:
        """All of what is written inside, or none of it."""
        try:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._db.execute("COMMIT")
            except BaseException:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise
        except sqlite3.Error as error:
            raise JournalError(f"{self._name} cannot be written ({error})") from None

    @contextmanager
    def reading(self) -> Iterator[None]:
        """What is read inside is one state of the journal, whatever another program writes
        meanwhile. Nothing can be written inside."""
        with self._reading():
            if self._db.in_transaction:
                yield
                return
            self._db.execute("BEGIN")
            try:
                yield
            finally:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")

    def _unreadable(self, what: str) -> JournalError:
        return JournalError(f"{self._name} cannot be read: it holds {what} that a journal would not have written")

    # ------------------------------------------------------------ decisions

    _DECISION = "SELECT at, agent, asset, version, answer, position, seen FROM decisions"

    @staticmethod
    def _row(decision: Decision) -> tuple:
        return (
            micro(decision.at),
            decision.agent,
            decision.asset,
            decision.version,
            canon(decision.answer),
            None if decision.position is None else canon(decision.position),
            None if decision.seen is None else canon(decision.seen),
        )

    def _decision(self, row: tuple) -> Decision:
        try:
            at, agent, asset, version, answer, position, seen = row
            return Decision(
                at=from_micro(at),
                agent=agent,
                asset=asset,
                version=version,
                answer=json.loads(answer),
                position=None if position is None else json.loads(position),
                seen=None if seen is None else json.loads(seen),
            )
        except (ValueError, TypeError, OverflowError):
            raise self._unreadable("a decision") from None

    def holds(self, decision: Decision) -> bool:
        """Whether the journal holds this decision. Raises `JournalError` when it holds
        another decision in its place. Nothing is written."""
        with self._reading():
            held = self._db.execute(f"{self._DECISION} WHERE id = ?", (decision.id,)).fetchone()
        if held is not None and tuple(held) != self._row(decision):
            raise JournalError(
                f"{self._name}: {decision}: it already holds a decision for this agent, asset and time, "
                "and it is not this one. A journal is never rewritten"
            )
        return held is not None

    def record(self, decision: Decision) -> bool:
        """Record a decision. True when it is new, false when the journal already holds it.
        Raises `JournalError` when the journal holds another decision in its place."""
        if self.holds(decision):
            return False  # with nothing written, so that a journal that may only be read takes it
        with self._writing():
            if self.holds(decision):  # another program recorded it meanwhile
                return False
            self._db.execute(
                "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (decision.id, *self._row(decision))
            )
        return True

    def decisions(self, agent: str | None = None) -> list[Decision]:
        """Every decision, or one agent's, in order of time, then agent, then asset."""
        where, given = ("WHERE agent = ?", (agent,)) if agent is not None else ("", ())
        with self._reading():
            rows = self._db.execute(f"{self._DECISION} {where} ORDER BY at, agent, asset", given).fetchall()
        return [self._decision(row) for row in rows]

    def get(self, decision_id: str) -> Decision | None:
        with self._reading():
            row = self._db.execute(f"{self._DECISION} WHERE id = ?", (decision_id,)).fetchone()
        return None if row is None else self._decision(row)

    # ------------------------------------------------------------- outcomes

    def add(self, outcomes: Iterable[Outcome]) -> int:
        """Add outcomes, all of them or none. Returns how many were new. Raises `JournalError`
        for one whose decision is not in the journal, one dated before its decision, and
        one that the journal already holds with another time or value."""
        new = 0
        with self._writing():
            for outcome in outcomes:
                held = self._db.execute(f"{self._DECISION} WHERE id = ?", (outcome.decision,)).fetchone()
                if held is None:
                    raise JournalError(
                        f"{self._name}: {outcome.kind} {outcome.name}: it holds no decision {outcome.decision}"
                    )
                about = f"{self._name}: {self._decision(held)}: {outcome.kind} {outcome.name}"
                row = (micro(outcome.at), canon(outcome.value))
                if row[0] < held[0]:
                    raise JournalError(f"{about} is dated {stamp(outcome.at)}, before its decision")
                key = (outcome.decision, outcome.kind, outcome.name)
                was = self._db.execute(
                    "SELECT at, value FROM outcomes WHERE decision = ? AND kind = ? AND name = ?", key
                ).fetchone()
                if was is None:
                    if (
                        outcome.kind == "fill"
                        and self._db.execute(
                            "SELECT 1 FROM outcomes WHERE kind = 'fill' AND name = ?", (outcome.name,)
                        ).fetchone()
                    ):
                        raise JournalError(f"{about} is already recorded for another decision")
                    self._db.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?, ?)", (*key, *row))
                    new += 1
                elif tuple(was) != row:
                    try:
                        when = stamp(from_micro(was[0]))
                    except (TypeError, OverflowError):
                        raise self._unreadable("an outcome") from None
                    raise JournalError(
                        f"{about} is already recorded as {was[1]} at {when}, "
                        f"and not as {row[1]} at {stamp(outcome.at)}. An outcome is never rewritten"
                    )
        return new

    def outcomes(self, decision: str | None = None, kind: str | None = None, name: str | None = None) -> list[Outcome]:
        """Outcomes, in the order of their decisions, then by kind and name. Each argument
        given narrows them: to one decision, one kind, one name."""
        asked = {"o.decision": decision, "o.kind": kind, "o.name": name}
        wanted = {column: value for column, value in asked.items() if value is not None}
        where = f"WHERE {' AND '.join(f'{column} = ?' for column in wanted)}" if wanted else ""
        with self._reading():
            rows = self._db.execute(
                "SELECT o.decision, o.kind, o.name, o.at, o.value FROM outcomes o "
                f"JOIN decisions d ON d.id = o.decision {where} ORDER BY d.at, d.agent, d.asset, o.kind, o.name",
                tuple(wanted.values()),
            ).fetchall()
        try:
            return [
                Outcome(of, sort, called, from_micro(at), json.loads(value)) for of, sort, called, at, value in rows
            ]
        except (ValueError, TypeError, OverflowError):
            raise self._unreadable("an outcome") from None

    def names(self, kind: str) -> list[str]:
        """The names that the outcomes of one kind go by: the horizons of the returns, say."""
        with self._reading():
            return [row[0] for row in self._db.execute("SELECT DISTINCT name FROM outcomes WHERE kind = ?", (kind,))]

    def counts(self) -> dict[str, int]:
        """How many decisions the journal holds, and how many outcomes of each kind."""
        with self._reading():
            by_kind = dict(self._db.execute("SELECT kind, COUNT(*) FROM outcomes GROUP BY kind"))
            decisions = self._db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
        return {"decisions": decisions, **{kind: by_kind.get(kind, 0) for kind in KINDS}}

    # --------------------------------------------------------------- export

    def export(self) -> str:
        """The journal as lines of JSON, one for each decision with its outcomes, written one
        way only. What an agent was shown is given by its hash."""
        with self.reading():
            outcomes, decisions = self.outcomes(), self.decisions()
        joined: dict[str, list[dict]] = {}
        for outcome in outcomes:
            joined.setdefault(outcome.decision, []).append(
                {"kind": outcome.kind, "name": outcome.name, "at": stamp(outcome.at), "value": outcome.value}
            )
        lines = []
        for decision in decisions:
            shown = None if decision.seen is None else hashlib.sha256(canon(decision.seen).encode("ascii")).hexdigest()
            lines.append(
                canon(
                    {
                        "id": decision.id,
                        "at": stamp(decision.at),
                        "agent": decision.agent,
                        "asset": decision.asset,
                        "version": decision.version,
                        "answer": decision.answer,
                        "position": decision.position,
                        "seen_sha256": shown,
                        "outcomes": joined.get(decision.id, []),
                    }
                )
            )
        return "".join(f"{one}\n" for one in lines)

    def digest(self) -> str:
        """`sha256:` and the hash of `export()`: the same on every machine that holds this journal."""
        return digest_of(self.export())
