"""Your own API as a source of data: one GET that answers with JSON records.

The settings say what to ask (the address, its parameters, how a stretch of time is written,
how the key is sent) and how to read the answer (where the records are, which name is which,
how times are written). The key is named by an environment variable and is never written in
a file or a message.

Whatever the API sends, a pull hands over only what became known inside the stretch that was
asked for, and nothing that is not yet known now: a bar that has not closed is not a bar.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

from ..config import Problem, _written
from ..journal import from_micro, micro, stamp, utc
from ..rows import MOST_PROBLEMS, Twice, no_name_twice, not_json
from . import Bar, DataError, Source, Terms, adapter, known, web
from .tables import Table

MOST_PARTS = 2000  # requests that one pull may take
PAUSE = 0.25  # seconds between two of them, unless the settings say otherwise
# An answer says when it was made in whole seconds, or by a clock read a moment after its
# records were: so a bar counts as closed in it only if it closed this long before that.
_SETTLES = 2_000_000  # microseconds
_A_KEY = 8  # characters: anything shorter is taken out of messages only, since an answer may hold it by chance
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@adapter("api")
class Api(Source):
    terms = Terms(
        of="you",
        relies_on=(
            "The API is yours, or you have the right to use what it answers to test and to train your own models. "
            "This package cannot check that. It asks the address you give, from your machine, "
            "and sends the key you name to that address and nowhere else."
        ),
    )

    def bars(self, start: Any = None, end: Any = None) -> list:
        return self._pull(start, end) if self.settings.holds == "bars" else []

    def items(self, start: Any = None, end: Any = None) -> list:
        return self._pull(start, end) if self.settings.holds == "items" else []

    def _pull(self, start: Any, end: Any) -> list:
        s = self.settings
        if start is None or end is None:
            raise DataError(self.name, "needs a start and an end: an API is asked for a stretch of time")
        first, last = utc(start), utc(end)
        if last < first:
            raise DataError(self.name, f"its end, {stamp(last)}, is before its start, {stamp(first)}")
        table = Table(s)
        lacking = table.lacking(s.fields) if s.fields is not None else None
        if lacking:
            raise DataError(self.name, f"the fields given for it {lacking}")
        key = self._key()
        # A value known at the start was published a delay before it, and a bar named by its
        # open was opened a bar before that. An API may also pick bars by their open while it
        # names them by their close, so the stretch starts a bar earlier wherever a bar's
        # length is known. What comes back from outside the stretch is not kept.
        back = table.delay + (table.bar if table.bar is not None else timedelta(0))
        try:
            earliest = first - back
        except OverflowError:
            earliest = first
        now = self._now() if self._now is not None else datetime.now(UTC)
        if first > now:  # nothing of the stretch can be known yet
            return []
        until = min(last, now)  # and nothing after this moment: it is not asked for
        got: list = []
        for part, (a, b) in enumerate(self._parts(earliest, until, table)):
            if part:
                (self._sleep or time.sleep)(PAUSE if s.window.pause is None else s.window.pause)
            params = {name: str(value) for name, value in s.params.items()}
            params.update(self._window(a, b))
            headers = {}
            if key is not None:
                if s.auth == "bearer":
                    headers["Authorization"] = f"Bearer {key}"
                elif s.auth == "header":
                    headers[s.key_name] = key
                else:
                    params[s.key_name] = key
            asked = s.url + (f"?{urlencode(params)}" if params else "")
            try:
                if self._fetch is not None:
                    body = self._fetch(asked, headers)
                else:
                    body = web.get(asked, headers) if key is None else web.get(asked, headers, hide=key)
            except web.Unanswered as error:
                raise self._refused(key, f"{s.url} {error}") from None
            # What of the stretch this answer is for: the part without its rounding to whole units.
            a, b = max(a, earliest), min(b, until)
            records, said = self._records(body, key, a, b)
            # When the answer says it was made: by its date, and by the time it names inside.
            stated = [micro(moment) for moment in (getattr(body, "at", None), said) if moment is not None]
            if not stated:
                self._undated(key)
            found, problems = table.read(self._rows(records))
            if problems:
                wrong = len({problem.field.split(":")[0] for problem in problems})
                more = len(problems) - MOST_PROBLEMS
                shown = [*problems[:MOST_PROBLEMS], Problem("", f"and {more} more")] if more > 0 else problems
                which = f"its {len(records)} records"
                if s.window.most is not None:  # one answer of several: say which
                    which = f"the {len(records)} records it gave for {stamp(a)} to {stamp(b)}"
                raise self._refused(key, f"{wrong} of {which} cannot be read", shown)
            opened = max((micro(r.start) for r in found if getattr(r, "start", None) is not None), default=None)
            if stated and opened is not None and opened > min(stated) + _SETTLES:
                raise self._refused(
                    key,
                    f"{s.url} says its answer was made at {stamp(from_micro(min(stated)))}, and the answer holds "
                    f"a bar that opened after that, at {stamp(from_micro(opened))}: one of the two is wrong, so "
                    "which bars had closed cannot be told",
                )
            # A copy from a cache was made before it was handed over: what had not closed
            # when it was made is not closed in it, whatever this machine's clock says now.
            # So the earliest counts: this clock, or what the answer says, less the time
            # a bar takes to settle in an answer.
            as_of = min([micro(now), *(moment - _SETTLES for moment in stated)])
            got += [record for record in found if micro(record.at) <= as_of]
        return known(self._once(got, key), first, last)

    def _undated(self, key: str | None) -> None:
        """An answer that does not say when it was made: what has closed is told by this
        machine's clock alone. An adapter for an API that gives a forming bar like any
        other, with nothing to tell it by, refuses here."""

    def _parts(self, earliest: datetime, last: datetime, table: Table) -> Iterator[tuple[datetime, datetime]]:
        """The stretches to ask for, one request each, in whole units of the API's time: the
        whole of it, or, where the API gives at most so many bars at once, parts that leave
        nothing out. Each part ends one unit before the next begins, and is short enough to
        hold no more than that many bars when it is asked a unit wider at each end."""
        window = self.settings.window
        unit = 1_000 if window.written == "milliseconds" else 1_000_000
        a, stop = micro(earliest) // unit * unit, -(-micro(last) // unit) * unit
        stop = min(stop, micro(datetime.max.replace(tzinfo=UTC)) // unit * unit)  # the last whole unit there is
        if window.most is None:
            yield from_micro(a), from_micro(stop)
            return
        span = window.most * micro(_EPOCH + table.bar) - 3 * unit
        parts = (stop - a) // (span + unit) + 1
        if parts > MOST_PARTS:
            raise DataError(
                self.name,
                f"the stretch from {stamp(earliest)} to {stamp(last)} would take {parts} requests of {window.most} "
                f"bars each, and one pull makes at most {MOST_PARTS}: ask for a shorter stretch",
            )
        while a <= stop:
            b = min(stop, a + span)
            yield from_micro(a), from_micro(b)
            a = b + unit

    def _window(self, a: datetime, b: datetime) -> dict[str, str]:
        """The parameters that ask for the stretch from `a` to `b`: one unit of the API's time
        wider at each end. An API may give what falls on the very moments it is asked from
        and to, or leave it out, and asked this way nothing is lost in either case."""
        window, asked = self.settings.window, {}
        unit = timedelta(milliseconds=1) if window.written == "milliseconds" else timedelta(seconds=1)
        try:
            a = a - unit
        except OverflowError:  # the first moment there is
            pass
        try:
            b = b + unit
        except OverflowError:  # or the last
            pass
        if window.start is not None:
            asked[window.start] = self._asked(a)
        if window.end is not None:
            asked[window.end] = self._asked(b)
        return asked

    def _rows(self, records: list) -> Iterator[tuple[str, dict | None, Problem | None]]:
        fields = self.settings.fields
        for number, record in enumerate(records, start=1):
            where = f"record {number}"
            if isinstance(record, dict):
                yield where, record, None
            elif not isinstance(record, list):
                yield where, None, Problem(where, "must be one {...} with names and values, or a list of values")
            elif fields is None:
                said = "is a list of values: name them in their order with fields, such as fields: [time, close]"
                yield where, None, Problem(where, said)
            elif len(record) != len(fields):
                yield where, None, Problem(where, f"has {len(record)} values, and fields names {len(fields)}")
            else:
                yield where, dict(zip(fields, record, strict=True)), None

    def _once(self, records: list, key: str | None) -> list:
        """Each record once: two parts of a pull may hold the same one. Raises when they do not agree."""
        seen: dict = {}
        for record in records:
            is_bar = isinstance(record, Bar)
            was = seen.setdefault((record.asset, record.at) if is_bar else record.id, record)
            if was != record:
                what = f"bar of {record.asset} known at {stamp(record.at)}" if is_bar else f"item {record.id}"
                raise self._refused(key, f"it gave the {what} twice, and not the same both times")
        return list(seen.values())

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        """What an answer holds, before the records are looked for in it, and the moment it
        says it was made, where it says one. An adapter for one API reads here what that API
        says beside its records: an error, the time, or which records are not final."""
        return found, None

    def _asked(self, moment: datetime) -> str:
        """A moment as the API takes it. Every moment asked for falls on a whole unit of the
        API's time, as `_parts` makes them, so writing it loses nothing."""
        written = self.settings.window.written
        if written == "iso":
            return stamp(moment)
        return str(micro(moment) // (1_000_000 if written == "seconds" else 1_000))

    def _key(self) -> str | None:
        name = self.settings.key_env
        if name is None:
            return None
        key = os.environ.get(name, "")
        if not key:
            raise DataError(self.name, f"the environment variable {name} is not set: it holds the key of this API")
        if key != key.strip() or any(ord(c) < 32 or ord(c) == 127 for c in key):
            raise DataError(
                self.name,
                f"the environment variable {name} holds a line end, a control character or a space at its end: "
                "a key has none of these",
            )
        if not key.isascii():
            raise DataError(self.name, f"the environment variable {name} holds a character that a request cannot carry")
        return key

    def _refused(self, key: str | None, message: str, problems: list[Problem] | None = None) -> DataError:
        """A refusal that does not show the key, even where the API said it back."""

        cleaned = [Problem(web.clean(p.field, key), web.clean(p.message, key)) for p in problems or []]
        return DataError(self.name, web.clean(message, key), cleaned)

    def _records(self, body: bytes, key: str | None, a: datetime, b: datetime) -> tuple[list, datetime | None]:
        """The list of records in an answer, by the way the settings give, and the moment the
        answer says it was made, where it says one."""
        where = self.settings.records
        if not body.strip():
            raise self._refused(key, "its answer is empty")
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise self._refused(key, "its answer is not UTF-8 text") from None
        if key is not None and len(key) >= _A_KEY:
            # An API may say the key back. It is taken out here, before anything is read or
            # cut to length, so that no part of it reaches a record or a message.
            text = web.clean(text, key)
        try:
            found = json.loads(text, object_pairs_hook=no_name_twice)
        except Twice as twice:
            raise self._refused(key, f"its answer gives {str(twice)!r} twice in one {{...}}") from None
        except RecursionError:
            raise self._refused(key, "its answer is not JSON: it is nested too deeply") from None
        except ValueError as error:
            raise self._refused(key, f"its answer is not JSON ({not_json(error)}): it starts {text[:60]!r}") from None
        found, said_at = self._found(found, key, a, b)
        walked: list[str] = []
        for name in where.split(".") if where else []:
            so_far = ".".join(walked)
            if isinstance(found, list):
                raise self._refused(
                    key, f"what its answer has at {so_far} is a list: records must lead to it by names alone"
                )
            if not isinstance(found, dict) or name not in found:
                has = (
                    f"it has: {', '.join(map(str, found))}"
                    if isinstance(found, dict)
                    else f"there is {_written(found)}"
                )
                raise self._refused(key, f"its answer has no {'.'.join([*walked, name])!r} ({has})")
            found = found[name]
            walked.append(name)
        if not isinstance(found, list):
            if where:
                raise self._refused(
                    key, f"what its answer has at {where} is not a list of records, but {_written(found)}"
                )
            if isinstance(found, dict):
                has = ", ".join(map(str, found))
                raise self._refused(
                    key, f"its answer is not a list of records: say where they are with records (it has: {has})"
                )
            raise self._refused(key, f"its answer is not a list of records, but {_written(found)}")
        return found, said_at
