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
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote, quote_plus, urlencode

from ..config import Problem, _written
from ..journal import micro, stamp, utc
from ..rows import MOST_PROBLEMS
from . import DataError, Source, Terms, adapter, known, web
from .tables import Table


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
        params = {name: str(value) for name, value in s.params.items()}
        if s.window.start is not None:
            # A value known at the start was published a delay before it, and a bar named
            # by its open was opened a bar before that.
            back = table.delay + (table.bar if s.time_is == "open" else timedelta(0))
            try:
                params[s.window.start] = self._asked(first - back, later=False)
            except OverflowError:
                params[s.window.start] = self._asked(first, later=False)
        if s.window.end is not None:
            params[s.window.end] = self._asked(last, later=True)
        key, headers = self._key(), {}
        if key is not None:
            if s.auth == "bearer":
                headers["Authorization"] = f"Bearer {key}"
            elif s.auth == "header":
                headers[s.key_name] = key
            else:
                params[s.key_name] = key
        try:
            body = (self._fetch or web.get)(s.url + (f"?{urlencode(params)}" if params else ""), headers)
        except web.Unanswered as error:
            raise self._refused(key, f"{s.url} {error}") from None
        records = self._records(body, key)

        def rows():
            for number, record in enumerate(records, start=1):
                where = f"record {number}"
                if isinstance(record, dict):
                    yield where, record, None
                elif not isinstance(record, list):
                    yield where, None, Problem(where, "must be one {...} with names and values, or a list of values")
                elif s.fields is None:
                    said = "is a list of values: name them in their order with fields, such as fields: [time, close]"
                    yield where, None, Problem(where, said)
                elif len(record) != len(s.fields):
                    yield where, None, Problem(where, f"has {len(record)} values, and fields names {len(s.fields)}")
                else:
                    yield where, dict(zip(s.fields, record, strict=True)), None

        got, problems = table.read(rows())
        if problems:
            wrong = len({problem.field.split(":")[0] for problem in problems})
            more = len(problems) - MOST_PROBLEMS
            shown = [*problems[:MOST_PROBLEMS], Problem("", f"and {more} more")] if more > 0 else problems
            raise self._refused(key, f"{wrong} of its {len(records)} records cannot be read", shown)
        now = self._now() if self._now is not None else datetime.now(UTC)
        return known(got, first, min(last, now))

    def _asked(self, moment: datetime, later: bool) -> str:
        """A moment as the API takes it. Where it does not fall on a whole unit, the start is
        written no later and the end no earlier, so that nothing in the stretch is left out."""
        written = self.settings.window.written
        if written == "iso":
            return stamp(moment)
        per = 1_000_000 if written == "seconds" else 1_000
        return str(-(-micro(moment) // per) if later else micro(moment) // per)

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

        def clean(text: str) -> str:
            for shown in {key, quote(key, safe=""), quote_plus(key)} if key else ():
                text = text.replace(shown, "***")
            return text

        return DataError(self.name, clean(message), [Problem(p.field, clean(p.message)) for p in problems or []])

    def _records(self, body: bytes, key: str | None) -> list:
        """The list of records in an answer, by the way the settings give."""
        where = self.settings.records
        if not body.strip():
            raise self._refused(key, "its answer is empty")
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise self._refused(key, "its answer is not UTF-8 text") from None
        try:
            found = json.loads(text)
        except RecursionError:
            raise self._refused(key, "its answer is not JSON: it is nested too deeply") from None
        except ValueError as error:
            said = (
                f"{error.msg} at character {error.pos + 1}" if isinstance(error, json.JSONDecodeError) else str(error)
            )
            raise self._refused(key, f"its answer is not JSON ({said}): it starts {text[:60]!r}") from None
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
        return found
