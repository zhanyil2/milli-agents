"""Rows of names and values, read as bars or as items.

A file and an API both hand over such rows. The source's settings say which of its names is
which of ours, how its times are written, and when a value was known to you. What is wrong
with a row is said by the row and by the source's own name for the value.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Any

from ..config import BAR_COLUMNS, ITEM_COLUMNS, Problem, _written, seconds
from ..journal import Refused, canon, from_micro, stamp, utc
from ..rows import NUMBER
from . import Bar, NewsItem

_PER_UNIT = {"seconds": 1_000_000, "milliseconds": 1_000, "microseconds": 1}  # microseconds in one
_FINER = {"seconds": ": is it written in milliseconds?", "milliseconds": ": is it written in microseconds?"}
_COARSER = {"milliseconds": ": is it written in seconds?", "microseconds": ": is it written in milliseconds?"}
_EARLY = 10**14  # microseconds: about three years, within which no time counted finely from 1970 is taken
_FARTHEST = 10**18  # a whole number beyond this is no time in any unit: the year 9999 is 2.5e17 microseconds
_EXPONENT = re.compile(r"[eE]")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_WHOLE = re.compile(r"[+-]?[0-9]+")
_LONGEST_NUMBER = 64  # characters of a time counted from 1970


class Table:
    """How one source's rows are read, from its settings."""

    def __init__(self, settings: Any):
        self.settings = s = settings
        self.bars = s.holds == "bars"
        self.theirs = {ours: s.columns.get(ours, ours) for ours in (BAR_COLUMNS if self.bars else ITEM_COLUMNS)}
        self.bar = timedelta(seconds=seconds(s.bar)) if s.bar else None
        self.delay = timedelta(seconds=seconds(s.delay)) if s.delay else timedelta(0)
        if self.bars:
            self.needed = ["time", "close"] if s.asset is not None else ["asset", "time", "close"]
        else:
            self.needed = ["time"] if s.feed is not None else ["time", "source"]

    def lacking(self, names: list[str]) -> str | None:
        """For rows that all have the same names, as in a CSV file: what those names lack, or None."""
        s = self.settings
        wanted = [self.theirs[ours] for ours in self.needed] + list(s.columns.values())
        missing = [name for name in dict.fromkeys(wanted) if name not in names]
        if not missing:
            return None
        has = ", ".join(name for name in names if name)
        message = f"has {' and '.join(f'no column {name!r}' for name in missing)} (it has: {has})"
        unnamed = [ours for ours in self.needed if ours not in s.columns and ours in missing]
        if unnamed == ["asset"]:
            message += ": say which column it is under columns, or give this source an asset"
        elif unnamed == ["source"]:
            message += ": say which column it is under columns, or give this source a feed"
        elif unnamed:
            example = next((name for name in names if name), "its_name")
            which = "each is" if len(unnamed) > 1 else "it is"
            message += f": say which column {which} under columns, such as columns: {{{unnamed[0]}: {example}}}"
        return message

    def read(self, rows: Iterable[tuple[str, dict | None, Problem | None]]) -> tuple[list, list[Problem]]:
        """The records of `rows`, and everything that is wrong with them. A row comes with
        where it is (`line 5`, `record 5`), or as a problem in its place. A row that says
        again what an earlier one said is left out; one that says otherwise is a problem."""
        records: list = []
        problems: list[Problem] = []
        first: dict[Any, tuple[str, Any]] = {}
        for where, row, problem in rows:
            if problem is not None:
                problems.append(problem)
                continue
            wrong: list[Problem] = []
            record = self._bar(row, where, wrong) if self.bars else self._item(row, where, wrong)
            if record is None:
                problems += wrong
                continue
            key = (record.asset, record.at) if self.bars else record.id
            if key not in first:
                first[key] = (where, record)
                records.append(record)
            elif first[key][1] != record:
                if self.bars:
                    here, what = where, f"bar of {record.asset} known at {stamp(record.at)}"
                else:
                    here, what = f"{where}: {self.theirs['id']}", f"item {record.id}"
                problems.append(Problem(here, f"is a second {what}, and not the same as the one on {first[key][0]}"))
        return records, problems

    # --------------------------------------------------------------- one row

    def _bar(self, row: dict, where: str, wrong: list[Problem]) -> Bar | None:
        s = self.settings
        asset = s.asset if s.asset is not None else self._text(row, "asset", where, wrong, required=True)
        when = self._time(row, where, wrong)
        values = {
            ours: self._number(row, ours, where, wrong, required=ours == "close")
            for ours in ("close", "open", "high", "low", "volume")
        }
        if wrong:
            return None
        try:
            if s.time_is == "open":
                start, closed = when, when + self.bar
            else:
                start, closed = (when - self.bar if self.bar is not None else None), when
            return Bar(asset, closed + self.delay, start=start, **values)
        except OverflowError:
            said = "is the time of a bar that begins before the year 1 or is known after the year 9999"
            wrong.append(self._problem(where, "time", said))
        except Refused as refused:
            ours = "time" if refused.field in ("at", "start") else refused.field
            wrong.append(self._problem(where, ours, refused.message))
        return None

    def _item(self, row: dict, where: str, wrong: list[Problem]) -> NewsItem | None:
        s = self.settings
        when = self._time(row, where, wrong)
        source = s.feed if s.feed is not None else self._text(row, "source", where, wrong, required=True)
        asset = s.asset if s.asset is not None else self._text(row, "asset", where, wrong) or ""
        title = self._text(row, "title", where, wrong) or ""
        body = self._text(row, "text", where, wrong) or ""
        ident = self._cell(row, "id", where, wrong)
        if isinstance(ident, int) and not isinstance(ident, bool):
            ident = str(ident)
        elif ident is not None and not isinstance(ident, str):
            said = repr(ident) if isinstance(ident, float) else _written(ident)
            wrong.append(self._problem(where, "id", f"must be text or a whole number, not {said}"))
        if wrong:
            return None
        if ident is None:  # from what the item says, so that the same rows give the same ids
            said = canon([source, stamp(when), asset, title, body])
            ident = "item-" + hashlib.sha256(said.encode("ascii")).hexdigest()[:24]
        try:
            return NewsItem(ident, when + self.delay, source, asset, title, body, published=when)
        except OverflowError:
            wrong.append(self._problem(where, "time", "is a time that is known after the year 9999"))
        except Refused as refused:
            ours = "time" if refused.field in ("at", "published") else refused.field
            wrong.append(self._problem(where, ours, refused.message))
        return None

    # ------------------------------------------------------------- one value

    def _problem(self, where: str, ours: str, message: str) -> Problem:
        return Problem(f"{where}: {self.theirs[ours]}", message)

    def _cell(self, row: dict, ours: str, where: str, wrong: list[Problem], required: bool = False) -> Any:
        """The row's value for one of our names, or None where it has none."""
        theirs = self.theirs[ours]
        value = row.get(theirs)
        if isinstance(value, str):
            value = value.strip()
        if value is None or value == "":
            if required:
                wrong.append(self._problem(where, ours, "is empty" if theirs in row else "is missing"))
            return None
        return value

    def _text(self, row: dict, ours: str, where: str, wrong: list[Problem], required: bool = False) -> str | None:
        value = self._cell(row, ours, where, wrong, required)
        if value is not None and not isinstance(value, str):
            wrong.append(self._problem(where, ours, f"must be text, not {_written(value)}"))
            return None
        return value

    def _number(self, row: dict, ours: str, where: str, wrong: list[Problem], required: bool = False) -> Any:
        value = self._cell(row, ours, where, wrong, required)
        if isinstance(value, str):
            if not NUMBER.fullmatch(value):
                wrong.append(self._problem(where, ours, f"must be a number, not {value!r}"))
                return None
            if _WHOLE.fullmatch(value):
                # As for a whole number in JSON: beyond 2^53 a double keeps a neighbour of it.
                digits = value.lstrip("+-").lstrip("0")
                if len(digits) > 16 or int(digits or "0") > 2**53:
                    said = "cannot be kept exactly: a whole number may be at most 2^53 either way"
                    wrong.append(self._problem(where, ours, said))
                    return None
            return float(value)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
            wrong.append(self._problem(where, ours, f"must be a number, not {_written(value)}"))
            return None
        return value

    def _time(self, row: dict, where: str, wrong: list[Problem]) -> datetime | None:
        value = self._cell(row, "time", where, wrong, required=True)
        if value is None:
            return None
        said = self._written_time(value) if self.settings.times == "iso" else self._counted_time(value)
        if isinstance(said, str):
            wrong.append(self._problem(where, "time", said))
            return None
        return said

    def _written_time(self, value: Any) -> datetime | str:
        """The moment that `value` writes, or why it writes none."""
        if not isinstance(value, str):
            return f"must be text such as 2026-01-05T04:00:00Z, not {_written(value)}"
        if _DAY.fullmatch(value):
            # A day is not a moment. A bar may open with its day; anything else that is read
            # as the day's first moment would be known before it happened.
            if not self.bars:
                return "is a day without a time: write when the item was known, such as 2026-01-05T21:30:00Z"
            if self.settings.time_is != "open":
                return (
                    "is a day without a time, and with time_is: close the bar would be known when its day began: "
                    "write the time of the close, or say time_is: open with bar: 1d"
                )
        try:
            return utc(value)
        except ValueError as error:
            if not str(error).startswith("has no time zone"):
                return str(error)
            zone = self.settings.zone
            if zone is None:
                return f"{error}, or give this source a zone"
        try:
            return utc((value if len(value) > 10 else f"{value}T00:00:00") + zone)
        except ValueError as error:
            return str(error)

    def _counted_time(self, value: Any) -> datetime | str:
        """The moment that is `value` seconds, milliseconds or microseconds after 1970, or why it is none."""
        times = self.settings.times
        too_far = f"is too far from 1970 to be {times}{_FINER.get(times, '')}"
        not_one = f"must be a number of {times} since 1970, not "
        if isinstance(value, str):
            if len(value) > _LONGEST_NUMBER or not NUMBER.fullmatch(value):
                return not_one + repr(value[:_LONGEST_NUMBER])
            if _EXPONENT.search(value):
                # 1.76757e+12 is what a program writes once it has dropped the digits that say when.
                return "is written with an exponent, which keeps only its first digits: write the number out"
            count = Fraction(value)
        elif isinstance(value, bool) or not isinstance(value, int | float):
            return not_one + _written(value)
        elif isinstance(value, int):
            if abs(value) > _FARTHEST:
                return too_far
            count = Fraction(value)
        elif not math.isfinite(value):
            return not_one + ("NaN" if value != value else "Infinity")
        else:
            count = Fraction(repr(value))
        count *= _PER_UNIT[times]
        if count.denominator != 1:
            return "has more digits than a microsecond"
        if times in _COARSER and abs(count.numerator) < _EARLY:
            return f"is within three years of 1970 as {times}{_COARSER[times]}"
        try:
            return from_micro(count.numerator)
        except OverflowError:
            return too_far
