"""Rows of a file that a person or another program wrote: lines of JSON, or CSV.

Each row comes with the number of the line it starts on, so that what is wrong with it can
be said by its line. A line that is not a row comes as a `Problem` in its place.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterator
from typing import Any

from .config import ConfigError, Problem

NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")  # a number as a file writes one
MOST_PROBLEMS = 20  # of one file that are listed; the rest are counted


def refuse(source: Any, problems: list[Problem]) -> None:
    """Raise a `ConfigError` for `source` if there are problems: the first twenty, and how many more."""
    if problems:
        more = len(problems) - MOST_PROBLEMS
        cut = [*problems[:MOST_PROBLEMS], Problem("", f"and {more} more")] if more > 0 else problems
        raise ConfigError(source, cut)


def not_json(error: ValueError) -> str:
    """Why text is not JSON, in words that are about the text."""
    if isinstance(error, json.JSONDecodeError):
        return f"{error.msg} at character {error.pos + 1}"
    if "set_int_max_str_digits" in str(error):  # Python's words for it are about Python
        return "it holds a whole number of more than 4300 digits"
    return str(error)


class Twice(ValueError):
    """A name that one record gives twice."""


def no_name_twice(pairs: list[tuple[str, Any]]) -> dict:
    record = dict(pairs)
    if len(record) < len(pairs):
        seen: set[str] = set()
        for name, _ in pairs:
            if name in seen:
                raise Twice(name)
            seen.add(name)
    return record


def json_rows(text: str) -> Iterator[tuple[int, dict | None, Problem | None]]:
    """The records of a file of JSON lines: for each line that is not empty, its number,
    and either the record or what is wrong with the line."""
    # A line ends at a line feed, at a carriage return, or at the two together. Not
    # `splitlines()`: it also ends one at U+2028, U+2029 and U+0085, which JSON takes inside
    # text as they are. (It takes neither a line feed nor a carriage return there.)
    for number, written in enumerate(re.split(r"\r\n|\r|\n", text), start=1):
        if not written.strip():
            continue
        where = f"line {number}"
        try:
            record = json.loads(written, object_pairs_hook=no_name_twice)
        except Twice as twice:
            yield number, None, Problem(f"{where}: {twice}", "is given twice")
            continue
        except RecursionError:
            yield number, None, Problem(where, "is not valid JSON: it is nested too deeply")
            continue
        except ValueError as error:
            yield number, None, Problem(where, f"is not valid JSON ({not_json(error)})")
            continue
        if not isinstance(record, dict):
            yield number, None, Problem(where, 'must be one {...} with names and values, such as {"at": ...}')
            continue
        yield number, record, None


def csv_rows(text: str, separator: str = ",") -> Iterator[tuple[int, list[str] | None, Problem | None]]:
    """The rows of a CSV file that are not empty: for each, the number of the line it starts
    on (a quoted value may run over several lines) and its values, without the spaces around
    them. Where the file stops being CSV, a problem comes in place of a row, and nothing after it."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    while True:
        number = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as error:
            yield number, None, Problem(f"line {number}", f"is not valid CSV ({error})")
            return
        cells = [cell.strip() for cell in row]
        if any(cells):
            yield number, cells, None
