"""Your own files as a source of data: a CSV file with a line of column names, or one JSON
record a line.

The file is read where it is and as it is. Its settings say which column is which, how its
times are written, and whether the time of a bar is its open or its close: a bar stamped
by its opening time is known only one bar later, and nothing here guesses which it is.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..config import Problem, data_path, file_text
from ..rows import csv_rows, json_rows, refuse
from . import Source, Terms, adapter, known
from .tables import Table


@adapter("file")
class File(Source):
    at_hand = True
    terms = Terms(
        of="you",
        relies_on=(
            "The file is yours, or you have the right to use it to test and to train your own models. "
            "This package cannot check that. It reads the file where it is, on your machine."
        ),
    )

    _records: list | None = None

    def bars(self, start: Any = None, end: Any = None) -> list:
        return known(self._read(), start, end) if self.settings.holds == "bars" else []

    def items(self, start: Any = None, end: Any = None) -> list:
        return known(self._read(), start, end) if self.settings.holds == "items" else []

    @property
    def path(self) -> Path:
        return data_path(self.folder if self.folder is not None else Path(), self.settings.path)

    def _read(self) -> list:
        """The file's records. Raises `ConfigError`, which names the file, the line and the
        column of everything that is wrong in it."""
        if self._records is None:
            path, table = self.path, Table(self.settings)
            text = file_text(path)
            # By the end of its name, as the settings check it: `.csv` alone is a name that ends in .csv.
            rows = self._csv(path, text, table) if path.name.lower().endswith(".csv") else self._json(text)
            records, problems = table.read(rows)
            refuse(path, problems)
            self._records = records
        return self._records

    @staticmethod
    def _json(text: str) -> Iterator[tuple[str, dict | None, Problem | None]]:
        for number, record, problem in json_rows(text):
            yield f"line {number}", record, problem

    def _csv(self, path: Path, text: str, table: Table) -> Iterator[tuple[str, dict | None, Problem | None]]:
        names = self.settings.header
        if names is not None:
            lacking = table.lacking(names)
            if lacking:
                refuse(path, [Problem("", f"the header given for it {lacking}")])
        elif not text.strip():
            refuse(path, [Problem("", "the file is empty: a CSV file starts with a line that names its columns")])
        for number, cells, problem in csv_rows(text, self.settings.separator):
            where = f"line {number}"
            if problem is not None:
                yield where, None, problem
            elif names is None:  # the first line names the columns
                names = cells
                twice = next((name for name in names if name and names.count(name) > 1), None)
                lacking = f"names the column {twice!r} twice" if twice else table.lacking(names)
                if lacking:
                    refuse(path, [Problem(where, lacking)])
            elif len(cells) < len(names) or any(cells[len(names) :]):
                yield where, None, Problem(where, f"has {len(cells)} values, and there are {len(names)} columns")
            else:
                yield where, {name: cell for name, cell in zip(names, cells, strict=False) if name}, None
