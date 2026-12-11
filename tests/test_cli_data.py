"""`milli-agents data`: what the sources of a configuration give, and under which terms."""

from __future__ import annotations

import errno
import io
import subprocess
import sys
from pathlib import Path

import pytest

from milli_agents.cli import main

pytestmark = pytest.mark.portability

# The same on Linux, macOS and Windows: CI runs this file on all three.
SAMPLE_DIGEST = "sha256:078df1b18c97ff89b294eba7c6fcc7c7c46436ce6ac2d58c01a6c464d8fef85b"
FILE_DIGEST = "sha256:2ab270961853cacec334f51f2b601087ad30f07e52eac1baf001891e728f209e"

SYSTEM = 'purpose: "a test"\nagents: {a: {model: m}}\n'
ROWS = ["time,open,high,low,close,volume"] + [
    f"2026-01-05T{hour:02d}:00:00Z,{100 + hour},{102 + hour},{99 + hour},{101 + hour},{10 + hour}" for hour in range(24)
]


def configured(tmp_path, data: str):
    path = tmp_path / "milli-agents.yaml"
    path.write_text(f"{SYSTEM}data:\n  mine: {data}\n" if data else SYSTEM, encoding="utf-8")
    return str(path)


def test_the_sample_runs_on_made_up_data(capsys):
    assert main(["data"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[:2] == ["Data of the sample configuration.", "  market (synthetic)"]
    assert "    terms: No one's data. " in out and "It is not market data" in out
    assert "    bars: 1440, known from 2026-01-05T01:00:00Z to 2026-02-04T00:00:00Z" in out
    assert "    items: 240, known from " in out
    assert f"    digest: {SAMPLE_DIGEST}" in out


def test_the_sample_that_init_writes_gives_the_same(tmp_path, capsys):
    assert main(["init", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["data", str(tmp_path / "milli-agents.yaml")]) == 0
    out = capsys.readouterr().out
    assert f"digest: {SAMPLE_DIGEST}" in out and out.startswith(f"Data of {tmp_path / 'milli-agents.yaml'}.")


def test_a_stretch_of_time_narrows_what_is_given(capsys):
    assert main(["data", "--start", "2026-01-05T01:00:00Z", "--end", "2026-01-05T03:00:00+00:00"]) == 0
    out = capsys.readouterr().out
    assert "    bars: 6, known from 2026-01-05T01:00:00Z to 2026-01-05T03:00:00Z" in out
    assert SAMPLE_DIGEST not in out
    assert main(["data", "--end", "2025-01-01T00:00:00Z"]) == 0
    assert "    bars: 0\n    items: 0\n" in capsys.readouterr().out


@pytest.mark.parametrize("ending, mark", [("\n", b""), ("\r\n", b"\xef\xbb\xbf"), ("\r", b"")])
def test_the_sample_runs_on_a_supplied_file_however_its_lines_end(tmp_path, capsys, ending, mark):
    (tmp_path / "bars.csv").write_bytes(mark + ending.join(ROWS).encode("utf-8") + ending.encode("utf-8"))
    config = configured(tmp_path, "{adapter: file, path: bars.csv, asset: AAA, time_is: open, bar: 1h}")
    assert main(["data", config]) == 0
    out = capsys.readouterr().out
    assert "  mine (file)" in out and "    terms: Your own data. " in out
    assert "    bars: 24, known from 2026-01-05T01:00:00Z to 2026-01-06T00:00:00Z" in out
    assert "    items: 0" in out
    assert f"    digest: {FILE_DIGEST}" in out


def test_a_file_that_is_not_there_is_refused_by_its_name(tmp_path, capsys):
    config = configured(tmp_path, "{adapter: file, path: missing.csv, asset: AAA, time_is: close}")
    assert main(["data", config]) == 2
    said = capsys.readouterr()
    assert "missing.csv" in said.err and "Traceback" not in said.err and said.out == ""


def test_a_wrong_row_of_a_file_is_refused_by_its_line(tmp_path, capsys):
    (tmp_path / "bars.csv").write_text("\n".join([*ROWS[:3], ROWS[3].replace("103", "abc")]), encoding="utf-8")
    config = configured(tmp_path, "{adapter: file, path: bars.csv, asset: AAA, time_is: open, bar: 1h}")
    assert main(["data", config]) == 2
    err = capsys.readouterr().err
    assert "bars.csv" in err and "line 4: close: must be a number, not 'abc'" in err


def test_an_api_is_not_asked_without_a_stretch_of_time(tmp_path, capsys):
    config = configured(tmp_path, "{adapter: api, url: 'https://data.example.com/bars', asset: AAA, time_is: close}")
    assert main(["data", config]) == 2
    assert capsys.readouterr().err == "data.mine: needs a start and an end: an API is asked for a stretch of time\n"


def test_a_configuration_without_data_says_so(tmp_path, capsys):
    config = configured(tmp_path, "")
    assert main(["data", config]) == 0
    assert capsys.readouterr().out == f"{config} names no data: it has no data section.\n"


@pytest.mark.parametrize("flag", ["--start", "--end"])
@pytest.mark.parametrize(
    "time, says",
    [
        ("soon", "is not a time: write it like 2026-01-05T04:00:00Z"),
        ("2026-01-05T00:00:00", "has no time zone: end it with Z, or with an offset such as +00:00"),
        ("2026-01-05", "has no time zone: end it with Z, or with an offset such as +00:00"),
    ],
)
def test_a_stretch_that_is_not_a_time_with_its_zone_is_refused(capsys, flag, time, says):
    with pytest.raises(SystemExit) as stopped:
        main(["data", flag, time])
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(f"milli-agents data: error: argument {flag}: {time!r} {says}\n")


def test_an_end_before_the_start_is_refused_and_not_answered_with_nothing(capsys):
    assert main(["data", "--start", "2026-01-06T00:00:00Z", "--end", "2026-01-05T00:00:00+00:00"]) == 2
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == "milli-agents data: --end, 2026-01-05T00:00:00Z, is before --start, 2026-01-06T00:00:00Z\n"
    assert main(["data", "--start", "2026-01-05T01:00:00Z", "--end", "2026-01-05T01:00:00Z"]) == 0  # one moment
    assert "    bars: 2, known from 2026-01-05T01:00:00Z to 2026-01-05T01:00:00Z" in capsys.readouterr().out


class Unwritable(io.TextIOBase):
    """An output that takes nothing."""

    def __init__(self, error: OSError):
        self.error = error

    def write(self, text: str) -> int:
        raise self.error


@pytest.mark.parametrize(
    "error, says",
    [
        (OSError(errno.ENOSPC, "No space left on device"), "its output could not be written (No space left on device)"),
        (OSError(), "its output could not be written (OSError)"),
        (BrokenPipeError(errno.EPIPE, "Broken pipe"), ""),  # the reader has gone: there is no one to tell
    ],
)
def test_output_that_cannot_be_written_ends_the_command_in_words(monkeypatch, capsys, error, says):
    monkeypatch.setattr(sys, "stdout", Unwritable(error))
    assert main(["data"]) == 1
    assert capsys.readouterr().err == (f"milli-agents: {says}\n" if says else "")


def test_a_file_that_cannot_be_opened_is_not_taken_for_output_that_cannot_be_written(monkeypatch, tmp_path):
    def run(args):
        raise PermissionError(errno.EACCES, "Permission denied", str(tmp_path / "locked"))

    monkeypatch.setattr("milli_agents.cli._data", run)
    with pytest.raises(PermissionError):
        main(["data"])


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full, which Linux has")
def test_a_full_disk_is_said_by_the_command_itself():
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [sys.executable, "-m", "milli_agents", "data"], stdout=full, stderr=subprocess.PIPE, text=True, check=False
        )
    assert done.returncode == 1
    assert done.stderr == "milli-agents: its output could not be written (No space left on device)\n"


def test_a_reader_that_has_gone_ends_the_command_without_a_traceback():
    asked = subprocess.Popen(
        [sys.executable, "-m", "milli_agents", "data"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    asked.stdout.close()  # before the command has written anything: as `| head -0` does
    said = asked.stderr.read().decode("utf-8", "replace")
    asked.stderr.close()
    assert asked.wait() == 1 and "Traceback" not in said and "Exception ignored" not in said, said
