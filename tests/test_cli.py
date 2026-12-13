"""The command line: check, show, init, and what it prints when things are wrong."""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys

import pytest
import yaml

from milli_agents import __version__
from milli_agents.cli import main
from milli_agents.config import load_config

pytestmark = pytest.mark.portability


@pytest.fixture
def sample(tmp_path, capsys):
    assert main(["init", str(tmp_path)]) == 0
    capsys.readouterr()
    return tmp_path / "milli-agents.yaml"


def test_init_writes_a_sample_that_passes_check(sample, capsys):
    assert (sample.parent / "my_rl" / "policy.py").is_file()
    assert main(["check", str(sample)]) == 0
    out = capsys.readouterr().out
    assert "is valid" in out
    assert "trader (all_answers on milli)" in out and "sizing (custom on local)" in out
    assert "$15" in out and "$120" in out


def test_init_never_overwrites(sample, capsys):
    sample.write_text("purpose: mine\n", encoding="utf-8")
    assert main(["init", str(sample.parent)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert sample.read_text(encoding="utf-8") == "purpose: mine\n"


def test_init_writes_nothing_when_one_of_its_files_exists(tmp_path, capsys):
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("# mine\n", encoding="utf-8")
    assert main(["init", str(tmp_path)]) == 2
    assert not (tmp_path / "milli-agents.yaml").exists()


def test_check_names_the_field_and_exits_2(sample, capsys):
    sample.write_text(sample.read_text(encoding="utf-8").replace("mode: paper", "mode: papr"), encoding="utf-8")
    assert main(["check", str(sample)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "mode:" in captured.err and "Traceback" not in captured.err


def test_check_of_a_missing_file_exits_2(tmp_path, capsys):
    assert main(["check", str(tmp_path / "nowhere.yaml")]) == 2
    assert "not found" in capsys.readouterr().err


def test_show_prints_every_default_and_its_output_is_a_configuration(sample, capsys):
    assert main(["show", str(sample)]) == 0
    shown = capsys.readouterr().out
    data = yaml.safe_load(shown)
    assert data["optimize"]["rounds"] == {
        "max": 12,
        "history": "walk_forward",
        "first": "14d",
        "window": "7d",
        "validation": 0.2,
        "then_every": "7d",
        "stop_after_no_gain": 2,
    }
    assert data["optimize"]["gate"] == {"looks": 10, "resamples": 10000, "disagreement": 0.08}
    assert data["optimize"]["slots"]["sentiment"]["algo"] == "all_answers"
    assert data["optimize"]["slots"]["sentiment"]["params"]["states_per_step"] == 64
    again = sample.parent / "shown.yaml"
    again.write_text(shown, encoding="utf-8")
    assert load_config(again) == load_config(sample)


def test_show_as_json(sample, capsys):
    assert main(["show", "--json", str(sample)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "paper"


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert __version__ in capsys.readouterr().out


PURPOSE = "BTC \u4ea4\u6613 caf\u00e9"


def in_another_script(tmp_path):
    file = tmp_path / "c.yaml"
    file.write_text(f'purpose: "{PURPOSE}"\nagents:\n  trader: {{model: m}}\n', encoding="utf-8")
    assert load_config(file).purpose == PURPOSE
    return file


def run(args: list[str], encoding: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": encoding}
    env.pop("PYTHONUTF8", None)
    return subprocess.run([sys.executable, "-m", "milli_agents", *args], capture_output=True, env=env, check=False)


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "utf-8"])
def test_show_sent_to_a_file_is_the_same_configuration_whatever_the_console_encoding(tmp_path, encoding):
    """`show a.yaml > b.yaml` through a console with a narrow encoding (a redirected
    Windows console, for one) must still give a file that loads to the same thing."""
    file = in_another_script(tmp_path)
    done = run(["show", str(file)], encoding)
    assert done.returncode == 0, done.stderr
    # Not even when this console could show the characters: whatever reads the pipe may decode it another way.
    assert done.stdout.isascii()
    copy = tmp_path / "copy.yaml"
    copy.write_bytes(done.stdout)
    assert load_config(copy) == load_config(file)

    as_json = run(["show", "--json", str(file)], encoding)
    assert as_json.returncode == 0, as_json.stderr
    assert json.loads(as_json.stdout.decode(encoding))["purpose"] == PURPOSE


class Screen(io.TextIOWrapper):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("encoding", ["utf-8", "ascii", "cp1252"])
def test_show_on_a_screen_is_the_configuration_and_as_written_when_the_screen_can_show_it(
    tmp_path, monkeypatch, encoding
):
    file = in_another_script(tmp_path)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", Screen(raw, encoding=encoding))
    assert main(["show", str(file)]) == 0
    sys.stdout.flush()
    assert yaml.safe_load(raw.getvalue().decode(encoding))["purpose"] == PURPOSE
    assert (PURPOSE.encode("utf-8") in raw.getvalue()) == (encoding == "utf-8")


def test_show_on_a_screen_that_is_not_utf8_prints_what_it_can_show_as_written(tmp_path, monkeypatch):
    file = tmp_path / "c.yaml"
    file.write_text('purpose: "caf\u00e9"\nagents:\n  trader: {model: m}\n', encoding="utf-8")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", Screen(raw, encoding="cp1252"))
    assert main(["show", str(file)]) == 0
    sys.stdout.flush()
    assert "purpose: caf\u00e9".encode("cp1252") in raw.getvalue()


def test_a_path_the_console_cannot_show_is_escaped_not_a_crash(tmp_path, monkeypatch):
    folder = tmp_path / "caf\u00e9"
    folder.mkdir()
    file = folder / "c.yaml"
    file.write_text("purpose: research\nagents:\n  trader: {model: m}\n", encoding="utf-8")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    assert main(["check", str(file)]) == 0
    sys.stdout.flush()
    assert b"caf\\xe9" in raw.getvalue() and b"is valid" in raw.getvalue()


def test_init_with_something_in_the_way_writes_nothing(tmp_path, capsys):
    (tmp_path / "my_rl").write_text("a file where the folder would go", encoding="utf-8")
    assert main(["init", str(tmp_path)]) == 2
    assert "Nothing was written" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["my_rl"]


def test_init_into_a_place_that_cannot_be_a_folder_is_refused_not_a_crash(tmp_path, capsys):
    (tmp_path / "afile").write_text("", encoding="utf-8")
    assert main(["init", str(tmp_path / "afile" / "sub")]) == 2
    assert "Nothing was written" in capsys.readouterr().err


def test_init_that_fails_half_way_takes_back_what_it_wrote(tmp_path, monkeypatch, capsys):
    real = pathlib.Path.write_text

    def fails_half_way_through_the_second_file(self, *args, **kwargs):
        if self.name == "policy.py":
            real(self, "half of it", encoding="utf-8")
            raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", fails_half_way_through_the_second_file)
    assert main(["init", str(tmp_path / "new")]) == 2
    assert "No space left" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_init_counts_a_link_that_leads_nowhere_as_already_there(tmp_path, capsys):
    outside, system = tmp_path / "outside", tmp_path / "system"
    outside.mkdir()
    system.mkdir()
    try:
        (system / "milli-agents.yaml").symlink_to(outside / "real.yaml")
    except (OSError, NotImplementedError):
        pytest.skip("this system does not let the test make a link")
    assert main(["init", str(system)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert list(outside.iterdir()) == []  # nothing was written through the link
    assert [p.name for p in system.iterdir()] == ["milli-agents.yaml"] and (system / "milli-agents.yaml").is_symlink()


def test_init_writes_the_same_line_endings_on_every_system(sample):
    assert b"\r" not in sample.read_bytes()
    assert b"\r" not in (sample.parent / "my_rl" / "policy.py").read_bytes()
