"""The command line: check, show, init, and what it prints when things are wrong."""

from __future__ import annotations

import json
import os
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
        "then_every": "7d",
        "stop_after_no_gain": 2,
    }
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


def test_text_the_console_cannot_show_does_not_crash_the_program(sample):
    """A purpose in another script, printed to a console with a narrow encoding
    (a redirected Windows console, for one), must not end in a traceback."""
    text = sample.read_text(encoding="utf-8").replace("Swing trading of BTC and ETH", "BTC 交易 é")
    sample.write_text(text, encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    env.pop("PYTHONUTF8", None)
    done = subprocess.run(
        [sys.executable, "-m", "milli_agents", "show", str(sample)],
        capture_output=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert b"Traceback" not in done.stderr
    assert b"purpose" in done.stdout
