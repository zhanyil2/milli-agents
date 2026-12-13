"""The commands `rounds`, `series` and `init --sample learning` (RL-7a). The rounds' jobs are
answered by the stand-in target of `test_rounds.py`, so these need no training extra."""

from __future__ import annotations

import json

import pytest
from test_rounds import Scripted, configured, gains, same

import milli_agents.rounds as rounds_module
from milli_agents.cli import main

pytestmark = pytest.mark.portability


@pytest.fixture
def scripted(monkeypatch):
    """Every target named in a configuration is a stand-in, which answers as `script` says."""
    made = {}

    def use(script):
        made["target"] = Scripted(script)
        monkeypatch.setattr(rounds_module, "target", lambda name: made["target"])
        return made["target"]

    return use


def test_rounds_says_each_verdict_and_series_tells_the_story(tmp_path, scripted, capsys):
    configured(tmp_path, rounds={"max": 2})
    scripted(lambda k, n: gains(k, n) if k == 1 else same(k, n))
    assert main(["rounds", str(tmp_path / "milli-agents.yaml")]) == 0
    said = capsys.readouterr().out
    assert "round 1: better: gains" in said and "round 2: no_clear_difference" in said
    assert "best so far: round 1, rounds/001/job/out/candidate" in said
    assert (tmp_path / "series" / "trader" / "lineage.json").is_file()  # beside the configuration
    assert main(["series", str(tmp_path / "series" / "trader")]) == 0
    story = capsys.readouterr().out
    assert (
        story.startswith("round 1: scored ") and "from base" in story and "from rounds/001/job/out/candidate" in story
    )
    assert "42 blocks, look 1; smallest gain 0.005, the window could prove" in story
    assert story.rstrip().endswith("stopped: rounds.max: 2 rounds have run")
    assert main(["series", str(tmp_path / "series" / "trader"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["best"]["round"] == 1


def test_a_failed_round_exits_with_one_and_a_folder_without_a_series_with_two(tmp_path, scripted, capsys):
    configured(tmp_path)
    scripted(lambda k, n: None)
    assert main(["rounds", str(tmp_path / "milli-agents.yaml"), "--series", str(tmp_path / "mine")]) == 1
    assert "stopped: round 1 failed: TrainingError: planted" in capsys.readouterr().out
    assert main(["series", str(tmp_path)]) == 2
    assert "holds no series (no lineage.json)" in capsys.readouterr().err


def test_rounds_asks_which_slot_when_there_are_several(tmp_path, capsys):
    import yaml

    configured(tmp_path)
    data = yaml.safe_load((tmp_path / "milli-agents.yaml").read_text(encoding="utf-8"))
    data["agents"]["other"] = {}
    data["optimize"]["slots"]["other"] = {"algo": "sac", "reward": [{"fn": "pnl_net"}]}
    (tmp_path / "milli-agents.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    assert main(["rounds", str(tmp_path / "milli-agents.yaml")]) == 2
    assert "name the slot to train with --slot (trader, other)" in capsys.readouterr().err


def test_the_learning_sample_needs_its_extra_and_writes_nothing_without_it(tmp_path, monkeypatch, capsys):
    import milli_rl.trainers as trainers

    def missing(extra, *modules, what="this trainer"):
        raise trainers.TrainingError(f"{what} needs the {extra} extra (torch is not installed)")

    monkeypatch.setattr(trainers, "need", missing)
    assert main(["init", "--sample", "learning", str(tmp_path)]) == 2
    assert "needs the rl-llm extra (torch is not installed). Nothing was written." in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_the_learning_sample_does_not_write_over_a_model(tmp_path, monkeypatch, capsys):
    import milli_rl.trainers as trainers

    monkeypatch.setattr(trainers, "need", lambda *a, **k: [])
    (tmp_path / "tiny-base").mkdir()
    assert main(["init", "--sample", "learning", str(tmp_path)]) == 2
    assert "already exists:" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["tiny-base"]
