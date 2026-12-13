"""Milestone 1 of the plan: on a Mac, a Windows PC and a Linux machine, the sample system (two
agents, a tiny model) runs three rounds in backtest. A candidate identical to its parent gets
`no_clear_difference`; a candidate that only trades more often does not win.

It runs as a user would, through the command line: `init --sample learning` makes the
configuration and the tiny model, `rounds` runs each round's job as a process of its own (the
`local` target), and `series` says what they did. CI runs it on all three systems (the
`milestone` jobs, and the `rl` job on Linux). It needs the rl-llm extra and skips without it.
"""

from __future__ import annotations

import json

import pytest
import tiny_llm
import yaml

from milli_agents.cli import main
from milli_agents.config import load_config
from milli_agents.gate import VERDICTS, compare
from milli_agents.market import Market
from milli_agents.rounds import walk_forward
from milli_agents.sources import open_sources
from milli_rl.scoring import Stretch, block_scores, blocks_of, sequential

pytestmark = pytest.mark.portability


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    tiny_llm.need_extra()
    folder = tmp_path_factory.mktemp("learning")
    assert main(["init", "--sample", "learning", str(folder)]) == 0
    return folder


def test_the_sample_runs_three_rounds_in_backtest(sample, capsys):
    capsys.readouterr()
    assert main(["rounds", str(sample / "milli-agents.yaml"), "--device", "cpu"]) == 0
    said = capsys.readouterr().out
    lineage = json.loads((sample / "series" / "trader" / "lineage.json").read_text(encoding="utf-8"))
    rounds = lineage["rounds"]
    assert [r["round"] for r in rounds] == [1, 2, 3]
    assert all(r["status"] == "done" and r["verdict"]["verdict"] in VERDICTS for r in rounds)
    assert lineage["stopped"] == "rounds.max: 3 rounds have run"
    assert [r["times"]["window"][0] for r in rounds[1:]] == [r["times"]["window"][1] for r in rounds[:2]]
    for r in rounds:  # each round's candidate is written, whatever its verdict
        assert (sample / "series" / "trader" / r["candidate"] / "adapter_model.safetensors").is_file()
    assert "round 3: " in said and "stopped: rounds.max" in said
    assert main(["series", str(sample / "series" / "trader")]) == 0
    assert "best so far: " in capsys.readouterr().out


def test_a_candidate_identical_to_its_parent_gets_no_clear_difference(sample, tmp_path):
    # A round whose training cannot move its decisions: one step at a learning rate of 1e-9.
    # Its candidate decides as the base does in every block, so they differ by 0 in each.
    data = yaml.safe_load((sample / "milli-agents.yaml").read_text(encoding="utf-8"))
    data["agents"]["trader"]["model"] = str(sample / "tiny-base")
    data["optimize"]["rounds"]["max"] = 1
    data["optimize"]["slots"]["trader"]["params"].update(steps=1, learning_rate=1e-9)
    (tmp_path / "milli-agents.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["rounds", str(tmp_path / "milli-agents.yaml"), "--device", "cpu"]) == 0
    lineage = json.loads((tmp_path / "series" / "trader" / "lineage.json").read_text(encoding="utf-8"))
    verdict = lineage["rounds"][0]["verdict"]
    assert verdict["verdict"] == "no_clear_difference"
    assert (verdict["mean"], verdict["low"], verdict["high"]) == (0.0, 0.0, 0.0)
    assert lineage["best"] is None


def test_a_candidate_that_only_trades_more_often_does_not_win(sample):
    # On the sample's own data, slot and first window: the parent holds half the worth; the
    # candidate holds the same on average, a quarter and three quarters in turn, and pays for it.
    config = load_config(sample / "milli-agents.yaml")
    slot = config.optimize.slots["trader"]
    market = Market.pull(open_sources(config, sample))
    rounds = config.optimize.rounds
    start, end = walk_forward(market.first("BTC-USD"), slot.env.step, slot.env.horizon, rounds, 1)[0].window
    blocks = blocks_of(start, end, slot.env.step, slot.env.horizon)
    steps = {"n": 0}

    def busy(cases):
        steps["n"] += 1
        return [0.25 if steps["n"] % 2 else 0.75] * len(cases)

    def scored(decide):
        replay = sequential(decide, Stretch(market, "BTC-USD", start, end), slot, len(blocks))
        return block_scores([replay], blocks)

    verdict = compare(scored(lambda cases: [0.5] * len(cases)), scored(busy), slot.smallest_gain)
    assert verdict.verdict != "better" and verdict.mean < 0
