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
import shutil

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
    shutil.copytree(sample / "tiny-base", tmp_path / "tiny-base")  # beside the configuration, as init makes it
    data["agents"]["trader"]["model"] = "tiny-base"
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
    # On the sample's own data and slot, in the week that rose most and the one that fell most:
    # the parent holds half the worth; the candidate holds the same on average, a quarter and
    # three quarters step by step in turn, on one paper account through the week as a round
    # scores it. Its fees are in its blocks' scores, and it is not better. (Whether it loses in
    # a week is chance: a quarter of the sample's 3% moves is more than its fees.)
    from datetime import timedelta

    config = load_config(sample / "milli-agents.yaml")
    slot = config.optimize.slots["trader"]
    market = Market.pull(open_sources(config, sample))
    rounds = config.optimize.rounds
    first = walk_forward(market.first("BTC-USD"), slot.env.step, slot.env.horizon, rounds, 1)[0].window[0]
    week = timedelta(days=7)
    weeks = []
    while first + week + timedelta(hours=3) <= market.last("BTC-USD"):
        weeks.append((first, first + week))
        first += timedelta(days=1)

    def moved(window):
        bars = market.between("BTC-USD", window[0] - timedelta(hours=3), window[1])
        return bars[-1].close / bars[0].close - 1

    falling, rising = min(weeks, key=moved), max(weeks, key=moved)
    assert moved(falling) < 0 < moved(rising)
    for start, end in (falling, rising):
        blocks = blocks_of(start, end, slot.env.step, slot.env.horizon)
        steps = {"n": 0}

        def busy(cases, steps=steps):
            steps["n"] += 1
            return [0.25 if steps["n"] % 2 else 0.75] * len(cases)

        def replayed(decide, start=start, end=end):
            return sequential(decide, Stretch(market, "BTC-USD", start, end), slot, 1)

        half, often = replayed(lambda cases: [0.5] * len(cases)), replayed(busy)
        assert steps["n"] == len(blocks)  # one decision a step: each block a step, as horizon = step
        for replay in (half, often):  # every step's reward, its fees taken, is in a block
            assert sum(block_scores([replay], blocks)) == pytest.approx(replay.accounts[0]["reward"])
        assert often.accounts[0]["fees"] > 10 * half.accounts[0]["fees"] > 0
        assert often.accounts[0]["turnover"] > 0.4 * len(blocks) > half.accounts[0]["turnover"]
        verdict = compare(block_scores([half], blocks), block_scores([often], blocks), slot.smallest_gain)
        assert verdict.verdict != "better", (start, verdict)


def test_a_candidate_of_the_rounds_runs_on_paper_in_the_agent_runtime(sample, capsys):
    # The paper period runs round 1's candidate, an adapter on the tiny base, as the agents run
    # models: its decisions carry the version of the adapter's and the base's files.
    from datetime import timedelta

    from milli_agents.journal import Journal, stamp, utc

    series = sample / "series" / "trader"
    if not (series / "lineage.json").exists():
        assert main(["rounds", str(sample / "milli-agents.yaml"), "--device", "cpu"]) == 0
    lineage = json.loads((series / "lineage.json").read_text(encoding="utf-8"))
    after = stamp(utc(lineage["rounds"][0]["times"]["window"][1]) + timedelta(days=1))
    capsys.readouterr()
    config = str(sample / "milli-agents.yaml")
    assert main(["paper", config, "--candidate", "1", "--as-of", after, "--for", "1d"]) == 0
    assert "paper period of round 1: 1.00 of the 14 days it needs before release" in capsys.readouterr().out
    with Journal(series / "paper" / "round-001-1.sqlite", create=False) as kept:
        versions = {d.version for d in kept.decisions("trader")}
    assert len(versions) == 1 and next(iter(versions)).startswith("weights:sha256:")
