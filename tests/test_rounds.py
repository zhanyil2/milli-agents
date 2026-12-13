"""Rounds on history (RL-7a): walk-forward times, the stop rules, the series folder and lineage.

A stand-in compute target answers each job with block scores the test chooses, so these tests
need no model and no training extra; `test_job.py` and the Milestone 1 test run real jobs."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
import yaml

from milli_agents.config import Rounds, load_config
from milli_agents.journal import utc
from milli_agents.market import Market
from milli_agents.rounds import RoundsError, describe, positions_of, run, walk_forward
from milli_agents.targets import Job

pytestmark = pytest.mark.portability

S = utc("2026-01-05T00:00:00Z")
H = timedelta(hours=1)


def configured(
    tmp_path: Path, slot: dict | None = None, agent: dict | None = None, others: dict | None = None, **optimize
) -> tuple:
    """A trader trained by ppo on 60 days of made-up hourly prices, written and loaded."""
    data = {
        "purpose": "Testing rounds",
        "agents": {"trader": {"role": "trader", **(agent or {})}, **(others or {})},
        "data": {"market": {"adapter": "synthetic", "seed": 3, "bars": 1440, "assets": {"BTC-USD": 95000}}},
        "optimize": {
            "target": "local",
            "slots": {
                "trader": {
                    "algo": "ppo",
                    "reward": [{"fn": "pnl_net"}],
                    "env": {"step": "1h", "horizon": "4h", "fees_bps": 5, "slippage_bps": 2},
                    "smallest_gain": 0.005,
                    **(slot or {}),
                }
            },
            **optimize,
        },
    }
    path = tmp_path / "milli-agents.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path), tmp_path


class Scripted:
    """A compute target that runs no job: it answers each with the parent's and the candidate's
    block scores from `script` (a function of the round and the number of blocks), or fails."""

    name = "scripted"

    def __init__(self, script):
        self.script = script
        self.jobs: list[dict] = []

    def submit(self, folder: Path) -> Job:
        spec = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        self.jobs.append(spec)
        out = folder / "out"
        out.mkdir()
        said = self.script(spec["seed"], len(spec["blocks"]))
        if said is None:
            (out / "failed.json").write_text(json.dumps({"error": "TrainingError: planted"}), encoding="utf-8")
            return Job(folder, self.name, stopped=True)
        parent, candidate = said
        (out / "candidate").mkdir()
        (out / "candidate" / "weights.txt").write_text(f"round {spec['seed']}", encoding="utf-8")
        blocks = {"format": "milli-agents blocks, version 1", "kind": "sequential", "blocks": spec["blocks"]}
        blocks.update(parent=parent, candidate=candidate)
        (out / "blocks.json").write_text(json.dumps(blocks), encoding="utf-8")
        return Job(folder, self.name)

    def wait(self, job: Job, timeout=None) -> str:
        return self.status(job)

    def status(self, job: Job) -> str:
        return "failed" if job.stopped else "done"

    def logs(self, job: Job) -> str:
        return ""

    def stop(self, job: Job) -> None:
        pass

    def fetch(self, job: Job) -> Path:
        return job.folder / "out"


def wobble(n: int) -> list[float]:
    return [0.01 * ((i * 7) % 5 - 2) for i in range(n)]


def same(k, n):
    return wobble(n), wobble(n)


def gains(k, n):
    return wobble(n), [w + 0.02 + 0.001 * (i % 3) for i, w in enumerate(wobble(n))]


# --------------------------------------------------------------------------- times


def test_rounds_walk_forward_with_a_gap_before_validation_and_before_the_window():
    rounds = Rounds(first="14d", window="7d", validation=0.2)
    one, two, three = walk_forward(S, "1h", "4h", rounds, 3)
    # Round 1: 336 steps less two gaps of 4 = 328; 65 validate, 263 train.
    assert one.train == (S, S + 263 * H) and one.validation == (S + 267 * H, S + 332 * H)
    assert one.earlier is None and one.window == (S + 336 * H, S + 504 * H)
    # Round 2 learns from round 1's window (160 steps: 32 validate), and replays all before it.
    assert two.train == (S + 336 * H, S + 464 * H) and two.validation == (S + 468 * H, S + 500 * H)
    assert two.earlier == (S, S + 336 * H) and two.window == (S + 504 * H, S + 672 * H)
    assert three.train[0] == two.window[0] and three.window[0] == two.window[1]
    for t in (one, two, three):
        assert t.train[1] + 4 * H <= t.validation[0] and t.validation[1] + 4 * H <= t.window[0]


def test_rounds_start_at_a_whole_step_and_refuse_too_little_time():
    rounds = Rounds(first="14d", window="7d")
    assert walk_forward(S + 30 * timedelta(minutes=1), "1h", "4h", rounds, 1)[0].train[0] == S + H
    # A horizon of 90 minutes is two whole steps of gap.
    t = walk_forward(S, "1h", "90m", rounds, 1)[0]
    assert t.validation[0] - t.train[1] == 2 * H
    with pytest.raises(RoundsError, match="Make rounds.first longer"):
        walk_forward(S, "1h", "4h", Rounds(first="9h", window="7d"), 1)
    with pytest.raises(RoundsError, match="Make rounds.window longer"):
        walk_forward(S, "1h", "4h", Rounds(first="14d", window="9h"), 2)


def test_a_trader_learns_from_every_position_and_an_analyst_from_none():
    assert positions_of("trader") == (-1.0, 0.0, 1.0)
    assert positions_of("analyst") == (0.0,)


# ------------------------------------------------------------------------ the series


def test_three_rounds_run_and_a_better_candidate_becomes_the_parent(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 3, "first": "14d", "window": "7d"})
    told: list[str] = []
    compute = Scripted(lambda k, n: gains(k, n) if k == 1 else same(k, n))
    series = run(config, folder, tmp_path / "series", "trader", compute=compute, told=told.append)
    assert [r["verdict"]["verdict"] for r in series.rounds] == ["better", "no_clear_difference", "no_clear_difference"]
    assert series.best["round"] == 1 and series.best["path"] == "rounds/001/job/out/candidate"
    assert series.stopped.startswith("rounds.max")
    assert compute.jobs[0]["parent"] is None
    assert compute.jobs[1]["parent"].replace("\\", "/").endswith("rounds/001/job/out/candidate")
    assert compute.jobs[2]["parent"] == compute.jobs[1]["parent"]
    assert series.rounds[1]["parent"] == "rounds/001/job/out/candidate"
    assert any("round 1: better" in line for line in told)
    lineage = json.loads((tmp_path / "series" / "lineage.json").read_text(encoding="utf-8"))
    assert lineage["best"]["round"] == 1 and lineage["stopped"] == series.stopped
    assert all(r["verdict"]["look"] == 1 for r in lineage["rounds"])  # each round has a window of its own


def test_the_job_sees_nothing_after_its_window_and_its_rewards(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    compute = Scripted(same)
    run(config, folder, tmp_path / "series", "trader", compute=compute)
    job = tmp_path / "series" / "rounds" / "001" / "job"
    spec = json.loads((job / "job.json").read_text(encoding="utf-8"))
    market = Market.read(job / "market.jsonl")
    assert market.digest() == spec["market_digest"]
    assert market.last("BTC-USD") == utc(spec["parts"]["scoring"][1]) + 4 * H
    assert spec["positions"] == [-1.0, 0.0, 1.0] and spec["agent"] == "trader" and spec["role"] == "trader"
    assert len(spec["blocks"]) == 42  # 168 steps of a 7-day window, in blocks of 4


def test_two_rounds_without_a_gain_stop_the_series(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 6})
    series = run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    assert len(series.rounds) == 2 and series.best is None
    assert series.stopped.startswith("stop_after_no_gain: 2 rounds in a row")


def test_the_series_stops_where_the_data_ends(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 12, "stop_after_no_gain": 12})
    series = run(config, folder, tmp_path / "series", "trader", compute=Scripted(gains))
    # 60 days: 14 for the first round, then 6 windows of 7 days; the 7th would end past the data.
    assert len(series.rounds) == 6
    assert series.stopped.startswith("the data ends at")


def test_a_window_that_cannot_prove_the_smallest_gain_asks_for_more_data(tmp_path):
    config, folder = configured(tmp_path, slot={"smallest_gain": 1e-6})
    compute = Scripted(gains)
    series = run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert series.rounds == [] and compute.jobs == []  # nothing trained
    assert series.stopped.startswith("collect more data first: round 1's window of 42 blocks can prove")


def test_a_failed_job_stops_the_series_and_says_why(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 3})
    series = run(config, folder, tmp_path / "series", "trader", compute=Scripted(lambda k, n: None))
    assert len(series.rounds) == 1 and series.rounds[0]["status"] == "failed"
    assert series.stopped == "round 1 failed: TrainingError: planted"


def test_running_the_series_again_continues_after_its_last_round(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(gains))
    config, folder = configured(tmp_path, rounds={"max": 3})
    compute = Scripted(same)
    series = run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert [r["round"] for r in series.rounds] == [1, 2, 3]
    assert [j["seed"] for j in compute.jobs] == [2, 3]  # rounds 2 and 3 only
    assert series.best["round"] == 1


def test_a_window_whose_looks_are_used_is_not_trained_on(tmp_path):
    # Trying again in a new series does not start the count again: the looks are the
    # configuration's, beside its series, whichever series takes them.
    config, folder = configured(tmp_path, rounds={"max": 1}, gate={"looks": 2})
    for name in ("first", "second"):
        series = run(config, folder, tmp_path / "series" / name, "trader", compute=Scripted(same))
        assert series.rounds[0]["verdict"]["look"] == (1 if name == "first" else 2)
    compute = Scripted(gains)
    series = run(config, folder, tmp_path / "series" / "third", "trader", compute=compute)
    assert compute.jobs == [] and series.stopped == "round 1's window has used its 2 looks"
    used = json.loads((tmp_path / "series" / "looks.json").read_text(encoding="utf-8"))["used"]
    assert list(used.values()) == [2]


def test_a_relative_series_folder_gives_each_job_its_parent_by_a_whole_path(tmp_path, monkeypatch):
    # A job runs in its own folder: a parent's path relative to where rounds was run would not
    # be found there.
    config, _ = configured(tmp_path, rounds={"max": 2})
    monkeypatch.chdir(tmp_path)
    compute = Scripted(lambda k, n: gains(k, n) if k == 1 else same(k, n))
    series = run(config, Path("."), Path("series"), "trader", compute=compute)
    assert [r["status"] for r in series.rounds] == ["done", "done"]
    parent = Path(compute.jobs[1]["parent"])
    assert parent.is_absolute() and (parent / "weights.txt").is_file()


def test_a_failed_round_is_run_again_and_kept_on_record(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 2})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(lambda k, n: None))
    compute = Scripted(same)
    series = run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert [j["seed"] for j in compute.jobs] == [1, 2]  # round 1 again, then round 2
    assert [(r["round"], r["status"]) for r in series.rounds] == [(1, "done"), (2, "done")]
    lineage = json.loads((tmp_path / "series" / "lineage.json").read_text(encoding="utf-8"))
    assert [(r["round"], r["error"], r["kept"]) for r in lineage["failed"]] == [
        (1, "TrainingError: planted", "rounds/001/failed-1")
    ]
    kept = tmp_path / "series" / "rounds" / "001" / "failed-1" / "out" / "failed.json"
    assert json.loads(kept.read_text(encoding="utf-8"))["error"] == "TrainingError: planted"
    assert "round 1 failed once and was run again: TrainingError: planted (its job is in rounds/001/failed-1)" in (
        describe(tmp_path / "series")
    )


def test_a_failed_round_set_aside_is_recorded_even_when_the_rerun_is_refused(tmp_path):
    # Round 2 fails; a rerun with another window is refused, but round 2's job folder, set
    # aside as it began, is on record already.
    config, folder = configured(tmp_path, rounds={"max": 2})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(lambda k, n: same(k, n) if k == 1 else None))
    other, _ = configured(tmp_path, rounds={"max": 2, "window": "3d"})
    with pytest.raises(RoundsError, match="round 1 of the series ran on other times"):
        run(other, folder, tmp_path / "series", "trader", compute=Scripted(same))
    lineage = json.loads((tmp_path / "series" / "lineage.json").read_text(encoding="utf-8"))
    assert [r["round"] for r in lineage["rounds"]] == [1]
    assert [(r["round"], r["kept"]) for r in lineage["failed"]] == [(2, "rounds/002/failed-1")]
    assert (tmp_path / "series" / "rounds" / "002" / "failed-1" / "out" / "failed.json").is_file()


def test_a_series_continued_on_other_times_or_other_data_is_refused(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, rounds={"max": 2, "window": "3d"})
    with pytest.raises(RoundsError, match="round 1 of the series ran on other times"):
        run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, rounds={"max": 2})
    config.data["market"] = type(config.data["market"]).model_validate(
        {"adapter": "synthetic", "seed": 4, "bars": 1440, "assets": {"BTC-USD": 95000}}
    )
    compute = Scripted(same)
    with pytest.raises(RoundsError, match="the data round 1 of the series ran on has changed"):
        run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert compute.jobs == []


def test_a_best_candidate_changed_since_its_verdict_is_refused(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(gains))
    (tmp_path / "series" / "rounds" / "001" / "job" / "out" / "candidate" / "weights.txt").write_text("other")
    config, folder = configured(tmp_path, rounds={"max": 2})
    with pytest.raises(RoundsError, match="round 1's candidate .* has changed since the gate judged it"):
        run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))


def test_a_window_too_short_for_round_two_is_said_before_round_one_trains(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 2, "window": "8h"})
    compute = Scripted(same)
    with pytest.raises(RoundsError, match="round 2 has 0 steps .* Make rounds.window longer"):
        run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert compute.jobs == []


def test_stopping_the_rounds_stops_the_running_job(tmp_path):
    class Interrupted(Scripted):
        stopped: list = []

        def wait(self, job, timeout=None):
            raise KeyboardInterrupt

        def stop(self, job):
            self.stopped.append(job.folder)

    config, folder = configured(tmp_path, rounds={"max": 1})
    compute = Interrupted(same)
    with pytest.raises(KeyboardInterrupt):
        run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert [f.name for f in compute.stopped] == ["job"]


def test_a_folder_of_something_else_or_another_series_is_refused(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(RoundsError, match="is not empty and holds no series"):
        run(config, folder, tmp_path / "busy", "trader", compute=Scripted(same))
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, slot={"algo": "sac"}, rounds={"max": 1})
    with pytest.raises(RoundsError, match="holds another series: its algo differ"):
        run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))


def test_what_rounds_cannot_train_yet_is_refused_in_words(tmp_path):
    config, folder = configured(tmp_path)
    with pytest.raises(RoundsError, match="no slot named 'analyst'"):
        run(config, folder, tmp_path / "s1", "analyst", compute=Scripted(same))
    sentiment = {"sentiment": {"model": "rule:headline", "answers": ["negative", "neutral", "positive"]}}
    config, folder = configured(tmp_path, agent={"listens_to": ["sentiment"]}, others=sentiment)
    with pytest.raises(RoundsError, match="cannot listen to another agent yet"):
        run(config, folder, tmp_path / "s5", "trader", compute=Scripted(same))
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("def train(context):\n    pass\n", encoding="utf-8")
    config, folder = configured(tmp_path, slot={"algo": "custom", "code": "my_rl/policy.py", "reward": []})
    with pytest.raises(RoundsError, match="own code"):
        run(config, folder, tmp_path / "s6", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, agent={"role": "analyst"})
    with pytest.raises(RoundsError, match="its agent is the trader"):
        run(config, folder, tmp_path / "s0", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, target="docker")
    with pytest.raises(RoundsError, match="docker target comes with step RL-20"):
        run(config, folder, tmp_path / "s2", "trader")
    two = {"adapter": "synthetic", "seed": 3, "bars": 1440, "assets": {"BTC-USD": 95000, "ETH-USD": 3200}}
    config, folder = configured(tmp_path)
    config.data["market"] = type(config.data["market"]).model_validate(two)
    with pytest.raises(RoundsError, match="decides about 2 assets"):
        run(config, folder, tmp_path / "s3", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, agent={"assets": ["ETH-USD"]})
    config.data["market"] = type(config.data["market"]).model_validate(two)
    series = run(config, folder, tmp_path / "s4", "trader", compute=Scripted(same))
    assert json.loads((tmp_path / "s4" / "series.json").read_text(encoding="utf-8"))["asset"] == "ETH-USD"
    assert series.rounds


def test_a_better_round_starts_the_count_of_rounds_without_a_gain_again(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 6, "stop_after_no_gain": 2})
    series = run(
        config,
        folder,
        tmp_path / "series",
        "trader",
        compute=Scripted(lambda k, n: gains(k, n) if k == 2 else same(k, n)),
    )
    assert [r["verdict"]["verdict"] for r in series.rounds] == [
        "no_clear_difference",
        "better",
        "no_clear_difference",
        "no_clear_difference",
    ]
    assert series.stopped.startswith("stop_after_no_gain: 2 rounds in a row")


def test_a_continued_series_counts_the_rounds_without_a_gain_it_had(tmp_path):
    config, folder = configured(tmp_path, rounds={"max": 1})
    run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    config, folder = configured(tmp_path, rounds={"max": 6, "stop_after_no_gain": 2})
    series = run(config, folder, tmp_path / "series", "trader", compute=Scripted(same))
    assert len(series.rounds) == 2 and series.stopped.startswith("stop_after_no_gain: 2 rounds in a row")


def test_a_window_needs_a_horizon_of_data_after_it(tmp_path):
    # The data ends an hour after round 1's window: its last rewards would read prices not there.
    config, folder = configured(tmp_path, rounds={"max": 1})
    config.data["market"] = type(config.data["market"]).model_validate(
        {"adapter": "synthetic", "seed": 3, "bars": 21 * 24 + 1, "assets": {"BTC-USD": 95000}}
    )
    compute = Scripted(same)
    series = run(config, folder, tmp_path / "series", "trader", compute=compute)
    assert compute.jobs == [] and series.stopped.startswith("the data ends at 2026-01-26T01:00:00Z, before round 1")
