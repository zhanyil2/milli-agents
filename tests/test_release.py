"""Rounds of own code, the paper period, release and roll back (RL-7b).

The own code is the package's example (`templates/my_rl/policy.py`), a bandit that needs nothing
but Python, so these tests run each round's job as a process of its own on every system."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from importlib import resources
from pathlib import Path

import pytest
import yaml

from milli_agents.cli import main
from milli_agents.journal import Journal, stamp, utc

pytestmark = pytest.mark.portability

EXAMPLE = (resources.files("milli_agents") / "templates" / "my_rl" / "policy.py").read_text(encoding="utf-8")
FLAT = """
import json


def train(context):
    context.artifact.write_text("{}", encoding="utf-8")


class Flat:
    def act(self, observation):
        return "flat"


def load(artifact):
    return Flat()
"""
BROKEN = "def train(context):\n    raise ValueError('planted')\n\n\ndef load(artifact):\n    return None\n"


def own(tmp_path: Path, code: str = EXAMPLE, **slot) -> Path:
    """A trader whose own code learns from made-up notes that are right 8 times in 10."""
    (tmp_path / "my_rl").mkdir(exist_ok=True)
    (tmp_path / "my_rl" / "policy.py").write_text(code, encoding="utf-8")
    data = {
        "purpose": "Testing own code and release",
        "agents": {"trader": {"role": "trader", "answers": ["long", "flat", "short"]}},
        "data": {
            "market": {
                "adapter": "synthetic",
                "seed": 11,
                "bars": 1440,
                "assets": {"BTC-USD": 95000},
                "swing_bps": 20,
                "notes": {"every": "3h", "lasts": "3h", "move_bps": 300, "right": 0.8},
            }
        },
        "optimize": {
            "target": "local",
            "rounds": {"max": 1},
            "release": {"paper_days": 2},
            "slots": {
                "trader": {
                    "algo": "custom",
                    "code": "my_rl/policy.py",
                    "reward": [{"fn": "pnl_net"}],
                    "env": {"step": "3h", "horizon": "3h", "bars_shown": 2, "items_shown": 1},
                    "smallest_gain": 0.006,
                    **slot,
                }
            },
        },
    }
    path = tmp_path / "milli-agents.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def lineage(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "series" / "trader" / "lineage.json").read_text(encoding="utf-8"))


def after_window(tmp_path: Path, days: float = 1) -> str:
    """A moment `days` after round 1's scoring window: time the candidate was not judged on."""
    return stamp(utc(lineage(tmp_path)["rounds"][0]["times"]["window"][1]) + timedelta(days=days))


@pytest.fixture
def learned(tmp_path, capsys):
    """One round of the example on the made-up notes, run as a user would."""
    config = own(tmp_path)
    assert main(["rounds", str(config)]) == 0
    capsys.readouterr()
    return config


def test_a_round_of_own_code_runs_as_a_process_and_is_judged_by_the_gate(learned, tmp_path):
    round1 = lineage(tmp_path)["rounds"][0]
    assert round1["status"] == "done" and round1["verdict"]["verdict"] == "better", round1["verdict"]
    job = tmp_path / "series" / "trader" / "rounds" / "001" / "job"
    record = json.loads((job / "out" / "round.json").read_text(encoding="utf-8"))
    assert record["algo"] == "custom" and record["parent"] == "nothing held"
    window = round1["times"]["window"]
    for side in ("parent", "candidate"):  # one paper account through the window, as any slot that trades
        assert [(a["start"], a["end"]) for a in record["scores"][side]["sequential"]["accounts"]] == [tuple(window)]
    assert (job / "code" / "policy.py").read_text(encoding="utf-8") == EXAMPLE  # the code travels in the job
    table = json.loads((job / "out" / "candidate").read_text(encoding="utf-8"))
    assert table["best"]["note up"] == "long" and table["best"]["note down"] == "short"


def test_a_candidate_is_not_released_before_its_paper_period(learned, tmp_path, capsys):
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "has 0.00 of the 2 days on paper it needs before release" in capsys.readouterr().err


def test_a_paper_period_on_time_the_candidate_was_judged_on_is_refused(learned, tmp_path, capsys):
    start = lineage(tmp_path)["rounds"][0]["times"]["window"][0]
    assert main(["paper", str(learned), "--candidate", "1", "--as-of", start]) == 2
    assert "would run on that time again" in capsys.readouterr().err
    assert not (tmp_path / "series" / "trader" / "paper.json").exists()


def test_paper_then_release_then_the_agents_run_it_then_roll_back(learned, tmp_path, capsys):
    assert main(["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path), "--for", "1d"]) == 0
    said = capsys.readouterr().out
    assert "paper period of round 1: 1.00 of the 2 days it needs before release" in said
    assert main(["release", str(learned), "--round", "1"]) == 2  # one day is not two
    capsys.readouterr()
    assert main(["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path, 2), "--for", "1d"]) == 0
    assert "2.00 of the 2 days" in capsys.readouterr().out
    paper = json.loads((tmp_path / "series" / "trader" / "paper.json").read_text(encoding="utf-8"))
    assert [run["journal"] for run in paper["runs"]] == ["paper/round-001-1.sqlite", "paper/round-001-2.sqlite"]
    assert all(run["clock"].startswith("replayed as of") and run["version"].startswith("own:") for run in paper["runs"])
    assert main(["release", str(learned), "--round", "1"]) == 0
    assert "released round 1 of trader" in capsys.readouterr().out
    releases = json.loads((tmp_path / "series" / "trader" / "releases.json").read_text(encoding="utf-8"))
    assert releases["current"] == 0 and releases["releases"][0]["paper_days"] == 2.0
    # backtest now runs the release: its decisions carry the version the paper runs did.
    journal = tmp_path / "backtest.sqlite"
    assert main(["backtest", str(learned), "--journal", str(journal)]) == 0
    assert "trader runs the candidate of round 1, released (series/trader)" in capsys.readouterr().out
    with Journal(journal, create=False) as kept:
        assert {d.version for d in kept.decisions("trader")} == {paper["runs"][0]["version"]}
    # Rolled back from the first release, the trader runs its own model: it has none yet.
    assert main(["rollback", str(learned)]) == 0
    assert "trader runs the configuration's own model again" in capsys.readouterr().out
    assert main(["backtest", str(learned)]) == 2
    assert "has no model yet" in capsys.readouterr().err
    assert main(["rollback", str(learned)]) == 2
    assert "has no release to roll back" in capsys.readouterr().err
    releases = json.loads((tmp_path / "series" / "trader" / "releases.json").read_text(encoding="utf-8"))
    assert [h["did"] for h in releases["history"]] == ["release", "rollback"] and releases["current"] is None


def two_days_on_paper(config: Path, tmp_path: Path, capsys) -> None:
    for days in (1, 2):
        assert (
            main(["paper", str(config), "--candidate", "1", "--as-of", after_window(tmp_path, days), "--for", "1d"])
            == 0
        )
    capsys.readouterr()


def test_a_roll_back_returns_to_what_ran_before_the_release(learned, tmp_path, capsys):
    # Released, rolled back, released again: a roll back returns to the configuration's model,
    # which ran before, not to the first release of the same round.
    two_days_on_paper(learned, tmp_path, capsys)
    for did in ("release", "rollback", "release", "rollback"):
        assert main([did, str(learned)] + (["--round", "1"] if did == "release" else [])) == 0
    assert "trader runs the configuration's own model again" in capsys.readouterr().out
    releases = json.loads((tmp_path / "series" / "trader" / "releases.json").read_text(encoding="utf-8"))
    assert releases["current"] is None and [r["before"] for r in releases["releases"]] == [None, None]


def test_a_candidate_changed_since_its_verdict_is_not_released_or_run(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    assert main(["release", str(learned), "--round", "1"]) == 0
    table = tmp_path / "series" / "trader" / "rounds" / "001" / "job" / "out" / "candidate"
    table.write_text(table.read_text(encoding="utf-8").replace('"long"', '"flat"'), encoding="utf-8")
    capsys.readouterr()
    assert main(["backtest", str(learned)]) == 2
    assert "is not the one the gate judged" in capsys.readouterr().err
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "is not the one the gate judged" in capsys.readouterr().err


def test_a_paper_run_whose_decisions_were_not_all_the_candidates_does_not_count(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    path = tmp_path / "series" / "trader" / "paper.json"
    paper = json.loads(path.read_text(encoding="utf-8"))
    paper["runs"][0]["version"] = "own:sha256:" + "0" * 64
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "round-001-1.sqlite: not every decision of trader was the candidate's" in capsys.readouterr().err


def test_a_paper_run_that_skipped_moments_or_made_no_decision_does_not_count(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    path = tmp_path / "series" / "trader" / "paper.json"
    paper = json.loads(path.read_text(encoding="utf-8"))
    paper["runs"][0]["skipped"], paper["runs"][1]["decisions"] = 3, 0
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert main(["release", str(learned), "--round", "1"]) == 2
    err = capsys.readouterr().err
    assert "has 0.00 of the 2 days" in err and "round-001-1.sqlite: skipped 3 moments" in err
    assert "round-001-2.sqlite: trader made no decision" in err


def test_paper_runs_on_the_same_time_count_it_once(learned, tmp_path, capsys):
    # The same day twice, then a day from its middle: a day and a half in all.
    for days in (1, 1, 1.5):
        assert (
            main(["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path, days), "--for", "1d"])
            == 0
        )
        said = capsys.readouterr().out.splitlines()[-1]
        assert f"{1.5 if days == 1.5 else 1:.2f} of the 2 days" in said


def test_a_job_whose_own_code_changed_is_refused(learned, tmp_path):
    import shutil

    from milli_rl.job import JobError, run

    job = tmp_path / "again"
    shutil.copytree(
        tmp_path / "series" / "trader" / "rounds" / "001" / "job", job, ignore=shutil.ignore_patterns("out")
    )
    (job / "code" / "policy.py").write_text(EXAMPLE + "\n# changed\n", encoding="utf-8")
    with pytest.raises(JobError, match="digest differs"):
        run(job)


def test_a_paper_run_whose_journal_changed_does_not_count(learned, tmp_path, capsys):
    for days in (1, 2):
        assert (
            main(["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path, days), "--for", "1d"])
            == 0
        )
    with sqlite3.connect(tmp_path / "series" / "trader" / "paper" / "round-001-2.sqlite") as db:
        db.execute("DELETE FROM decisions WHERE at = (SELECT MAX(at) FROM decisions)")
    capsys.readouterr()
    assert main(["release", str(learned), "--round", "1"]) == 2
    err = capsys.readouterr().err
    assert "has 1.00 of the 2 days" in err and "round-001-2.sqlite: the journal has changed since the run" in err


def test_a_candidate_the_gate_did_not_call_better_is_not_released(tmp_path, capsys):
    config = own(tmp_path, FLAT)
    assert main(["rounds", str(config)]) == 0
    verdict = lineage(tmp_path)["rounds"][0]["verdict"]
    assert verdict["verdict"] == "no_clear_difference" and verdict["mean"] == 0.0  # it holds nothing, as its parent
    capsys.readouterr()
    assert main(["release", str(config), "--round", "1"]) == 2
    assert "is no_clear_difference, not better than its parent" in capsys.readouterr().err


def test_own_code_that_fails_stops_the_series_with_its_error(tmp_path, capsys):
    assert main(["rounds", str(own(tmp_path, BROKEN))]) == 1
    assert "round 1 failed: OwnCodeError: the own code's train failed: ValueError: planted" in capsys.readouterr().out


def test_own_code_without_rewards_is_refused(tmp_path, capsys):
    assert main(["rounds", str(own(tmp_path, reward=[]))]) == 2
    assert "reward is empty: a round of own code is scored by the slot's rewards" in capsys.readouterr().err


# ------------------------------------------------------------------ fixes from the review


def data_end(config: Path) -> str:
    from milli_agents.config import load_config
    from milli_agents.market import Market
    from milli_agents.sources import open_sources

    return Market.pull(open_sources(load_config(config), config.parent)).last("BTC-USD")


def test_paper_time_past_the_data_does_not_count(learned, tmp_path, capsys):
    # Past the data's end a run decides on the last price known: no time on paper.
    assert main(["paper", str(learned), "--candidate", "1", "--as-of", "2099-01-01T00:00:00Z", "--for", "2d"]) == 0
    said = capsys.readouterr().out
    assert "0.00 of the 2 days" in said and "no new market data came while it ran" in said
    # A run that starts half a day before the data ends counts to the last bar and a step after it.
    import re

    end = data_end(learned)
    assert (
        main(["paper", str(learned), "--candidate", "1", "--as-of", stamp(end - timedelta(hours=12)), "--for", "1d"])
        == 0
    )
    said = capsys.readouterr().out
    counted = float(re.search(r"([0-9.]+) of the 2 days", said)[1])
    assert (
        0.5 - 1 / 8 <= counted <= 0.5 + 1 / 8
        and f"counts {counted:.2f} of its 1.00 days, when new market data came" in said
    )


def test_own_code_runs_on_paper_by_the_code_the_gate_judged(learned, tmp_path, capsys):
    (tmp_path / "my_rl" / "policy.py").write_text(BROKEN, encoding="utf-8")  # edited since round 1
    two_days_on_paper(learned, tmp_path, capsys)
    assert main(["release", str(learned), "--round", "1"]) == 0
    assert main(["backtest", str(learned)]) == 0
    job_code = tmp_path / "series" / "trader" / "rounds" / "001" / "job" / "code" / "policy.py"
    job_code.write_text(EXAMPLE + "\n# changed\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["backtest", str(learned)]) == 2
    assert "the own code round 1's candidate was judged with" in capsys.readouterr().err


def test_train_cannot_replay_the_scoring_window(tmp_path, capsys):
    peeks = EXAMPLE.replace(
        "def train(context):\n",
        "def train(context):\n    context.replay(context.parts['validation'][0], '2099-01-01T00:00:00Z')\n",
    )
    assert main(["rounds", str(own(tmp_path, peeks))]) == 1
    assert "context.replay ends by" in capsys.readouterr().out


def test_each_way_of_scoring_asks_a_fresh_policy(tmp_path, capsys):
    # A policy that would see later states before earlier ones, were it asked again in a second
    # pass, or that finds what train set in its module, stops the round.
    keeps = (
        EXAMPLE.replace(
            "class Policy:\n    def __init__(self, table):\n        self.table = table\n",
            "TRAINED = []\n\n\nclass Policy:\n    def __init__(self, table):\n        self.table = table\n"
            "        self.seen = ''\n        assert not TRAINED, 'train left something in the module'\n",
        )
        .replace(
            "    def act(self, observation):\n",
            "    def act(self, observation):\n        at = observation['state']['at']\n"
            "        assert at >= self.seen, 'asked about the past after the future'\n        self.seen = at\n",
        )
        .replace("    context.artifact.write_text(", "    TRAINED.append(1)\n    context.artifact.write_text(")
    )
    assert main(["rounds", str(own(tmp_path, keeps))]) == 0, capsys.readouterr().out
    assert lineage(tmp_path)["rounds"][0]["status"] == "done"


def test_an_answer_the_runtime_would_refuse_stops_the_round(tmp_path, capsys):
    shares = EXAMPLE.replace('        return self.table["best"]', '        return 1.0 or self.table["best"]')
    assert main(["rounds", str(own(tmp_path, shares))]) == 1
    assert "answered 1.0, which is not text" in capsys.readouterr().out


def test_a_release_is_run_only_while_its_lineage_names_it(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    assert main(["release", str(learned), "--round", "1"]) == 0
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "is the release the agents run already" in capsys.readouterr().err
    series = tmp_path / "series" / "trader"
    releases = json.loads((series / "releases.json").read_text(encoding="utf-8"))
    releases["releases"][0]["candidate_digest"] = "sha256:" + "0" * 64
    (series / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    assert main(["backtest", str(learned)]) == 2
    assert "is not the candidate its lineage names now" in capsys.readouterr().err
    (series / "releases.json").write_text("{not json", encoding="utf-8")
    assert main(["backtest", str(learned)]) == 2
    assert "releases.json cannot be read" in capsys.readouterr().err
    (series / "lineage.json").unlink()
    (series / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    assert main(["rounds", str(learned)]) == 2
    assert "holds releases but no lineage" in capsys.readouterr().err


def test_a_journal_named_beside_where_paper_is_run_is_found_again(learned, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for days, name in ((1, "one.sqlite"), (2, "two.sqlite")):
        args = ["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path, days), "--for", "1d"]
        assert main(args + ["--journal", name]) == 0
    assert "2.00 of the 2 days" in capsys.readouterr().out
    paper = json.loads((tmp_path / "series" / "trader" / "paper.json").read_text(encoding="utf-8"))
    assert [Path(run["journal"]) for run in paper["runs"]] == [
        (tmp_path / n).resolve() for n in ("one.sqlite", "two.sqlite")
    ]


def test_a_series_or_a_paper_run_of_another_slot_is_refused(learned, tmp_path, capsys):
    import shutil

    shutil.copytree(tmp_path / "series" / "trader", tmp_path / "other")
    said = json.loads((tmp_path / "other" / "series.json").read_text(encoding="utf-8"))
    (tmp_path / "other" / "series.json").write_text(json.dumps({**said, "slot": "analyst"}), encoding="utf-8")
    once = ["--as-of", after_window(tmp_path), "--for", "1d"]  # replayed, so a missing refusal ends fast
    assert main(["paper", str(learned), "--candidate", "1", "--series", str(tmp_path / "other"), *once]) == 2
    assert "is the series of the slot analyst, not of trader" in capsys.readouterr().err
    assert main(["paper", str(learned), "--slot", "trader", *once]) == 2
    assert "give --candidate with them" in capsys.readouterr().err
    two_days_on_paper(learned, tmp_path, capsys)
    path = tmp_path / "series" / "trader" / "paper.json"
    paper = json.loads(path.read_text(encoding="utf-8"))
    paper["runs"][0]["agent"] = "analyst"
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "round-001-1.sqlite: ran analyst, not trader" in capsys.readouterr().err


def test_hidden_files_do_not_change_what_was_judged(tmp_path):
    from milli_rl.trainers import digest_of_folder

    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "weights.safetensors").write_bytes(b"weights")
    before = digest_of_folder(tmp_path / "adapter")
    (tmp_path / "adapter" / ".DS_Store").write_bytes(b"finder")
    (tmp_path / "adapter" / ".cache").mkdir()
    (tmp_path / "adapter" / ".cache" / "x").write_bytes(b"cache")
    assert digest_of_folder(tmp_path / "adapter") == before


def test_act_cannot_change_the_states_the_next_one_is_asked_about():
    from milli_rl.own import observation

    state = {"at": "2026-01-01T00:00:00Z", "asset": "BTC-USD", "bars": [{"close": 1.0}], "items": []}
    shown = observation("trader", "trader", ["long", "flat", "short"], {})(state, 0.0)
    shown["state"]["bars"].clear()
    assert state["bars"] == [{"close": 1.0}]


def test_train_knows_nothing_from_the_scoring_window_on(tmp_path):
    notes = EXAMPLE.replace(
        '{"best": best, "default": choices[len(choices) // 2]}',
        '{"best": best, "default": choices[len(choices) // 2], '
        '"last_known": context._market.last(context._asset).isoformat()}',
    )
    assert main(["rounds", str(own(tmp_path, notes))]) == 0
    record = lineage(tmp_path)["rounds"][0]
    table = json.loads((tmp_path / "series" / "trader" / record["candidate"]).read_text(encoding="utf-8"))
    assert utc(table["last_known"]) < utc(record["times"]["window"][0])


def test_an_artifact_that_needs_the_training_module_fails_as_it_would_in_the_runtime(tmp_path, capsys):
    pickles = EXAMPLE.replace(
        '    context.artifact.write_text(json.dumps({"best": best, "default": choices[len(choices) // 2]}), '
        'encoding="utf-8")',
        "    import pickle\n\n"
        '    context.artifact.write_bytes(pickle.dumps(Policy({"best": best, "default": choices[len(choices) // 2]})))',
    ).replace(
        '    with open(artifact, encoding="utf-8") as file:\n        return Policy(json.load(file))',
        '    import pickle\n\n    with open(artifact, "rb") as file:\n        return pickle.load(file)',
    )
    assert pickles != EXAMPLE and "pickle.load" in pickles
    assert main(["rounds", str(own(tmp_path, pickles))]) == 1
    assert "the own code's load of the candidate failed: ModuleNotFoundError" in capsys.readouterr().out


def test_a_hole_in_the_data_is_no_time_on_paper():
    from milli_agents.market import Market
    from milli_agents.runtime.run import fresh_at
    from milli_agents.sources import Bar

    start, hour = utc("2026-01-01T00:00:00Z"), timedelta(hours=1)
    hours = [n for n in range(24) if not 6 <= n < 12]  # nothing came from 07:00 to 12:00
    eth = Market([Bar("ETH-USD", start + (n + 1) * hour, 3000.0, start=start + n * hour) for n in hours])
    fresh = [n for n in range(1, 25) if fresh_at(eth, start + n * hour, "1h")]
    assert fresh == [n for n in range(1, 25) if not 7 <= n < 13]
    # Daily bars count a day each; a source's delay does not lengthen that.
    late = Market(
        [Bar("BTC-USD", start + (d + 1) * 24 * hour + 5 * hour, 95000.0, start=start + d * 24 * hour) for d in range(3)]
    )
    last = start + 3 * 24 * hour + 5 * hour
    assert fresh_at(late, last + 23 * hour, "1h") == ["BTC-USD"] and fresh_at(late, last + 24 * hour, "1h") == []


def test_paper_time_counts_when_the_agents_own_assets_had_new_data(tmp_path):
    from types import SimpleNamespace

    from milli_agents.journal import Decision
    from milli_agents.release import record_paper

    start, hour = utc("2026-01-01T00:00:00Z"), timedelta(hours=1)
    with Journal(tmp_path / "paper.sqlite") as journal:
        journal.record(Decision(start, "analyst", "up", "ETH-USD", "v1"))
        journal.record(Decision(start, "trader", "long", "BTC-USD", "v2"))
        journal.record(Decision(start, "pair", "long", "BTC-USD", "v3"))
        journal.record(Decision(start, "pair", "short", "ETH-USD", "v3"))
    ran = SimpleNamespace(
        start=start,
        end=start + 5.5 * hour,
        step="1h",
        moments=6,
        skipped=0,
        failed=None,
        stopped="",
        fresh={
            "BTC-USD": tuple(start + n * hour for n in range(6)),
            "ETH-USD": (start, start + hour, start + 4 * hour),
        },
    )
    record = {"round": 1, "candidate_digest": "sha256:" + "1" * 64}
    analyst = record_paper(tmp_path, record, tmp_path / "paper.sqlite", ran, "v1", "clock", "analyst")
    assert analyst["fresh"] == [
        [stamp(start), stamp(start + 2 * hour)],
        [stamp(start + 4 * hour), stamp(start + 5 * hour)],
    ]
    trader = record_paper(tmp_path, record, tmp_path / "paper.sqlite", ran, "v2", "clock", "trader")
    assert trader["fresh"] == [[stamp(start), stamp(start + 5.5 * hour)]]  # to the run's end, not a step past it
    pair = record_paper(tmp_path, record, tmp_path / "paper.sqlite", ran, "v3", "clock", "pair")
    assert pair["fresh"] == analyst["fresh"]  # an agent of two assets needs new data on both


def test_a_broken_release_of_the_slot_does_not_stop_its_next_candidate_going_on_paper(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    assert main(["release", str(learned), "--round", "1"]) == 0
    series = tmp_path / "series" / "trader"
    releases = json.loads((series / "releases.json").read_text(encoding="utf-8"))
    releases["releases"][0]["candidate_digest"] = "sha256:" + "0" * 64
    (series / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    capsys.readouterr()
    assert main(["backtest", str(learned)]) == 2
    args = ["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path, 3), "--for", "1d"]
    assert main(args) == 0, capsys.readouterr().err


def test_an_own_code_artifact_with_hidden_files_is_refused(tmp_path, capsys):
    hides = FLAT.replace(
        '    context.artifact.write_text("{}", encoding="utf-8")',
        "    context.artifact.mkdir()\n"
        '    (context.artifact / ".state.json").write_text("{}", encoding="utf-8")\n'
        '    (context.artifact / "table.json").write_text("{}", encoding="utf-8")',
    )
    assert hides != FLAT
    assert main(["rounds", str(own(tmp_path, hides))]) == 1
    assert "the artifact holds hidden files (.state.json)" in capsys.readouterr().out


def test_a_release_whose_judged_code_changed_is_not_run(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    assert main(["release", str(learned), "--round", "1"]) == 0
    series = tmp_path / "series" / "trader"
    releases = json.loads((series / "releases.json").read_text(encoding="utf-8"))
    assert releases["releases"][0]["code_digest"] == lineage(tmp_path)["rounds"][0]["code_digest"]
    releases["releases"][0]["code_digest"] = "sha256:" + "0" * 64
    (series / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    capsys.readouterr()
    assert main(["backtest", str(learned)]) == 2
    assert "is not the candidate its lineage names now" in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["current", "before", "candidate", "status", "times"])
def test_a_series_file_edited_by_hand_is_said_in_words(learned, tmp_path, capsys, damage):
    series = tmp_path / "series" / "trader"
    if damage in ("current", "before"):
        two_days_on_paper(learned, tmp_path, capsys)
        assert main(["release", str(learned), "--round", "1"]) == 0
        path = series / "releases.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if damage == "current":
            del data["current"]
        else:
            del data["releases"][0]["before"]
        args = ["release", str(learned), "--round", "1"] if damage == "current" else ["rollback", str(learned)]
    else:
        path = series / "lineage.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["rounds"][0][damage]
        args = ["paper", str(learned), "--candidate", "1", "--as-of", after_window(tmp_path), "--for", "1d"]
    path.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert main(args) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and ("was edited by hand" in err or "cannot be read" in err), err


def test_a_paper_run_recorded_without_when_data_came_is_not_counted(learned, tmp_path, capsys):
    two_days_on_paper(learned, tmp_path, capsys)
    path = tmp_path / "series" / "trader" / "paper.json"
    paper = json.loads(path.read_text(encoding="utf-8"))
    del paper["runs"][0]["fresh"]
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert main(["release", str(learned), "--round", "1"]) == 2
    assert "round-001-1.sqlite: written by an earlier version" in capsys.readouterr().err


def test_a_hole_before_the_data_ends_does_not_stretch_what_counts_as_new():
    from milli_agents.market import Market
    from milli_agents.runtime.run import fresh_at
    from milli_agents.sources import Bar

    start, day = utc("2026-01-05T00:00:00Z"), timedelta(days=1)
    days = [1, 2, 3, 4, 5, 8]  # a week of daily bars, a weekend, one bar on Monday, then nothing
    bars = Market([Bar("SPY", start + d * day, 600.0, start=start + (d - 1) * day) for d in days])
    monday = start + 8 * day
    assert fresh_at(bars, monday + 0.5 * day, "1h") == ["SPY"]
    assert fresh_at(bars, monday + 1.5 * day, "1h") == []  # a day's bars, not the weekend's three days
    # A run keeps the bar times it has seen, for a market later narrowed to the latest bar only.
    known: dict = {}
    assert fresh_at(bars, start + 5.5 * day, "3h", known) == ["SPY"]
    latest = Market([Bar("SPY", start + 6 * day, 601.0, start=start + 5 * day)])
    assert fresh_at(latest, start + 6.5 * day, "3h") == []  # alone, a bar a step old is stale
    assert fresh_at(latest, start + 6.5 * day, "3h", known) == ["SPY"]  # but the bars came a day apart


def test_an_own_code_artifact_given_and_written_both_is_refused(tmp_path, capsys):
    both = FLAT.replace(
        '    context.artifact.write_text("{}", encoding="utf-8")',
        "    context.artifact.mkdir()\n"
        '    (context.artifact / "table.json").write_text("{}", encoding="utf-8")\n'
        '    other = context.artifact.parent / "elsewhere.json"\n'
        '    other.write_text("{}", encoding="utf-8")\n'
        "    return other",
    )
    assert both != FLAT
    assert main(["rounds", str(own(tmp_path, both))]) == 1
    assert "give one artifact" in capsys.readouterr().out


def test_an_own_code_share_too_long_to_print_stops_the_round_in_words(tmp_path, capsys):
    huge = EXAMPLE.replace('        return self.table["best"]', '        return 10**5000 or self.table["best"]')
    assert huge != EXAMPLE
    assert main(["rounds", str(own(tmp_path, huge))]) == 1
    assert "answered an integer of 16610 bits, which is not text" in capsys.readouterr().out
