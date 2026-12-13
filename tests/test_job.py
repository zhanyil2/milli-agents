"""The job contract and the `local` target (RL-7a): a market written and read back the same,
a job that checks what it is given, and a job run as a process of its own.

The jobs that train need the rl-policy or rl-llm extra and skip without it."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import yaml
from test_rounds import configured

from milli_agents.config import parse_config
from milli_agents.journal import utc
from milli_agents.market import Market, MarketError
from milli_agents.rounds import run
from milli_agents.sources import open_sources
from milli_agents.targets import Local, TargetError, target
from milli_rl.job import FORMAT, JobError, read

pytestmark = pytest.mark.portability


def made_up(**data) -> Market:
    source = {"adapter": "synthetic", "seed": 5, "bars": 200, "assets": {"AAA": 100.0}, **data}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": {"market": source}})
    made = open_sources(config)["market"]
    return Market(made.bars(), made.items())


# --------------------------------------------------------------------------- the market


def test_a_market_is_written_one_way_and_read_back_the_same(tmp_path):
    market = made_up(notes={"every": "6h", "lasts": "4h"})
    digest = market.write(tmp_path / "market.jsonl")
    assert digest == market.digest()
    again = Market.read(tmp_path / "market.jsonl")
    assert again.digest() == digest and again.assets == ("AAA",)
    assert again.write(tmp_path / "again.jsonl") == digest
    assert (tmp_path / "again.jsonl").read_bytes() == (tmp_path / "market.jsonl").read_bytes()
    assert b"\r\n" not in (tmp_path / "market.jsonl").read_bytes()  # the same bytes on Windows


def test_a_market_until_a_moment_holds_nothing_later():
    market = made_up(notes={"every": "6h", "lasts": "4h"})
    cut = utc("2026-01-07T00:00:00Z")
    early = market.until(cut)
    assert early.last("AAA") == cut and early.first("AAA") == market.first("AAA")
    assert all(item.at <= cut for item in early.view(cut).items("AAA"))
    before = utc("2026-01-01T00:00:00Z")
    assert (
        0
        < len(early.items_between("AAA", before, market.last("AAA")))
        < len(market.items_between("AAA", before, market.last("AAA")))
    )


def test_a_line_that_is_not_a_bar_or_an_item_is_refused_with_its_number(tmp_path):
    market = made_up()
    market.write(tmp_path / "market.jsonl")
    lines = (tmp_path / "market.jsonl").read_text(encoding="utf-8").splitlines()
    for n, wrong in enumerate(['{"trade": {}}', '{"bar": {"asset": "AAA"}}', "not json", '{"bar": {}, "item": {}}']):
        (tmp_path / f"bad{n}.jsonl").write_text("\n".join([lines[0], wrong, *lines[1:]]) + "\n", encoding="utf-8")
        with pytest.raises(MarketError, match=r"bad\d.jsonl, line 2: not a bar or an item"):
            Market.read(tmp_path / f"bad{n}.jsonl")


# ------------------------------------------------------------------------------ the job


def job_folder(tmp_path: Path, **spec) -> Path:
    folder = tmp_path / "job"
    folder.mkdir()
    digest = made_up().write(folder / "market.jsonl")
    data = {"format": FORMAT, "market": "market.jsonl", "market_digest": digest, **spec}
    (folder / "job.json").write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_a_job_checks_its_format_and_its_market(tmp_path):
    folder = job_folder(tmp_path)
    assert read(folder)["_market"].assets == ("AAA",)
    spec = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    (folder / "job.json").write_text(json.dumps({**spec, "market_digest": "sha256:" + "0" * 64}), encoding="utf-8")
    with pytest.raises(JobError, match="its digest differs"):
        read(folder)
    (folder / "job.json").write_text(json.dumps({**spec, "format": "something else"}), encoding="utf-8")
    with pytest.raises(JobError, match="not a job of this version"):
        read(folder)


# ---------------------------------------------------------------------- the local target


def test_a_job_that_fails_says_why_in_its_folder(tmp_path):
    folder = job_folder(tmp_path, market_digest="sha256:" + "0" * 64)
    local = Local()
    job = local.submit(folder)
    assert local.wait(job, 120) == "failed"
    said = json.loads((folder / "out" / "failed.json").read_text(encoding="utf-8"))
    assert said["error"].startswith("JobError: market.jsonl is not the market job.json names")
    assert "JobError" in local.logs(job)
    with pytest.raises(TargetError, match="has not finished: it is failed"):
        local.fetch(job)


def test_a_running_job_can_be_stopped(tmp_path):
    class Sleeping(Local):
        def command(self, folder):
            return [self.python, "-c", "import time; time.sleep(120)"]

    folder = job_folder(tmp_path)
    local = Sleeping()
    job = local.submit(folder)
    assert local.status(job) == "running"
    started = time.monotonic()
    local.stop(job)
    assert local.status(job) == "stopped" and time.monotonic() - started < 30


def test_a_relative_python_path_still_leads_to_the_package_from_the_job_folder(tmp_path, monkeypatch):
    # A development setup that runs with PYTHONPATH=src: the job runs in its own folder.
    import os

    import milli_rl

    source = Path(milli_rl.__file__).resolve().parents[1]
    monkeypatch.chdir(source.parent)
    monkeypatch.setenv("PYTHONPATH", source.name)

    class Says(Local):
        def command(self, folder):
            return [self.python, "-c", "import os, milli_rl; print(os.environ['PYTHONPATH'])"]

    local = Says()
    job = local.submit(job_folder(tmp_path))
    local.wait(job, 60)
    assert local.logs(job).strip() == os.path.abspath(source.name)


def test_a_job_that_ends_without_its_blocks_has_failed(tmp_path):
    class Quiet(Local):
        def command(self, folder):
            return [self.python, "-c", "pass"]

    local = Quiet()
    job = local.submit(job_folder(tmp_path))
    assert local.wait(job, 60) == "failed"


def test_a_folder_without_a_job_is_refused_and_targets_to_come_name_their_step(tmp_path):
    with pytest.raises(TargetError, match="holds no job.json"):
        Local().submit(tmp_path)
    for name, step in (("docker", "RL-20"), ("milli", "RL-14"), ("aws", "RL-21"), ("azure", "RL-22"), ("gcp", "RL-23")):
        with pytest.raises(TargetError, match=f"comes with step {step}"):
            target(name)
    assert target("local").python == sys.executable


# ------------------------------------------------------------------ jobs that train


def test_a_policy_round_runs_as_a_process_and_is_judged_on_its_blocks(tmp_path):
    import extras

    extras.need("rl-policy", "torch", "stable_baselines3", "onnx", "onnxscript", "onnxruntime")
    config, folder = configured(tmp_path, slot={"params": {"total_timesteps": 256, "net_arch": [8]}}, rounds={"max": 1})
    series = run(config, folder, tmp_path / "series", "trader", device="cpu")
    assert series.rounds[0]["status"] == "done", series.rounds[0].get("error")
    out = tmp_path / "series" / "rounds" / "001" / "job" / "out"
    blocks = json.loads((out / "blocks.json").read_text(encoding="utf-8"))
    assert blocks["kind"] == "sequential" and len(blocks["parent"]) == len(blocks["candidate"]) == 42
    assert (out / "candidate" / "policy.onnx").is_file()
    record = json.loads((out / "round.json").read_text(encoding="utf-8"))
    assert record["parent"] == "base" and record["algo"] == "ppo"
    window = json.loads((out.parent / "job.json").read_text(encoding="utf-8"))["parts"]["scoring"]
    for side in ("parent", "candidate"):  # one paper account through the window, cut into the blocks
        accounts = record["scores"][side]["sequential"]["accounts"]
        assert [(a["start"], a["end"]) for a in accounts] == [tuple(window)]
        assert sum(blocks[side]) == pytest.approx(accounts[0]["reward"])
    assert series.rounds[0]["verdict"]["verdict"] in ("better", "no_clear_difference", "worse")
    assert not (out / "patterns.json").exists()  # a policy trains on stretches, not weighted episodes


def test_a_language_model_round_weights_its_episodes_by_the_pattern_report(tmp_path):
    import tiny_llm

    tiny_llm.need_extra()
    from milli_agents.cli import main

    assert main(["init", "--sample", "learning", str(tmp_path)]) == 0
    path = tmp_path / "milli-agents.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["optimize"]["rounds"]["max"] = 1
    data["optimize"]["slots"]["trader"]["params"]["steps"] = 5
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["rounds", str(path), "--device", "cpu"]) == 0
    out = tmp_path / "series" / "trader" / "rounds" / "001" / "job" / "out"
    report = json.loads((out / "patterns.json").read_text(encoding="utf-8"))
    record = json.loads((out / "round.json").read_text(encoding="utf-8"))
    assert report["rows"] == record["training"]["episodes"]
    assert record["training"]["weighted"] is True
