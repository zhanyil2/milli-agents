"""The two-agent sample from the command line: written, then run in a backtest and on a paper day."""

from __future__ import annotations

import re

import pytest
import yaml

from milli_agents.cli import main
from milli_agents.journal import Journal

pytestmark = pytest.mark.portability

DAY = ("--as-of", "2026-01-20T00:00:00Z", "--for", "1d")


@pytest.fixture
def sample(tmp_path, capsys):
    assert main(["init", str(tmp_path), "--sample", "two-agents"]) == 0
    written = tmp_path / "milli-agents.yaml"
    out = capsys.readouterr().out
    assert f"wrote {written}" in out and f"next: milli-agents backtest {written}" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["milli-agents.yaml"]
    return written


def lines(out: str) -> dict[str, str]:
    return dict(re.findall(r"^  (\w[\w ]*): (.*)$", out, re.MULTILINE))


def test_the_two_agent_sample_passes_check(sample, capsys):
    assert main(["check", str(sample)]) == 0
    assert "agents: sentiment, trader" in capsys.readouterr().out


def test_the_two_agent_sample_runs_a_backtest(sample, tmp_path, capsys):
    kept = tmp_path / "backtest.db"
    args = ["backtest", str(sample), "--start", "2026-01-06T00:00:00Z", "--end", "2026-01-13T00:00:00Z"]
    assert main([*args, "--journal", str(kept)]) == 0
    out = capsys.readouterr().out
    said = lines(out)
    assert out.startswith("Backtest from 2026-01-06T00:00:00Z to 2026-01-13T00:00:00Z, every 1h.")
    assert said["moments"] == "168"
    assert said["decisions"] == str(168 * 2)  # two agents, one asset
    orders, filled = re.fullmatch(r"(\d+), filled (\d+)", said["orders"]).groups()
    assert int(orders) > 10 and filled == orders
    with Journal(kept, create=False) as journal:
        assert said["digest"] == journal.digest()
        assert {d.agent for d in journal.decisions()} == {"sentiment", "trader"}
    assert "leverage" not in said  # one asset: the trader holds the worth at most
    assert main(args) == 0  # the same again, with no journal kept, gives the same digest
    assert lines(capsys.readouterr().out)["digest"] == said["digest"]


def test_a_backtest_without_times_runs_over_the_whole_data(sample, capsys):
    assert main(["backtest", str(sample)]) == 0
    out = capsys.readouterr().out
    # 720 made-up hourly bars from 5 January, less the longest horizon, 4h
    assert out.startswith("Backtest from 2026-01-05T01:00:00Z to 2026-02-03T20:00:00Z, every 1h.")


def test_the_two_agent_sample_runs_a_paper_day_as_the_backtest_of_that_day(sample, tmp_path, capsys):
    assert main(["paper", str(sample), *DAY, "--journal", str(tmp_path / "paper.db")]) == 0
    papered = lines(capsys.readouterr().out)
    args = ["backtest", str(sample), "--start", "2026-01-20T00:00:00Z", "--end", "2026-01-21T00:00:00Z"]
    assert main([*args, "--journal", str(tmp_path / "test.db")]) == 0
    tested = lines(capsys.readouterr().out)
    assert papered["moments"] == tested["moments"] == "24"
    assert papered["decisions"] == tested["decisions"] == "48"
    assert papered["orders"] == tested["orders"] and papered["worth"] == tested["worth"]
    with Journal(tmp_path / "paper.db", create=False) as one, Journal(tmp_path / "test.db", create=False) as other:
        assert one.decisions() == other.decisions()


def test_a_paper_run_needs_a_journal_of_its_own(sample, tmp_path, capsys):
    kept = str(tmp_path / "paper.db")
    assert main(["paper", str(sample), *DAY, "--journal", kept]) == 0
    capsys.readouterr()
    assert main(["paper", str(sample), *DAY, "--journal", kept]) == 2
    assert "holds decisions already: a run starts a journal of its own" in capsys.readouterr().err


def test_a_team_that_cannot_run_says_why_and_runs_nothing(sample, capsys):
    data = yaml.safe_load(sample.read_text(encoding="utf-8"))
    data["agents"]["sentiment"]["model"] = "models/sentiment"
    data["agents"]["trader"]["model"] = "anthropic:claude-haiku-5-5"
    sample.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["backtest", str(sample)]) == 2
    err = capsys.readouterr().err
    assert "the team cannot run:" in err
    assert "agents.sentiment.model: no folder models/sentiment beside the configuration" in err


def test_a_bad_length_of_time_is_refused_by_the_parser(sample, capsys):
    with pytest.raises(SystemExit):
        main(["paper", str(sample), "--for", "a day"])
    assert "must be a whole number and a unit" in capsys.readouterr().err


ONE_DAY = ("--start", "2026-01-06T00:00:00Z", "--end", "2026-01-07T00:00:00Z")


def test_a_trader_of_two_assets_is_told_it_can_hold_twice_the_worth(sample, capsys):
    data = yaml.safe_load(sample.read_text(encoding="utf-8"))
    data["data"]["market"]["assets"] = {"BTC-USD": 95000, "ETH-USD": 3300}
    sample.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["backtest", str(sample), *ONE_DAY]) == 0
    said = lines(capsys.readouterr().out)
    assert said["leverage"] == "the trader can hold up to 2 times the worth, 1 of it in each of 2 assets"


def test_a_run_whose_model_cannot_answer_stops_says_why_and_ends_with_1(sample, capsys, monkeypatch):
    from milli_agents.runtime import models

    data = yaml.safe_load(sample.read_text(encoding="utf-8"))
    data["agents"]["sentiment"]["model"] = "anthropic:claude-haiku-5-5"
    sample.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-0123456789abcdef")

    def unreachable(*args, **kwargs):
        raise models.Unanswered("could not be reached")

    monkeypatch.setattr(models, "post_json", unreachable)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    assert main(["backtest", str(sample), *ONE_DAY]) == 1
    said = lines(capsys.readouterr().out)
    assert said["stopped"] == "at 2026-01-06T00:00:00Z, anthropic did not answer sentiment: could not be reached"
    assert said["decisions"] == "0" and said["moments"] == "1"
    assert main(["paper", str(sample), *DAY]) == 1
    said = lines(capsys.readouterr().out)
    assert said["stopped"] == "at 2026-01-20T00:00:00Z, anthropic did not answer sentiment: could not be reached"
