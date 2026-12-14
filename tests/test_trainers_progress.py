"""Progress lines: a job's client follows a round's reward curve while it trains.

With `MILLI_PROGRESS=1` the all-answers update and GRPO each print `milli-progress` and a line of
JSON on standard output, at most about a hundred a round besides the looks at the validation slice:
the step, the steps of the round, the batch's reward and, where the round looked, the validation
score. The same numbers are in `round.json` once the round ends. Without the variable nothing is
printed. The tests that train need the rl-llm extra."""

from __future__ import annotations

import json
import math

import extras
import pytest
import tiny_llm
from planted import ENV, market, round_of, slot

from milli_agents.config import Grpo, Reward
from milli_rl.trainers import PROGRESS_ENV, PROGRESS_MARK, PROGRESS_POINTS, progress
from milli_rl.trainers.all_answers import CHECKS

pytestmark = pytest.mark.portability


def lines(out: str) -> list[dict]:
    said = [line for line in out.splitlines() if line.startswith(PROGRESS_MARK)]
    return [json.loads(line[len(PROGRESS_MARK) :]) for line in said]


def test_nothing_is_printed_unless_the_variable_is_1(monkeypatch, capsys):
    for value in (None, "", "0", "true", "yes", " 1"):
        if value is None:
            monkeypatch.delenv(PROGRESS_ENV, raising=False)
        else:
            monkeypatch.setenv(PROGRESS_ENV, value)
        progress("all_answers", 1, 10, reward=0.5)
    assert capsys.readouterr().out == ""


def test_a_line_is_one_object_of_json_with_numbers_that_are_not_finite_as_null(monkeypatch, capsys):
    monkeypatch.setenv(PROGRESS_ENV, "1")
    progress("grpo", 3, 10, reward=float("nan"), validation=float("inf"), zero_std=None, spread=0.25)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith(PROGRESS_MARK)
    assert lines(out) == [
        {"trainer": "grpo", "step": 3, "steps": 10, "reward": None, "validation": None}
        | {"zero_std": None, "spread": 0.25}
    ]
    assert list(json.loads(out[len(PROGRESS_MARK) :])) == sorted(json.loads(out[len(PROGRESS_MARK) :]))


def test_a_number_too_large_for_a_float_is_null_and_a_step_must_be_a_whole_number(monkeypatch, capsys):
    monkeypatch.setenv(PROGRESS_ENV, "1")
    progress("all_answers", 2, 4, reward=10**400)
    assert lines(capsys.readouterr().out)[0]["reward"] is None
    with pytest.raises(TypeError):
        progress("all_answers", 2.5, 4)


def test_the_all_answers_update_prints_its_curve_and_its_looks(tmp_path, monkeypatch, capsys):
    tiny_llm.need_extra()
    from milli_rl.trainers import run_round

    made = market(1, 1.0, bars=600)
    train, check, rows, stretch = round_of(made, 1)
    base = tiny_llm.base(tmp_path / "base", ["long flat short"], seed=1)
    steps = 250  # more steps than points, so that the lines are thinned
    monkeypatch.setenv(PROGRESS_ENV, "1")
    done = run_round(
        slot(lora_r=8, lora_alpha=16, learning_rate=3e-3, steps=steps, states_per_step=8),
        tmp_path / "round",
        train=train,
        validation=check[:12],
        scoring_rows=rows[:12],
        scoring=stretch,
        base=base,
        seed=1,
        accounts=2,
    )
    said = lines(capsys.readouterr().out)
    training = done.record["training"]
    assert all(one["trainer"] == "all_answers" and one["steps"] == steps for one in said)
    taken = [one["step"] for one in said]
    assert taken == sorted(set(taken)) and taken[0] == 0 and taken[-1] == steps
    assert len(said) <= PROGRESS_POINTS + CHECKS + 1
    # Every look at the validation slice is printed with its score, step 0 included.
    looks = [[one["step"], one["validation"]] for one in said if "validation" in one]
    assert looks == [[step, pytest.approx(score, abs=1e-12)] for step, score in training["validation"]]
    # The batch's reward on the steps the curve keeps is the curve's.
    printed = {one["step"]: one["reward"] for one in said if "reward" in one}
    assert {step for step, _, _ in training["curve"]} <= set(printed)
    for step, reward, _ in training["curve"]:
        assert printed[step] == pytest.approx(reward, abs=1e-12)
    assert all(math.isfinite(one["reward"]) for one in said if "reward" in one)
    assert len(printed) >= steps // math.ceil(steps / PROGRESS_POINTS)


def test_grpo_prints_its_curve_and_its_looks(tmp_path, monkeypatch, capsys):
    tiny_llm.need_extra()
    extras.need("rl-llm", "trl", "datasets")
    from milli_rl.trainers import run_round

    made = market(1, 1.0, bars=600)
    train, check, rows, stretch = round_of(made, 1)
    base = tiny_llm.base(tmp_path / "base", ["long flat short"], seed=1, quiet=["long", "flat", "short"], by=0.4)
    params = {"lora_r": 8, "lora_alpha": 16, "learning_rate": 1e-2, "steps": 6, "prompts_per_step": 2}
    writer = Grpo(
        algo="grpo",
        reward=[Reward(fn="pnl_net"), Reward(fn="invalid_answer", weight=0.5)],
        env=ENV,
        params={**params, "num_generations": 4, "max_completion_length": 1},
    )
    monkeypatch.setenv(PROGRESS_ENV, "1")
    done = run_round(
        writer,
        tmp_path / "round",
        train=train,
        validation=check[:8],
        scoring_rows=rows[:8],
        scoring=stretch,
        base=base,
        seed=1,
        accounts=2,
        agent="news",
        role="analyst",
    )
    said = lines(capsys.readouterr().out)
    training = done.record["training"]
    assert all(one["trainer"] == "grpo" and one["steps"] == 6 for one in said)
    looks = [[one["step"], one["validation"]] for one in said if "validation" in one]
    assert looks == [[step, pytest.approx(score, abs=1e-12)] for step, score in training["validation"]]
    curve = [[one["step"], one["reward"], one["zero_std"]] for one in said if "reward" in one]
    assert curve == [[step, pytest.approx(reward, abs=1e-12), flat] for step, reward, flat in training["curve"]]
    assert [step for step, _, _ in curve] == list(range(1, 7))
