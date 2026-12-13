"""GRPO on a tiny model: an option for a slot that writes text. It is shown to run, to change the
model, to start from a parent, to choose its checkpoint by the validation slice, to record the
share of its steps that had no gradient, and to write its adapter as safetensors; not to learn
the market (spike RL-S1 found it unreliable; RL-9 looks for settings that learn).

The tiny model knows ten words, three of them the answers, and writes one token: so its answers
differ, and earn differently, often enough for a gradient. Its base's answers are quieted, so
its greedy answer means nothing; trained, it writes one of the three. The tests that
train need the rl-llm extra."""

from __future__ import annotations

import json

import extras
import pytest
import tiny_llm
from planted import ENV, market, round_of

from milli_agents.config import Grpo, Reward
from milli_rl.rewards import Judged, total
from milli_rl.trainers.grpo import reward_function, text_of

pytestmark = pytest.mark.portability

REWARDS = [Reward(fn="pnl_net"), Reward(fn="invalid_answer", weight=0.5)]
SETTINGS = {
    "lora_r": 8,
    "lora_alpha": 16,
    "learning_rate": 1e-2,
    "steps": 16,
    "prompts_per_step": 4,
    "num_generations": 4,
    "max_completion_length": 1,
}


def writer(**params) -> Grpo:
    return Grpo(algo="grpo", reward=REWARDS, env=ENV, params={**SETTINGS, **params})


def test_a_completion_s_text_is_read_from_each_form_trl_gives():
    assert text_of(" long ") == " long "
    assert text_of({"role": "assistant", "content": "short"}) == "short"
    assert text_of([{"role": "assistant", "content": "x"}, {"role": "assistant", "content": "flat"}]) == "flat"
    assert text_of([]) == "" and text_of(None) == ""


def test_the_reward_function_gives_what_the_library_gives_a_whole_known_word():
    _, _, rows, _ = round_of(market(1, 1.0), 1)
    reward = reward_function(writer())
    written = [json.dumps(row.as_data()) for row in rows[:4]]
    said = [" Long ", [{"role": "assistant", "content": "short"}], "long, then flat", "flat"]
    got = reward(said, episode=written, prompts=None)
    meanings = [1.0, -1.0, None, 0.0]
    for row, value, meaning in zip(rows[:4], got, meanings, strict=True):
        assert value == total(Judged.of(row.at, row.position, row.later, ENV), meaning, REWARDS)
    assert got[2] == -0.5  # no meaning: only invalid_answer judges it


@pytest.fixture(scope="module")
def rounds(tmp_path_factory):
    tiny_llm.need_extra()
    extras.need("rl-llm", "trl", "datasets")
    from milli_rl.trainers import run_round

    folder = tmp_path_factory.mktemp("grpo")
    made = market(1, 1.0, bars=600)
    train, check, rows, stretch = round_of(made, 1)
    # Answers quieted by 0.4: over seeds 1-11 no base answered meaningfully and every candidate
    # learned to, in 16 steps, asked as an analyst (a probe on the build host); seed 1 is one of them.
    base = tiny_llm.base(folder / "base", ["long flat short"], seed=1, quiet=["long", "flat", "short"], by=0.4)
    kwargs = {"train": train, "validation": check[:12], "scoring_rows": rows[:24], "scoring": stretch, "base": base}
    # A slot trained by grpo writes text, so its agent is an analyst, shown no position.
    asked = {"agent": "news", "role": "analyst"}
    first = run_round(writer(), folder / "round1", seed=1, accounts=4, **asked, **kwargs)
    second = run_round(
        writer(), folder / "round2", parent=folder / "round1" / "candidate", seed=2, accounts=4, **asked, **kwargs
    )
    return {"folder": folder, "base": base, "round1": first, "round2": second, "kwargs": kwargs}


def test_a_grpo_round_refuses_a_trader(tmp_path):
    from milli_rl.trainers import TrainingError, run_round

    with pytest.raises(TrainingError, match="grpo writes text, and a trader answers with a position: its agent is an"):
        run_round(writer(), tmp_path / "round", train=[], validation=[], scoring_rows=[])  # role trader by default


def test_grpo_changes_the_model_and_records_the_share_of_its_steps_without_a_gradient(rounds):
    done = rounds["round1"]
    training = done.record["training"]
    assert training["trainer"] == "grpo" and training["steps"] == 16
    assert len(training["curve"]) == 16  # one line a step, so that each step's gradient is seen
    # A step without a gradient is one where every prompt's answers earned the same.
    share = training["health"]["steps_without_gradient"]
    assert share == sum(1 for _, _, flat in training["curve"] if flat == 1.0) / 16 and share < 1
    # The base writes an answer that means nothing; the candidate one of the three answers.
    said = [d.answer for d in done.parent["single"].decisions if d.holds is not None]
    assert not said, f"the tiny base (seed 1, answers quieted) should answer nothing meaningful, but said {said}"
    assert all(d.answer in ("long", "flat", "short") for d in done.candidate["single"].decisions)
    assert done.record["differences"]["single"]["low"] > 0
    looked = training["validation"]
    assert [step for step, _ in looked] == list(range(17))
    assert training["chosen_step"] == max(looked, key=lambda one: (one[1], -one[0]))[0] > 0
    assert training["chosen_score"] == pytest.approx(dict(looked)[training["chosen_step"]], abs=1e-12)
    assert {"turnover", "spread"} <= set(training["health"])


class Stop(Exception):
    pass


def test_grpo_s_prompts_replay_earlier_rounds_episodes_by_the_replay_share(rounds, monkeypatch):
    import datasets

    from milli_rl.trainers import grpo, llm

    def caught(rows):  # the prompts GRPO would train on, before any training
        raise Stop(rows)

    monkeypatch.setattr(datasets.Dataset, "from_list", caught)
    now, earlier = rounds["kwargs"]["train"], round_of(market(2, 1.0, bars=600), 1)[0]
    model = llm.load(rounds["base"], None, writer().params, seed=1)
    with pytest.raises(Stop) as stopped:
        grpo.train(model, writer(), now, rounds["kwargs"]["validation"], earlier=earlier, seed=1)
    (prompts,) = stopped.value.args
    old = {json.dumps(r.as_data(), sort_keys=True) for r in earlier}
    # 16 steps of 4 prompts, 30% of them (19) replayed from the earlier round, the rest this round's.
    assert len(prompts) == 64 and sum(p["episode"] in old for p in prompts) == 19


def test_grpo_round_2_starts_from_round_1_s_adapter(rounds):
    first, second = rounds["round1"].record, rounds["round2"].record
    assert second["parent"]["digest"] == first["candidate"]["digest"]
    # Its parent's scores are round 1's candidate's, and its score on the validation slice before
    # its first step is the score round 1 chose its candidate by: the same weights.
    assert second["scores"]["parent"] == first["scores"]["candidate"]
    assert second["training"]["validation"][0][1] == pytest.approx(first["training"]["chosen_score"], abs=1e-12)


def test_grpo_writes_its_adapter_as_safetensors(rounds):
    candidate = rounds["folder"] / "round1" / "candidate"
    names = {p.name for p in candidate.iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors"} <= names
    assert not [n for n in names if n.endswith((".bin", ".pt", ".pth", ".pkl"))]
    assert set(rounds["round1"].record["scores"]["candidate"]) == {"single", "sequential"}


def test_grpo_trains_a_model_without_a_chat_template(rounds, tmp_path):
    from milli_rl.trainers import llm, run_round

    base = tiny_llm.base(tmp_path / "plain", ["long flat short"], seed=1, chat=False)
    model = llm.load(base, None, writer().params)
    assert model.render([{"role": "system", "content": "a b"}, {"role": "user", "content": "c"}]) == "a b\n\nc\n"
    kwargs = {**rounds["kwargs"], "base": base}
    done = run_round(writer(steps=2), tmp_path / "round", seed=1, accounts=4, agent="news", role="analyst", **kwargs)
    assert len(done.record["training"]["curve"]) == 2
    # It was asked as the agent runtime asks the news agent's slot, an analyst's.
    assert (done.record["agent"], done.record["role"]) == ("news", "analyst")
    assert done.record["prompt"] == "asking('news', 'analyst')"
