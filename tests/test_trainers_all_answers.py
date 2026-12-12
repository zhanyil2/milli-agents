"""The all-answers update on a tiny model: RL-6's "done when".

"On a tiny model the all-answers update learns a planted signal in each of five seeded runs and
does not on noise; round 2 starts from round 1 and follows a changed signal."

Each seed makes its own markets (`planted`): one whose notes are right, one later whose notes
are wrong (the changed signal) and one whose notes are noise, and its own tiny model. Round 1
trains on the first, round 2 starts from round 1's candidate as written to disk and trains on
the second with 30% of round 1's episodes replayed (the default `replay_share`), and a round
on the noise starts from the base. Each is scored against its parent on a later window it
never saw, in single states and in a sequential replay of 20 paper accounts.

These tests need the rl-llm extra; without it they are skipped, with the reason.
"""

from __future__ import annotations

import json

import pytest
import tiny_llm
from planted import market, notes, round_of, slot

from milli_rl.prompts import messages, render
from milli_rl.scoring import walk
from milli_rl.trainers.all_answers import draw
from milli_rl.trainers.llm import TRADER, asking

pytestmark = pytest.mark.portability

SEEDS = (1, 2, 3, 4, 5)
SETTINGS = {"lora_r": 8, "lora_alpha": 16, "learning_rate": 3e-3, "steps": 150, "states_per_step": 32}


def following(decisions, said, way=1) -> float:
    return sum(1 for d in decisions if d.holds is not None and d.holds == way * said[d.at]) / len(decisions)


def texts(*parts):
    return [m["content"] for rows in parts for r in rows for m in TRADER(r.state, r.position, slot().answers)]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every seed's three rounds, run once for the tests of this file."""
    tiny_llm.need_extra()
    from milli_rl.trainers import run_round

    done = {}
    trader = slot(**SETTINGS)
    for seed in SEEDS:
        folder = tmp_path_factory.mktemp(f"seed{seed}")
        right = market(seed, 1.0)
        changed = market(seed + 100, 0.0, start="2026-03-10T00:00:00Z")
        noise = market(seed + 200, 0.5)
        a, b, n = round_of(right, seed), round_of(changed, seed), round_of(noise, seed)
        base = tiny_llm.base(folder / "base", texts(*a[:3], *b[:3], *n[:3]), seed=seed)

        def one(name, parts, parent=None, earlier=(), folder=folder, base=base, seed=seed):
            train, check, rows, stretch = parts
            return run_round(
                trader,
                folder / name,
                train=train,
                validation=check,
                scoring_rows=rows,
                scoring=stretch,
                base=base,
                parent=parent,
                earlier=earlier,
                seed=seed,
            )

        first = one("round1", a)
        second = one("round2", b, parent=folder / "round1" / "candidate", earlier=a[0])
        noisy = one("noise", n)
        done[seed] = {
            "folder": folder,
            "base": base,
            "markets": (right, changed, noise),
            "parts": (a, b, n),
            "round1": first,
            "round2": second,
            "noise": noisy,
        }
    return done


def test_the_update_learns_a_planted_signal_in_each_of_five_seeded_runs(runs):
    for seed, run in runs.items():
        said, made = notes(run["markets"][0]), run["round1"]
        # On the scoring window, which it never saw, it holds the side the note says...
        assert following(made.candidate["single"].decisions, said) >= 0.95, seed
        assert following(made.candidate["sequential"].decisions, said) >= 0.95, seed
        # ...and its own paper accounts earn more than its parent's, beyond resampling noise.
        gain = made.record["differences"]["sequential"]
        assert gain["low"] > 0.05, (seed, gain)
        assert made.record["differences"]["single"]["low"] > 0, seed


def test_it_does_not_learn_on_noise(runs):
    for seed, run in runs.items():
        said, made = notes(run["markets"][2]), run["noise"]
        assert following(made.candidate["single"].decisions, said) <= 0.65, seed
        gain = made.record["differences"]["sequential"]
        assert not gain["low"] > 0, (seed, gain)  # never shown better than its parent
        # No checkpoint did clearly better on the validation slice than the parent did: 0.01 is
        # about four standard errors of a mean over the slice's ~74 decisions of ±2% each.
        scores = [score for _, score in made.record["training"]["validation"]]
        assert max(scores) - scores[0] < 0.01, (seed, scores)


def test_round_2_starts_from_round_1_and_follows_a_changed_signal(runs):
    for seed, run in runs.items():
        made, parent = run["round2"], run["round1"]
        # It started from what round 1 wrote: the same weights, by their digest.
        assert made.record["parent"]["digest"] == parent.record["candidate"]["digest"], seed
        assert made.record["parent"]["path"].endswith("candidate") and made.record["training"]["earlier_episodes"] > 0
        # Its parent, round 1's candidate, still reads the notes the old way on the new market...
        said = notes(run["markets"][1])
        assert following(made.parent["single"].decisions, said, way=1) >= 0.95, seed
        # ...and it now holds the other side, and its accounts earn more than its parent's.
        assert following(made.candidate["single"].decisions, said, way=-1) >= 0.95, seed
        assert following(made.candidate["sequential"].decisions, said, way=-1) >= 0.9, seed
        assert made.record["differences"]["sequential"]["low"] > 0.1, seed


def test_a_round_records_its_turnover_the_spread_of_its_answers_and_steps_without_gradient(runs):
    run = runs[SEEDS[0]]
    written = json.loads((run["folder"] / "round1" / "round.json").read_text("utf-8"))
    assert written == run["round1"].record
    health = written["training"]["health"]
    assert set(health) == {"turnover", "spread", "steps_without_gradient"}
    assert health["steps_without_gradient"] == 0.0  # every batch had answers that earned differently
    assert set(health["spread"]["answers"]) == {"long", "short"} and 0.9 < health["spread"]["entropy_bits"] <= 1.0
    # Asked at each moment with what its own answers hold, it changes sides with the notes: about
    # once in two moments, a trade of 2 each time. One that kept a side would trade about 0.
    assert 0.6 < health["turnover"] < 1.4
    for who in ("parent", "candidate"):
        for kind in ("single", "sequential"):
            scored = written["scores"][who][kind]
            assert {"mean", "turnover", "spread", "units"} <= set(scored)
    assert len(written["scores"]["candidate"]["sequential"]["accounts"]) == 20
    assert (
        written["training"]["chosen_step"]
        == max(written["training"]["validation"], key=lambda looked: (looked[1], -looked[0]))[0]
    )
    assert written["algo"] == "all_answers" and written["parent"] == "base" and written["seed"] == SEEDS[0]
    assert written["training"]["update"] == "advantage"  # the default
    assert [step for step, _ in written["training"]["validation"]] == list(range(0, 151, 15))
    assert {"torch", "transformers", "peft"} <= set(written["libraries"])


def test_the_weights_written_are_those_the_validation_slice_chose(runs):
    for seed, run in runs.items():
        for name in ("round1", "round2", "noise"):
            training = run[name].record["training"]
            looked = dict((step, score) for step, score in training["validation"])
            assert training["chosen_score"] == pytest.approx(looked[training["chosen_step"]], abs=1e-12), (seed, name)


def test_replayed_episodes_are_learned_from_with_their_own_rewards(runs):
    from milli_rl.scoring import single
    from milli_rl.trainers import llm
    from milli_rl.trainers.all_answers import train

    run = runs[SEEDS[0]]
    (right, check, rows, _), _, (noise, *_) = run["parts"]
    # This round's episodes are noise; nine in ten of each batch are replayed from a round whose
    # notes were right. It learns the notes only from the replayed ones, with their own rewards.
    replaying = slot(**SETTINGS).model_copy(update={"replay_share": 0.9})
    model = llm.load(run["base"], None, replaying.params, seed=SEEDS[0])
    done = train(model, replaying, noise, check, earlier=right, seed=SEEDS[0])
    assert done.record["earlier_episodes"] == len(right) and done.record["replay_share"] == 0.9
    scored = single(llm.decider(done.llm, replaying, TRADER), rows, replaying)
    assert following(scored.decisions, notes(run["markets"][0])) >= 0.9


def test_a_round_s_parts_must_follow_one_another_by_a_horizon(tmp_path):
    from milli_rl.trainers import TrainingError, check_order, run_round

    made = market(1, 1.0, bars=300)
    train, check, rows, stretch = round_of(made, 1)
    trader = slot()
    check_order(trader, train, check, rows, stretch, earlier=train)  # as `slices` cuts them
    with pytest.raises(TrainingError, match="the training part reads prices up to .*, after the validation part"):
        check_order(trader, train, train, rows, stretch)
    with pytest.raises(TrainingError, match="earlier rounds' replayed part reads prices up to"):
        check_order(trader, train, check, rows, stretch, earlier=rows)
    with pytest.raises(TrainingError, match="the validation part reads prices up to .*, after the scoring episodes"):
        check_order(trader, train, check, check, stretch)
    # A training episode reads prices a horizon (3h, a step here) after it: one whose horizon
    # ends where validation starts is allowed, one whose horizon runs past it is not.
    check_order(trader, [*train, check[0]], check[1:], rows, stretch)
    with pytest.raises(TrainingError, match="the training part"):
        check_order(trader, [*train, check[0], check[1]], check[1:], rows, stretch)
    # run_round checks before it loads anything.
    with pytest.raises(TrainingError, match="the training part reads prices up to"):
        run_round(trader, tmp_path / "round", train=train, validation=train, scoring_rows=rows, base=None)


def test_a_slot_is_asked_with_the_agent_runtime_s_own_messages():
    made = market(1, 1.0, bars=60)
    row = round_of(made, 1)[0][0]
    answers = slot().answers
    assert TRADER(row.state, 0.5, answers) == messages("trader", row.state, answers, 0.5)
    assert asking("boss", "trader")(row.state, 0.5, answers) == messages("boss", row.state, answers, 0.5)
    # The runtime shows the account's position to the trader only: an analyst learns without it.
    news = asking("news", "analyst")
    assert news(row.state, 0.5, answers) == messages("news", row.state, answers, None)
    # A slot that writes text has no answers, and is asked for its decision.
    assert news(row.state, 0.5, None) == messages("news", row.state, (), None)
    assert (
        news(row.state, 0.5, None)[0]["content"]
        == "You are the news agent of a trading team. Answer with your decision."
    )
    assert (news.__qualname__, TRADER.__qualname__) == ("asking('news', 'analyst')", "asking('trader', 'trader')")
    with pytest.raises(ValueError, match="role 'Trader': an agent's role is analyst or trader"):
        asking("boss", "Trader")
    # The share held to two places, as training draws it: a share after costs reads the same.
    assert TRADER(row.state, 0.9966978011010003, answers) == messages("trader", row.state, answers, 1.0)
    assert TRADER(row.state, -0.001, answers) == messages("trader", row.state, answers, 0.0)
    assert TRADER(row.state, None, answers) == messages("trader", row.state, answers, None)


def test_a_batch_s_loss_is_the_one_the_docstring_writes():
    tiny_llm.need_extra()
    import math

    import torch

    from milli_rl.trainers.all_answers import loss_of

    p = [[0.5, 0.25, 0.125], [0.1, 0.2, 0.3]]  # out of the whole vocabulary: they need not sum to 1
    reward = [[1.0, 0.0, 0.0], [0.0, 0.0, 3.0]]  # rows whose means are not 0
    values = [r for row in reward for r in row]
    std = math.sqrt(sum((r - sum(values) / 6) ** 2 for r in values) / 5)  # the batch's, as torch's std

    def by_hand(update):
        total = 0.0
        for row_p, row_r in zip(p, reward, strict=True):
            mass, middle = sum(row_p), sum(row_r) / 3
            for pi, ri in zip(row_p, row_r, strict=True):
                moved = math.log(pi / mass) if update == "advantage" else pi / mass
                total -= (ri - middle) / (std + 1e-6) * moved / 2
            total -= math.log(mass) / 2
        return total

    for update in ("advantage", "expected"):
        loss, policy, mass, flat = loss_of(torch, torch.tensor(p).log(), torch.tensor(reward), update)
        assert float(loss) == pytest.approx(by_hand(update), rel=1e-5) and not flat
    assert policy[0].tolist() == pytest.approx([0.5 / 0.875, 0.25 / 0.875, 0.125 / 0.875], rel=1e-5)
    assert mass.tolist() == pytest.approx([0.875, 0.6], rel=1e-5)
    # Every answer earned the same in each episode: no reward gradient, only the mass term.
    loss, _, _, flat = loss_of(torch, torch.tensor(p).log(), torch.tensor([[2.0] * 3, [-1.0] * 3]), "advantage")
    assert flat and float(loss) == pytest.approx(-(math.log(0.875) + math.log(0.6)) / 2, rel=1e-5)


def test_the_spike_update_is_kept_as_an_option_and_learns_the_planted_signal_too(runs, tmp_path):
    from milli_rl.trainers import run_round

    run = runs[SEEDS[0]]
    train, check, rows, stretch = run["parts"][0]
    made = run_round(
        slot(**SETTINGS, update="expected"),
        tmp_path / "round1",
        train=train,
        validation=check,
        scoring_rows=rows,
        scoring=stretch,
        base=run["base"],
        seed=SEEDS[0],
    )
    assert made.record["training"]["update"] == "expected"
    assert made.record["candidate"]["digest"] != run["round1"].record["candidate"]["digest"]  # it trained otherwise
    assert following(made.candidate["single"].decisions, notes(run["markets"][0])) >= 0.95
    assert made.record["differences"]["sequential"]["low"] > 0.05


def test_the_candidate_is_written_as_safetensors_and_answers_the_same_when_loaded_again(runs):
    from milli_rl.trainers import digest_of_folder, llm

    run = runs[SEEDS[0]]
    candidate = run["folder"] / "round1" / "candidate"
    names = sorted(p.name for p in candidate.iterdir())
    assert names == ["README.md", "adapter_config.json", "adapter_model.safetensors"] or names == [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    assert digest_of_folder(candidate) == run["round1"].record["candidate"]["digest"]
    trader = slot(**SETTINGS)
    again = llm.load(run["base"], candidate, trader.params, seed=99)
    rows = run["parts"][0][2]
    decide = llm.decider(again, trader, TRADER)
    answers = decide([(r.state, r.position) for r in rows])
    assert answers == [d.answer for d in run["round1"].candidate["single"].decisions]
    # Its health is that of these weights on the validation slice, each moment asked with its own share.
    health = run["round1"].record["training"]["health"]
    walked = walk(decide, run["parts"][0][1], trader)
    assert health["turnover"] == pytest.approx(walked.turnover, abs=1e-12) and health["spread"] == walked.spread


def test_going_back_to_weights_the_model_does_not_have_is_refused(tmp_path):
    tiny_llm.need_extra()
    import torch

    from milli_rl.trainers import TrainingError, llm

    model = llm.load(tiny_llm.base(tmp_path / "base", ["long flat short"], seed=0), None, slot(**SETTINGS).params)
    kept = model.trainable()
    model.restore(kept)
    with pytest.raises(TrainingError, match="1 of the .* weights to go back to are not in the model, such as module."):
        model.restore({**kept, "module.wrapped": torch.zeros(1)})


def test_answers_that_share_a_first_token_are_refused(tmp_path):
    tiny_llm.need_extra()
    from milli_rl.trainers import TrainingError, llm

    base = tiny_llm.base(tmp_path / "base", ["long flat short"], seed=0)
    model = llm.load(base, None, slot(**SETTINGS).params)
    assert len(set(model.first_tokens(["long", "flat", "short"]))) == 3
    # The text a model reads is the runtime's rendering of the messages.
    said = TRADER(round_of(market(1, 1.0, bars=60), 1)[0][0].state, 1.0, ["long", "flat", "short"])
    assert model.render(said) == render(model.tokenizer, said) and model.render(said).endswith("assistant :")
    with pytest.raises(TrainingError, match="'long' and 'long now' begin with the same token"):
        model.first_tokens(["long", "long now"])


def test_a_parent_with_another_adapter_size_is_refused(runs):
    from milli_rl.trainers import TrainingError, llm

    run = runs[SEEDS[0]]
    other = slot(**{**SETTINGS, "lora_r": 4, "lora_alpha": 8})
    with pytest.raises(TrainingError, match="has lora_r 8 and lora_alpha 16, and the slot says 4 and 8"):
        llm.load(run["base"], run["folder"] / "round1" / "candidate", other.params)
    with pytest.raises(TrainingError, match="holds no adapter"):
        llm.load(run["base"], run["folder"], other.params)


def test_a_round_writes_into_a_folder_of_its_own(runs):
    from milli_rl.trainers import TrainingError, run_round

    run = runs[SEEDS[0]]
    train, check, rows, stretch = run["parts"][0]
    with pytest.raises(TrainingError, match="is not empty"):
        run_round(
            slot(**SETTINGS),
            run["folder"] / "round1",
            train=train,
            validation=check,
            scoring_rows=rows,
            base=run["base"],
        )


def test_a_step_whose_answers_all_earn_the_same_counts_as_a_step_without_gradient(runs):
    from milli_agents.config import AllAnswers, Reward
    from milli_rl.trainers import llm
    from milli_rl.trainers.all_answers import train

    run = runs[SEEDS[0]]
    rows, check = run["parts"][0][0], run["parts"][0][1]
    # Rewarded only for answering a word it knows: every allowed answer earns 0, in every step.
    judge = AllAnswers(
        algo="all_answers",
        answers=["long", "flat", "short"],
        reward=[Reward(fn="invalid_answer")],
        env=slot().env,
        params={**SETTINGS, "steps": 20, "states_per_step": 8},
    )
    done = train(llm.load(run["base"], None, judge.params), judge, rows, check[:20])
    assert done.record["health"]["steps_without_gradient"] == 1.0
    # The validation slice is looked at before the first step and every tenth of the steps.
    assert [step for step, _ in done.record["validation"]] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]


def test_a_loss_that_is_no_longer_a_number_stops_the_round_with_the_step(runs):
    from milli_rl.trainers import TrainingError, llm
    from milli_rl.trainers.all_answers import train

    run = runs[SEEDS[0]]
    rows, check = run["parts"][0][0], run["parts"][0][1][:8]
    # 20 steps check the validation slice every 2: step 2's loss comes before any check.
    wild = slot(**{**SETTINGS, "learning_rate": 1e30, "steps": 20, "states_per_step": 8})
    with pytest.raises(TrainingError, match=r"the loss is not a finite number at step 2 "):
        train(llm.load(run["base"], None, wild.params), wild, rows, check)
    # After the last step there is no loss to look at: the validation slice's scores are.
    once = slot(**{**SETTINGS, "learning_rate": 1e30, "steps": 1, "states_per_step": 8})
    with pytest.raises(TrainingError, match="scores on the validation slice are not finite numbers"):
        train(llm.load(run["base"], None, once.params), once, rows, check)


def test_weights_must_be_one_number_of_0_or_more_for_each_episode(runs):
    from milli_rl.trainers import TrainingError, llm
    from milli_rl.trainers.all_answers import train

    run = runs[SEEDS[0]]
    rows, check = run["parts"][0][0][:4], run["parts"][0][1][:4]
    model = llm.load(run["base"], None, slot(**SETTINGS).params)
    for weights in ([1.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, float("nan"), 1.0, 1.0]):
        with pytest.raises(TrainingError, match="weights must be one number of 0 or more for each of the 4"):
            train(model, slot(**SETTINGS), rows, check, weights=weights)


def test_a_step_draws_the_replayed_share_from_earlier_rounds_and_the_rest_by_weight():
    import random

    rng = random.Random(0)
    picked = draw(rng, 32, now=10, before=5, share=0.3, weights=None)
    assert sum(1 for old, _ in picked if old) == 10 and all(n < 5 for old, n in picked if old)
    assert draw(random.Random(0), 32, now=10, before=0, share=0.3, weights=None) == [
        (False, n) for _, n in draw(random.Random(0), 32, now=10, before=0, share=0.0, weights=None)
    ]
    weighted = draw(random.Random(1), 1000, now=3, before=0, share=0.3, weights=[0.0, 1.0, 3.0])
    counts = [sum(1 for _, n in weighted if n == k) for k in range(3)]
    assert counts[0] == 0 and 2.4 < counts[2] / counts[1] < 3.6
