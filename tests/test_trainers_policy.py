"""PPO and SAC for a policy slot, step by step on the replayed market. The tests that train need
the rl-policy extra; without it they are skipped, with the reason."""

from __future__ import annotations

import json
from datetime import timedelta

import extras
import pytest
from hand_market import market as hand
from hand_market import t

from milli_agents.config import Env, Ppo, Reward, Sac
from milli_agents.journal import utc
from milli_agents.market import Market
from milli_agents.sources import Bar
from milli_rl.features import vector
from milli_rl.scoring import Stretch
from milli_rl.trainers.policy import width

pytestmark = pytest.mark.portability

HOUR = timedelta(hours=1)
START = utc("2026-01-05T00:00:00Z")
ENV = Env(step="1h", horizon="2h", bars_shown=3, fees_bps=5, slippage_bps=2)  # a price after the fill


def need_extra():
    extras.need(
        "rl-policy", "torch", "stable_baselines3", "gymnasium", "safetensors", "onnx", "onnxscript", "onnxruntime"
    )


def onnx_shares(path, cases, bars: int) -> list[float]:
    """What the policy in the ONNX file at `path` answers, run as the agent runtime runs it: one
    state at a time, shown `milli_rl.features.vector`, its first output the share."""
    import numpy as np
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    given = session.get_inputs()[0]
    run = (session.run(None, {given.name: np.asarray([vector(s, p, bars)], np.float32)})[0] for s, p in cases)
    return [float(np.asarray(out).reshape(-1)[0]) for out in run]


def rising(hours: int = 240, by: float = 0.01) -> Market:
    """A price that rises by `by` every hour: holding long is all there is to learn."""
    closes = [100.0 * (1 + by) ** n for n in range(1, hours + 1)]
    return Market([Bar("AAA", START + (n + 1) * HOUR, close, start=START + n * HOUR) for n, close in enumerate(closes)])


def stretch(made, a: int, b: int) -> Stretch:
    return Stretch(made, "AAA", START + a * HOUR, START + b * HOUR)


def ppo(**params) -> Ppo:
    settings = {"learning_rate": 1e-3, "total_timesteps": 3000, "net_arch": [16, 16], **params}
    return Ppo(algo="ppo", reward=[Reward(fn="pnl_net")], env=ENV, params=settings)


def sac(**params) -> Sac:
    settings = {"learning_rate": 1e-3, "total_timesteps": 400, "net_arch": [16, 16], **params}
    return Sac(algo="sac", reward=[Reward(fn="pnl_net")], env=ENV, params=settings)


def test_a_policy_sees_the_agent_runtime_s_numbers():
    # milli_rl.features.vector (RL-5's): at 12:00 the last three closes of BTC are A's 100, B's
    # 110 and C's 105, moves of +10% and -4.545...%, and the share held comes last.
    state = hand().view(t("12:00")).state("BTC", bars=3)
    assert vector(state, 0.5, 3) == pytest.approx([0.1, 105 / 110 - 1, 0.5], abs=1e-12)
    one_move = hand().view(t("11:00")).state("BTC", bars=3)  # A and B: one move, the latest last
    assert vector(one_move, 0.0, 3) == pytest.approx([0.0, 0.1, 0.0], abs=1e-12)
    # As many numbers as features.size gives for the bars shown.
    assert width(ppo()) == 3 and width(Ppo(algo="ppo", reward=[Reward(fn="pnl_net")], env=Env(bars_shown=1))) == 1


def test_an_episode_of_training_replays_an_earlier_round_s_stretch_by_the_replay_share():
    need_extra()
    from milli_rl.trainers.policy import market_env

    made = rising()
    now, old = [stretch(made, 2, 50)], [stretch(made, 60, 100), stretch(made, 110, 150)]
    never = market_env(ppo().model_copy(update={"replay_share": 0.0}), now, old, seed=0)
    for _ in range(20):
        seen, _ = never.reset()
        assert never.env in never.now and seen.shape == (3,)
    mixed = market_env(ppo(), now, old, seed=0)  # the default share, 0.3
    picked = []
    for _ in range(400):
        mixed.reset()
        picked.append(mixed.env in mixed.old)
    assert 0.25 < sum(picked) / 400 < 0.35
    assert market_env(ppo(), now, (), seed=0).reset()[0].shape == (3,)  # no earlier round: this one's


def test_a_policy_is_shown_in_training_the_share_it_is_shown_in_scoring():
    need_extra()
    from milli_rl.trainers.policy import market_env

    # A step of half a bar: an order waits a step for its bar. Like `sequential`, training shows
    # the share held with it counted, not the none filled yet.
    half = ppo().model_copy(update={"env": ENV.model_copy(update={"step": "30m"})})
    env = market_env(half, [stretch(rising(), 2, 20)], seed=0)
    env.reset()
    seen, *_ = env.step([1.0])
    assert env.env.broker.account(env.env._now).positions.get("AAA", 0.0) == 0.0  # not filled yet
    assert seen[-1] == pytest.approx(1.0, abs=0.01)


@pytest.fixture(scope="module")
def ppo_round(tmp_path_factory):
    need_extra()
    from milli_rl.episodes import build
    from milli_rl.trainers import run_round

    folder = tmp_path_factory.mktemp("ppo")
    made = rising()
    slot = ppo()
    rows = build(made, "AAA", START + 200 * HOUR, START + 230 * HOUR, ENV, positions=(0.0,), rewards=slot.reward).rows
    done = run_round(
        slot,
        folder / "round1",
        train=[stretch(made, 2, 150)],
        validation=stretch(made, 152, 190),
        scoring_rows=rows,
        scoring=stretch(made, 200, 230),
        seed=3,
        accounts=3,
    )
    return {"folder": folder, "made": made, "round": done, "rows": rows}


def test_ppo_learns_to_hold_a_rising_price(ppo_round):
    done = ppo_round["round"]
    candidate, parent = done.candidate["sequential"], done.parent["sequential"]
    assert candidate.spread["mean"] > 0.8 and candidate.spread["long"] > 0.9
    assert candidate.mean > parent.mean + 0.05
    assert done.record["differences"]["sequential"]["low"] > 0
    training = done.record["training"]
    assert training["chosen_step"] > 0
    # The weights written are those the validation stretch chose: they earn there what was seen.
    looked = {step: score for step, score in training["validation"]}
    assert training["chosen_score"] == pytest.approx(looked[training["chosen_step"]], abs=1e-12)


def test_a_policy_is_written_as_safetensors_and_loads_back_the_same(ppo_round):
    from milli_rl.trainers import policy

    candidate = ppo_round["folder"] / "round1" / "candidate"
    assert sorted(p.name for p in candidate.iterdir()) == ["policy.json", "policy.onnx", "policy.safetensors"]
    settings = json.loads((candidate / "policy.json").read_text("utf-8"))
    assert settings == {
        "algo": "ppo",
        "bars_shown": 3,
        "features": 3,
        "features_version": 1,
        "format": "milli-agents policy, version 1",
        "net_arch": [16, 16],
        "reward_scale": 100.0,
    }
    again = policy.load(ppo(), candidate, seed=11)
    cases = [(row.state, row.position) for row in ppo_round["rows"]]
    assert policy.decider(again)(cases) == [d.answer for d in ppo_round["round"].candidate["single"].decisions]


def test_a_policy_is_exported_as_onnx_as_the_agent_runtime_runs_it(ppo_round, tmp_path, monkeypatch):
    need_extra()
    import onnx
    import onnxruntime
    import torch

    from milli_rl.features import VERSION
    from milli_rl.trainers import policy

    candidate = ppo_round["folder"] / "round1" / "candidate"
    exported = onnx.load(str(candidate / "policy.onnx"))
    # Once, at model level (ModelProto's metadata_props): the agent runtime refuses it missing or twice.
    assert [(m.key, m.value) for m in exported.metadata_props] == [("features_version", str(VERSION))]
    # Opset 18 and IR 10 at most: what the oldest onnxruntime the agent runtime allows (1.18) reads.
    assert [(o.domain, o.version) for o in exported.opset_import] == [("", 18)] and exported.ir_version <= 10
    assert not [
        p for p in candidate.iterdir() if p.suffix not in (".json", ".onnx", ".safetensors")
    ]  # no external data
    session = onnxruntime.InferenceSession(str(candidate / "policy.onnx"), providers=["CPUExecutionProvider"])
    (given,), (gives,) = session.get_inputs(), session.get_outputs()
    assert (given.type, given.shape, gives.type, gives.shape) == ("tensor(float)", [1, 3], "tensor(float)", [1, 1])
    # It answers what scoring scored: the decider's deterministic share, clipped to -1..1. The
    # trained candidate is long nearly everywhere, so new policies of both kinds are checked too.
    rows = ppo_round["rows"]
    cases = [(row.state, row.position) for row in rows] + [
        (row.state, held) for row in rows[:6] for held in (-1.3, 0.37)
    ]
    trained = policy.load(ppo(), candidate, seed=11)
    assert onnx_shares(candidate / "policy.onnx", cases, 3) == pytest.approx(policy.decider(trained)(cases), abs=1e-6)
    # The round records the exporter's libraries.
    assert {"onnx", "onnxruntime", "onnxscript", "torch"} <= set(ppo_round["round"].record["libraries"])
    for make in (ppo, sac):
        new = policy.load(make(), None, seed=5)
        monkeypatch.setattr(torch.distributions.Distribution, "_validate_args", True)
        new.save(tmp_path / make.__name__)
        assert torch.distributions.Distribution._validate_args is True  # turned off for the export only
        shares = onnx_shares(tmp_path / make.__name__ / "policy.onnx", cases, 3)
        assert shares == pytest.approx(policy.decider(new)(cases), abs=1e-6)
        # Shares that differ and sit at no bound, so that the numbers themselves are compared.
        assert len({round(s, 4) for s in shares}) >= 3 and max(abs(s) for s in shares) < 0.99


def test_a_policy_whose_onnx_answers_otherwise_is_not_written(tmp_path, monkeypatch):
    need_extra()
    from milli_rl.trainers import TrainingError, policy

    new = policy.load(ppo(), None, seed=5)
    share = policy.deterministic_share
    monkeypatch.setattr(policy, "deterministic_share", lambda model, seen: share(model, seen) * 0.5)
    with pytest.raises(TrainingError, match="policy.onnx does not answer as the policy does: by up to "):
        new.save(tmp_path / "half")
    assert not (tmp_path / "half" / "policy.onnx").exists()
    # Nor one that onnxruntime cannot run.
    import onnxruntime

    def refused(*args, **kwargs):
        raise RuntimeError("no session")

    monkeypatch.setattr(policy, "deterministic_share", share)
    monkeypatch.setattr(onnxruntime, "InferenceSession", refused)
    with pytest.raises(TrainingError, match="policy.onnx could not be written and checked: RuntimeError: no session"):
        new.save(tmp_path / "unrun")
    assert not (tmp_path / "unrun" / "policy.onnx").exists()


def test_a_policy_round_without_the_exporter_stops_before_training(ppo_round, tmp_path, monkeypatch):
    import sys

    from milli_rl.trainers import TrainingError, run_round

    made = ppo_round["made"]
    monkeypatch.setitem(sys.modules, "onnxscript", None)  # as if it were not installed
    with pytest.raises(TrainingError, match=r"a policy slot needs the rl-policy extra \(onnxscript is not installed\)"):
        run_round(
            ppo(),
            tmp_path / "round",
            train=[stretch(made, 2, 150)],
            validation=stretch(made, 152, 190),
            scoring_rows=ppo_round["rows"],
            scoring=stretch(made, 200, 230),
            seed=3,
            accounts=3,
        )
    assert not (tmp_path / "round" / "candidate").exists()


def test_a_parent_of_another_algorithm_or_network_is_refused(ppo_round):
    need_extra()
    from milli_rl.trainers import TrainingError, policy

    candidate = ppo_round["folder"] / "round1" / "candidate"
    with pytest.raises(TrainingError, match=r"algo 'ppo' \(the slot's: 'sac'\)"):
        policy.load(sac(), candidate)
    with pytest.raises(TrainingError, match=r"net_arch \[16, 16\] \(the slot's: \[8\]\)"):
        policy.load(ppo(net_arch=[8]), candidate)
    with pytest.raises(TrainingError, match="holds no policy"):
        policy.load(ppo(), ppo_round["folder"])


def test_a_round_refuses_a_role_the_runtime_would_not_run_the_slot_in(tmp_path):
    from milli_rl.trainers import TrainingError, run_round

    parts = {"train": [], "validation": None, "scoring_rows": []}
    with pytest.raises(TrainingError, match="ppo gives a share of the worth to hold: its agent is the trader"):
        run_round(ppo(), tmp_path / "a", role="analyst", **parts)
    with pytest.raises(TrainingError, match="role 'Trader': an agent's role is analyst or trader"):
        run_round(sac(), tmp_path / "b", role="Trader", **parts)


def test_a_policy_that_learned_on_other_features_is_refused(ppo_round, tmp_path):
    need_extra()
    import shutil

    from milli_rl.trainers import TrainingError, policy

    for version, said in ((0, "0"), (None, "None")):
        other = tmp_path / f"v{version}"
        shutil.copytree(ppo_round["folder"] / "round1" / "candidate", other)
        settings = json.loads((other / "policy.json").read_text("utf-8"))
        settings["features_version"] = version
        (other / "policy.json").write_text(json.dumps(settings), "utf-8")
        with pytest.raises(TrainingError, match=rf"features_version {said} \(the slot's: 1\)"):
            policy.load(ppo(), other)


def test_sac_trains_from_a_parent_and_records_its_round(tmp_path):
    need_extra()
    from milli_rl.trainers import digest_of_folder, run_round

    made = rising()
    slot = sac()
    parts = {
        "train": [stretch(made, 2, 100)],
        "validation": stretch(made, 102, 130),
        "scoring_rows": [],
        "scoring": stretch(made, 140, 170),
        "seed": 4,
        "accounts": 2,
    }
    from milli_rl.episodes import build

    parts["scoring_rows"] = build(made, "AAA", START + 140 * HOUR, START + 150 * HOUR, ENV, rewards=slot.reward).rows
    first = run_round(slot, tmp_path / "round1", **parts)
    # Another seed, so that a network built afresh would differ from the parent's.
    second = run_round(
        slot,
        tmp_path / "round2",
        parent=tmp_path / "round1" / "candidate",
        earlier=parts["train"],
        **{**parts, "seed": 5},
    )
    assert second.record["parent"]["digest"] == digest_of_folder(tmp_path / "round1" / "candidate")
    assert second.record["training"]["earlier_stretches"] == 1 and second.record["training"]["replay_share"] == 0.3
    # Round 2's parent is round 1's candidate: its scores are round 1's candidate's.
    assert second.record["scores"]["parent"] == first.record["scores"]["candidate"]
    health = first.record["training"]["health"]
    assert health["steps_without_gradient"] is None and set(health["spread"]) == {
        "mean",
        "deviation",
        "long",
        "flat",
        "short",
    }


def test_a_round_goes_back_to_the_checkpoint_validation_chose(monkeypatch):
    need_extra()
    import dataclasses

    import torch

    from milli_rl.trainers import policy

    real, looks = policy.sequential, []

    def falling(*args, **kwargs):  # each look at the validation stretch scores lower than the last
        looks.append(None)
        return dataclasses.replace(real(*args, **kwargs), units=[-float(len(looks))])

    monkeypatch.setattr(policy, "sequential", falling)
    made = rising()
    start = policy.load(ppo(), None, seed=4)
    before = start.weights()
    done = policy.train(start, ppo(), [stretch(made, 2, 100)], stretch(made, 102, 130), seed=4)
    # Step 0 did best: the round ends with the weights it started from, though it trained.
    assert done.record["chosen_step"] == 0 and len(done.record["validation"]) > 2
    after = done.policy.weights()
    assert after.keys() == before.keys() and all(torch.equal(after[k], before[k]) for k in before)


def test_sac_s_entropy_coefficient_is_written_and_read_back(tmp_path):
    need_extra()
    import torch

    from milli_rl.trainers import policy

    made = policy.load(sac(), None, seed=1)
    with torch.no_grad():
        made.model.log_ent_coef.fill_(0.7)
    made.save(tmp_path / "sac")
    again = policy.load(sac(), tmp_path / "sac", seed=9)
    assert float(again.model.log_ent_coef.detach()) == pytest.approx(0.7, abs=1e-7)
    assert again.weights().keys() == made.weights().keys() and policy.ENTROPY in made.weights()


def test_a_policy_round_refuses_weights_and_parts_out_of_order(tmp_path):
    from milli_rl.trainers import TrainingError, run_round

    made = rising()
    parts = {
        "train": [stretch(made, 2, 100)],
        "validation": stretch(made, 102, 130),
        "scoring_rows": [],
        "scoring": stretch(made, 140, 170),
    }
    with pytest.raises(TrainingError, match="weights choose the episodes a language-model slot trains on"):
        run_round(ppo(), tmp_path / "a", weights=[1.0], **parts)
    with pytest.raises(TrainingError, match="the training part reads prices up to"):
        run_round(ppo(), tmp_path / "b", **{**parts, "validation": stretch(made, 90, 130)})
    with pytest.raises(TrainingError, match="the validation part reads prices up to .*, after the scoring stretch"):
        run_round(ppo(), tmp_path / "c", **{**parts, "scoring": stretch(made, 120, 170)})
