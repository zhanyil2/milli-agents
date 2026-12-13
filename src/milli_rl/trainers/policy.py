"""PPO and SAC for a policy slot (sizing, execution), through Stable-Baselines3, step by step on
the replayed market (`milli_rl.env.ReplayEnv`).

The policy sees numbers: `milli_rl.features.vector`, the agent runtime's own (RL-5's), so that
a policy runs on exactly what it learned on: the moves of the last `bars_shown` closes, from one
close to the next (zeros before the first bar), and the share of the worth held, orders still
waiting counted (`scoring.kept_share`). It answers the share
to hold, from -1 to 1. Its reward is the slot's step rewards (`pnl_net`, `drawdown_penalty`,
`turnover_penalty`), in percent of the starting cash, so that their size suits the libraries'
defaults; the scores of a round are in shares, as everywhere else.

An episode of training is one stretch of the market, from the start: one of this round's, or,
with the chance `replay_share`, one of earlier rounds'. Every tenth of `total_timesteps` the
policy trades the validation stretch once, by its most likely answers, and the weights that
did best there (the parent's own included) are kept. PPO collects a tenth of the round at a
time, at least 64 steps and at most 2048, so that the weights change between two looks.

The weights are written as safetensors with the settings they need (`policy.json`), and read
back by building the same network and loading them: nothing is pickled. For SAC they include
the entropy coefficient it learns (`sac.log_ent_coef`), so that a round goes on from its parent's.
The policy is also written as `policy.onnx`, for the agent runtime to run (`Policy.export`): it
computes what `decider` acts on, the deterministic share clipped to -1 to 1.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..features import MOST_HELD, vector
from ..features import VERSION as FEATURES
from ..features import size as size_of
from ..scoring import Stretch, kept_share, sequential, step_rewards
from . import TrainingError, need, pick_device

FORMAT = "milli-agents policy, version 1"
REWARD_SCALE = 100.0  # the step rewards in percent of the starting cash
CHECKS = 10
ENTROPY = "sac.log_ent_coef"  # SAC's learned entropy coefficient, beside the network's weights
ONNX_TOLERANCE = 1e-5  # how far policy.onnx may answer from the policy itself, in share
# Written as IR 10, which onnxruntime 1.18 and later read (the agent runtime asks for 1.19, the
# first to work with numpy 2); checked with 1.18 and 1.32.
ONNX_OPSET = 18


def deterministic_share(model: Any, seen: Any) -> Any:
    """The share a Stable-Baselines3 policy network holds for each row of `seen`, as `decider`
    reads it: the deterministic action (what `predict(deterministic=True)` computes), clipped to
    -1 to 1. What policy.onnx computes."""
    return model._predict(seen, deterministic=True).clamp(-1.0, 1.0)


def width(slot: Any) -> int:
    """How many numbers the policy sees (`milli_rl.features.size`)."""
    return size_of(slot.env.bars_shown)


@dataclass
class Policy:
    """A Stable-Baselines3 model of `algo` and the slot it was made for."""

    algo: str
    model: Any
    slot: Any
    size: int

    def weights(self) -> dict[str, Any]:
        """A copy of everything that learns: the network's weights and, for SAC, its entropy coefficient."""
        copied = {name: value.detach().cpu().clone() for name, value in self.model.policy.state_dict().items()}
        entropy = getattr(self.model, "log_ent_coef", None)
        if entropy is not None:
            copied[ENTROPY] = entropy.detach().cpu().clone()
        return copied

    def set_weights(self, weights: dict[str, Any]) -> None:
        """Load what `weights` copied; a TrainingError when it does not fit this network."""
        weights = dict(weights)
        entropy, mine = weights.pop(ENTROPY, None), getattr(self.model, "log_ent_coef", None)
        if (entropy is None) != (mine is None):
            raise TrainingError("the weights and the network differ in whether they learn an entropy coefficient")
        try:
            self.model.policy.load_state_dict(weights, strict=True)
        except RuntimeError as error:
            raise TrainingError(f"the weights do not fit the slot's network: {error}") from None
        if entropy is not None:
            with need("rl-policy", "torch", what="a policy slot")[0].no_grad():
                mine.copy_(entropy.to(mine.device))

    def save(self, folder: Path) -> None:
        (safetensors_torch,) = need("rl-policy", "safetensors.torch", what="a policy slot")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        weights = {name: value.contiguous() for name, value in self.weights().items()}
        safetensors_torch.save_file(weights, str(folder / "policy.safetensors"), metadata={"format": FORMAT})
        settings = {
            "format": FORMAT,
            "algo": self.algo,
            "net_arch": list(self.slot.params.net_arch),
            "features": self.size,
            "features_version": FEATURES,
            "bars_shown": self.slot.env.bars_shown,
            "reward_scale": REWARD_SCALE,
        }
        (folder / "policy.json").write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", "utf-8")
        self.export(folder / "policy.onnx")

    def export(self, path: Path) -> None:
        """The policy as the agent runtime runs it: an ONNX file whose input is a state's
        `milli_rl.features.vector`, float32 [1, size], whose output is the share, [1, 1], and whose
        metadata names the features' version (`features_version`). It is one file, no weights kept
        apart, of opset `ONNX_OPSET`, and it is checked with onnxruntime against the policy itself
        on a few made-up states, small and large: a file that cannot be written and checked, or
        answers otherwise, is removed and the save refused."""
        torch, np, onnxruntime = need(
            "rl-policy", "torch", "numpy", "onnxruntime", "onnx", "onnxscript", what="a policy slot"
        )[:3]
        try:
            off = self._exported(path, torch, np, onnxruntime)
        except Exception as error:  # the exporter's, onnx's or onnxruntime's own errors
            path.unlink(missing_ok=True)
            raise TrainingError(
                f"policy.onnx could not be written and checked: {type(error).__name__}: {error}"
            ) from error
        if not off <= ONNX_TOLERANCE:  # NaN is not
            path.unlink()
            raise TrainingError(f"policy.onnx does not answer as the policy does: by up to {off:.3g} in share")

    def _exported(self, path: Path, torch: Any, np: Any, onnxruntime: Any) -> float:
        """Writes policy.onnx; how far, at most, it answers from the policy on made-up states."""
        network = copy.deepcopy(self.model.policy).to("cpu").eval()

        class Shares(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = network

            def forward(self, seen):
                return deterministic_share(self.network, seen)

        # A distribution checks its arguments with an operation ONNX lacks; the share needs no check.
        validating = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        try:
            program = torch.onnx.export(
                Shares().eval(),
                (torch.zeros(1, self.size),),
                dynamo=True,
                opset_version=ONNX_OPSET,
                verbose=False,
                input_names=["features"],
                output_names=["share"],
            )
        finally:
            torch.distributions.Distribution.set_default_validate_args(validating)
        program.model.metadata_props["features_version"] = str(FEATURES)
        program.save(str(path), external_data=False)
        seen = np.random.default_rng(0).normal(0.0, 0.02, (12, self.size)).astype(np.float32)
        seen[:8, -1] = np.linspace(-1.0, 1.0, 8)  # the share held, from short to long
        seen[8:, :-1] = np.array([[0.5], [-0.5], [0.5], [-0.5]], np.float32)  # and moves and shares as large as
        seen[8:, -1] = [MOST_HELD, -MOST_HELD, -MOST_HELD, MOST_HELD]  # the features give, past the clip
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        given = session.get_inputs()[0].name
        got = np.array([np.asarray(session.run(None, {given: row[None, :]})[0]).reshape(-1)[0] for row in seen])
        actions, _ = self.model.predict(seen, deterministic=True)
        return float(np.max(np.abs(got - np.clip(np.asarray(actions, np.float64).reshape(-1), -1.0, 1.0))))


def _spaces(size: int):
    (gymnasium, np) = need("rl-policy", "gymnasium", "numpy", what="a policy slot")
    observe = gymnasium.spaces.Box(-np.inf, np.inf, (size,), np.float32)
    act = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)
    return observe, act


def market_env(slot: Any, stretches: Sequence[Stretch], earlier: Sequence[Stretch] = (), seed: int = 0):
    """A Gymnasium environment over the stretches, for Stable-Baselines3."""
    (gymnasium, np) = need("rl-policy", "gymnasium", "numpy", what="a policy slot")
    from ..env import ReplayEnv

    size = width(slot)
    rewards = step_rewards(slot)
    observe, act = _spaces(size)

    def made(s: Stretch) -> ReplayEnv:
        return ReplayEnv(s.market, s.asset, s.start, s.end, slot.env, rewards)

    class MarketEnv(gymnasium.Env):
        def __init__(self):
            self.observation_space, self.action_space = observe, act
            self.now = [made(s) for s in stretches]
            self.old = [made(s) for s in earlier]
            self.rng = random.Random(seed)
            self.env = self.now[0]

        def _seen(self, observation):
            account, state = observation["account"], observation["state"]
            position = None if account["position"] is None else kept_share(account, state)  # as `sequential` shows it
            return np.asarray(vector(state, position, slot.env.bars_shown), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            pool = self.old if self.old and self.rng.random() < slot.replay_share else self.now
            self.env = pool[self.rng.randrange(len(pool))]
            observation, _ = self.env.reset()
            return self._seen(observation), {}

        def step(self, action):
            share = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
            observation, reward, terminated, truncated, _ = self.env.step(share)
            return self._seen(observation), REWARD_SCALE * reward, terminated, truncated, {}

    return MarketEnv()


class _Shapes:
    """An environment that only has the spaces: enough to build a model to load weights into."""

    def __init__(self, size: int):
        (gymnasium,) = need("rl-policy", "gymnasium", what="a policy slot")
        observe, act = _spaces(size)

        class Shapes(gymnasium.Env):
            def __init__(self):
                self.observation_space, self.action_space = observe, act

            def reset(self, *, seed=None, options=None):
                raise TrainingError("this environment only has spaces")

            def step(self, action):
                raise TrainingError("this environment only has spaces")

        self.env = Shapes()


def _model(slot: Any, env: Any, device: str, seed: int):
    (sb3,) = need("rl-policy", "stable_baselines3", what="a policy slot")
    params = slot.params
    kwargs = {"policy_kwargs": {"net_arch": list(params.net_arch)}, "seed": seed, "device": device, "verbose": 0}
    if slot.algo == "ppo":
        batch = 64
        rollout = max(batch, min(2048, params.total_timesteps // CHECKS // batch * batch))
        return sb3.PPO(
            "MlpPolicy", env, learning_rate=params.learning_rate, n_steps=rollout, batch_size=batch, **kwargs
        )
    return sb3.SAC(
        "MlpPolicy",
        env,
        learning_rate=params.learning_rate,
        buffer_size=min(1_000_000, max(params.total_timesteps, 100)),
        learning_starts=min(100, params.total_timesteps // CHECKS),
        **kwargs,
    )


def load(slot: Any, parent: Path | None, device: str | None = None, seed: int = 0) -> Policy:
    """A new policy for `slot`, or the one an earlier round wrote to `parent`, which must be of
    the same algorithm, network and inputs."""
    if slot.algo not in ("ppo", "sac"):
        raise TrainingError(f"PPO and SAC train ppo and sac slots, not {slot.algo}")
    torch, safetensors_torch = need("rl-policy", "torch", "safetensors.torch", what="a policy slot")
    device = pick_device(torch, device)
    device = device if device == "cuda" else "cpu"  # Stable-Baselines3 has cuda and cpu, not mps
    size = width(slot)
    policy = Policy(slot.algo, _model(slot, _Shapes(size).env, device, seed), slot, size)
    if parent is None:
        return policy
    parent = Path(parent)
    try:
        settings = json.loads((parent / "policy.json").read_text("utf-8"))
    except FileNotFoundError:
        raise TrainingError(f"{parent} holds no policy (no policy.json): name an earlier round's candidate") from None
    except (OSError, ValueError) as error:
        raise TrainingError(f"the policy settings in {parent} cannot be read: {error}") from None
    wanted = {
        "format": FORMAT,
        "algo": slot.algo,
        "net_arch": list(slot.params.net_arch),
        "features": size,
        "features_version": FEATURES,  # what the numbers mean, as `milli_rl.features` defines them
    }
    differs = [f"{k} {settings.get(k)!r} (the slot's: {v!r})" for k, v in wanted.items() if settings.get(k) != v]
    if differs:
        raise TrainingError(f"the parent policy in {parent} does not fit the slot: {', '.join(differs)}")
    weights = safetensors_torch.load_file(str(parent / "policy.safetensors"), device=device)
    try:
        policy.set_weights(weights)
    except TrainingError as error:
        raise TrainingError(f"the parent policy in {parent}: {error}") from None
    return policy


def decider(policy: Policy):
    """`decide(cases)` for scoring: the share the policy most likely holds for each state."""
    (np,) = need("rl-policy", "numpy", what="a policy slot")

    def decide(cases):
        if not cases:
            return []
        bars = policy.slot.env.bars_shown
        seen = np.asarray([vector(state, position, bars) for state, position in cases], np.float32)
        actions, _ = policy.model.predict(seen, deterministic=True)
        return [max(-1.0, min(1.0, float(a))) for a in np.asarray(actions).reshape(-1)]

    return decide


@dataclass
class Trained:
    policy: Policy
    record: dict[str, Any]

    def save(self, folder: Path) -> None:
        self.policy.save(folder)


def train(
    policy: Policy,
    slot: Any,
    stretches: Sequence[Stretch],
    validation: Stretch,
    *,
    earlier: Sequence[Stretch] = (),
    seed: int = 0,
) -> Trained:
    """Train `policy` on `stretches` (and, by chance, `earlier`), and leave it at the weights
    that earn most trading `validation` once from its start. Ties keep the earlier weights."""
    import time

    (sb3_callbacks,) = need("rl-policy", "stable_baselines3.common.callbacks", what="a policy slot")
    if not stretches:
        raise TrainingError("there are no stretches to train on")
    if not isinstance(validation, Stretch):
        raise TrainingError("a policy slot's validation slice is one stretch of the market")
    params = slot.params
    env = market_env(slot, stretches, earlier, seed)
    policy.model.set_env(env)
    decide = decider(policy)
    every = max(1, params.total_timesteps // CHECKS)

    def check() -> float:
        return sequential(decide, validation, slot, accounts=1).units[0]

    state: dict[str, Any] = {"score": check(), "step": 0, "weights": policy.weights()}
    looked = [[0, state["score"]]]

    class Check(sb3_callbacks.BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = 0

        def _look(self):
            self.last = self.num_timesteps
            score = check()
            looked.append([self.num_timesteps, score])
            if score > state["score"]:
                state.update(score=score, step=self.num_timesteps, weights=policy.weights())

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= every:
                self._look()
            return True

        def _on_training_end(self) -> None:
            if looked[-1][0] != self.num_timesteps:
                self._look()

    started = time.monotonic()
    policy.model.learn(total_timesteps=params.total_timesteps, callback=Check())
    seconds = time.monotonic() - started
    policy.set_weights(state["weights"])
    chosen = sequential(decide, validation, slot, accounts=1)
    record = {
        "trainer": slot.algo,
        "total_timesteps": params.total_timesteps,
        "learning_rate": params.learning_rate,
        "net_arch": list(params.net_arch),
        "stretches": len(stretches),
        "earlier_stretches": len(earlier),
        "replay_share": slot.replay_share if earlier else 0.0,
        "validation": looked,
        "chosen_step": state["step"],
        "chosen_score": chosen.units[0],  # what the weights written earn trading the validation stretch
        "reward_scale": REWARD_SCALE,
        "seconds": round(seconds, 3),
        "health": {"turnover": chosen.turnover, "spread": chosen.spread, "steps_without_gradient": None},
    }
    return Trained(policy, record)
