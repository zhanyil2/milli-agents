"""Own RL code in a round (RL-7b): the slot's code is a Python file with two functions.

    train(context) -> artifact     learn from the round, and write what to keep at context.artifact
    load(artifact) -> policy       a policy has act(observation) -> answer

`train` is given a `Context`: the round's episodes (each as a dict: `id`, `at`, `asset`,
`position`, `state`, `later`), its validation and replayed episodes, a replayed market to trade
through step by step (`replay(start, end)`, the environment the policy trainers learn on), the
reward of any answer to an episode (`reward(episode, answer)`), the parent's artifact (None for
a first round with none), the slot's `params`, and where to write the artifact. It writes a
file or a folder at `context.artifact` and returns its path (or None for that path).

`act` is given what the agent runtime gives own code at each decision (`Ask.observation`): the
agent's name, the state known then, its answers and what they mean, the share held (the trader
only) and what the agents it listens to said. It answers with one of its answers, or a share
from -1 to 1. The round scores the parent's and the candidate's `act` as it scores any slot, so
the gate judges own code as it judges the built-in trainers.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import numbers
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from milli_agents.market import Market, MarketError
from milli_agents.runtime.team import said_of

from .env import ReplayEnv
from .rewards import Judged, meaning_of, total


class OwnCodeError(MarketError):
    """What own code did wrong, said in words."""


@dataclass
class Context:
    """What `train(context)` is given. Times are text in UTC, as episodes write them."""

    episodes: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    earlier: list[dict[str, Any]]
    parts: dict[str, list[str] | None]  # train, validation, earlier: [start, end]
    artifact: Path  # where to write what to keep: a file or a folder, not there yet
    parent: Path | None  # the parent's artifact; None for a first round with none
    params: dict[str, Any]
    agent: str
    role: str
    answers: list[str] | None
    means: dict[str, Any]
    env: dict[str, Any]  # the slot's env, as data
    rewards: list[dict[str, Any]]  # the slot's rewards, as data
    seed: int
    budget_usd: float | None  # what a round may cost on a target that charges; None on local
    _market: Market = field(repr=False, default=None)
    _asset: str = field(repr=False, default="")
    _slot: Any = field(repr=False, default=None)

    def replay(self, start: str, end: str) -> ReplayEnv:
        """The replayed market from `start` to `end`, a step at a time, rewarded step by step by
        the slot's rewards that the environment gives (as the policy trainers learn on it). It
        ends by the validation part's end at the latest: the scoring window is not replayed."""
        from milli_agents.journal import utc

        from .scoring import step_rewards

        last = self.parts["validation"][1]
        if utc(end) > utc(last):
            raise OwnCodeError(f"context.replay ends by {last}, the validation part's end, at the latest: not {end}")
        return ReplayEnv(self._market, self._asset, start, end, self._slot.env, step_rewards(self._slot))

    def reward(self, episode: Mapping[str, Any], answer: Any) -> float:
        """The reward of `answer` (one of the answers, or a share) to `episode`, by the slot's rewards."""
        c = Judged.of(episode["at"], episode["position"], episode["later"], self._slot.env)
        meant = float(answer) if isinstance(answer, numbers.Real) and not isinstance(answer, bool) else None
        if meant is None:
            meant = meaning_of(answer, self.means)
        return total(c, meant, self._slot.reward)


def module_of(code: Path, name: str = "milli_own_code"):
    """The own code in `code`, loaded as a module."""
    spec = importlib.util.spec_from_file_location(name, code)
    if spec is None or spec.loader is None:
        raise OwnCodeError(f"{code.name} cannot be loaded as Python code: name a .py file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # as an import does: dataclasses and pickle look the module up
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise OwnCodeError(f"{code.name} failed as it was loaded: {type(error).__name__}: {error}") from None
    for function in ("train", "load"):
        if not callable(getattr(module, function, None)):
            raise OwnCodeError(
                f"{code.name} has no function {function}: own code gives train(context) and load(artifact)"
            )
    return module


def trained(module: Any, context: Context) -> Path:
    """Run the code's `train(context)`, and the artifact it wrote, at `context.artifact`."""
    try:
        made = module.train(context)
    except Exception as error:
        raise OwnCodeError(f"the own code's train failed: {type(error).__name__}: {error}") from None
    made = context.artifact if made is None else Path(made)
    if not made.exists():
        raise OwnCodeError(f"the own code's train gave {made}, which is not there: write the artifact first")
    if made.resolve() != context.artifact.resolve():  # written elsewhere: kept with the round
        if context.artifact.exists():
            raise OwnCodeError(
                f"the own code's train wrote {context.artifact.name} and gave {made}: give one artifact, "
                "written where context.artifact says or anywhere else"
            )
        (shutil.copytree if made.is_dir() else shutil.copy2)(made, context.artifact)
    if context.artifact.is_dir():
        hidden = sorted(p.relative_to(context.artifact).as_posix() for p in context.artifact.rglob(".*"))
        if hidden:
            raise OwnCodeError(
                f"the artifact holds hidden files ({', '.join(hidden[:3])}): they are left out of its digest and "
                "version, so a change to them would go unseen. Name them without a leading dot"
            )
    return context.artifact


def loaded(module: Any, artifact: Path | None, what: str) -> Any:
    """The policy the code's `load(artifact)` gives: it must have `act(observation)`."""
    try:
        policy = module.load(None if artifact is None else str(artifact))
    except Exception as error:
        raise OwnCodeError(f"the own code's load of {what} failed: {type(error).__name__}: {error}") from None
    if not callable(getattr(policy, "act", None)):
        raise OwnCodeError(f"what the own code's load gave for {what} has no act(observation)")
    return policy


def observation(agent: str, role: str, answers: Sequence[str] | None, means: Mapping[str, Any]):
    """How a state and the share held become what the runtime gives `act` (`Ask.observation`):
    the share held is shown to the trader only, and a round has no other agents' answers."""

    def shown(state: Mapping[str, Any], position: float | None) -> dict[str, Any]:
        return {
            "agent": agent,
            "state": copy.deepcopy(dict(state)),  # act may change it: the next one is asked the same
            "answers": None if answers is None else list(answers),
            "means": dict(means),
            "position": position if role == "trader" else None,
            "others": {},
        }

    return shown


def decider(
    policy: Any, shown: Callable[[Mapping[str, Any], float | None], dict[str, Any]], what: str, answers: Any = None
):
    """A `decide` for scoring: each case asked of the policy's `act`, one at a time, and its answer
    read as the agent runtime reads it (`Team._meant`): text for a slot with answers, a share from
    -1 to 1 otherwise. What the runtime would refuse stops the round."""

    def read(answer: Any) -> Any:
        if answers is not None:
            if not isinstance(answer, str):
                raise OwnCodeError(f"the own code's act for {what} answered {said_of(answer)}, which is not text")
            return answer
        if isinstance(answer, numbers.Integral) and not isinstance(answer, bool):
            share_ok = -1 <= answer <= 1  # as an integer: float() of a huge one overflows
        elif isinstance(answer, numbers.Real) and not isinstance(answer, bool):
            share_ok = math.isfinite(float(answer)) and -1 <= float(answer) <= 1
        else:
            share_ok = False
        if not share_ok:
            raise OwnCodeError(f"the own code's act for {what} gave {said_of(answer)}: a share from -1 to 1 is given")
        return float(answer)

    def decide(cases):
        out = []
        for state, position in cases:
            try:
                answer = policy.act(shown(state, position))
            except Exception as error:
                raise OwnCodeError(f"the own code's act for {what} failed: {type(error).__name__}: {error}") from None
            out.append(read(answer))
        return out

    return decide
