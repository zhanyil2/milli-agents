"""A team of agents that decides together at each moment.

At a moment, for each asset whose price is known, the agents decide one after another: each
after the agents it listens to, and is shown their answers. As in the environment, a moment
comes every step whatever the bars: on a market that is closed, or whose data has stopped, the
latest price known is the price. Each is shown the state known then
(its env's `bars_shown` and `items_shown`) and nothing later. The trader is also shown the share
of the worth it holds, orders still waiting counted (as training shows it; the journal keeps the
share held, and the shown one in `seen` when an order was waiting), and its answer sets the
position: an answer's meaning is the share to
hold (`keep`, or an answer with no meaning, holds what is held), and a policy gives the share.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..broker import Account
from ..config import Config, Env, deciding_order, env_of, model_kind, team_answers
from ..journal import Decision
from ..market import View
from .models import Ask, ModelError, load_model, meaning_of


class RunError(Exception):
    """A team that cannot run, with every reason found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("the team cannot run:\n" + "\n".join(f"  {problem}" for problem in problems))


@dataclass
class Member:
    name: str
    role: str
    answers: tuple[str, ...] | None
    means: dict[str, Any]
    listens_to: list[str]
    assets: tuple[str, ...] | None
    env: Env
    writes: bool  # a slot trained by grpo: it writes text
    model: Any = None


def runnable(config: Config) -> list[str]:
    """Why the agents of `config` cannot run, before any model is loaded: an empty list if they can."""
    problems: list[str] = []
    slots = config.optimize.slots if config.optimize else {}
    for name, agent in config.agents.items():
        slot = slots.get(name)
        algo = slot.algo if slot is not None else None
        answers, _ = team_answers(config, name)
        kind = model_kind(agent.model)[0] if agent.model is not None else None
        if algo in ("ppo", "sac") and agent.role != "trader":
            problems.append(
                f"agents.{name}.role: a slot trained by {algo} gives a share of the worth to hold: "
                "its agent is the trader"
            )
        elif algo == "grpo" and agent.role == "trader":
            problems.append(
                f"agents.{name}.role: a slot trained by grpo writes text, and a trader answers with a position"
            )
        elif answers is None and algo not in ("grpo", "ppo", "sac"):
            gives_a_share = agent.role == "trader" and (kind == "onnx" or algo == "custom")
            if not gives_a_share:
                problems.append(f"agents.{name}.answers: is required to run: say what this agent may answer")
        if algo in ("all_answers", "grpo", "custom") and agent.listens_to:  # a policy is shown numbers only
            problems.append(
                f"agents.{name}.listens_to: a slot trains {name} on episodes that show no other agents' answers "
                "yet (step RL-16), so its model would be asked what it never saw: leave listens_to out"
            )
    return problems


def said_of(answer: Any) -> str:
    """An answer as words for a message: an integer too long to print (Python refuses past 4300
    digits) is described, not printed."""
    if isinstance(answer, numbers.Integral) and not isinstance(answer, bool) and abs(answer) >= 10**30:
        return f"an integer of {answer.bit_length()} bits"
    return repr(answer)


class Team:
    """The agents of `config`, with their models loaded from the configuration's `folder`.
    `models` names, for an agent, another model to run than its own (a candidate on paper, or a
    released one): a path, or for own code a path and the code to load it by (the copy of the
    code that the gate judged it with). `load` loads a model (`load_model`'s arguments); its keyword `options` are
    passed on."""

    def __init__(self, config: Config, folder: Path, *, models=None, load=load_model, **options):
        problems = runnable(config)
        if problems:
            raise RunError(problems)
        slots = config.optimize.slots if config.optimize else {}
        self.members: list[Member] = []
        for name in deciding_order(config):
            agent, slot = config.agents[name], slots.get(name)
            answers, means = team_answers(config, name)
            env = env_of(config, name)
            member = Member(
                name,
                agent.role,
                None if answers is None else tuple(answers),
                dict(means),
                list(agent.listens_to),
                None if agent.assets is None else tuple(agent.assets),
                env,
                writes=slot is not None and slot.algo == "grpo",
            )
            chosen = models.get(name) if models else None
            model, code = chosen if isinstance(chosen, tuple) else (chosen, None)
            try:
                member.model = load(
                    agent.model if model is None else str(model),
                    folder,
                    name,
                    bars=env.bars_shown,
                    code=(str(code) if code is not None else slot.code)
                    if slot is not None and slot.algo == "custom"
                    else None,
                    most_calls=agent.most_calls,
                    most_tokens=slot.params.max_completion_length if member.writes else 64,
                    **options,
                )
            except ModelError as error:
                problems.append(f"agents.{name}.model: {error}")
            self.members.append(member)
        if problems:
            raise RunError(problems)
        traders = [member for member in self.members if member.role == "trader"]
        self.trader: Member | None = traders[0] if traders else None
        # The team's step, costs and cash: the trader's, or with no trader the first agent's, as
        # the configuration's check takes them.
        self.env = self.trader.env if self.trader is not None else env_of(config, next(iter(config.agents)))
        self.most_held = self._most_held()

    def _most_held(self) -> float:
        """The largest share of the worth the trader can hold in one asset: what its answers mean
        at most, or 1 for a policy, which gives the share itself."""
        if self.trader is None:
            return 0.0
        if self.trader.answers is None:
            return 1.0
        meant = (meaning_of(answer, self.trader.means) for answer in self.trader.answers)
        return max(
            (abs(float(value)) for value in meant if isinstance(value, numbers.Real) and not isinstance(value, bool)),
            default=0.0,
        )

    @property
    def names(self) -> list[str]:
        return [member.name for member in self.members]

    def decide(self, view: View, assets: tuple[str, ...], account: Account) -> Iterator[tuple[Decision, Member, Any]]:
        """What each agent decides at the view's moment about each asset whose price is known
        then: the decision, its agent, and what its answer means (the share a trader holds),
        each as soon as it is made, so that what was asked before a model fails is kept."""
        at = view.at
        for asset in sorted(assets):
            priced = view.price(asset)
            if priced is None:
                continue  # nothing is known of it yet
            said: dict[str, tuple[Any, Any]] = {}
            for member in self.members:
                if member.assets is not None and asset not in member.assets:
                    continue
                state = view.state(asset, bars=member.env.bars_shown, items=member.env.items_shown)
                position = shown = None
                if member.role == "trader":
                    # The journal keeps the share held, as the environment and the rewards read it; the
                    # trader is shown it with orders still waiting counted, as training shows it.
                    held = kept = account.positions.get(asset, 0.0)
                    for waiting in account.pending:
                        if waiting.asset == asset:
                            kept = kept + waiting.quantity
                    worth = account.equity
                    position = held * priced.close / worth if worth > 0 else 0.0
                    shown = kept * priced.close / worth if worth > 0 else 0.0
                heard = [name for name in member.listens_to if name in said]
                ask = Ask(
                    member.name,
                    state,
                    member.answers,
                    member.means,
                    shown,
                    {name: said[name][0] for name in heard},
                    {name: said[name][1] for name in heard},
                )
                answer = member.model.answer(ask)
                meant = self._meant(member, answer)
                if member.answers is None and not member.writes:
                    answer = meant  # a share as a plain number, whatever kind the model gave
                seen: dict[str, Any] = {"bars": len(state["bars"]), "items": [item["id"] for item in state["items"]]}
                if heard:
                    seen["others"] = {name: said[name][0] for name in heard}
                if shown != position:
                    seen["position"] = shown  # an order was still waiting: exact, before it is written or clipped
                decision = Decision(at, member.name, answer, asset, member.model.version, position, seen)
                said[member.name] = (answer, meant)
                yield decision, member, meant

    @staticmethod
    def _meant(member: Member, answer: Any) -> Any:
        """What `answer` means. A policy's must be a share from -1 to 1, and text must be text. A slot
        trained by grpo writes its decision: the whole of it is read as one word, as its rewards read
        it, so "long, then flat" means nothing."""
        if member.answers is not None or member.writes:
            if not isinstance(answer, str):
                raise ModelError(f"{member.name} answered {said_of(answer)}, which is not text")
            return meaning_of(answer, member.means)
        if isinstance(answer, numbers.Integral) and not isinstance(answer, bool):
            share = -1 <= answer <= 1  # as an integer: float() of a huge one overflows
        else:
            share = not isinstance(answer, bool) and isinstance(answer, numbers.Real) and -1 <= float(answer) <= 1
        if not share:
            raise ModelError(
                f"{member.name} gave {said_of(answer)}: a policy gives the share of the worth to hold, from -1 to 1"
            )
        return float(answer)
