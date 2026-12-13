"""Scoring a policy, so that a round's parent and candidate can be compared on the same window.

Two ways, as the plan's gate asks:

- **Single states** (`single`): each episode of the window as it is, with the position it
  states, and the reward the slot gives the policy's answer. A diagnosis: it does not see the
  policy's own turnover, since every state starts from a position the policy did not choose.
- **Sequential replay** (`sequential`): the window cut into paper accounts, each starting with
  the slot's cash and no position, in which the policy trades its own account step by step in
  the replayed market (`ReplayEnv`): it is asked with the position it holds itself, and pays
  for every change it makes. Each account's score is the sum of the slot's step rewards over it.
  This is the main score of a slot that trades.

A third, `walk`, takes the moments of a set of episodes in order of time and asks the policy
with the share its own answers left it holding, with no broker: the turnover a trainer records
of its checkpoint on the validation slice, where there is no stretch to replay.

A policy is asked through one function, `decide(cases)`, given a list of (state, position)
pairs and answering one answer for each: the text of an answer for a language-model slot, a
share from -1 to 1 for a policy slot. Nothing else about the policy is needed here, so scoring
needs none of the training extras.

Also here: `slices` cuts a stretch of time into a round's training, validation and scoring
parts, and `paired` compares two policies' scores unit by unit. `paired` is a diagnosis for a
round's record, not the gate: the gate (RL-7) compares on blocks of time and counts its looks.

Numbers are added one at a time in a fixed order, so that the same scores come out on every
system and Python version.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from milli_agents.config import STEP_REWARDS, Reward, seconds
from milli_agents.journal import stamp, utc
from milli_agents.market import Market, MarketError, count_of, moment_of

from .env import ReplayEnv
from .episodes import Episode
from .rewards import KEEP, Judged, meaning_of, total

Decide = Callable[[list[tuple[Mapping[str, Any], float | None]]], list[Any]]
TRADING_REWARDS = (*STEP_REWARDS, "risk_adjusted")  # the rewards of a slot whose answers are positions


def add(values: Sequence[float]) -> float:
    """The sum, added one at a time from the first."""
    added = 0.0
    for value in values:
        added = added + value
    return added


def mean(values: Sequence[float]) -> float:
    return add(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class Stretch:
    """A stretch of the replayed market: `asset` from `start` to `end`."""

    market: Market
    asset: str
    start: datetime
    end: datetime

    def __post_init__(self):
        object.__setattr__(self, "start", moment_of(self.start, "a stretch's start"))
        object.__setattr__(self, "end", moment_of(self.end, "a stretch's end"))
        if self.end <= self.start:
            raise MarketError(f"a stretch ends at {stamp(self.end)}, no later than it starts")


def slices(
    start: Any, end: Any, step: str, horizon: str, validation: float = 0.2, scoring: float = 0.2
) -> tuple[tuple[datetime, datetime], tuple[datetime, datetime], tuple[datetime, datetime]]:
    """A round's three parts of time, in order: training, validation (which chooses the
    checkpoint) and scoring (where parent and candidate are compared), each a whole number of
    `step`s, with a gap of one `horizon` before validation and before scoring. A decision's
    reward reads prices up to a horizon after it, so no later part's states are among what an
    earlier part's rewards saw. `validation` and `scoring` are shares of the time left after
    the gaps, each rounded down to whole steps and at least one step; training gets the rest."""
    start, end = moment_of(start, "a round's start"), moment_of(end, "a round's end")
    one, gap = timedelta(seconds=seconds(step)), timedelta(seconds=seconds(horizon))
    for name, share in (("validation", validation), ("scoring", scoring)):
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
            raise MarketError(f"{name} is a share of the round's time, above 0 and below 1: not {share!r}")
    if validation + scoring >= 1:
        raise MarketError("validation and scoring together take all the round's time: leave some for training")
    steps = (end - start - 2 * gap) // one
    checking = max(1, int(steps * validation))
    scored = max(1, int(steps * scoring))
    training = steps - checking - scored
    if training < 1:
        raise MarketError(
            f"from {stamp(start)} to {stamp(end)} there are {max(steps, 0)} steps of {step} after two gaps of "
            f"{horizon}: too few for a step of training, one of validation and one of scoring"
        )
    a = start + training * one
    b = a + gap + checking * one
    return (start, a), (a + gap, b), (b + gap, b + gap + scored * one)


@dataclass(frozen=True)
class Decision:
    """One answer of a policy, as it was scored."""

    at: str
    position: float | None  # the share of the worth held before it
    answer: Any  # what the policy said
    holds: float | None  # the share it holds after; None for an answer that means nothing
    reward: float

    def as_data(self) -> dict[str, Any]:
        return {
            "at": self.at,
            "position": self.position,
            "answer": self.answer,
            "holds": self.holds,
            "reward": self.reward,
        }


@dataclass(frozen=True)
class Scores:
    """A policy's scores on a window: `units` are what two policies are compared by, a reward
    per state in single states and a sum per paper account in a sequential replay."""

    kind: str  # "single states" or "sequential replay"
    units: list[float]
    decisions: list[Decision]
    accounts: list[dict[str, Any]] = field(default_factory=list)  # a sequential replay's, one per account

    @property
    def mean(self) -> float:
        return mean(self.units)

    @property
    def turnover(self) -> float:
        """The mean share of the worth a decision traded: an answer that means nothing trades none."""
        return mean([abs(d.holds - (d.position or 0.0)) if d.holds is not None else 0.0 for d in self.decisions])

    @property
    def spread(self) -> dict[str, Any]:
        """How the answers spread: for answers in words, the share of each and the entropy of
        those shares in bits (0 when one answer is always given); for shares, their mean and
        standard deviation and the share of answers long (above 1/3), flat and short (below -1/3)."""
        return spread([d.answer for d in self.decisions])

    def as_data(self) -> dict[str, Any]:
        said: dict[str, Any] = {
            "kind": self.kind,
            "units": len(self.units),
            "mean": self.mean,
            "turnover": self.turnover,
            "spread": self.spread,
        }
        if self.accounts:
            said["accounts"] = self.accounts
        return said


def spread(answers: Sequence[Any]) -> dict[str, Any]:
    if not answers:
        return {}
    if all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in answers):
        values = [float(a) for a in answers]
        middle = mean(values)
        deviation = math.sqrt(mean([(v - middle) * (v - middle) for v in values]))
        n = len(values)
        return {
            "mean": middle,
            "deviation": deviation,
            "long": sum(1 for v in values if v > 1 / 3) / n,
            "flat": sum(1 for v in values if -1 / 3 <= v <= 1 / 3) / n,
            "short": sum(1 for v in values if v < -1 / 3) / n,
        }
    counts: dict[str, int] = {}
    for a in answers:
        name = a if isinstance(a, str) else repr(a)
        counts[name] = counts.get(name, 0) + 1
    shares = {name: counts[name] / len(answers) for name in sorted(counts)}
    entropy = 0.0 - add([p * math.log2(p) for p in shares.values()])
    return {"answers": shares, "entropy_bits": entropy}


def held(meaning: float | str | None, position: float) -> float | None:
    """The share an answer's meaning holds: `keep` holds `position`. None for no meaning."""
    if meaning is None:
        return None
    return position if meaning == KEEP else float(meaning)


def meaning(answer: Any, slot: Any) -> float | str | None:
    """What an answer means to `slot`: a share as it is, text by the slot's `means` and the
    common words; None when it means nothing."""
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return float(answer) if math.isfinite(answer) else None
    return meaning_of(answer, getattr(slot, "means", None))


def single(decide: Decide, rows: Sequence[Episode], slot: Any) -> Scores:
    """Each episode as it is: the policy answers its state with its position, and the answer
    gets the slot's reward."""
    if not rows:
        raise MarketError("there are no episodes to score")
    answers = decide([(row.state, row.position) for row in rows])
    if len(answers) != len(rows):
        raise MarketError(f"the policy gave {len(answers)} answers to {len(rows)} states")
    rewards = list(slot.reward)
    decisions = []
    for row, answer in zip(rows, answers, strict=True):
        means = meaning(answer, slot)
        c = Judged.of(row.at, row.position, row.later, slot.env)
        decisions.append(
            Decision(stamp(row.at), row.position, answer, held(means, row.position), total(c, means, rewards))
        )
    return Scores("single states", [d.reward for d in decisions], decisions)


def walk(decide: Decide, rows: Sequence[Episode], slot: Any) -> Scores:
    """The policy through the moments of `rows` in order of time, one episode a moment (the
    first given for it), each asked with the share its own answers left it holding, from none:
    `keep`, or an answer that means nothing, holds it. Each answer gets the slot's reward from
    its episode's later prices, judged from that share. Its turnover is the policy's own, where
    that of `single`, whose positions are the episodes', is not."""
    if not rows:
        raise MarketError("there are no episodes to score")
    moments: dict[Any, Episode] = {}
    for row in rows:
        moments.setdefault(row.at, row)
    rewards = list(slot.reward)
    position, decisions = 0.0, []
    for at in sorted(moments):
        row = moments[at]
        answers = decide([(row.state, position)])
        if len(answers) != 1:
            raise MarketError(f"the policy gave {len(answers)} answers to 1 state")
        means = meaning(answers[0], slot)
        holds = held(means, position)
        c = Judged.of(row.at, position, row.later, slot.env)
        decisions.append(Decision(stamp(row.at), position, answers[0], holds, total(c, means, rewards)))
        if holds is not None:
            position = max(-1.0, min(1.0, holds))
    return Scores("walk", [d.reward for d in decisions], decisions)


def trades(slot: Any) -> bool:
    """Whether a slot's answers are positions in the market, so that it can trade a paper account."""
    return any(r.fn in TRADING_REWARDS for r in slot.reward)


def step_rewards(slot: Any) -> list[Reward]:
    """What a paper account of `slot` is scored by, step by step: those of its rewards the
    environment gives (`pnl_net`, `drawdown_penalty`, `turnover_penalty`), with their weights,
    or `pnl_net` alone for a slot that names none of them (`risk_adjusted` only)."""
    kept = [r for r in slot.reward if r.fn in STEP_REWARDS]
    return kept or [Reward(fn="pnl_net")]


def accounts_of(stretch: Stretch, step: str, accounts: int) -> list[tuple[datetime, datetime]]:
    """`stretch` cut into `accounts` parts one after another, of whole steps each, as even as
    they can be: the earlier parts get one step more where the steps do not share out."""
    accounts = count_of(accounts, "the number of paper accounts", 1)
    return _parts(stretch.start, stretch.end, step, accounts, "paper accounts")


def _parts(start: datetime, end: datetime, step: str, count: int, what: str) -> list[tuple[datetime, datetime]]:
    one = timedelta(seconds=seconds(step))
    steps = (end - start) // one
    if steps < count:
        raise MarketError(
            f"from {stamp(start)} to {stamp(end)} there are {steps} whole steps of {step}: "
            f"too few for {count} {what} of a step or more"
        )
    parts, at = [], start
    for n in range(count):
        length = steps // count + (1 if n < steps % count else 0)
        parts.append((at, at + length * one))
        at = at + length * one
    return parts


def block_steps(step: str, horizon: str) -> int:
    """The steps of one block of the gate: a horizon, rounded up to whole steps, at least one."""
    return max(1, (seconds(horizon) + seconds(step) - 1) // seconds(step))


def blocks_of(start: Any, end: Any, step: str, horizon: str) -> list[tuple[datetime, datetime]]:
    """A scoring window cut into the blocks of time that the gate compares by (rule 5 of the
    improvement-loop plan): as many as fit whole, each at least a horizon long (rounded up to
    whole steps), and the steps shared out as `accounts_of` shares them. A sequential replay's
    step rewards stay inside their step, so its blocks share no reward. A single state's reward
    reads the prices of a horizon after it, which for a decision late in a block reach into the
    next one: neighbouring blocks then share prices, and the interval of a slot that does not
    trade is somewhat narrower than it should be."""
    start, end = moment_of(start, "a scoring window's start"), moment_of(end, "a scoring window's end")
    count = ((end - start) // timedelta(seconds=seconds(step))) // block_steps(step, horizon)
    if count < 1:
        raise MarketError(
            f"from {stamp(start)} to {stamp(end)} there is no whole block of {horizon} in steps of {step}"
        )
    return _parts(start, end, step, count, "blocks")


def block_scores(scores: Sequence[Scores], blocks: Sequence[tuple[datetime, datetime]]) -> list[float | None]:
    """Each block's score, every asset's scores of it together (one `Scores` an asset), from the
    decisions made in it. For a sequential replay, in which the policy trades one paper account
    through the whole window, its step rewards in the block added up: its own turnover and fees
    count, at the block's edges too, and a block it no longer traded in (its account worth
    nothing) scores 0. For single states, the mean reward of the block's decisions, and None for
    a block that none fell in."""
    if not scores:
        raise MarketError("there are no scores to cut into blocks")
    replayed = {bool(s.accounts) for s in scores}
    if len(replayed) != 1:
        raise MarketError("a block is scored one way: sequential replays and single states cannot be mixed")
    starts = [a for a, _ in blocks]
    sums: list[list[float]] = [[] for _ in blocks]
    for its in scores:
        if its.accounts:
            _covers(its, blocks)
        for decision in its.decisions:
            at = utc(decision.at)
            n = bisect.bisect_right(starts, at) - 1
            if 0 <= n and at < blocks[n][1]:
                sums[n].append(decision.reward)
    if replayed == {True}:
        return [add(values) if values else 0.0 for values in sums]
    return [mean(values) if values else None for values in sums]


def _covers(replay: Scores, blocks: Sequence[tuple[datetime, datetime]]) -> None:
    """Refuse a sequential replay that is not one paper account through the blocks' window,
    deciding from its first moment, and that leaves a block without a decision but at its end
    (once its account is worth nothing, it decides no more)."""
    window = (stamp(blocks[0][0]), stamp(blocks[-1][1]))
    if [(row["start"], row["end"]) for row in replay.accounts] != [window]:
        spans = ", ".join(f"{row['start']} to {row['end']}" for row in replay.accounts)
        raise MarketError(
            f"a replay to cut into blocks is one paper account from {window[0]} to {window[1]}, not {spans}"
        )
    if not replay.decisions or utc(replay.decisions[0].at) != blocks[0][0]:
        raise MarketError(f"the replay does not decide at the window's start, {window[0]}")
    starts = [a for a, _ in blocks]
    decided = {bisect.bisect_right(starts, utc(d.at)) - 1 for d in replay.decisions}
    if decided != set(range(max(decided) + 1)):
        raise MarketError("the replay left a block without a decision and then decided again")


def sequential(decide: Decide, stretch: Stretch, slot: Any, accounts: int = 20) -> Scores:
    """The policy trades its own paper accounts through `stretch`, cut into `accounts` parts
    that each start with the slot's cash and no position. At each step it is asked with the
    state and the share of the worth it holds, orders still waiting counted (`none` for an
    account worth nothing); `keep`, or an answer that means nothing, keeps that share. A share
    past 1 either way (a short after the price rose) is held as 1, which trades. The accounts
    move in step, so that the policy is asked about all of them at once."""
    if not trades(slot):
        raise MarketError(
            "the slot's rewards do not trade (it names none of "
            f"{', '.join(TRADING_REWARDS)}): its answers are no positions, so its scores are its single states"
        )
    rewards = step_rewards(slot)
    envs = [
        ReplayEnv(stretch.market, stretch.asset, a, b, slot.env, rewards)
        for a, b in accounts_of(stretch, slot.env.step, accounts)
    ]
    seen = [env.reset()[0] for env in envs]
    running = list(range(len(envs)))
    decided: list[list[Decision]] = [[] for _ in envs]
    sums: list[list[float]] = [[] for _ in envs]
    fees: list[list[float]] = [[] for _ in envs]
    while running:
        keeps = {n: kept_share(seen[n]["account"], seen[n]["state"]) for n in running}
        cases = [(seen[n]["state"], None if seen[n]["account"]["position"] is None else keeps[n]) for n in running]
        answers = decide(cases)
        if len(answers) != len(cases):
            raise MarketError(f"the policy gave {len(answers)} answers to {len(cases)} states")
        still = []
        for n, (state, position), answer in zip(running, cases, answers, strict=True):
            holds = held(meaning(answer, slot), keeps[n])
            share = max(-1.0, min(1.0, keeps[n] if holds is None else holds))
            holds = None if holds is None else share  # what it holds: a keep past 1 is held at 1
            observation, reward, terminated, truncated, info = envs[n].step(share)
            decided[n].append(Decision(state["at"], position, answer, holds, reward))
            sums[n].append(reward)
            fees[n].append(info["fees"])
            seen[n] = observation
            if not (terminated or truncated):
                still.append(n)
        running = still
    rows = []
    for n, env in enumerate(envs):
        account = seen[n]["account"]
        rows.append(
            {
                "start": stamp(env.start),
                "end": stamp(env.end),
                "steps": len(decided[n]),
                "reward": add(sums[n]),
                "return": account["equity"] / slot.env.cash - 1,
                "fees": add(fees[n]),
                "turnover": add([abs(d.holds - (d.position or 0.0)) for d in decided[n] if d.holds is not None]),
            }
        )
    return Scores("sequential replay", [row["reward"] for row in rows], [d for its in decided for d in its], rows)


def kept_share(account: Mapping[str, Any], state: Mapping[str, Any]) -> float:
    """The share of the worth held now, orders still waiting counted: what keeping it holds, and
    the share a policy is shown, in training (`trainers.policy`) as in scoring."""
    if account["equity"] <= 0 or not state["bars"]:
        return 0.0
    units = account["units"]
    for waiting in account["pending"]:
        units = units + waiting["quantity"]
    return units * state["bars"][-1]["close"] / account["equity"]


@dataclass(frozen=True)
class Difference:
    """A candidate's units less its parent's, unit by unit: the mean and a 95% interval by
    resampling the units with replacement; no interval (None) from a single unit, such as the
    one paper account a round replays through its window."""

    units: int
    mean: float
    low: float | None
    high: float | None

    def as_data(self) -> dict[str, Any]:
        return {"units": self.units, "mean": self.mean, "low": self.low, "high": self.high}


def paired(parent: Sequence[float], candidate: Sequence[float], resamples: int = 4000, seed: int = 0) -> Difference:
    """The candidate's scores less the parent's, unit by unit (the same episode, or the same
    paper account), with a 95% percentile interval from `resamples` resamplings of the units."""
    if len(parent) != len(candidate) or not parent:
        raise MarketError(f"a paired comparison needs the same units on both sides: {len(parent)} and {len(candidate)}")
    resamples = count_of(resamples, "resamples", 100)
    diffs = [c - p for p, c in zip(parent, candidate, strict=True)]
    n = len(diffs)
    if n == 1:  # resampling one unit gives it back every time: no interval
        return Difference(1, diffs[0], None, None)
    rng = random.Random(seed)
    means = sorted(add([diffs[rng.randrange(n)] for _ in range(n)]) / n for _ in range(resamples))
    return Difference(n, mean(diffs), means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1])
