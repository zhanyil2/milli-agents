"""Rewards: what a decision earned, worked from what came after it.

Each function judges one decision from the columns that only rewards read (an episode's
`later`, see `milli_rl.episodes`) and from what the answer means. The same functions judge an
episode in a training job and a decision in the journal (`score_journal`, which rebuilds those
columns from the market), so both give the same numbers. The account is valued as the paper
broker values it: at the last price known, with a trade counted once its fill is known. So
`pnl_net` over a horizon is what the environment's step of that length gives.

What an answer means is a number from -1 to 1, or `keep`. For trading it is the share of the
account's worth to hold after the decision (long 1, flat 0, short -1), and `keep` holds what was
held before. For sentiment its sign is the direction the agent expects. For news tracking
anything but 0 is an alert. Common words have a meaning (`WORDS`); a slot's `means` gives one to
any other answer. An answer that has none is invalid: only `invalid_answer` judges it, and every
other reward gives it 0.

Every number is worked with the four basic operations and a square root, added up one term at
a time in a fixed order, and thresholds are compared exactly, so the same episode gives the
same rewards on every system and Python version.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Any

from milli_agents.broker import Costs
from milli_agents.config import ANSWER_WORDS, HOLDING_REWARDS, KEEP, NEWS_REWARDS, Env, Reward, seconds
from milli_agents.journal import Journal, stamp, utc
from milli_agents.market import Market, MarketError, finite, moment_of

from .episodes import later_of, why_unpriced

WORDS = ANSWER_WORDS  # what common answers mean
BAND_BPS = 10.0  # outcome_match: a move this small or smaller, in basis points, counts as no move
FLOOR = 1e-4  # risk_adjusted: the least volatility a profit is divided by, one basis point
MOST_HELD = 10.0  # a position past this many times the worth is refused: units, likely, not a share


Meaning = float | str  # a number from -1 to 1, or KEEP


def meaning_of(answer: Any, means: Mapping[str, Meaning] | None = None) -> Meaning | None:
    """What `answer` means, from `means` or from `WORDS`, compared without case; None if nothing."""
    if not isinstance(answer, str):
        return None
    said = answer.strip().lower()
    own = {name.strip().lower(): value for name, value in (means or {}).items()}
    found = own[said] if said in own else WORDS.get(said)
    return found if found is None or found == KEEP else float(found)


@dataclass(frozen=True)
class Judged:
    """One decision as the rewards see it: the share of worth held before it, and what came after."""

    at: datetime
    position: float
    price: float  # the last price known at the decision: what an order is sized by
    entry: tuple[datetime, float]  # the bar an order placed then fills at
    closes: tuple[tuple[datetime, float], ...]  # known after the decision, up to a horizon after it
    items: tuple[tuple[datetime, str, str], ...]  # about the asset: when known, source, id
    earlier_price: tuple[datetime, float] | None  # the last price known a horizon before the decision
    earlier_closes: tuple[tuple[datetime, float], ...]  # known in the horizon before the decision
    earlier_items: tuple[tuple[datetime, str, str], ...]
    costs: Costs
    horizon: timedelta  # how far `closes` and `items` reach, and `earlier_*` go back

    @classmethod
    def of(cls, at: Any, position: Any, later: Mapping[str, Any], settings: Env) -> Judged:
        """From an episode's moment, position and `later` columns, and the slot's settings,
        whose horizon must be the one the columns were made with."""
        at = moment_of(at, "a decision")
        position = finite(position, "a decision's position")  # a share of the worth: past 1 after a rise
        if abs(position) > MOST_HELD:
            raise MarketError(
                f"a decision's position is a share of the worth, and {position!r} is more than {MOST_HELD:g} times "
                "it: was a number of units written?"
            )
        try:
            made = later["horizon"]
            same = seconds(made) == seconds(settings.horizon)
        except (KeyError, TypeError, ValueError) as error:
            raise MarketError(f"the later columns of a decision at {stamp(at)} cannot be read: {error!r}") from None
        if not same:
            raise MarketError(
                f"the later columns of a decision at {stamp(at)} were made with a horizon of {made}, and are judged "
                f"with one of {settings.horizon}: make them again with the slot's settings"
            )
        try:
            earlier = later["earlier"]
            return cls(
                at=at,
                position=position,
                price=float(later["price"]["close"]),
                entry=_point(later["entry"]),
                closes=tuple((utc(when), float(close)) for when, close in later["closes"]),
                items=tuple((utc(when), source, ident) for when, source, ident in later["items"]),
                earlier_price=None if earlier["price"] is None else _point(earlier["price"]),
                earlier_closes=tuple((utc(when), float(close)) for when, close in earlier["closes"]),
                earlier_items=tuple((utc(when), source, ident) for when, source, ident in earlier["items"]),
                costs=Costs(settings.fees_bps, settings.slippage_bps),
                horizon=timedelta(seconds=seconds(settings.horizon)),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise MarketError(f"the later columns of a decision at {stamp(at)} cannot be read: {error!r}") from None

    def traded(self, target: float) -> tuple[float, float]:
        """Cash and units after moving to `target` of the worth, as a share of the worth at the
        decision: sized at the price known then, filled at the entry bar's close with slippage
        against the order and the fee on what was traded, as the paper broker does."""
        quantity = (target - self.position) / self.price
        slip, rate = self.costs.slippage_bps / 10_000, self.costs.fees_bps / 10_000
        fill = self.entry[1] * (1 + slip) if quantity > 0 else self.entry[1] * (1 - slip)
        fee = abs(quantity) * fill * rate
        cash = (1 - self.position) - quantity * fill - fee
        return cash, self.position / self.price + quantity

    def worths(self, target: float) -> list[float]:
        """The worth at the decision and at each close known up to a horizon after it, as a
        share of the worth at the decision: the position held before until the order's fill
        is known, the new one from then on."""
        cash, units = self.traded(target)
        before_cash, before_units = 1 - self.position, self.position / self.price
        end = self.at + self.horizon
        return [1.0] + [
            cash + units * close if when >= self.entry[0] else before_cash + before_units * close
            for when, close in self.closes
            if when <= end
        ]

    def unpriced(self) -> str:
        """Why the position the decision takes earns no move of the price within the horizon,
        so that `HOLDING_REWARDS` would see only its costs; '' when it earns one."""
        return why_unpriced(self.at, self.entry[0], (when for when, _ in self.closes), self.horizon)

    def reach(self, reward: Reward) -> timedelta:
        """The horizon `reward` looks over: its own, or the slot's. It cannot be longer than
        the slot's, since nothing later than that was kept."""
        own = self.horizon if reward.horizon is None else timedelta(seconds=seconds(reward.horizon))
        if own > self.horizon:
            raise MarketError(
                f"{reward.fn} looks {reward.horizon} ahead, past the slot's horizon: only that much was kept"
            )
        return own


def _point(point: Mapping[str, Any]) -> tuple[datetime, float]:
    return utc(point["at"]), float(point["close"])


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))  # the number as it is written: 0.1 is a tenth


# ------------------------------------------------------------------------ trading


def pnl_net(c: Judged, meaning: float, reward: Reward) -> float:
    """The change in the worth from the decision to a horizon after it, as a share of the worth
    at the decision, when `meaning` of it is held from then on: the trade that gets there pays
    its slippage and fee once its fill is known, and the worth is valued at the last price known."""
    return c.worths(meaning)[-1] - 1


def drawdown_penalty(c: Judged, meaning: float, reward: Reward) -> float:
    """Minus the largest fall of the worth from its highest so far, over the closes known up to
    a horizon after the decision, as a share of the worth at the decision. 0 when it never falls."""
    peak, worst = 1.0, 0.0
    for worth in c.worths(meaning):
        peak = max(peak, worth)
        worst = max(worst, peak - worth)
    return 0.0 - worst  # never -0.0


def turnover_penalty(c: Judged, meaning: float, reward: Reward) -> float:
    """Minus the share of the worth that the decision trades."""
    return 0.0 - abs(meaning - c.position)


def risk_adjusted(c: Judged, meaning: float, reward: Reward) -> float:
    """`pnl_net` divided by how much the price moved on the way: the square root of the sum
    of the squared moves from close to close, from the price at the decision to a horizon
    after it. At least one basis point, so a market that did not move gives no huge number."""
    squares, before, end = 0.0, c.price, c.at + c.horizon
    for when, close in c.closes:
        if when > end:
            break
        move = close / before - 1
        squares = squares + move * move
        before = close
    return pnl_net(c, meaning, reward) / max(math.sqrt(squares), FLOOR)


# ------------------------------------------------------------------------ sentiment


def outcome_match(c: Judged, meaning: float, reward: Reward) -> float:
    """1 when the direction of the answer is the direction the price then took, else 0. The
    move is the last price known at the horizon over the price at the decision; a move of
    `band_bps` or less either way (10 unless given) counts as none, the direction 0. With a
    horizon shorter than a bar no price becomes known in it: every move is none."""
    ahead = c.at + c.reach(reward)
    then = c.price
    for when, close in c.closes:
        if when > ahead:
            break
        then = close
    band = _exact(BAND_BPS if reward.band_bps is None else reward.band_bps) / 10_000
    moved = (_exact(then) - _exact(c.price)) / _exact(c.price)
    went = 1 if moved > band else -1 if moved < -band else 0
    said = 1 if meaning > 0 else -1 if meaning < 0 else 0
    return 1.0 if said == went else 0.0


# ------------------------------------------------------------------------ news tracking


def _confirmed(
    reward: Reward,
    after: datetime,
    until: datetime,
    price: float | None,
    closes: Iterable[tuple[datetime, float]],
    items: Iterable[tuple[datetime, str, str]],
) -> datetime | None:
    """When the event that `reward` describes was first confirmed after `after`, up to
    `until`: an item about the asset from one of its sources, or a close that has moved by
    `move` or more from `price`. An item comes first when both are at one moment. None if not."""
    first: datetime | None = None
    sources = set(reward.sources or ())
    for when, source, _ in items:
        if after < when <= until and source in sources:
            first = when
            break
    if reward.move is not None and price is not None:
        needed = _exact(reward.move) * _exact(price)
        for when, close in closes:
            if after < when <= until and abs(_exact(close) - _exact(price)) >= needed:
                if first is None or when < first:
                    first = when
                break
    return first


def _after(c: Judged, reward: Reward) -> datetime | None:
    return _confirmed(reward, c.at, c.at + c.reach(reward), c.price, c.closes, c.items)


def event_recall(c: Judged, meaning: float, reward: Reward) -> float:
    """1 for an alert about an event that is then confirmed within the horizon, else 0."""
    return 1.0 if meaning != 0 and _after(c, reward) is not None else 0.0


def false_alarm(c: Judged, meaning: float, reward: Reward) -> float:
    """-1 for an alert about an event that is not confirmed within the horizon, else 0."""
    return -1.0 if meaning != 0 and _after(c, reward) is None else 0.0


def lateness(c: Judged, meaning: float, reward: Reward) -> float:
    """For an alert about an event that had already been confirmed within the horizon before
    the decision: minus how long before, as a share of the horizon. The rule is the same,
    measured from a horizon before: a move from the price known then (so with no price known
    then, only an item can confirm). Else 0."""
    if meaning == 0:
        return 0.0
    span = c.reach(reward)
    since = c.at - span
    price = c.earlier_price[1] if c.earlier_price is not None else None
    for when, close in c.earlier_closes:
        if when > since:
            break
        price = close
    first = _confirmed(reward, since, c.at, price, c.earlier_closes, c.earlier_items)
    return 0.0 if first is None else 0.0 - (c.at - first) / span


# ------------------------------------------------------------------------ answers


def invalid_answer(c: Judged, meaning: float | None, reward: Reward) -> float:
    """-1 for an answer that has no meaning, else 0."""
    return -1.0 if meaning is None else 0.0


REWARDS: dict[str, Callable[[Judged, Any, Reward], float]] = {
    "pnl_net": pnl_net,
    "drawdown_penalty": drawdown_penalty,
    "turnover_penalty": turnover_penalty,
    "risk_adjusted": risk_adjusted,
    "outcome_match": outcome_match,
    "event_recall": event_recall,
    "false_alarm": false_alarm,
    "lateness": lateness,
    "invalid_answer": invalid_answer,
}


def parts(c: Judged, meaning: Meaning | None, rewards: Iterable[Reward]) -> list[float]:
    """Each reward's value, unweighted, in the order given. `keep` is the position held before,
    and to the news rewards it is no alert: it says nothing new."""
    values: list[float] = []
    for r in rewards:
        said = meaning
        if said == KEEP:
            said = 0.0 if r.fn in NEWS_REWARDS else c.position
        values.append(REWARDS[r.fn](c, said, r) if said is not None or r.fn == "invalid_answer" else 0.0)
    return values


def total(c: Judged, meaning: Meaning | None, rewards: Iterable[Reward]) -> float:
    """The weighted sum of the rewards, added in the order given."""
    rewards = list(rewards)
    added = 0.0
    for r, value in zip(rewards, parts(c, meaning, rewards), strict=True):
        added = added + r.weight * value
    return added


def every_answer(
    episode: Mapping[str, Any],
    answers: Iterable[str],
    rewards: Iterable[Reward],
    settings: Env,
    means: Mapping[str, Meaning] | None = None,
) -> dict[str, float]:
    """The reward of each of a slot's answers to one episode, from the same later prices: what
    the all-answers update learns from."""
    try:
        at, position, later = episode["at"], episode["position"], episode["later"]
    except (KeyError, TypeError):
        raise MarketError("an episode must have its at, position and later columns") from None
    c = Judged.of(at, position, later, settings)
    rewards = list(rewards)
    why = c.unpriced() if any(r.fn in HOLDING_REWARDS for r in rewards) else ""
    if why:
        raise MarketError(f"the episode at {stamp(c.at)} cannot be judged: {why}")
    return {answer: total(c, meaning_of(answer, means), rewards) for answer in answers}


@dataclass(frozen=True)
class Scored:
    """A decision in the journal and the reward it earned."""

    decision: Any
    reward: float
    parts: tuple[float, ...]


def score_journal(
    journal: Journal,
    market: Market,
    rewards: Iterable[Reward],
    settings: Env,
    means: Mapping[str, Meaning] | None = None,
    agent: str | None = None,
) -> tuple[list[Scored], list[tuple[Any, str]]]:
    """The reward each decision in the journal earned (`agent`'s only, when named), judged
    from the market as the episodes are; and the decisions that cannot be, with the reason.
    A decision's `position` is read as the share of the worth held before it (none: 0)."""
    rewards = list(rewards)
    holding = any(r.fn in HOLDING_REWARDS for r in rewards)
    scored: list[Scored] = []
    skipped: list[tuple[Any, str]] = []
    for decision in journal.decisions(agent):
        position = 0.0 if decision.position is None else decision.position
        if decision.asset not in market.assets:
            skipped.append((decision, f"there are no prices of {decision.asset or 'no one asset'} in the market"))
            continue
        later, why = later_of(market, decision.asset, decision.at, settings)
        if later is None:
            skipped.append((decision, why))
            continue
        try:
            c = Judged.of(decision.at, position, later, settings)
        except MarketError as error:
            skipped.append((decision, str(error)))
            continue
        why = c.unpriced() if holding else ""
        if why:
            skipped.append((decision, why))
            continue
        meaning = meaning_of(decision.answer, means)
        values = parts(c, meaning, rewards)
        added = 0.0
        for r, value in zip(rewards, values, strict=True):
            added = added + r.weight * value
        scored.append(Scored(decision, added, tuple(values)))
    return scored, skipped
