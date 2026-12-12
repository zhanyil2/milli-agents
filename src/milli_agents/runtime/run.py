"""A team run in a backtest, or on paper as time passes.

A **backtest** pulls the stretch's data at once and moves through it a step at a time. **Paper**
looks at a clock: at each step it pulls what has become known by then, and orders fill once the
bar after them is known. Both decide at the same moments (whole steps since 1970, UTC, from the
start), show each agent only what was known at the moment, trade on the paper broker with the
trader's env (its step, fees, slippage and cash), and write every decision and its fills and
returns to the journal. So a paper run over data that a backtest also covers decides and fills
as the backtest does; a test checks it.

The trader holds its answer's share of the worth, sized at the last price known and filled at
the close of the next bar, as the environment (`milli_rl.env.ReplayEnv`) does. With several
assets, each has an equal part of the worth: long in two assets holds half the worth in each.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..broker import Costs, PaperBroker
from ..config import Config, seconds
from ..journal import Journal, micro, stamp
from ..market import Market, MarketError
from ..outcomes import join_fills, join_returns
from ..sources import Source, open_sources
from .team import Team

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Ran:
    """What a run did."""

    start: datetime
    end: datetime
    step: str
    moments: int
    decisions: int  # new in the journal
    orders: int
    filled: int
    cash: float  # the account began with
    worth: float  # at the end, by the latest prices known then
    outcomes: int  # added to the journal
    waiting: int  # returns whose horizon lies past what is known
    digest: str  # of the journal


class Clock:
    """The time it is, and a way to wait for a moment."""

    def now(self) -> datetime:
        raise NotImplementedError

    def wait_until(self, moment: datetime) -> None:
        raise NotImplementedError


class WallClock(Clock):
    """This machine's clock. A moment is waited for until `settle` after it: an answer is dated in
    whole seconds and a bar takes a moment to settle, so a source hands over a bar that closed at
    the moment only a little later (see Data in the README)."""

    def __init__(
        self, settle: float = 3.0, sleep: Callable[[float], Any] = time.sleep, read: Callable[[], float] = time.time
    ):
        self.settle, self.sleep, self.read = settle, sleep, read

    def now(self) -> datetime:
        return datetime.fromtimestamp(self.read(), UTC)

    def wait_until(self, moment: datetime) -> None:
        target = moment.timestamp() + self.settle
        while (left := target - self.read()) > 0:
            self.sleep(min(left, 60.0))


class ReplayClock(Clock):
    """A clock that reads what it is set to, and that reaches a moment as soon as it is waited for:
    paper as if it were run then, on data that already exists."""

    def __init__(self, start: datetime):
        self.at = start

    def now(self) -> datetime:
        return self.at

    def wait_until(self, moment: datetime) -> None:
        self.at = max(self.at, moment)


def first_moment(at: datetime, step: str) -> datetime:
    """The first moment of the team at or after `at`: a whole number of steps since 1970, UTC."""
    length = seconds(step) * 1_000_000
    since = micro(at) - micro(_EPOCH)
    return _EPOCH + timedelta(microseconds=-(-since // length) * length)


def moments(start: datetime, end: datetime, step: str) -> Iterator[datetime]:
    """The moments the team decides at, from the first at or after `start`, before `end`."""
    at, length = first_moment(start, step), timedelta(seconds=seconds(step))
    while at < end:
        yield at
        at += length


def _horizons(team: Team) -> dict[str, str]:
    return {member.name: member.env.horizon for member in team.members}


class _Run:
    """What a backtest and a paper run share: the team, the account and the journal."""

    def __init__(self, team: Team, journal: Journal, start: datetime, end: datetime):
        if end <= start:
            raise MarketError(f"the run ends at {stamp(end)}, not after it starts at {stamp(start)}")
        self.team, self.journal, self.start, self.end = team, journal, start, end
        env = team.env
        self.costs = Costs(env.fees_bps, env.slippage_bps)
        self.broker: PaperBroker | None = None
        self.own: list[str] = []  # the ids of this run's decisions
        self.decisions = self.outcomes = self.waiting = self.count = 0

    def trade(self, market: Market, at: datetime) -> None:
        if self.broker is None:
            self.broker = PaperBroker(market, self.team.env.cash, self.costs)
        else:
            self.broker.update(market)
        account = self.broker.account(at)
        view = market.view(at)
        self.count += 1
        trader = self.team.trader
        parts = len(trader.assets) if trader is not None and trader.assets is not None else len(market.assets)
        for decision, member, meant in self.team.decide(view, market.assets, account):
            self.decisions += self.journal.record(decision)
            self.own.append(decision.id)
            if member.role != "trader" or meant is None or isinstance(meant, str):
                continue  # an analyst, or keep, or an answer with no meaning: nothing is traded
            price = view.price(decision.asset).close
            held = account.positions.get(decision.asset, 0.0)
            for waiting in account.pending:
                if waiting.asset == decision.asset:
                    held = held + waiting.quantity
            wanted = meant / parts * account.equity / price - held
            if wanted != 0:
                self.broker.order(at, decision.asset, wanted, decision=decision.id)

    def join(self, market: Market, until: datetime | None) -> None:
        fills = [order.fill for order in self.broker.orders if order.fill is not None] if self.broker else []
        if until is not None:
            fills = [fill for fill in fills if fill.at <= until]
        joined = join_fills(self.journal, fills)
        prices = [bar.price() for asset in market.assets for bar in market.view(market.last(asset)).bars(asset)]
        for name, horizon in _horizons(self.team).items():
            joined += join_returns(self.journal, prices, horizon, until=until, agents=[name], decisions=self.own)
        self.outcomes += joined.added
        self.waiting = joined.waiting

    def ran(self, market: Market) -> Ran:
        account = self.broker.account(self.end) if self.broker else None
        orders = self.broker.orders if self.broker else []
        return Ran(
            self.start,
            self.end,
            self.team.env.step,
            self.count,
            self.decisions,
            len(orders),
            sum(1 for order in orders if order.fill is not None and order.fill.at <= self.end),
            self.team.env.cash,
            account.equity if account else self.team.env.cash,
            self.outcomes,
            self.waiting,
            self.journal.digest(),
        )


def _sources(config: Config, folder: Path, sources: Mapping[str, Source] | None, **options) -> Mapping[str, Source]:
    return sources if sources is not None else open_sources(config, folder, **options)


def backtest(
    config: Config,
    folder: Path,
    journal: Journal,
    start: datetime,
    end: datetime,
    *,
    team: Team | None = None,
    history: str = "7d",
    sources: Mapping[str, Source] | None = None,
) -> Ran:
    """Run the team from `start` to `end` on the data its sources give. `history` is how far
    before `start` data is pulled, so that the first states show their bars; data is pulled up
    to the longest horizon after `end`, so that the returns of the last decisions are known."""
    team = team or Team(config, folder)
    longest = max(seconds(horizon) for horizon in _horizons(team).values())
    market = Market.pull(
        _sources(config, folder, sources),
        start - timedelta(seconds=seconds(history)),
        end + timedelta(seconds=longest),
    )
    run = _Run(team, journal, start, end)
    for at in moments(start, end, team.env.step):
        run.trade(market, at)
    run.join(market, None)
    return run.ran(market)


def paper(
    config: Config,
    folder: Path,
    journal: Journal,
    start: datetime,
    end: datetime,
    *,
    clock: Clock,
    team: Team | None = None,
    history: str = "7d",
    sources: Mapping[str, Source] | None = None,
    told: Callable[[str], Any] | None = None,
) -> Ran:
    """Run the team on paper from `start` to `end` by `clock`: at each moment, pull what has
    become known by then, decide, and order. The journal must hold no decision yet: an account
    on paper is not taken up again where an earlier run left it (that comes later)."""
    if journal.counts()["decisions"]:
        raise MarketError(f"{journal.name} holds decisions already: a paper run starts a journal of its own")
    team = team or Team(config, folder)
    pulled_from = _sources(config, folder, sources, now=clock.now)
    back = timedelta(seconds=seconds(history))
    run = _Run(team, journal, start, end)
    market = None
    for at in moments(start, end, team.env.step):
        clock.wait_until(at)
        market = Market.pull(pulled_from, start - back, at)  # from where a backtest pulls: the same states
        run.trade(market, at)
        run.join(market, at)
        if told is not None:
            told(f"{stamp(at)}: {run.decisions} decisions, {len(run.broker.orders)} orders")
    clock.wait_until(end)
    market = Market.pull(pulled_from, start - back, end)
    if run.broker is not None:
        run.broker.update(market)
    run.join(market, end)
    return run.ran(market)
