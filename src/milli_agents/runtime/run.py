"""A team run in a backtest, or on paper as time passes.

A **backtest** pulls the stretch's data at once and moves through it a step at a time. **Paper**
looks at a clock: at each step it pulls what has become known by then, and orders fill once the
bar after them is known. Both decide at the same moments (whole steps since 1970, UTC, from the
start), show each agent only what was known at the moment, trade on the paper broker with the
trader's env (its step, fees, slippage and cash), and write every decision, its fills known by
the end, and its returns to a journal of their own. So a paper run over data that a backtest
also covers decides and fills as the backtest does; a test checks it.

A source whose data is at hand (a file, made-up data) is pulled whole, so the states at the first
moment show every bar and item they would with all of the data; paper pulls it whole at its first
moment only, and then each from the earliest record of it a state can still show (`still_shown`). A source
asked for a stretch over the network is pulled from where `pulled_from` says.

The trader trades each asset as the environment (`milli_rl.env.ReplayEnv`) trades one: it holds
its answer's share of the whole worth, sized at the last price known and filled at the close of
the next bar. So `long` in two assets holds the worth twice over. A run stops, as the
environment's stretch does, once the account is worth nothing, and is worth then what it was
worth at that moment. It also stops when a model cannot answer (an outside LLM that is not
reached, or asked past its `most_calls`), with every decision made until then in the journal.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..broker import Costs, PaperBroker
from ..config import Config, seconds
from ..journal import Journal, micro, stamp
from ..market import Market, MarketError
from ..outcomes import join_fills, join_returns
from ..sources import Source, open_sources
from .models import ModelError
from .team import RunError, Team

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
    worth: float  # at the end, or where it stopped, by the latest prices known then
    outcomes: int  # added to the journal
    waiting: int  # returns whose horizon lies past what is known
    digest: str  # of the journal
    skipped: int = 0  # moments a paper run's clock was already a step past
    stopped: str = ""  # why it stopped before its end, if it did
    failed: bool = False  # it stopped as a model could not answer
    assets: int = 0  # that the trader decided on
    most_held: float = 0.0  # the largest share of the worth its answers hold in one asset
    fresh: Mapping[str, tuple[datetime, ...]] = field(
        default_factory=dict
    )  # a paper run: each asset's moments with new data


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


def _estimate(source: Source, team: Team) -> int:
    """Seconds before the first moment a source asked for a stretch is pulled from: what every
    agent's `bars_shown` bars take, by the bar it states, with two bars and its delay to spare;
    a week when it states no bar."""
    settings = source.settings
    delay = seconds(settings.delay) if getattr(settings, "delay", None) else 0
    bar = getattr(settings, "bar", None)
    if bar is None:
        return seconds("7d") + delay
    return (max(member.env.bars_shown for member in team.members) + 2) * seconds(bar) + delay


def pulled_from(
    sources: Mapping[str, Source], team: Team, first: datetime, history: str | None = None
) -> dict[str, datetime | None]:
    """Where each source is pulled from, for states from `first`, the first moment, on.

    A source whose data is at hand (`at_hand`: a file, made-up data) is pulled whole (None), so
    the states at `first` show every bar and item they would with all of the data. A source asked
    for a stretch over the network (an API, an exchange) is asked once, from `_estimate` before
    `first`: its first states show fewer items than all of its data would when its items are
    older, and fewer bars when its market closes for longer than the two bars to spare. With
    `history`, every source is pulled from that long before `first`."""
    if history is not None:
        return {name: first - timedelta(seconds=seconds(history)) for name in sources}
    return {
        name: None if source.at_hand else first - timedelta(seconds=_estimate(source, team))
        for name, source in sources.items()
    }


def still_shown(market: Market, team: Team, at: datetime, gave: Mapping[str, tuple[list, list]]) -> dict[str, datetime]:
    """For each source, by what it `gave`, the earliest moment a record of it known at `at` can be
    shown in a state from `at` on: the oldest of its records among the latest bars of each asset,
    the latest items about each asset an item names, and the latest items about no one asset, as
    many as an agent is shown (`at` when none of its records is among them). A record older than
    those is older than what any later state shows: about an asset that gets its first price only
    later, a state shows its items, or those about no one asset, and both are counted."""
    view = market.view(at)
    bars = max(member.env.bars_shown for member in team.members)
    items = max(member.env.items_shown for member in team.members)
    shown: set[int] = set()
    for asset in market.assets:
        shown |= {id(bar) for bar in view.bars(asset, last=bars)}
    for asset in {item.asset for item in view.items()}:  # "" among them: the items about no one asset
        shown |= {id(item) for item in view.items(asset, last=items)}
    return {
        name: min((record.at for record in (*its_bars, *its_items) if id(record) in shown), default=at)
        for name, (its_bars, its_items) in gave.items()
    }


class _Run:
    """What a backtest and a paper run share: the team, the account and the journal."""

    def __init__(self, team: Team, journal: Journal, start: datetime, end: datetime):
        if end <= start:
            raise MarketError(f"the run ends at {stamp(end)}, not after it starts at {stamp(start)}")
        if journal.counts()["decisions"]:
            # Its orders' ids start again, and an account is not taken up where it was left.
            raise MarketError(f"{journal.name} holds decisions already: a run starts a journal of its own")
        self.team, self.journal, self.start, self.end = team, journal, start, end
        env = team.env
        self.costs = Costs(env.fees_bps, env.slippage_bps)
        self.broker: PaperBroker | None = None
        self.own: list[str] = []  # the ids of this run's decisions
        self.decisions = self.outcomes = self.waiting = self.count = self.skipped = 0
        self.stopped, self.failed = "", False
        self.until = end  # where it ended: its end, or where it stopped
        self.traded: set[str] = set()  # the assets the trader decided on

    def check_calls(self, market: Market, count: int) -> None:
        """Refuse, before any call, a run that may ask an outside LLM more than its `most_calls`:
        up to once a moment for each asset of `market` it decides on."""
        problems = []
        for member in self.team.members:
            most = getattr(member.model, "most_calls", None)
            if most is None:
                continue
            assets = [asset for asset in market.assets if member.assets is None or asset in member.assets]
            asked = count * len(assets)
            if asked > most:
                problems.append(
                    f"agents.{member.name}.most_calls: {member.name} may be asked up to {asked} times in this run, "
                    f"once a moment about each asset, more than its most_calls, {most}: "
                    "raise it, or run a shorter stretch"
                )
        if problems:
            raise RunError(problems)

    def trade(self, market: Market, at: datetime) -> bool:
        """Decide at `at` and place the trader's orders. False once the account is worth nothing."""
        if self.broker is None:
            self.broker = PaperBroker(market, self.team.env.cash, self.costs)
        else:
            self.broker.update(market)
        account = self.broker.account(at)
        if account.equity <= 0:
            self.stop(at, f"the account was worth {account.equity:,.2f} at {stamp(at)}: nothing more is traded")
            return False
        view = market.view(at)
        self.count += 1
        try:
            for decision, member, meant in self.team.decide(view, market.assets, account):
                self.decisions += self.journal.record(decision)
                self.own.append(decision.id)
                if member.role == "trader":
                    self.traded.add(decision.asset)
                if member.role != "trader" or meant is None or isinstance(meant, str):
                    continue  # an analyst, or keep, or an answer with no meaning: nothing is traded
                price = view.price(decision.asset).close
                held = account.positions.get(decision.asset, 0.0)
                for waiting in account.pending:
                    if waiting.asset == decision.asset:
                        held = held + waiting.quantity
                wanted = meant * account.equity / price - held
                if wanted != 0:
                    self.broker.order(at, decision.asset, wanted, decision=decision.id)
        except ModelError as error:
            self.stop(at, f"at {stamp(at)}, {error}", failed=True)
            return False
        return True

    def stop(self, at: datetime, why: str, *, failed: bool = False) -> None:
        self.stopped, self.failed, self.until = why, failed, at

    def join(self, market: Market, until: datetime | None) -> None:
        """Join the fills known by `until` (where the run ended, when None) and the returns the
        market gives (all of them, when None)."""
        limit = until if until is not None else self.until
        fills = [order.fill for order in self.broker.orders if order.fill is not None] if self.broker else []
        joined = join_fills(self.journal, [fill for fill in fills if fill.at <= limit])
        prices = [bar.price() for asset in market.assets for bar in market.view(market.last(asset)).bars(asset)]
        for name, horizon in _horizons(self.team).items():
            joined += join_returns(self.journal, prices, horizon, until=until, agents=[name], decisions=self.own)
        self.outcomes += joined.added
        self.waiting = joined.waiting

    def ran(self) -> Ran:
        account = self.broker.account(self.until) if self.broker else None
        orders = self.broker.orders if self.broker else []
        return Ran(
            self.start,
            self.end,
            self.team.env.step,
            self.count,
            self.decisions,
            len(orders),
            sum(1 for order in orders if order.fill is not None and order.fill.at <= self.until),
            self.team.env.cash,
            account.equity if account else self.team.env.cash,
            self.outcomes,
            self.waiting,
            self.journal.digest(),
            skipped=self.skipped,
            stopped=self.stopped,
            failed=self.failed,
            assets=len(self.traded),
            most_held=self.team.most_held,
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
    history: str | None = None,
    sources: Mapping[str, Source] | None = None,
) -> Ran:
    """Run the team from `start` to `end` on the data its sources give, into a journal of its own.
    Each source is pulled from where `pulled_from` says (`history` before the first moment, when
    given) up to the longest horizon after `end`, so that the returns of the last decisions are
    known."""
    team = team or Team(config, folder)
    run = _Run(team, journal, start, end)
    longest = max(seconds(horizon) for horizon in _horizons(team).values())
    given = _sources(config, folder, sources)
    froms = pulled_from(given, team, first_moment(start, team.env.step), history)
    market = Market.pull(given, froms, end + timedelta(seconds=longest))
    times = list(moments(start, end, team.env.step))
    run.check_calls(market, len(times))
    for at in times:
        if not run.trade(market, at):
            break
    run.join(market, None)
    return run.ran()


def paper(
    config: Config,
    folder: Path,
    journal: Journal,
    start: datetime,
    end: datetime,
    *,
    clock: Clock,
    team: Team | None = None,
    history: str | None = None,
    sources: Mapping[str, Source] | None = None,
    told: Callable[[str], Any] | None = None,
) -> Ran:
    """Run the team on paper from `start` to `end` by `clock`, into a journal of its own: at each
    moment, pull what has become known by then, decide, and order. A moment the clock is already
    a step past (a machine that slept) is skipped, not decided late."""
    team = team or Team(config, folder)
    run = _Run(team, journal, start, end)
    given = _sources(config, folder, sources, now=clock.now)
    step = timedelta(seconds=seconds(team.env.step))
    times = list(moments(start, end, team.env.step))
    say = told or (lambda line: None)
    froms: dict[str, datetime] | None = None
    last = end
    fresh: dict[str, list[datetime]] = {}
    known: dict[str, list[datetime]] = {}  # each asset's latest bar times, across moments
    for at in times:
        clock.wait_until(at)
        if clock.now() - at >= step:
            run.skipped += 1
            say(f"{stamp(at)}: skipped, as the clock was at {stamp(clock.now())} already")
            continue
        narrowed = froms is not None
        if froms is None:  # where a backtest pulls from: the same states
            froms = pulled_from(given, team, first_moment(start, team.env.step), history)
        market, gave = Market.pulled(given, froms, at)
        if not narrowed and None in froms.values():  # a source at hand: whole once, then what can be shown
            since = still_shown(market, team, at, gave)
            froms = {name: since[name] if begins is None else begins for name, begins in froms.items()}
        if run.broker is None:
            run.check_calls(market, len(times))  # the assets known at its first moment
        for asset in fresh_at(market, at, team.env.step, known):
            fresh.setdefault(asset, []).append(at)
        if not run.trade(market, at):
            say(f"{stamp(at)}: stopped: {run.stopped}")
            last = at
            break
        run.join(market, at)
        say(f"{stamp(at)}: {run.decisions} decisions, {len(run.broker.orders)} orders")
    clock.wait_until(last)
    if froms is None:
        froms = pulled_from(given, team, first_moment(start, team.env.step), history)
    market = Market.pull(given, froms, last)
    if run.broker is not None:
        run.broker.update(market)
    run.join(market, last)
    return replace(run.ran(), fresh={asset: tuple(ats) for asset, ats in fresh.items()})


def fresh_at(market: Market, at: datetime, step: str, known: dict[str, list[datetime]] | None = None) -> list[str]:
    """The assets of `market` with new data at `at`: a bar known less than a step ago, or less
    than the shortest time between its last few bars (a daily bar, a day). Past it the team decides
    on the last price known, which is no new time on paper. The time between bars, not a bar's own
    span, since that would count a source's delay too; the shortest, so a hole just before the
    data ends does not stretch it. `known` keeps the bar times seen at earlier moments of a run, for
    a market narrowed to the bars its agents are still shown."""
    reach = timedelta(seconds=seconds(step))
    known = {} if known is None else known
    view = market.view(at)
    fresh = []
    for asset in market.assets:
        times = sorted({*known.get(asset, ()), *(bar.at for bar in view.bars(asset, last=4))})[-4:]
        known[asset] = times
        if times:
            gaps = [later - earlier for earlier, later in zip(times, times[1:], strict=False)]
            if at - times[-1] < max(reach, min(gaps, default=reach)):
                fresh.append(asset)
    return fresh
