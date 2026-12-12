"""The paper broker: market orders filled from the replayed market, with fees and slippage.

An order placed at a moment fills at the close of the bar after the one it was decided on
(see `Market.fill`), with slippage against it: a buyer pays more than the close and a seller
gets less. The fee is a share of what was traded. The fill becomes part of the account when
that bar became known, not before. These are the conservative defaults of the plan's first
risk ("the simulator is not the market"): an order never fills at a price it has already seen.

Shorts and negative cash are allowed: limits on them are the risk rules' business, not the
broker's. The arithmetic is the four basic operations on doubles, added up one at a time in
a fixed order, so the same orders give the same numbers on every system and Python version.
(`sum()` of floats is not used for that reason: from Python 3.12 it rounds differently.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .journal import stamp
from .market import Market, MarketError, finite, moment_of
from .outcomes import Fill


@dataclass(frozen=True)
class Costs:
    """What trading costs, in basis points (hundredths of a percent): the fee on what is
    traded, and how far the price moves against an order."""

    fees_bps: float = 5.0
    slippage_bps: float = 2.0

    def __post_init__(self):
        for name in ("fees_bps", "slippage_bps"):
            value = finite(getattr(self, name), name)
            if value < 0:
                raise MarketError(f"{name} must be 0 or more")
            object.__setattr__(self, name, value)
        if self.slippage_bps >= 10_000:
            raise MarketError("slippage_bps must be below 10000: a price cannot fall to 0 or below")


@dataclass(frozen=True)
class Order:
    """A market order: placed at `at`, for `quantity` of `asset` (above 0 buys, below sells).
    `decision` is the id of the decision that caused it; `fill` is None when the data has no
    bar to fill it at."""

    id: str
    at: datetime
    asset: str
    quantity: float
    decision: str
    fill: Fill | None


@dataclass(frozen=True)
class Account:
    """An account as it was known at `at`: only the fills known by then count."""

    at: datetime
    cash: float
    positions: dict[str, float]  # units of each asset held, below 0 when short; none held is left out
    equity: float  # cash, and each position at the latest price known
    fees: float  # paid so far
    pending: tuple[Order, ...] = ()  # placed, and not yet known to have filled
    fills: tuple[Fill, ...] = field(default=())  # known, oldest first


class PaperBroker:
    """An account that starts with `cash` and trades on the replayed `market`."""

    def __init__(self, market: Market, cash: float = 10_000.0, costs: Costs | None = None):
        cash = finite(cash, "the cash an account begins with")
        if cash <= 0:
            raise MarketError("the cash an account begins with must be above 0")
        self.market, self.cash, self.costs = market, cash, costs or Costs()
        self.orders: list[Order] = []

    def order(self, at: Any, asset: str, quantity: Any, decision: str | None = None) -> Order:
        """Place a market order at `at` and say how it filled. Orders are placed in time order."""
        at = moment_of(at, "an order")
        quantity = finite(quantity, "the quantity of an order")
        if quantity == 0:
            raise MarketError("the quantity of an order must not be 0")
        if self.orders and at < self.orders[-1].at:
            raise MarketError(
                f"an order at {stamp(at)} comes after one at {stamp(self.orders[-1].at)}: "
                "orders are placed in time order"
            )
        bar = self.market.fill(asset, at)
        ident = f"paper-{len(self.orders) + 1}"
        decision = ident if decision is None else decision
        fill = None
        if bar is not None:
            slip = self.costs.slippage_bps / 10_000
            price = bar.close * (1 + slip) if quantity > 0 else bar.close * (1 - slip)
            fee = abs(quantity) * price * (self.costs.fees_bps / 10_000)
            fill = Fill(ident, decision, bar.at, quantity, price, fee)
        placed = Order(ident, at, asset, quantity, decision, fill)
        self.orders.append(placed)
        return placed

    def account(self, at: Any) -> Account:
        """The account as it was known at `at`."""
        at = moment_of(at, "an account")
        cash, fees = self.cash, 0.0
        units: dict[str, float] = {}
        pending: list[Order] = []
        fills: list[Fill] = []
        for placed in self.orders:  # an order placed later never fills sooner, so this is the order of the fills
            if placed.at > at:
                break
            fill = placed.fill
            if fill is None or fill.at > at:
                pending.append(placed)
                continue
            cash = cash - fill.quantity * fill.price - fill.fee
            fees = fees + fill.fee
            units[placed.asset] = units.get(placed.asset, 0.0) + fill.quantity
            fills.append(fill)
        positions = {asset: units[asset] for asset in sorted(units) if units[asset] != 0}
        equity = cash
        view = self.market.view(at)
        for asset, held in positions.items():
            equity = equity + held * view.price(asset).close  # a fill known by now means its bar is
        return Account(at, cash, positions, equity, fees, tuple(pending), tuple(fills))
