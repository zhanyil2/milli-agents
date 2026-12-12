"""A step-by-step environment over the replayed market, for slots trained by PPO or SAC.

It keeps Gymnasium's calls, `reset()` and `step(action)`, without importing Gymnasium, so the
base install stays small; a wrapper with spaces comes with the `[rl-policy]` extra.

At each step the action is the share of the account's worth to hold in one asset, from -1
(all of it short) to 1 (all of it long). The difference from what is held, with orders still
waiting counted as held, is ordered at the step's moment and filled by the paper broker. The
observation is what was known at the step: the market's state and the account. The reward is
the change in the account's worth over the step, as a share of the cash it began with
(`pnl_net`); a slot may add `drawdown_penalty` (minus how much the step deepened the worst
fall of the worth from its highest, as a share of that cash) and `turnover_penalty` (minus
the share of the worth the step traded), each with its weight. The worth is looked at once a
step, at the step's moment. For a full step that starts with no order waiting, its
`turnover_penalty`, and its `pnl_net` times the starting cash over the worth at the step, are
what `milli_rl.rewards` gives the same decision with a horizon of one step; its drawdown is
over the whole stretch, where the library's is within one. (The library's position holds no
order still waiting.)
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from milli_agents.broker import Costs, PaperBroker
from milli_agents.config import STEP_REWARDS, Env, Reward, seconds
from milli_agents.journal import stamp
from milli_agents.market import Market, MarketError, moment_of


class ReplayEnv:
    """Steps through `market` from `start` to `end`, one `settings.step` at a time, trading `asset`.

    The last step ends at `end` and is shorter when the stretch is not a whole number of
    steps. The stretch is over (truncated) at `end`, and ends early (terminated) when the
    account is worth nothing or less.
    """

    def __init__(
        self,
        market: Market,
        asset: str,
        start: Any,
        end: Any,
        settings: Env | None = None,
        rewards: Sequence[Reward] | None = None,
    ):
        self.market, self.asset, self.settings = market, asset, settings or Env()
        self.rewards = tuple(rewards) if rewards is not None else (Reward(fn="pnl_net"),)
        if not self.rewards:
            raise MarketError("an environment needs at least one reward")
        for reward in self.rewards:
            if not isinstance(reward, Reward):
                raise MarketError(f"each reward must be a Reward, such as Reward(fn='pnl_net'): not {reward!r}")
            if reward.fn not in STEP_REWARDS:
                raise MarketError(
                    f"the environment rewards step by step, by {', '.join(STEP_REWARDS)}: not {reward.fn}"
                )
        self.start, self.end = moment_of(start, "the stretch's start"), moment_of(end, "the stretch's end")
        self.step_length = timedelta(seconds=seconds(self.settings.step))
        self.costs = Costs(self.settings.fees_bps, self.settings.slippage_bps)
        if asset not in market.assets:
            raise MarketError(f"there are no prices of {asset} in the market")
        if self.end < self.start:
            raise MarketError(f"the stretch ends at {stamp(self.end)}, before it starts")
        if self.end - self.start < self.step_length:
            raise MarketError(
                f"the stretch from {stamp(self.start)} to {stamp(self.end)} "
                f"is shorter than one step of {self.settings.step}"
            )
        if market.view(self.start).price(asset) is None:
            raise MarketError(f"no price of {asset} is known at {stamp(self.start)}, where the stretch starts")
        if market.last(asset) < self.end:
            raise MarketError(
                f"the data of {asset} ends at {stamp(market.last(asset))}, before the stretch does, "
                f"at {stamp(self.end)}: nothing is made up past the data"
            )
        market.fill(asset, self.start)  # refuses bars an order cannot be filled on, before the first step
        self.broker: PaperBroker | None = None  # the account of the stretch: its orders and fills
        self._over = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        """Start the stretch again with the cash the account begins with. The market is
        replayed as it was, so `seed` changes nothing; it is taken as Gymnasium passes it."""
        self.broker = PaperBroker(self.market, self.settings.cash, self.costs)
        self._now, self._over = self.start, False
        account = self.broker.account(self._now)
        self._worth = self._peak = account.equity
        self._fall = 0.0  # the worst fall of the worth from its highest so far
        return self._observation(account), self._info(account, [], [], [])

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        """Hold `action` of the account's worth in the asset until the next step."""
        if self.broker is None:
            raise MarketError("the environment has not been reset: call reset() first")
        if self._over:
            raise MarketError("the stretch is over: reset the environment to start again")
        share = _share(action)
        account = self.broker.account(self._now)
        price = self.market.view(self._now).price(self.asset).close
        held = account.positions.get(self.asset, 0.0)
        for waiting in account.pending:
            if waiting.asset == self.asset:
                held = held + waiting.quantity
        wanted = share * account.equity / price - held
        orders = [] if wanted == 0 else [self.broker.order(self._now, self.asset, wanted)]
        before = self._now
        self._now = self.end if self.end - before <= self.step_length else before + self.step_length
        after = self.broker.account(self._now)
        self._peak = max(self._peak, after.equity)
        fall = max(self._fall, self._peak - after.equity)
        values = {
            "pnl_net": (after.equity - self._worth) / self.settings.cash,
            "drawdown_penalty": 0.0 - (fall - self._fall) / self.settings.cash,  # 0.0 - x: never -0.0
            "turnover_penalty": 0.0 - abs(wanted * price) / account.equity,
        }
        parts = [values[reward.fn] for reward in self.rewards]
        reward = 0.0
        for weighted, value in zip(self.rewards, parts, strict=True):
            reward = reward + weighted.weight * value
        self._worth, self._fall = after.equity, fall
        terminated, truncated = after.equity <= 0, self._now >= self.end
        self._over = terminated or truncated
        came = [fill for fill in after.fills if fill.at > before]
        return self._observation(after), reward, terminated, truncated, self._info(after, orders, came, parts)

    def _observation(self, account) -> dict[str, Any]:
        view = self.market.view(self._now)
        units = account.positions.get(self.asset, 0.0)
        price = view.price(self.asset).close
        return {
            "state": view.state(self.asset, bars=self.settings.bars_shown, items=self.settings.items_shown),
            "account": {
                "cash": account.cash,
                "units": units,
                "position": units * price / account.equity if account.equity > 0 else None,
                "equity": account.equity,
                "pending": [
                    {"id": order.id, "at": stamp(order.at), "quantity": order.quantity}
                    for order in account.pending
                    if order.asset == self.asset
                ],
            },
        }

    def _info(self, account, orders, fills, parts) -> dict[str, Any]:
        fees = 0.0
        for fill in fills:
            fees = fees + fill.fee
        return {
            "at": stamp(self._now),
            "equity": account.equity,
            "orders": [order.id for order in orders],
            "fills": [
                {
                    "id": fill.id,
                    "decision": fill.decision,
                    "at": stamp(fill.at),
                    "quantity": fill.quantity,
                    "price": fill.price,
                    "fee": fill.fee,
                }
                for fill in fills
            ],
            "fees": fees,
            "rewards": parts,  # each reward's value, unweighted, in the order given
        }


def _share(action: Any) -> float:
    """`action` as a share from -1 to 1, or a MarketError that says what it is instead."""
    if isinstance(action, bool):
        raise MarketError("an action is a number, not true or false")
    if isinstance(action, str):
        raise MarketError("an action is a number, not text")
    if not isinstance(action, numbers.Real):
        raise MarketError(f"an action is a number, not {type(action).__name__}")
    try:
        share = float(action)
    except OverflowError:  # a whole number past any float
        raise MarketError(
            "an action is the share of the account to hold, from -1 to 1: not a number that large"
        ) from None
    if not -1 <= share <= 1:  # nan is neither
        raise MarketError(f"an action is the share of the account to hold, from -1 to 1: not {share}")
    return share
