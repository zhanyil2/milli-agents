"""The paper broker: market orders filled from the replayed market, worked here by hand."""

from __future__ import annotations

import math

import pytest
from hand_market import HOUR, bars, market, t
from pytest import approx

from milli_agents.broker import Costs, PaperBroker
from milli_agents.journal import Decision, Journal
from milli_agents.market import Market, MarketError
from milli_agents.outcomes import join_fills
from milli_agents.sources import Bar

pytestmark = pytest.mark.portability

COSTS = Costs(fees_bps=10, slippage_bps=20)
CENT = 1e-9  # the hand-worked numbers are exact decimals; a double is within this of each


def test_the_broker_s_fills_match_a_hand_worked_case():
    broker = PaperBroker(market(), cash=10_000.0, costs=COSTS)

    # Bought 10 at 10:00. The first bar that opened at or after 10:00 is B, from 10:00 to
    # 11:00. It closed at 110, and 20 bps of slippage go against the buyer: 110 * 1.002 =
    # 110.22. The fee is 10 bps of what was traded: 10 * 110.22 * 0.001 = 1.1022. The fill
    # becomes known when B does, at 11:00.
    buy = broker.order(t("10:00"), "BTC", 10.0, decision="d1")
    assert (buy.id, buy.decision, buy.at, buy.quantity) == ("paper-1", "d1", t("10:00"), 10.0)
    assert (buy.fill.id, buy.fill.decision, buy.fill.at, buy.fill.quantity) == ("paper-1", "d1", t("11:00"), 10.0)
    assert buy.fill.price == approx(110.22, abs=CENT) and buy.fill.fee == approx(1.1022, abs=CENT)

    # Until 11:00 nothing is known of the fill: the order waits and the cash is untouched.
    waiting = broker.account(t("10:30"))
    assert (waiting.cash, waiting.positions, waiting.equity, waiting.fees) == (10_000.0, {}, 10_000.0, 0.0)
    assert [order.id for order in waiting.pending] == ["paper-1"] and waiting.fills == ()

    # At 11:00: 10000 - 10 * 110.22 - 1.1022 = 8896.6978 in cash, and 10 BTC at B's 110.
    filled = broker.account(t("11:00"))
    assert filled.cash == approx(8896.6978, abs=CENT) and filled.positions == {"BTC": 10.0}
    assert filled.equity == approx(8896.6978 + 10 * 110, abs=CENT) and filled.pending == ()

    # Sold 25 at 11:30: the 10 held, and 15 short. The first bar that opened at or after
    # 11:30 is D, at 12:00; it closed at 120, less 20 bps for the seller: 119.76. The fee:
    # 25 * 119.76 * 0.001 = 2.994. Known at 13:00.
    sell = broker.order(t("11:30"), "BTC", -25.0, decision="d2")
    assert (sell.fill.at, sell.fill.quantity) == (t("13:00"), -25.0)
    assert sell.fill.price == approx(119.76, abs=CENT) and sell.fill.fee == approx(2.994, abs=CENT)

    # At 12:00 the 10 held are priced by C, which closed at 105; the sale is still waiting.
    noon = broker.account(t("12:00"))
    assert noon.positions == {"BTC": 10.0} and noon.equity == approx(8896.6978 + 10 * 105, abs=CENT)
    assert [order.id for order in noon.pending] == ["paper-2"]

    # At 13:00: 8896.6978 + 25 * 119.76 - 2.994 = 11887.7038 in cash, and 15 short at D's 120.
    after = broker.account(t("13:00"))
    assert after.cash == approx(11887.7038, abs=CENT) and after.positions == {"BTC": -15.0}
    assert after.equity == approx(11887.7038 - 15 * 120, abs=CENT)
    assert after.fees == approx(1.1022 + 2.994, abs=CENT) and [fill.id for fill in after.fills] == [
        "paper-1",
        "paper-2",
    ]

    # Bought back at 13:30. No bar in the data opened at or after 13:30, so it never fills:
    # nothing is made up for it.
    back = broker.order(t("13:30"), "BTC", 15.0)
    assert back.fill is None and back.decision == "paper-3"
    end = broker.account(t("14:00"))
    assert end.positions == {"BTC": -15.0} and [order.id for order in end.pending] == ["paper-3"]
    assert end.equity == approx(11887.7038 - 15 * 90, abs=CENT)


def test_an_order_fills_at_the_next_close_and_never_at_the_one_its_decision_saw():
    broker = PaperBroker(market(), cash=1_000.0, costs=Costs(0, 0))
    # At 11:00 the decision has seen B's close, 110. The order fills at C, from 11:00.
    assert broker.order(t("11:00"), "BTC", 1.0).fill.price == 105.0
    # A microsecond before 12:00 the bar from 12:00 has not opened: D again.
    assert broker.order(t("12:00") - HOUR / 3600 / 10**6, "BTC", 1.0).fill.price == 120.0


def test_bars_that_do_not_say_when_they_opened_are_refused_for_a_fill():
    broker = PaperBroker(Market(bars(starts=False)), cash=1_000.0)
    with pytest.raises(MarketError) as error:
        broker.order(t("10:00"), "BTC", 1.0)
    assert str(error.value).startswith("the bars of BTC do not say when they opened")
    assert broker.orders == []


def test_a_pending_order_does_not_show_how_it_will_fill():
    broker = PaperBroker(market(), costs=Costs(0, 0))
    placed = broker.order(t("10:00"), "BTC", 1.0)
    [waiting] = broker.account(t("10:30")).pending
    assert (waiting.id, waiting.quantity, waiting.fill) == ("paper-1", 1.0, None) and placed.fill.price == 110.0


def test_with_no_costs_a_fill_is_at_the_close():
    broker = PaperBroker(market(), cash=1_000.0, costs=Costs(fees_bps=0, slippage_bps=0))
    fill = broker.order(t("10:00"), "BTC", -2.5).fill
    assert (fill.price, fill.fee) == (110.0, 0.0)
    account = broker.account(t("11:00"))
    assert (account.cash, account.positions, account.equity) == (1_000.0 + 2.5 * 110, {"BTC": -2.5}, 1_000.0)


def test_an_account_s_fills_are_in_the_order_their_orders_were_placed():
    # A day-long bar of ETH filled at the next day's close, and an hourly one of BTC at noon:
    # the order placed first comes first, though it became known later.
    eth = [
        Bar("ETH", t("10:00") + day * HOUR * 24, 10.0 + day, start=t("10:00") + (day - 1) * HOUR * 24) for day in (0, 1)
    ]
    broker = PaperBroker(Market([*bars(), *eth]), costs=Costs(0, 0))
    broker.order(t("10:00"), "ETH", 1.0)
    broker.order(t("10:30"), "BTC", 1.0)
    assert [fill.id for fill in broker.account(t("10:00") + HOUR * 24).fills] == ["paper-1", "paper-2"]


def test_an_account_holds_several_assets_and_drops_one_that_is_sold_out():
    eth = bars("ETH", closes={"10:00": 10.0, "11:00": 11.0, "12:00": 12.0, "13:00": 13.0, "14:00": 14.0})
    broker = PaperBroker(Market([*bars(), *eth]), cash=1_000.0, costs=Costs(0, 0))
    broker.order(t("10:00"), "ETH", 3.0)
    broker.order(t("10:00"), "BTC", 1.0)
    held = broker.account(t("11:00"))
    assert list(held.positions) == ["BTC", "ETH"] and held.equity == 1_000.0
    broker.order(t("11:00"), "ETH", -3.0)
    sold = broker.account(t("12:00"))
    # ETH bought at 11 and sold at 12: 3 more in cash. BTC bought at 110 and priced at 105.
    assert sold.positions == {"BTC": 1.0} and sold.equity == 1_000.0 + 3 * (12 - 11) + (105 - 110)


def test_an_account_before_any_order_is_the_cash_it_began_with():
    account = PaperBroker(market(), cash=500.0).account(t("09:00"))
    assert (account.cash, account.positions, account.pending, account.fills, account.equity) == (
        500.0,
        {},
        (),
        (),
        500.0,
    )


def test_an_order_placed_later_is_not_in_an_account_of_an_earlier_moment():
    broker = PaperBroker(market(), cash=1_000.0, costs=Costs(0, 0))
    broker.order(t("12:00"), "BTC", 1.0)
    assert broker.account(t("11:00")).pending == () and broker.account(t("12:00")).pending != ()


def test_the_paper_broker_s_fills_join_the_journal_as_a_broker_s_do():
    journal = Journal()
    decisions = [Decision(t("10:00"), "trader", "long", "BTC"), Decision(t("11:30"), "trader", "short", "BTC")]
    for decision in decisions:
        journal.record(decision)
    broker = PaperBroker(market(), cash=10_000.0, costs=COSTS)
    orders = [broker.order(d.at, "BTC", q, decision=d.id) for d, q in zip(decisions, (10.0, -25.0), strict=True)]
    joined = join_fills(journal, [order.fill for order in orders])
    assert (joined.added, joined.without) == (2, ()) and len(journal.outcomes(kind="fill")) == 2
    value = journal.outcomes(decisions[1].id, kind="fill")[0].value
    assert value["quantity"] == -25.0 and value["price"] == approx(119.76, abs=CENT)


@pytest.mark.parametrize(
    "asset, quantity, says",
    [
        ("ETH", 1.0, "there are no prices of ETH in the market"),
        ("BTC", 0.0, "the quantity of an order must not be 0"),
        ("BTC", math.nan, "the quantity of an order must be a finite number"),
        ("BTC", math.inf, "the quantity of an order must be a finite number"),
        ("BTC", True, "the quantity of an order must be a number, not true or false"),
        ("BTC", "1", "the quantity of an order must be a number, not text"),
        ("BTC", 10**400, "the quantity of an order must be a finite number"),
        ("BTC", 1e307, "the quantity of an order is too large: what it costs cannot be worked out"),
        ("BTC", (1.0, "x" * 65), "the decision of an order is 65 characters long, and may be at most 64"),
        ("BTC", (1.0, ""), "the decision of an order is empty"),
        ("BTC", (1.0, 7), "the decision of an order must be text, not int"),
    ],
)
def test_an_order_that_cannot_be_placed_is_refused_in_words(asset, quantity, says):
    broker = PaperBroker(market())
    quantity, decision = quantity if isinstance(quantity, tuple) else (quantity, None)
    with pytest.raises(MarketError) as error:
        broker.order(t("10:00"), asset, quantity, decision=decision)
    assert str(error.value) == says
    with pytest.raises(MarketError):  # whether or not the data has a bar to fill it at
        broker.order(t("14:30"), asset, quantity, decision=decision)
    assert broker.orders == []


def test_orders_are_placed_in_the_order_of_their_time():
    broker = PaperBroker(market())
    broker.order(t("11:00"), "BTC", 1.0)
    with pytest.raises(MarketError) as error:
        broker.order(t("10:00"), "BTC", 1.0)
    assert str(error.value) == (
        "an order at 2026-03-02T10:00:00Z comes after one at 2026-03-02T11:00:00Z: orders are placed in time order"
    )


@pytest.mark.parametrize(
    "made, says",
    [
        (lambda: PaperBroker(market(), cash=0.0), "the cash an account begins with must be above 0"),
        (lambda: PaperBroker(market(), cash=-5.0), "the cash an account begins with must be above 0"),
        (lambda: PaperBroker(market(), cash=math.inf), "the cash an account begins with must be a finite number"),
        (lambda: PaperBroker(market(), cash=10**400), "the cash an account begins with must be a finite number"),
        (lambda: Costs(fees_bps=10**400), "fees_bps must be a finite number"),
        (lambda: Costs(fees_bps=-1), "fees_bps must be 0 or more"),
        (lambda: Costs(slippage_bps=math.nan), "slippage_bps must be a finite number"),
        (lambda: Costs(slippage_bps=10_000), "slippage_bps must be below 10000: a price cannot fall to 0 or below"),
    ],
)
def test_an_account_or_costs_that_cannot_be_are_refused(made, says):
    with pytest.raises(MarketError) as error:
        made()
    assert str(error.value) == says
