"""The reward library: what a decision earned, worked from what came after it, the same way
for an episode, a decision in the journal and every answer of a slot."""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path

import pytest
from hand_market import HOUR, market, t
from pytest import approx

from milli_agents.broker import Costs, PaperBroker
from milli_agents.config import ANSWER_WORDS, Env, Reward, RewardName, load_config
from milli_agents.journal import Decision, Journal, canon, utc
from milli_agents.market import Market, MarketError
from milli_agents.sources import open_sources
from milli_rl.env import ReplayEnv
from milli_rl.episodes import build, later_of
from milli_rl.rewards import REWARDS, WORDS, Judged, every_answer, meaning_of, parts, score_journal, total

pytestmark = pytest.mark.portability

COSTS = {"fees_bps": 10, "slippage_bps": 20}
HAND = Env(step="1h", horizon="2h", **COSTS)
CLOSE = 1e-12
WIRE = Reward(fn="event_recall", sources=["wire"])
STEP = [Reward(fn="pnl_net"), Reward(fn="drawdown_penalty"), Reward(fn="turnover_penalty")]


def r(fn: str, **settings) -> Reward:
    return Reward(fn=fn, **settings)


def judged(at: str = "10:00", position: float = 0.0, settings: Env = HAND) -> Judged:
    later, why = later_of(market(), "BTC", t(at), settings)
    assert later is not None, why
    return Judged.of(t(at), position, later, settings)


# ------------------------------------------------------------------ the later columns


def test_the_later_columns_of_a_hand_worked_decision():
    # At 10:00 the last price is A's 100, and an order then fills at B (110, known at 11:00).
    # Known in the two hours after: B and C, and the item n1 about BTC at 10:30 (n2 is about
    # no one asset, n3 about ETH). In the two hours before 10:00 only A became known, and no
    # price was known at 08:00.
    later, why = later_of(market(), "BTC", t("10:00"), HAND)
    assert why == ""
    assert later == {
        "horizon": "2h",
        "price": {"at": "2026-03-02T10:00:00Z", "close": 100.0},
        "entry": {"at": "2026-03-02T11:00:00Z", "close": 110.0},
        "closes": [["2026-03-02T11:00:00Z", 110.0], ["2026-03-02T12:00:00Z", 105.0]],
        "items": [["2026-03-02T10:30:00Z", "wire", "n1"]],
        "earlier": {"price": None, "closes": [["2026-03-02T10:00:00Z", 100.0]], "items": []},
    }
    later, _ = later_of(market(), "BTC", t("11:00"), HAND)
    assert later["earlier"] == {
        "price": None,
        "closes": [["2026-03-02T10:00:00Z", 100.0], ["2026-03-02T11:00:00Z", 110.0]],
        "items": [["2026-03-02T10:30:00Z", "wire", "n1"]],
    }
    assert later["items"] == [] and [close for _, close in later["closes"]] == [105.0, 120.0]
    assert later_of(market(), "BTC", t("09:00"), HAND) == (None, "no price is known yet")
    # At 12:00 no bar opened at 14:00 or later: the data does not go on past the horizon.
    assert later_of(market(), "BTC", t("12:00"), HAND)[1].startswith("the data ends before an order")


def test_items_between_are_about_the_asset_and_after_the_start_up_to_the_end():
    m = market()
    assert [item.id for item in m.items_between("BTC", t("10:00"), t("10:30"))] == ["n1"]
    assert m.items_between("BTC", t("10:30"), t("14:00")) == []
    assert [item.id for item in m.items_between("ETH", t("11:00"), t("12:00"))] == ["n3"]
    assert m.items_between("ETH", t("12:00"), t("12:00")) == []


# ------------------------------------------------------------------ trading


def test_pnl_net_matches_a_hand_worked_case():
    c = judged()
    # All of the worth long: 1/100 of a unit per unit of worth, bought at B's close with
    # slippage, 110.22, for a fee of 0.01 * 110.22 * 0.001. Two hours on, at 12:00, the last
    # price is C's 105: worth 1 - 1.1022 - 0.0011022 + 1.05 = 0.9466978.
    assert REWARDS["pnl_net"](c, 1.0, r("pnl_net")) == approx(-0.0533022, abs=CLOSE)
    # Short: sold at 110 * 0.998 = 109.78, fee 0.0010978: 1 + 1.0978 - 0.0010978 - 1.05.
    assert REWARDS["pnl_net"](c, -1.0, r("pnl_net")) == approx(0.0467022, abs=CLOSE)
    assert REWARDS["pnl_net"](c, 0.0, r("pnl_net")) == 0.0
    # Already half long and staying there: nothing is traded, 0.005 units gain 5 each.
    assert REWARDS["pnl_net"](judged(position=0.5), 0.5, r("pnl_net")) == approx(0.025, abs=CLOSE)
    # Half long, then all of it: 0.005 more units at 110.22 and the fee on them.
    assert REWARDS["pnl_net"](judged(position=0.5), 1.0, r("pnl_net")) == approx(
        0.5 - 0.005 * 110.22 - 0.005 * 110.22 * 0.001 + 0.01 * 105 - 1, abs=CLOSE
    )


@pytest.mark.parametrize("target", [1.0, 0.5, 0.25, 0.0, -0.5, -1.0])
@pytest.mark.parametrize("at", ["10:00", "11:00"])
def test_pnl_net_is_what_the_paper_broker_makes_of_the_same_order(target, at):
    m = market()
    broker = PaperBroker(m, 10_000.0, Costs(**COSTS))
    c = judged(at)
    if target:
        broker.order(t(at), "BTC", target * 10_000.0 / c.price)
    worth = broker.account(t(at) + c.horizon).equity
    assert REWARDS["pnl_net"](c, target, r("pnl_net")) == approx(worth / 10_000.0 - 1, abs=CLOSE)


def test_a_trade_not_filled_by_the_horizon_costs_nothing_yet():
    # With a horizon of half an hour no bar closes before it ends: the order is still waiting,
    # as the paper broker has it, and the half held is still worth what it was.
    c = judged("10:00", position=0.5, settings=Env(step="1h", horizon="30m", **COSTS))
    assert c.worths(1.0) == [1.0] and REWARDS["pnl_net"](c, -1.0, r("pnl_net")) == 0.0
    broker = PaperBroker(market(), 10_000.0, Costs(**COSTS))
    broker.order(t("10:00"), "BTC", 10_000.0 / c.price)
    assert broker.account(t("10:30")).equity == 10_000.0 and len(broker.account(t("10:30")).pending) == 1


ONE_BAR = Env(step="1h", horizon="1h", **COSTS)


def test_a_position_that_earns_no_move_is_not_judged_by_the_holding_rewards():
    # A horizon of one bar: an order at 10:00 fills at B's close at 11:00, the horizon's end,
    # so every answer would earn only its costs and flat would always win.
    c = judged("10:00", settings=ONE_BAR)
    assert c.unpriced() == (
        "an order placed then fills at 2026-03-02T11:00:00Z, and no price is known after that up to "
        "2026-03-02T11:00:00Z: pnl_net, drawdown_penalty and risk_adjusted need a horizon longer than the wait "
        "for a fill"
    )
    assert judged("10:00").unpriced() == ""  # two hours: C's close at 12:00 is after the fill
    # The horizon must reach the next close after the fill: C's, at 12:00.
    assert judged("10:00", settings=Env(step="1h", horizon="119m", **COSTS)).unpriced() != ""
    assert judged("10:00", settings=Env(step="1h", horizon="120m", **COSTS)).unpriced() == ""
    made = build(market(), "BTC", t("10:00"), t("12:00"), ONE_BAR)
    assert made.rows == [] and made.header["rewards"] == ["pnl_net"]
    assert made.left_out == [(t(at), judged(at, settings=ONE_BAR).unpriced()) for at in ("10:00", "11:00")]
    for fn in ("pnl_net", "drawdown_penalty", "risk_adjusted"):
        assert build(market(), "BTC", t("10:00"), t("12:00"), ONE_BAR, rewards=[r(fn)]).rows == []
    assert build(market(), "BTC", t("10:00"), t("12:00"), ONE_BAR, rewards=[WIRE, r("pnl_net")]).rows == []
    for fn in ("turnover_penalty", "outcome_match"):  # these need no move after the fill
        assert len(build(market(), "BTC", t("10:00"), t("12:00"), ONE_BAR, rewards=[r(fn)]).rows) == 2
    episode = build(market(), "BTC", t("10:00"), t("11:00"), ONE_BAR, rewards=[WIRE]).rows[0].as_data()
    assert list(every_answer(episode, ["long"], [r("turnover_penalty"), WIRE], ONE_BAR)) == ["long"]
    with pytest.raises(MarketError) as error:
        every_answer(episode, ["long"], [WIRE, r("risk_adjusted")], ONE_BAR)
    assert str(error.value) == f"the episode at 2026-03-02T10:00:00Z cannot be judged: {c.unpriced()}"


def test_build_takes_a_list_of_rewards():
    for wrong, said in (
        ("pnl_net", "rewards must be a list of at least one Reward"),
        ([], "rewards must be a list of at least one Reward"),
        (["pnl_net"], "each reward must be a Reward, such as Reward"),
    ):
        with pytest.raises(MarketError, match=said):
            build(market(), "BTC", t("10:00"), t("12:00"), HAND, rewards=wrong)


def test_the_environment_s_steps_are_the_library_s_rewards_over_one_step():
    config = load_config(resources.files("milli_agents") / "templates" / "milli-agents.yaml")
    sample = Market.pull(open_sources(config))
    settings = Env(step="1h", horizon="1h", fees_bps=10, slippage_bps=20)
    env = ReplayEnv(sample, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-08T00:00:00Z", settings, STEP)
    obs, info = env.reset()
    shares = (1.0, 0.5, -1.0, -1.0, 0.0, 0.25, 1.0)
    for n in range(10_000):
        at, worth, held = utc(info["at"]), info["equity"], obs["account"]["position"]
        assert obs["account"]["pending"] == []  # what the claim covers: an order fills within its step
        later, why = later_of(sample, "BTC-USD", at, settings)
        assert later is not None, why
        c = Judged.of(at, held, later, settings)
        obs, _, terminated, truncated, info = env.step(shares[n % len(shares)])
        pnl, _, turnover = info["rewards"]
        assert pnl * settings.cash / worth == approx(REWARDS["pnl_net"](c, shares[n % len(shares)], STEP[0]), abs=1e-12)
        assert turnover == approx(REWARDS["turnover_penalty"](c, shares[n % len(shares)], STEP[2]), abs=1e-12)
        if terminated or truncated:
            break
    assert n == 47


def test_drawdown_penalty_is_the_largest_fall_from_the_highest_worth():
    c = judged()
    # Long from 11:00 on: worth 0.9966978 at 11:00, 0.9466978 at 12:00. The highest before
    # the fall is the 1 it started at.
    assert REWARDS["drawdown_penalty"](c, 1.0, r("drawdown_penalty")) == approx(-0.0533022, abs=CLOSE)
    # Short: 0.9967022 at 11:00, by the costs of the trade, then 1.0467022 at 12:00.
    assert REWARDS["drawdown_penalty"](c, -1.0, r("drawdown_penalty")) == approx(-0.0032978, abs=CLOSE)
    # Short at 11:00, at 110: sold at C's 105 * 0.998 = 104.79, then D's 120 at 13:00.
    later_short = judged("11:00")
    fall = (120 - 104.79) / 110 + 104.79 / 110 * 0.001
    assert REWARDS["drawdown_penalty"](later_short, -1.0, r("drawdown_penalty")) == approx(-fall, abs=CLOSE)
    assert REWARDS["pnl_net"](later_short, -1.0, r("pnl_net")) == approx(-fall, abs=CLOSE)
    flat = REWARDS["drawdown_penalty"](c, 0.0, r("drawdown_penalty"))
    assert flat == 0.0 and math.copysign(1, flat) == 1  # never -0.0


def test_the_worth_counts_the_position_held_before_until_the_order_fills():
    # A bar in progress at 10:00 closes at 10:30, before the bar the order fills at (11:30).
    # All long before and selling: at 10:30 the worth is still the 0.01 units held, at 90.
    # Sold at 110 * 0.998 = 109.78, for a fee of 0.0010978: 1.0967022 from then on. A close
    # past the horizon, at 12:30, is not looked at.
    data = {
        "horizon": "2h",
        "price": {"at": "2026-03-02T10:00:00Z", "close": 100.0},
        "entry": {"at": "2026-03-02T11:30:00Z", "close": 110.0},
        "closes": [["2026-03-02T10:30:00Z", 90.0], ["2026-03-02T11:30:00Z", 110.0], ["2026-03-02T12:30:00Z", 50.0]],
        "items": [],
        "earlier": {"price": None, "closes": [], "items": []},
    }
    c = Judged.of(t("10:00"), 1.0, data, HAND)
    assert c.worths(0.0) == approx([1.0, 0.9, 1.0967022], abs=CLOSE)
    assert REWARDS["drawdown_penalty"](c, 0.0, r("drawdown_penalty")) == approx(-0.1, abs=CLOSE)
    assert REWARDS["pnl_net"](c, 0.0, r("pnl_net")) == approx(0.0967022, abs=CLOSE)
    assert REWARDS["risk_adjusted"](c, 0.0, r("risk_adjusted")) == approx(
        0.0967022 / math.sqrt(0.1**2 + (110 / 90 - 1) ** 2), rel=1e-12
    )


def test_turnover_penalty_is_the_share_of_the_worth_traded():
    assert REWARDS["turnover_penalty"](judged(), 1.0, r("turnover_penalty")) == -1.0
    assert REWARDS["turnover_penalty"](judged(position=0.5), -1.0, r("turnover_penalty")) == -1.5
    held = REWARDS["turnover_penalty"](judged(position=0.5), 0.5, r("turnover_penalty"))
    assert held == 0.0 and math.copysign(1, held) == 1


def test_risk_adjusted_divides_the_profit_by_how_much_the_price_moved():
    moved = math.sqrt((110 / 100 - 1) ** 2 + (105 / 110 - 1) ** 2)
    assert REWARDS["risk_adjusted"](judged(), 1.0, r("risk_adjusted")) == approx(-0.0533022 / moved, rel=1e-12)
    still = later(closes=[100.0, 100.0, 100.0])
    c = Judged.of(t("10:00"), 0.0, still, HAND)
    # A market that did not move: divided by one basis point, not by nothing.
    assert REWARDS["risk_adjusted"](c, 1.0, r("risk_adjusted")) == approx(
        REWARDS["pnl_net"](c, 1.0, r("pnl_net")) / 1e-4, rel=1e-12
    )


# ------------------------------------------------------------------ sentiment


def test_outcome_match_compares_the_direction_said_with_the_one_taken():
    c = judged()
    # Two hours on, at 12:00, the last price is C's 105: up 5% from 100.
    assert [REWARDS["outcome_match"](c, m, r("outcome_match")) for m in (1.0, 0.0, -1.0)] == [1.0, 0.0, 0.0]
    # One hour on, B's 110: up too. A band of 600 bps makes the 5% at two hours no move.
    assert REWARDS["outcome_match"](c, 0.4, r("outcome_match", horizon="1h")) == 1.0
    assert [REWARDS["outcome_match"](c, m, r("outcome_match", band_bps=600)) for m in (1.0, 0.0)] == [0.0, 1.0]


def test_outcome_match_s_band_is_compared_exactly():
    # From 100 to 100.1 is a move of exactly 10 basis points: within the band, so no move.
    c = Judged.of(t("10:00"), 0.0, later(closes=[100.05, 100.1, 100.2]), HAND)
    assert REWARDS["outcome_match"](c, 0.0, r("outcome_match")) == 1.0
    assert REWARDS["outcome_match"](c, 0.0, r("outcome_match", band_bps=9.99)) == 0.0
    # 100 to 99.93 is exactly 7 bps down: at a band of 7, no move; just under it, down.
    c = Judged.of(t("10:00"), 0.0, later(closes=[100.0, 99.93, 99.0]), HAND)
    assert REWARDS["outcome_match"](c, 0.0, r("outcome_match", band_bps=7)) == 1.0
    assert REWARDS["outcome_match"](c, -1.0, r("outcome_match", band_bps=6.99)) == 1.0


def test_a_reward_cannot_look_past_what_the_episode_kept():
    with pytest.raises(MarketError, match="past the slot's horizon"):
        REWARDS["outcome_match"](judged(), 1.0, r("outcome_match", horizon="3h"))


# ------------------------------------------------------------------ news tracking


def test_an_alert_is_recalled_when_a_named_source_confirms_it():
    c = judged()  # n1, from "wire", is about BTC at 10:30
    assert REWARDS["event_recall"](c, 1.0, WIRE) == 1.0
    assert REWARDS["false_alarm"](c, 1.0, r("false_alarm", sources=["wire"])) == 0.0
    assert REWARDS["event_recall"](c, 0.0, WIRE) == 0.0  # no alert, nothing recalled
    assert REWARDS["false_alarm"](c, 0.0, r("false_alarm", sources=["desk"])) == 0.0  # and no false alarm
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", sources=["desk"])) == 0.0
    assert REWARDS["false_alarm"](c, -1.0, r("false_alarm", sources=["desk"])) == -1.0
    # Within twenty minutes n1 has not come yet; within half an hour it has, just.
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", sources=["wire"], horizon="20m")) == 0.0
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", sources=["wire"], horizon="30m")) == 1.0


def test_an_alert_is_recalled_when_the_price_moves_far_enough():
    c = judged()  # 100 at the decision, then 110 at 11:00 and 105 at 12:00
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", move=0.1)) == 1.0  # 10 from 100: just enough
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", move=0.11)) == 0.0
    # 0.07 * 100 is 7.000000000000001 in floating point: the share is compared as written.
    c = Judged.of(t("10:00"), 0.0, later(closes=[107.0, 100.0, 100.0]), HAND)
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", move=0.07)) == 1.0
    c = Judged.of(t("10:00"), 0.0, later(closes=[93.0, 100.0, 100.0]), HAND)
    assert REWARDS["event_recall"](c, 1.0, r("event_recall", move=0.07)) == 1.0  # either way


def test_lateness_is_how_long_before_the_alert_the_event_was_confirmed():
    c = judged("11:00")  # n1 came at 10:30, half an hour before
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"])) == -0.25  # of two hours
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"], horizon="1h")) == -0.5
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"], horizon="20m")) == 0.0
    assert REWARDS["lateness"](c, 0.0, r("lateness", sources=["wire"])) == 0.0
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["desk"])) == 0.0


def test_lateness_measures_a_move_from_the_price_known_a_horizon_before():
    earlier = {
        "price": {"at": "2026-03-02T08:00:00Z", "close": 100.0},
        "closes": [["2026-03-02T09:00:00Z", 104.0], ["2026-03-02T09:30:00Z", 106.0], ["2026-03-02T10:00:00Z", 100.0]],
        "items": [],
    }
    c = Judged.of(t("10:00"), 0.0, later(earlier=earlier), HAND)
    # From 100 at 08:00, 6% is reached at 09:30: half an hour of two before 10:00.
    assert REWARDS["lateness"](c, 1.0, r("lateness", move=0.06)) == -0.25
    # Over one hour the price known at 09:00 is 104, and 106 is not 6% from it.
    assert REWARDS["lateness"](c, 1.0, r("lateness", move=0.06, horizon="1h")) == 0.0
    assert REWARDS["lateness"](c, 1.0, r("lateness", move=0.019, horizon="1h")) == -0.5


def test_an_item_counts_first_when_it_comes_with_the_move():
    rule = r("lateness", sources=["wire"], move=0.05)
    earlier = {
        "price": {"at": "2026-03-02T08:00:00Z", "close": 100.0},
        "closes": [["2026-03-02T09:00:00Z", 110.0]],
        "items": [["2026-03-02T09:00:00Z", "wire", "x"], ["2026-03-02T09:30:00Z", "wire", "y"]],
    }
    assert REWARDS["lateness"](Judged.of(t("10:00"), 0.0, later(earlier=earlier), HAND), 1.0, rule) == -0.5
    earlier["items"] = [["2026-03-02T09:30:00Z", "wire", "y"]]  # the move comes first
    assert REWARDS["lateness"](Judged.of(t("10:00"), 0.0, later(earlier=earlier), HAND), 1.0, rule) == -0.5
    earlier["closes"] = [["2026-03-02T09:00:00Z", 101.0]]
    assert REWARDS["lateness"](Judged.of(t("10:00"), 0.0, later(earlier=earlier), HAND), 1.0, rule) == -0.25


def test_the_first_item_confirms_and_one_at_the_start_of_the_horizon_does_not():
    earlier = {
        "price": None,
        "closes": [],
        "items": [["2026-03-02T09:00:00Z", "wire", "x"], ["2026-03-02T09:30:00Z", "wire", "y"]],
    }
    c = Judged.of(t("10:00"), 0.0, later(earlier=earlier), HAND)
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"])) == -0.5
    # Over one hour x, at 09:00 exactly, came at its start, not within it: y is the first.
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"], horizon="1h")) == -0.5
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"], horizon="40m")) == -0.75
    assert REWARDS["lateness"](c, 1.0, r("lateness", sources=["wire"], horizon="30m")) == 0.0


# ------------------------------------------------------------------ answers


def test_what_an_answer_means():
    assert meaning_of("Long") == 1.0 and meaning_of(" short ") == -1.0 and meaning_of("neutral") == 0.0
    assert meaning_of("buy_more") is None and meaning_of(1) is None and meaning_of(None) is None
    assert meaning_of("buy_more", {"Buy_More": 0.5}) == 0.5
    assert meaning_of("long", {"long": 0.5}) == 0.5  # a slot's own meaning comes first
    assert WORDS is ANSWER_WORDS
    # "buy" and "sell" say nothing of how much: a slot that answers them says what they mean.
    assert meaning_of("buy") is None and meaning_of("sell") is None
    assert meaning_of("Hold") == "keep" and meaning_of("trim", {"trim": "keep"}) == "keep"


def test_keep_holds_what_was_held_before():
    rewards = [r("pnl_net"), r("turnover_penalty"), r("invalid_answer")]
    half = judged(position=0.5)
    assert parts(half, "keep", rewards) == parts(half, 0.5, rewards) == [approx(0.025, abs=CLOSE), 0.0, 0.0]
    episode = build(market(), "BTC", t("10:00"), t("11:00"), HAND, positions=(-0.5,)).rows[0].as_data()
    got = every_answer(episode, ["hold", "flat"], rewards, HAND)
    assert got["hold"] == approx(-0.025, abs=CLOSE) and got["flat"] < got["hold"]  # leaving pays the costs
    # Holding a long is a call that the price goes up; to the news rewards it says nothing new.
    news = [r("outcome_match"), WIRE, r("false_alarm", sources=["wire"]), r("lateness", sources=["wire"])]
    assert parts(half, "keep", news[:1]) == parts(half, 0.5, news[:1]) != parts(half, 0.0, news[:1])
    assert parts(half, "keep", news[1:]) == parts(half, 0.0, news[1:]) != parts(half, 0.5, news[1:])


def test_an_invalid_answer_gets_only_its_own_penalty():
    rewards = [r("pnl_net"), r("turnover_penalty"), r("invalid_answer", weight=2.0)]
    c = judged()
    assert parts(c, None, rewards) == [0.0, 0.0, -1.0]
    assert total(c, None, rewards) == -2.0
    assert parts(c, 1.0, rewards) == [approx(-0.0533022, abs=CLOSE), -1.0, 0.0]
    assert total(c, 1.0, rewards) == approx(-0.0533022 - 1.0, abs=CLOSE)


def test_every_reward_the_configuration_names_is_built():
    from typing import get_args

    assert set(REWARDS) == set(get_args(RewardName))


def test_every_answer_is_judged_from_the_same_later_prices():
    episode = build(market(), "BTC", t("10:00"), t("11:00"), HAND).rows[0].as_data()
    rewards = [r("pnl_net"), r("drawdown_penalty", weight=0.5), r("invalid_answer")]
    got = every_answer(episode, ["long", "flat", "short", "maybe"], rewards, HAND)
    assert got == {
        "long": approx(-0.0533022 - 0.5 * 0.0533022, abs=CLOSE),
        "flat": 0.0,
        "short": approx(0.0467022 - 0.5 * 0.0032978, abs=CLOSE),
        "maybe": -1.0,
    }
    assert every_answer(episode, ["up", "down"], rewards, HAND, means={"up": 0.5, "down": -0.5})["up"] == approx(
        total(judged(), 0.5, rewards), abs=CLOSE
    )


def test_a_decision_in_the_journal_earns_what_its_episode_does():
    rewards = [r("pnl_net"), r("drawdown_penalty", weight=0.5), r("outcome_match"), WIRE, r("invalid_answer", weight=3)]
    journal = Journal()
    journal.record(Decision(t("10:00"), "trader", "long", asset="BTC", position=0.5))
    journal.record(Decision(t("10:00"), "analyst", "bearish", asset="BTC"))
    journal.record(Decision(t("11:00"), "trader", "maybe", asset="BTC", position=0.0))
    journal.record(Decision(t("12:00"), "trader", "long", asset="BTC"))  # a horizon later, no bar
    journal.record(Decision(t("11:00"), "trader", "long", asset="ETH"))  # no prices of ETH
    journal.record(Decision(t("10:00"), "trader", "long", asset="BTC-X", position=0.0))
    journal.record(Decision(t("13:00"), "watcher", "long", asset="BTC", position=0.5))
    journal.record(Decision(t("10:30"), "trader", "long", asset="BTC"))  # fills at 12:00; nothing after by 12:30
    journal.record(Decision(t("11:00"), "units", "long", asset="BTC", position=250))
    scored, skipped = score_journal(journal, market(), rewards, HAND)
    episodes = {row.at: row.as_data() for row in build(market(), "BTC", t("10:00"), t("12:00"), HAND).rows}
    assert [(s.decision.agent, s.decision.at) for s in scored] == [
        ("analyst", t("10:00")),
        ("trader", t("10:00")),
        ("trader", t("11:00")),
    ]
    for s in scored:
        episode = {**episodes[s.decision.at], "position": s.decision.position or 0.0}
        assert s.reward == every_answer(episode, [s.decision.answer], rewards, HAND)[s.decision.answer]
        assert s.reward == sum_in_order(rewards, s.parts)
    assert scored[2].parts == (0.0, 0.0, 0.0, 0.0, -1.0) and scored[2].reward == -3.0
    assert [(d.asset, d.agent, why[:30]) for d, why in skipped] == [
        ("BTC-X", "trader", "there are no prices of BTC-X i"),
        ("BTC", "trader", "an order placed then fills at "),
        ("ETH", "trader", "there are no prices of ETH in "),
        ("BTC", "units", "a decision's position is a sha"),
        ("BTC", "trader", "the data ends before an order "),
        ("BTC", "watcher", "the data ends before an order "),
    ]
    assert skipped[1][1] == (
        "an order placed then fills at 2026-03-02T12:00:00Z, and no price is known after that up to "
        "2026-03-02T12:30:00Z: pnl_net, drawdown_penalty and risk_adjusted need a horizon longer than the wait "
        "for a fill"
    )
    news, missed = score_journal(journal, market(), [r("outcome_match"), WIRE], HAND)  # no position valued
    assert (t("10:30"), "trader") in {(s.decision.at, s.decision.agent) for s in news}
    assert "no price is known after that" not in " ".join(why for _, why in missed)
    only, _ = score_journal(journal, market(), rewards, HAND, agent="analyst")
    assert [s.decision.agent for s in only] == ["analyst"]


def sum_in_order(rewards, values) -> float:
    added = 0.0
    for reward, value in zip(rewards, values, strict=True):
        added = added + reward.weight * value
    return added


def test_unreadable_later_columns_are_refused_in_words():
    with pytest.raises(MarketError, match="the later columns of a decision at .* cannot be read"):
        Judged.of(t("10:00"), 0.0, {"price": {"close": 1.0}}, HAND)
    with pytest.raises(MarketError, match="the later columns of a decision at .* cannot be read"):
        Judged.of(t("10:00"), 0.0, {**later(), "entry": None}, HAND)


def test_later_columns_made_with_another_horizon_are_refused():
    made, _ = later_of(market(), "BTC", t("10:00"), Env(step="1h", horizon="1h", **COSTS))
    with pytest.raises(MarketError) as error:
        Judged.of(t("10:00"), 0.0, made, HAND)
    assert str(error.value) == (
        "the later columns of a decision at 2026-03-02T10:00:00Z were made with a horizon of 1h, and are judged "
        "with one of 2h: make them again with the slot's settings"
    )
    assert Judged.of(t("10:00"), 0.0, made, Env(step="1h", horizon="60m", **COSTS)).horizon == HOUR


def test_a_wrong_moment_position_or_episode_is_refused_in_words():
    with pytest.raises(MarketError, match="the moment of a decision"):
        Judged.of("soon", 0.0, later(), HAND)
    with pytest.raises(MarketError, match="a decision's position must be a number"):
        Judged.of(t("10:00"), "half", later(), HAND)
    with pytest.raises(MarketError, match="a decision's position must be a finite number"):
        Judged.of(t("10:00"), math.inf, later(), HAND)
    assert Judged.of(t("10:00"), 1.5, later(), HAND).position == 1.5  # all long, after a rise: past 1
    assert Judged.of(t("10:00"), -10.0, later(), HAND).position == -10.0
    with pytest.raises(MarketError) as error:
        Judged.of(t("10:00"), 10.5, later(), HAND)
    assert str(error.value) == (
        "a decision's position is a share of the worth, and 10.5 is more than 10 times it: was a number of units "
        "written?"
    )
    with pytest.raises(MarketError, match="an episode must have its at, position and later columns"):
        every_answer({"position": 0.0, "later": later()}, ["long"], [r("pnl_net")], HAND)


def test_penalties_are_never_minus_zero():
    c = judged(position=0.0)
    for fn in ("drawdown_penalty", "turnover_penalty"):
        assert math.copysign(1, REWARDS[fn](c, 0.0, r(fn))) == 1
    late = REWARDS["lateness"](judged("11:00"), 1.0, r("lateness", sources=["desk"]))
    assert math.copysign(1, late) == 1


# ------------------------------------------------------------------ the same on every system

GOLDEN = Path(__file__).parent / "golden" / "sample_rewards.json"
TOLERANCE = 1e-12  # relative, and absolute near 0: the stated tolerance of the golden rewards
ANSWERS = ("long", "flat", "short", "maybe")  # the last means nothing
GOLDEN_REWARDS = [
    r("pnl_net"),
    r("drawdown_penalty"),
    r("turnover_penalty"),
    r("risk_adjusted"),
    r("outcome_match", horizon="4h"),
    r("event_recall", sources=["made_up_notes"], move=0.01),
    r("false_alarm", sources=["made_up_notes"], horizon="2h"),
    r("lateness", move=0.01),
    r("invalid_answer"),
]


def sample_rewards() -> dict[str, dict[str, list[float]]]:
    """Each reward of each answer to every sixth episode of the sample's made-up market."""
    config = load_config(resources.files("milli_agents") / "templates" / "milli-agents.yaml")
    sample = Market.pull(open_sources(config))
    env = config.optimize.slots["trader"].env
    made = build(sample, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", env, (-1.0, 0.0, 0.5, 1.0), 5)
    out = {}
    for row in made.rows[::6]:
        c = Judged.of(row.at, row.position, row.later, env)
        out[row.id] = {answer: parts(c, meaning_of(answer), GOLDEN_REWARDS) for answer in ANSWERS}
    return out


def write_golden() -> (
    None
):  # python -c "import sys; sys.path[:0] = ['tests']; import test_rewards as t; t.write_golden()"
    GOLDEN.write_text(canon(sample_rewards()) + "\n", encoding="ascii", newline="")


def test_the_sample_s_rewards_are_the_same_on_every_system():
    golden = json.loads(GOLDEN.read_text(encoding="ascii"))
    got = sample_rewards()
    assert list(got) == list(golden) and len(got) == 56
    for ident, answers in golden.items():
        for answer, values in answers.items():
            assert got[ident][answer] == approx(values, rel=TOLERANCE, abs=TOLERANCE), (ident, answer)
    # Every reward is seen at work in the golden file, not only at 0.
    seen = [{value for answers in golden.values() for v in answers.values() for value in [v[n]]} for n in range(9)]
    assert all(len(values) > 1 for values in seen)


def later(closes=(110.0, 105.0, 120.0), earlier=None) -> dict:
    """The later columns of a decision at 10:00 at a price of 100, with bars closing hourly from 11:00."""
    hours = ["11:00", "12:00", "13:00"]
    return {
        "horizon": "2h",
        "price": {"at": "2026-03-02T10:00:00Z", "close": 100.0},
        "entry": {"at": "2026-03-02T11:00:00Z", "close": closes[0]},
        "closes": [[f"2026-03-02T{h}:00Z", c] for h, c in zip(hours, closes, strict=True)],
        "items": [],
        "earlier": earlier or {"price": None, "closes": [], "items": []},
    }
