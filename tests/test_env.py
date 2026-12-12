"""The step-by-step environment: an action is the share of the account to hold, a reward
the change in the account's worth, and an observation what was known at the step."""

from __future__ import annotations

import math
from importlib import resources

import pytest
from hand_market import HOUR, bars, market, t
from pytest import approx

from milli_agents.config import Env, Reward, load_config
from milli_agents.journal import canon, digest_of, utc
from milli_agents.market import Market, MarketError
from milli_agents.sources import Bar, open_sources
from milli_rl.env import ReplayEnv

pytestmark = pytest.mark.portability

COSTS = {"fees_bps": 10, "slippage_bps": 20}
CENT = 1e-9


def hand(**settings) -> ReplayEnv:
    return ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), Env(step="1h", cash=10_000, **{**COSTS, **settings}))


def test_the_environment_s_steps_match_a_hand_worked_case():
    env = hand()
    obs, info = env.reset()
    assert obs["state"] == market().view(t("10:00")).state("BTC", bars=24, items=10)
    assert obs["account"] == {"cash": 10_000.0, "units": 0.0, "position": 0.0, "equity": 10_000.0, "pending": []}
    assert info == {
        "at": "2026-03-02T10:00:00Z",
        "equity": 10_000.0,
        "orders": [],
        "fills": [],
        "fees": 0.0,
        "rewards": [],
    }

    # At 10:00 the account is worth 10000 and BTC's last price is A's 100: all of it is 100
    # BTC. They are bought at B's close, 110 * 1.002 = 110.22, for a fee of 100 * 110.22 *
    # 0.001 = 11.022, known at 11:00. Cash: 10000 - 11022 - 11.022 = -1033.022, so the fill
    # at a higher price than the decision saw has borrowed. Worth: -1033.022 + 100 * 110.
    obs, reward, terminated, truncated, info = env.step(1.0)
    assert obs["account"]["cash"] == approx(-1033.022, abs=CENT) and obs["account"]["units"] == 100.0
    assert obs["account"]["equity"] == approx(9966.978, abs=CENT)
    assert obs["account"]["position"] == approx(100 * 110 / 9966.978, abs=CENT)
    assert reward == approx((9966.978 - 10_000) / 10_000, abs=CENT) and (terminated, truncated) == (False, False)
    assert info["orders"] == ["paper-1"] and [fill["id"] for fill in info["fills"]] == ["paper-1"]
    assert info["fees"] == approx(11.022, abs=CENT) and obs["state"]["at"] == "2026-03-02T11:00:00Z"

    # At 11:00, nothing: the 100 are sold at C's close, 105 * 0.998 = 104.79, for a fee of
    # 10.479. Cash: -1033.022 + 10479 - 10.479 = 9435.499, and that is all it is worth.
    obs, reward, terminated, truncated, info = env.step(0.0)
    assert obs["account"]["units"] == 0.0 and obs["account"]["equity"] == approx(9435.499, abs=CENT)
    assert reward == approx((9435.499 - 9966.978) / 10_000, abs=CENT)
    assert info["orders"] == ["paper-2"] and [fill["id"] for fill in info["fills"]] == ["paper-2"]
    assert info["fees"] == approx(10.479, abs=CENT) and info["equity"] == obs["account"]["equity"]

    # At 12:00, all of it short: 9435.499 / 105 BTC (C's close), sold at D's close less
    # slippage, 119.76, and known at 13:00, when D's 120 prices them.
    obs, reward, terminated, truncated, info = env.step(-1.0)
    short = 9435.499 / 105
    cash = 9435.499 + short * 119.76 - short * 119.76 * 0.001
    assert obs["account"]["units"] == approx(-short, abs=CENT) and obs["account"]["cash"] == approx(cash, abs=CENT)
    assert obs["account"]["equity"] == approx(cash - short * 120, abs=CENT)
    assert reward == approx((cash - short * 120 - 9435.499) / 10_000, abs=CENT)

    # At 13:00, short again: the account is worth less, so a little is bought back at E's
    # 90 * 1.002. The step ends at 14:00, the end of the stretch.
    worth = cash - short * 120
    back = -worth / 120 + short
    obs, reward, terminated, truncated, info = env.step(-1.0)
    assert (terminated, truncated) == (False, True)
    after = cash - back * 90 * 1.002 - back * 90 * 1.002 * 0.001
    assert obs["account"]["units"] == approx(-short + back, abs=CENT)
    assert obs["account"]["equity"] == approx(after + (-short + back) * 90, abs=CENT)
    with pytest.raises(MarketError) as error:
        env.step(0.0)
    assert str(error.value) == "the stretch is over: reset the environment to start again"
    assert [(order.id, order.at) for order in env.broker.orders] == [
        ("paper-1", t("10:00")),
        ("paper-2", t("11:00")),
        ("paper-3", t("12:00")),
        ("paper-4", t("13:00")),
    ]
    env.reset()
    assert env.broker.orders == []


def test_an_order_still_waiting_counts_toward_the_share_held():
    env = ReplayEnv(market(), "BTC", t("10:00"), t("12:00"), Env(step="30m", cash=10_000, fees_bps=0, slippage_bps=0))
    env.reset()
    obs, *_ = env.step(1.0)  # 100 BTC ordered at 10:00, to be filled when B closes at 11:00
    assert obs["account"]["units"] == 0.0 and obs["account"]["pending"] == [
        {"id": "paper-1", "at": "2026-03-02T10:00:00Z", "quantity": 100.0}
    ]
    obs, reward, _, _, info = env.step(1.0)  # at 10:30 the 100 waiting are the whole share: nothing more is ordered
    assert info["orders"] == [] and obs["account"]["units"] == 100.0 and obs["account"]["pending"] == []
    assert reward == 0.0  # bought at 110 and priced at 110


def test_a_stretch_that_is_not_a_whole_number_of_steps_ends_with_a_shorter_one():
    env = ReplayEnv(market(), "BTC", t("10:00"), t("12:30"), Env(step="1h"))
    env.reset()
    seen = [env.step(0.0) for _ in range(3)]
    assert [obs["state"]["at"] for obs, *_ in seen] == [
        "2026-03-02T11:00:00Z",
        "2026-03-02T12:00:00Z",
        "2026-03-02T12:30:00Z",
    ]
    assert [step[3] for step in seen] == [False, False, True]


def test_an_account_worth_nothing_ends_the_stretch():
    closes = {"10:00": 100.0, "11:00": 100.0, "12:00": 300.0, "13:00": 300.0}
    env = ReplayEnv(
        Market(bars(closes=closes)), "BTC", t("10:00"), t("13:00"), Env(cash=10_000, fees_bps=0, slippage_bps=0)
    )
    env.reset()
    _, _, terminated, _, _ = env.step(-1.0)  # 100 short at 100
    assert not terminated
    obs, reward, terminated, truncated, info = env.step(-1.0)  # and the price trebles
    assert (terminated, truncated) == (True, False) and obs["account"]["equity"] == 20_000.0 - 100 * 300
    assert obs["account"]["position"] is None and reward == approx(-2.0)
    with pytest.raises(MarketError):
        env.step(0.0)


def test_reset_starts_the_same_stretch_again():
    env = hand()
    first = [env.reset()[0], *(env.step(a)[:2] for a in (1.0, -0.5))]
    again = [env.reset(seed=3)[0], *(env.step(a)[:2] for a in (1.0, -0.5))]
    assert canon(first) == canon(again)


@pytest.mark.parametrize(
    "action, says",
    [
        (1.5, "an action is the share of the account to hold, from -1 to 1: not 1.5"),
        (-2, "an action is the share of the account to hold, from -1 to 1: not -2.0"),
        (10**400, "an action is the share of the account to hold, from -1 to 1: not a number that large"),
        (math.nan, "an action is the share of the account to hold, from -1 to 1: not nan"),
        (True, "an action is a number, not true or false"),
        ("1", "an action is a number, not text"),
    ],
)
def test_an_action_that_is_not_a_share_is_refused(action, says):
    env = hand()
    env.reset()
    with pytest.raises(MarketError) as error:
        env.step(action)
    assert str(error.value) == says


def test_a_step_before_reset_is_refused():
    with pytest.raises(MarketError) as error:
        hand().step(0.0)
    assert str(error.value) == "the environment has not been reset: call reset() first"


@pytest.mark.parametrize(
    "asset, start, end, step, says",
    [
        ("ETH", "10:00", "14:00", "1h", "there are no prices of ETH in the market"),
        ("BTC", "14:00", "10:00", "1h", "the stretch ends at 2026-03-02T10:00:00Z, before it starts"),
        (
            "BTC",
            "10:00",
            "10:30",
            "1h",
            "the stretch from 2026-03-02T10:00:00Z to 2026-03-02T10:30:00Z is shorter than one step of 1h",
        ),
        ("BTC", "09:00", "12:00", "1h", "no price of BTC is known at 2026-03-02T09:00:00Z, where the stretch starts"),
        (
            "BTC",
            "10:00",
            "14:01",
            "1h",
            "the data of BTC ends at 2026-03-02T14:00:00Z, before the stretch does, at 2026-03-02T14:01:00Z: "
            "nothing is made up past the data",
        ),
    ],
)
def test_a_stretch_that_cannot_be_stepped_through_is_refused(asset, start, end, step, says):
    with pytest.raises(MarketError) as error:
        ReplayEnv(market(), asset, t(start), t(end), Env(step=step))
    assert str(error.value) == says


def test_bars_an_order_cannot_be_filled_on_are_refused_before_the_first_step():
    with pytest.raises(MarketError) as error:
        ReplayEnv(Market(bars(starts=False)), "BTC", t("10:00"), t("14:00"))
    assert str(error.value).startswith("the bars of BTC do not say when they opened")


def test_a_stretch_that_ends_at_the_last_moment_there_is_is_stepped_through():
    last = utc("9999-12-31T23:59:59.999999Z")
    closes = [Bar("BTC", last - HOUR * (3 - n), 100.0 + n, start=last - HOUR * (4 - n)) for n in range(4)]
    env = ReplayEnv(Market(closes), "BTC", last - HOUR * 3, last, Env(step="2h", fees_bps=0, slippage_bps=0))
    env.reset()
    assert env.step(1.0)[4]["at"] == "9999-12-31T22:59:59.999999Z"  # three hours before, and two on
    obs, _, _, truncated, info = env.step(1.0)
    assert (info["at"], truncated) == ("9999-12-31T23:59:59.999999Z", True)


def test_the_settings_default_to_those_of_a_slot_s_env():
    env = ReplayEnv(market(), "BTC", t("10:00"), t("14:00"))
    obs, _ = env.reset()
    assert obs["account"]["cash"] == 10_000.0 and len(env.step(1.0)[4]["fills"]) == 1


def test_a_policy_slot_is_rewarded_step_by_step_by_the_rewards_it_names():
    rewards = [
        Reward(fn="pnl_net"),
        Reward(fn="drawdown_penalty", weight=0.5),
        Reward(fn="turnover_penalty", weight=0.1),
    ]
    env = ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), Env(step="1h", cash=10_000, **COSTS), rewards)
    _, info = env.reset()
    assert info["rewards"] == []
    # The steps of the hand-worked case above. At 10:00 all of the 10000 is put in BTC:
    # worth 9966.978 an hour on, the first fall from the highest, 10000; all of it traded.
    _, reward, _, _, info = env.step(1.0)
    assert info["rewards"] == approx([-0.0033022, -0.0033022, -1.0], abs=CENT)
    assert reward == approx(-0.0033022 - 0.5 * 0.0033022 - 0.1 * 1.0, abs=CENT)
    # At 11:00 the 100 BTC, at 110 each, are sold: 11000 of a worth of 9966.978. The worth
    # falls to 9435.499, and the fall from 10000 deepens by 531.479.
    _, reward, _, _, info = env.step(0.0)
    assert info["rewards"] == approx([-0.0531479, -0.0531479, -11_000 / 9966.978], abs=CENT)
    worths, falls = [10_000.0, 9966.978, 9435.499], [-0.0033022, -0.0531479]
    for action in (-1.0, -1.0):
        _, reward, _, _, info = env.step(action)
        worths.append(info["equity"])
        falls.append(info["rewards"][1])
        assert reward == approx(info["rewards"][0] + 0.5 * info["rewards"][1] + 0.1 * info["rewards"][2], abs=1e-15)
    # Short from 12:00 the worth falls a little more, then rises past 10000 as BTC drops to 90:
    # a step that does not deepen the fall costs nothing, and never -0.0.
    assert falls[2] < 0 and falls[3] == 0.0 and math.copysign(1, falls[3]) == 1 and worths[4] > 10_000
    added = 0.0
    for fall in falls:
        added = added + fall
    assert added == approx(-(10_000 - min(worths)) / 10_000, abs=CENT)


def test_the_drawdown_penalties_of_a_run_add_up_to_its_largest_fall():
    config = load_config(resources.files("milli_agents") / "templates" / "milli-agents.yaml")
    market_ = Market.pull(open_sources(config))
    rewards = [Reward(fn="drawdown_penalty"), Reward(fn="turnover_penalty")]
    env = ReplayEnv(market_, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-10T00:00:00Z", Env(), rewards)
    _, info = env.reset()
    worths, added, turned = [info["equity"]], 0.0, []
    shares = (1.0, -1.0, 0.5, 1.0, 0.0, -0.5, 1.0)
    for n in range(10_000):
        _, reward, terminated, truncated, info = env.step(shares[n % len(shares)])
        worths.append(info["equity"])
        added = added + info["rewards"][0]
        turned.append(info["rewards"][1])
        if terminated or truncated:
            break
    peak, fall = worths[0], 0.0
    for worth in worths:
        peak = max(peak, worth)
        fall = max(fall, peak - worth)
    assert added == approx(-fall / 10_000, rel=1e-9) and fall > 0
    assert max(worths) > worths[0]  # the worth rose above where it began, and fell from there
    assert turned[0] == approx(-1.0, rel=1e-12) and turned[1] == approx(-2.0, rel=1e-2)  # long to short: twice


def test_only_step_by_step_rewards_can_reward_the_environment():
    with pytest.raises(MarketError, match="at least one reward"):
        ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), Env(step="1h"), [])
    with pytest.raises(MarketError, match="rewards step by step, by pnl_net, drawdown_penalty, turnover_penalty"):
        ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), Env(step="1h"), [Reward(fn="risk_adjusted")])
    with pytest.raises(MarketError, match="each reward must be a Reward, such as Reward"):
        ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), Env(step="1h"), ["pnl_net"])


SAMPLE_RUN = "sha256:a68e50d23f9a39eeabd35c34a64942d2e140d8be81064515e88172c1428b739b"


def test_a_run_over_the_sample_s_made_up_market_is_the_same_on_every_system():
    config = load_config(resources.files("milli_agents") / "templates" / "milli-agents.yaml")
    market_ = Market.pull(open_sources(config))
    slot = config.optimize.slots["trader"]
    env = ReplayEnv(market_, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", slot.env)
    lines = [canon(env.reset())]
    shares = (1.0, 0.5, 0.0, -0.5, -1.0, 0.25)
    for n in range(10_000):
        step = env.step(shares[n % len(shares)])
        lines.append(canon(step))
        if step[2] or step[3]:
            break
    assert len(lines) == 14 * 24 + 1
    assert digest_of("".join(f"{line}\n" for line in lines)) == SAMPLE_RUN
