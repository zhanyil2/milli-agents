"""Scoring a policy on a window: single states, a sequential replay on its own paper accounts,
a round's parts of time, and a paired comparison. None of it needs the training extras."""

from __future__ import annotations

import math

import pytest
from hand_market import market, t
from pytest import approx

from milli_agents.config import AllAnswers, Env, Ppo, Reward
from milli_agents.market import Market, MarketError
from milli_agents.sources import Bar
from milli_rl.env import ReplayEnv
from milli_rl.episodes import build
from milli_rl.rewards import every_answer
from milli_rl.scoring import (
    Stretch,
    accounts_of,
    held,
    paired,
    sequential,
    single,
    slices,
    spread,
    step_rewards,
    trades,
    walk,
)

pytestmark = pytest.mark.portability

ANSWERS = ["long", "flat", "short"]
COSTS = {"fees_bps": 10, "slippage_bps": 20}
CENT = 1e-12


def trader(*rewards: Reward, **env) -> AllAnswers:
    return AllAnswers(
        algo="all_answers",
        answers=ANSWERS,
        reward=list(rewards) or [Reward(fn="pnl_net")],
        env=Env(**{"step": "1h", "horizon": "2h", **COSTS, **env}),
    )


def saying(*answers):
    """A policy that gives these answers in turn, whatever it is asked, and keeps what it was asked."""
    asked = []
    left = list(answers)

    def decide(cases):
        asked.extend(cases)
        return [left.pop(0) for _ in cases]

    decide.asked = asked
    return decide


def test_a_round_s_parts_match_a_hand_worked_case():
    # From 00:00 to 24:00 with a horizon of 2h there are 20 hours after the two gaps: 4 for
    # validation, 4 for scoring and 12 for training.
    train, check, score = slices(t("00:00"), t("23:00") + (t("01:00") - t("00:00")), "1h", "2h", 0.2, 0.2)
    assert train == (t("00:00"), t("12:00"))
    assert check == (t("14:00"), t("18:00"))
    assert score == (t("20:00"), t("23:00") + (t("01:00") - t("00:00")))
    # A share that rounds to no step still gets one; what is left over at the end is not used.
    train, check, score = slices(t("00:00"), t("10:30"), "1h", "1h", 0.01, 0.01)
    assert (train, check, score) == ((t("00:00"), t("06:00")), (t("07:00"), t("08:00")), (t("09:00"), t("10:00")))


def test_a_round_too_short_or_shared_out_wrongly_is_refused():
    with pytest.raises(MarketError, match="too few for a step of training"):
        slices(t("00:00"), t("06:00"), "1h", "2h")
    for validation, scoring, says in ((0, 0.2, "validation is a share"), (0.5, 0.5, "leave some for training")):
        with pytest.raises(MarketError, match=says):
            slices(t("00:00"), t("23:00"), "1h", "1h", validation, scoring)
    with pytest.raises(MarketError, match="scoring is a share"):
        slices(t("00:00"), t("23:00"), "1h", "1h", 0.2, True)


def test_paper_accounts_share_the_steps_out_in_order():
    stretch = Stretch(market(), "BTC", t("10:00"), t("14:00"))
    assert accounts_of(stretch, "1h", 3) == [
        (t("10:00"), t("12:00")),
        (t("12:00"), t("13:00")),
        (t("13:00"), t("14:00")),
    ]
    assert accounts_of(stretch, "1h", 1) == [(t("10:00"), t("14:00"))]
    with pytest.raises(MarketError, match="too few for 5 paper accounts"):
        accounts_of(stretch, "1h", 5)
    with pytest.raises(MarketError):
        accounts_of(stretch, "1h", 0)


def test_single_states_give_each_answer_the_reward_the_library_gives_it():
    slot = trader()
    rows = build(market(), "BTC", t("09:00"), t("14:00"), slot.env, positions=(0.0, 1.0), seed=3).rows
    scores = single(saying("long", "short"), rows, slot)
    known = [every_answer(row.as_data(), ANSWERS, slot.reward, slot.env) for row in rows]
    assert scores.units == [known[0]["long"], known[1]["short"]]
    assert [d.answer for d in scores.decisions] == ["long", "short"]
    assert [d.holds for d in scores.decisions] == [1.0, -1.0]
    assert scores.turnover == approx((abs(1 - rows[0].position) + abs(-1 - rows[1].position)) / 2, abs=CENT)
    assert scores.spread == {"answers": {"long": 0.5, "short": 0.5}, "entropy_bits": 1.0}
    assert scores.mean == approx((known[0]["long"] + known[1]["short"]) / 2, abs=CENT)


def test_single_states_ask_with_the_state_and_the_position_the_episode_gives():
    slot = trader()
    rows = build(market(), "BTC", t("09:00"), t("14:00"), slot.env, positions=(-1.0,)).rows
    decide = saying("flat", "flat")
    single(decide, rows, slot)
    assert decide.asked == [(row.state, -1.0) for row in rows]


def test_an_answer_that_means_nothing_gets_only_invalid_answer_and_trades_nothing():
    slot = trader(Reward(fn="pnl_net"), Reward(fn="invalid_answer", weight=2.0))
    rows = build(market(), "BTC", t("09:00"), t("12:00"), slot.env).rows
    scores = single(saying("maybe", "Maybe"), rows, slot)
    assert scores.units == [-2.0, -2.0] and [d.holds for d in scores.decisions] == [None, None]
    assert scores.turnover == 0.0


def test_a_policy_must_answer_every_state():
    slot = trader()
    rows = build(market(), "BTC", t("09:00"), t("14:00"), slot.env).rows
    with pytest.raises(MarketError, match="gave 1 answers to 2 states"):
        single(lambda cases: ["long"], rows, slot)
    with pytest.raises(MarketError, match="no episodes"):
        single(saying(), [], slot)


def test_a_walk_takes_each_moment_once_in_order_asked_with_what_its_own_answers_hold():
    slot = trader()
    at_none = build(market(), "BTC", t("09:00"), t("14:00"), slot.env, positions=(0.0,)).rows
    at_long = build(market(), "BTC", t("09:00"), t("14:00"), slot.env, positions=(1.0,)).rows
    assert len(at_none) == 2
    decide = saying("long", "keep")
    walked = walk(decide, list(reversed(at_long)) + at_none, slot)  # each moment twice, out of order
    assert [state["at"] for state, _ in decide.asked] == [row.state["at"] for row in at_none]
    assert [position for _, position in decide.asked] == [0.0, 1.0]
    # Each answer is judged from the share it held: as a single state whose episode held it.
    assert walked.units == [
        single(saying("long"), at_none[:1], slot).units[0],
        single(saying("keep"), at_long[1:], slot).units[0],
    ]
    assert [d.holds for d in walked.decisions] == [1.0, 1.0] and walked.turnover == 0.5
    # Its turnover is its own: from long to short is a trade of two.
    assert walk(saying("long", "short"), at_none, slot).turnover == approx((1 + 2) / 2, abs=CENT)
    assert walk(saying("maybe", "maybe"), at_none, slot).turnover == 0.0  # meaning nothing, it holds none
    with pytest.raises(MarketError, match="no episodes"):
        walk(saying(), [], slot)


def test_a_sequential_replay_is_the_environment_stepped_by_the_policy_s_own_answers():
    """The hand-worked steps of the environment's test: long, flat, short, short."""
    slot = trader(step="1h", cash=10_000)
    stretch = Stretch(market(), "BTC", t("10:00"), t("14:00"))
    decide = saying("long", "flat", "short", "short")
    scores = sequential(decide, stretch, slot, accounts=1)
    env = ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), slot.env)
    env.reset()
    by_hand = [env.step(share)[1] for share in (1.0, 0.0, -1.0, -1.0)]
    assert scores.units == [approx(math.fsum(by_hand), abs=CENT)]
    assert [d.reward for d in scores.decisions] == [approx(r, abs=CENT) for r in by_hand]
    account = scores.accounts[0]
    assert (
        account["steps"] == 4
        and account["start"] == "2026-03-02T10:00:00Z"
        and account["end"] == "2026-03-02T14:00:00Z"
    )
    assert account["return"] == approx(env.broker.account(t("14:00")).equity / 10_000 - 1, abs=CENT)
    assert account["fees"] == approx(env.broker.account(t("14:00")).fees, abs=1e-9)
    # It is asked with the share it holds itself: none at first, then the 100 BTC it bought at
    # 110.22 a unit plus fees, valued at B's 110 (the environment's test works this out).
    positions = [position for _, position in decide.asked]
    assert positions[0] == 0.0 and positions[1] == approx(100 * 110 / 9966.978, abs=1e-9)
    assert [state["at"] for state, _ in decide.asked] == [f"2026-03-02T{h}:00:00Z" for h in ("10", "11", "12", "13")]
    assert scores.turnover == approx(sum(abs(d.holds - d.position) for d in scores.decisions) / 4, abs=CENT)


def test_each_paper_account_starts_with_the_cash_and_no_position():
    slot = trader(step="1h", cash=10_000)
    decide = saying("long", "long", "long", "long")
    scores = sequential(decide, Stretch(market(), "BTC", t("10:00"), t("14:00")), slot, accounts=2)
    assert [a["start"] for a in scores.accounts] == ["2026-03-02T10:00:00Z", "2026-03-02T12:00:00Z"]
    assert [a["steps"] for a in scores.accounts] == [2, 2]
    # The two accounts move in step: both are asked at once, each with its own position.
    assert [position for _, position in decide.asked[:2]] == [0.0, 0.0]
    assert [state["at"] for state, _ in decide.asked] == [
        "2026-03-02T10:00:00Z",
        "2026-03-02T12:00:00Z",
        "2026-03-02T11:00:00Z",
        "2026-03-02T13:00:00Z",
    ]
    assert len(scores.units) == 2 and scores.mean == approx(sum(scores.units) / 2, abs=CENT)


def test_keep_and_an_answer_that_means_nothing_hold_what_is_held():
    slot = trader(step="1h", cash=10_000)
    stretch = Stretch(market(), "BTC", t("10:00"), t("14:00"))
    kept = sequential(saying("long", "hold", "maybe", "keep"), stretch, slot, accounts=1)
    env = ReplayEnv(market(), "BTC", t("10:00"), t("14:00"), slot.env)
    observation, _ = env.reset()
    rewards = []
    observation, reward, *_ = env.step(1.0)
    rewards.append(reward)
    for _ in range(3):  # keep the units held: the share they are of the worth now
        account, close = observation["account"], observation["state"]["bars"][-1]["close"]
        observation, reward, *_ = env.step(min(1.0, account["units"] * close / account["equity"]))
        rewards.append(reward)
    assert [d.reward for d in kept.decisions] == [approx(r, abs=CENT) for r in rewards]
    assert [d.holds is None for d in kept.decisions] == [False, False, True, False]
    # Holding grew past the worth (the price rose): it is held at a whole share.
    assert kept.decisions[1].position > 1.0 and kept.decisions[1].holds == 1.0


def test_a_policy_is_asked_with_the_share_its_waiting_orders_will_hold():
    # Steps of half an hour on hourly bars: the long placed at 10:00 fills at 11:00, at the close
    # of the bar that opened at 10:00, so at 10:30 it is still waiting. The policy is asked with
    # the share it will hold, and keeping holds that share.
    asked = saying("long", "keep", "keep", "keep")
    scores = sequential(asked, Stretch(market(), "BTC", t("10:00"), t("12:00")), trader(step="30m"), accounts=1)
    waiting = scores.decisions[1]
    assert waiting.position == approx(1.0, abs=0.01) and waiting.holds == approx(waiting.position, abs=CENT)
    assert asked.asked[1][1] == approx(1.0, abs=0.01)


def test_a_keep_past_a_whole_share_is_held_at_one_and_counted_as_a_trade():
    hour = t("01:00") - t("00:00")
    rising = Market(
        [Bar("AAA", t("00:00") + (n + 1) * hour, 100.0 * 1.05**n, start=t("00:00") + n * hour) for n in range(12)]
    )
    slot = trader(step="1h", cash=10_000)
    stretch = Stretch(rising, "AAA", t("01:00"), t("05:00"))  # the first close is known at 01:00
    scores = sequential(saying("short", "keep", "keep", "keep"), stretch, slot, accounts=1)
    # Short a whole share at about 100; as the price rises 5% an hour the short grows past the
    # worth of the account, and each keep buys it back to a whole share.
    assert [d.holds for d in scores.decisions] == [-1.0, -1.0, -1.0, -1.0]
    assert all(d.position < -1.03 for d in scores.decisions[1:]), [d.position for d in scores.decisions]
    assert scores.accounts[0]["turnover"] == approx(sum(abs(d.holds - d.position) for d in scores.decisions), abs=CENT)
    assert scores.accounts[0]["turnover"] > 1.05


def test_a_slot_whose_answers_are_no_positions_has_no_sequential_replay():
    sentiment = trader(Reward(fn="outcome_match"))
    assert not trades(sentiment) and trades(trader())
    with pytest.raises(MarketError, match="its scores are its single states"):
        sequential(saying(), Stretch(market(), "BTC", t("10:00"), t("14:00")), sentiment)


def test_a_paper_account_is_scored_by_the_slot_s_step_rewards():
    weighted = [Reward(fn="pnl_net"), Reward(fn="drawdown_penalty", weight=0.5), Reward(fn="outcome_match")]
    assert step_rewards(trader(*weighted)) == weighted[:2]
    assert step_rewards(trader(Reward(fn="risk_adjusted"))) == [Reward(fn="pnl_net")]
    assert trades(trader(Reward(fn="risk_adjusted")))  # its answers are positions: it has accounts
    policy = Ppo(algo="ppo", reward=[Reward(fn="turnover_penalty", weight=3.0)])
    assert step_rewards(policy) == [Reward(fn="turnover_penalty", weight=3.0)] and trades(policy)


def test_what_a_meaning_holds():
    assert held("keep", 0.25) == 0.25 and held(-1.0, 0.25) == -1.0 and held(None, 0.25) is None
    assert held(0, 0.25) == 0.0 and isinstance(held(0, 0.25), float)


def test_a_paired_comparison_resamples_the_units():
    same = paired([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert (same.units, same.mean, same.low, same.high) == (3, 0.0, 0.0, 0.0)
    shifted = paired([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], seed=5)
    assert (shifted.mean, shifted.low, shifted.high) == (1.0, 1.0, 1.0)
    mixed = paired([0.0] * 40, [1.0] * 20 + [-1.0] * 20, seed=2)
    assert mixed.mean == 0.0 and mixed.low < 0 < mixed.high
    # 95% of the resampled means: about 1.96 standard errors (1/sqrt(40)) each side, not the
    # most extreme of 4000 resamplings (about 3.5).
    assert 0.25 < -mixed.low < 0.37 and 0.25 < mixed.high < 0.37
    assert paired([0.0] * 40, [1.0] * 20 + [-1.0] * 20, seed=2) == mixed  # the seed fixes it
    with pytest.raises(MarketError, match="the same units on both sides"):
        paired([1.0], [1.0, 2.0])
    one = paired([0.5], [0.75])  # one unit, such as a round's one paper account: no interval
    assert (one.units, one.mean, one.low, one.high) == (1, 0.25, None, None)
    with pytest.raises(MarketError):
        paired([], [])


def test_the_spread_of_answers_in_words_and_in_shares():
    assert spread(["long", "long", "short", "flat"]) == {
        "answers": {"flat": 0.25, "long": 0.5, "short": 0.25},
        "entropy_bits": 1.5,
    }
    assert spread(["long"] * 3) == {"answers": {"long": 1.0}, "entropy_bits": 0.0}
    shares = spread([1.0, -1.0, 0.0, 0.5])
    assert shares["mean"] == 0.125 and shares["deviation"] == approx(
        math.sqrt((0.875**2 + 1.125**2 + 0.125**2 + 0.375**2) / 4)
    )
    assert (shares["long"], shares["flat"], shares["short"]) == (0.5, 0.25, 0.25)
    assert spread([]) == {}
