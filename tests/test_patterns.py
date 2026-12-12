"""The pattern report: the slices of scored decisions where a policy loses, found from data
known at each decision, and sampled more often in the next round."""

from __future__ import annotations

import json
import math
import random
from datetime import timedelta

import pytest
from hand_market import HOUR, bars, market, t
from pytest import approx

from milli_agents.config import Env, Reward
from milli_agents.journal import Decision, Journal, utc
from milli_agents.market import Market, MarketError
from milli_agents.sources import Bar
from milli_rl.patterns import Row, regime, report, rows_from_journal
from milli_rl.rewards import score_journal

pytestmark = pytest.mark.portability

ONE_BAR = Market([Bar("BTC", t("00:00"), 100.0, start=t("00:00") - HOUR)])  # no regime can be read
BY_TRADES = [Reward(fn="turnover_penalty")]  # needs no price after a fill: a horizon of one bar judges it
MONDAY, TUESDAY = "2026-03-02T10:00:00Z", "2026-03-03T10:00:00Z"


def rows_on(days: dict[str, list[float]]) -> list[Row]:
    return [
        Row(utc(day) + timedelta(minutes=n), "BTC", "trader", value)
        for day, values in days.items()
        for n, value in enumerate(values)
    ]


def test_a_losing_slice_matches_a_hand_worked_case():
    made = report(rows_on({MONDAY: [-1, -2, -1, -2], TUESDAY: [1, 2, 1, 2]}), ONE_BAR, z=1, least=2)
    # Monday: mean -1.5, variance 1/3 over 4; Tuesday the same around 1.5. Welch's standard
    # error is the root of 1/12 + 1/12, and the gap -3 is 3 * sqrt(6) of them.
    monday = next(s for s in made.slices if (s.dimension, s.value) == ("weekday", "Monday"))
    assert (monday.rows, monday.mean, monday.rest_mean) == (4, -1.5, 1.5)
    assert monday.z == approx(-3 * math.sqrt(6), rel=1e-12) and monday.losing
    assert [(s.dimension, s.value) for s in made.losing] == [("weekday", "Monday")]
    assert made.rows == 8 and made.mean == 0.0
    # Every row is about BTC and in the 06-11h hours: a slice with no rest is never losing.
    assert [(s.dimension, s.value, s.z, s.losing) for s in made.slices if s.dimension != "weekday"] == [
        ("asset", "BTC", None, False),
        ("hour", "06-11h", None, False),
    ]


def test_a_slice_exactly_z_below_the_rest_is_losing():
    # Monday: -3 and -1, mean -2, variance 2 over 2. The rest: 0, 3 and 6, mean 3, variance 9
    # over 3. The standard error is the root of 1 + 3, 2, and the gap -5 is 2.5 of them.
    rows = rows_on({MONDAY: [-3, -1], TUESDAY: [0, 3, 6]})
    assert report(rows, ONE_BAR, z=2.5, least=2).slices[-2].z == -2.5
    assert [s.value for s in report(rows, ONE_BAR, z=2.5, least=2).losing] == ["Monday"]
    assert report(rows, ONE_BAR, z=2.5000001, least=2).losing == []


def test_volatility_is_calm_up_to_the_median_of_the_earlier_decisions():
    # Over one bar the moves are 10% at 11:00, 4.5% at 12:00, 14.3% at 13:00 and 25% at 14:00.
    # 11:00 has no earlier decision to compare with. 12:00's 4.5% is below 11:00's 10%: calm.
    # 13:00's 14.3% is above the lower middle of 10% and 4.5%, and 14:00's 25% above 10%.
    rows = [Row(t(clock), "BTC", "trader", 0.0) for clock in ("11:00", "12:00", "13:00", "14:00")]
    made = report(rows, market(), lookback=1, z=1, least=2, history=1)
    assert [labels.get("volatility") for labels in made.labels] == [None, "calm", "volatile", "volatile"]
    assert [labels["trend"] for labels in made.labels] == ["up", "down", "up", "down"]
    assert "regime" not in made.labels[0] and made.labels[1]["regime"] == "down, calm"
    # Later decisions change no earlier label, in whatever order the rows are given.
    for cut in range(1, 5):
        assert report(rows[:cut], market(), lookback=1, z=1, least=2, history=1).labels == made.labels[:cut]
    backwards = report(rows[::-1], market(), lookback=1, z=1, least=2, history=1)
    assert backwards.labels == made.labels[::-1]
    # With two earlier decisions needed, only 13:00 and 14:00 have a volatility.
    two = report(rows, market(), lookback=1, z=1, least=2, history=2)
    assert [labels.get("volatility") for labels in two.labels] == [None, None, "volatile", "volatile"]


def test_decisions_at_one_moment_do_not_see_each_other_s_volatility():
    rows = [Row(t("12:00"), "BTC", agent, 0.0) for agent in ("a", "b")] + [Row(t("13:00"), "BTC", "a", 0.0)]
    made = report(rows, market(), lookback=1, z=1, least=2, history=1)
    assert [labels.get("volatility") for labels in made.labels] == [None, None, "volatile"]
    other = [Row(t("12:00"), "ETH", "a", 0.0), Row(t("13:00"), "BTC", "a", 0.0)]
    two_assets = Market([*bars(), *bars("ETH")])
    assert [labels.get("volatility") for labels in report(other, two_assets, 1, 1, 2, history=1).labels] == [None, None]


def test_overlapping_horizons_widen_the_standard_error():
    rows = rows_on({MONDAY: [-1, -2, -1, -2], TUESDAY: [1, 2, 1, 2]})
    wide = report(rows, ONE_BAR, z=1, least=2, overlap=4)
    assert wide.slices[-2].z == approx(-3 * math.sqrt(6) / 2, rel=1e-12)
    assert report(rows, ONE_BAR, z=4, least=2, overlap=4).losing == []
    assert report(rows, ONE_BAR, z=4, least=2).losing != []


def test_a_slice_needs_enough_decisions_a_mean_below_zero_and_below_the_rest():
    rows = rows_on({MONDAY: [-1, -2, -1, -2], TUESDAY: [1, 2, 1, 2]})
    assert report(rows, ONE_BAR, z=1, least=5).losing == []
    # Below the rest but not below 0: not losing.
    assert report(rows_on({MONDAY: [1, 2, 1, 2], TUESDAY: [5, 6, 5, 6]}), ONE_BAR, z=1, least=2).losing == []
    # No spread at all: losing when below 0 and below the rest, with no z.
    flat = report(rows_on({MONDAY: [-1, -1], TUESDAY: [1, 1]}), ONE_BAR, z=1, least=2)
    assert [(s.value, s.z) for s in flat.losing] == [("Monday", None)]
    # Both below 0: only the one below the other.
    flat = report(rows_on({MONDAY: [-1, -1], TUESDAY: [-2, -2]}), ONE_BAR, z=1, least=2)
    assert [(s.value, s.z) for s in flat.losing] == [("Tuesday", None)]


def test_weights_sample_the_rows_of_losing_slices_more_often():
    rows = rows_on({MONDAY: [-1, -2, -1, -2], TUESDAY: [1, 2, 1, 2]})
    made = report(rows, ONE_BAR, z=1, least=2)
    assert made.weights() == [2.0] * 4 + [1.0] * 4
    assert made.weights(3) == [3.0] * 4 + [1.0] * 4
    with pytest.raises(MarketError, match="boost must be 1 or more"):
        made.weights(0.5)


def test_the_regime_is_read_from_the_bars_known_then_and_nothing_later():
    # At 12:00 the last two moves known are A to B and B to C: up from 100 to 105, with
    # moves of 10% and -4.5%.
    trend, volatility = regime(market(), "BTC", t("12:00"), lookback=2)
    assert trend == "up" and volatility == approx(math.sqrt((0.1**2 + (105 / 110 - 1) ** 2) / 2), rel=1e-12)
    for moment in ("10:00", "11:00", "12:00", "12:59", "13:00", "14:00"):
        known = Market([bar for bar in bars() if bar.at <= t(moment)])
        assert regime(market(), "BTC", t(moment), 2) == regime(known, "BTC", t(moment), 2)
    assert regime(market(), "BTC", t("13:00"), 1)[0] == "up" and regime(market(), "BTC", t("14:00"), 1)[0] == "down"
    assert regime(market(), "BTC", t("10:00"), 3) is None  # one bar known: no move yet


def test_the_report_lists_disagreement_from_the_journal():
    journal = Journal()
    said = [
        ("10:00", "trader", "long"),
        ("10:00", "analyst", "bearish"),
        ("10:00", "risk", "long"),  # agrees with the trader, not with the analyst
        ("11:00", "trader", "short"),
        ("11:00", "analyst", "flat"),  # 0 is not the way of -1
        ("11:30", "trader", "long"),
        ("11:30", "analyst", "positive"),
        ("12:00", "trader", "long"),  # alone
    ]
    for clock, agent, answer in said:
        journal.record(Decision(t(clock), agent, answer, asset="BTC"))
    scored, skipped = score_journal(journal, market(), BY_TRADES, Env(step="1h", horizon="1h"))
    assert skipped == []
    rows = rows_from_journal(scored, journal)
    assert [(row.agent, stamp_of(row), row.disagree) for row in rows] == [
        ("analyst", "10:00", True),
        ("risk", "10:00", True),
        ("trader", "10:00", True),
        ("analyst", "11:00", True),
        ("trader", "11:00", True),
        ("analyst", "11:30", False),
        ("trader", "11:30", False),
        ("trader", "12:00", None),
    ]
    made = report(rows, market(), lookback=1, z=1, least=2)
    assert [labels.get("disagreement") for labels in made.labels] == [
        *["agents disagree"] * 5,
        *["agents agree"] * 2,
        None,
    ]


def stamp_of(row: Row) -> str:
    return row.at.strftime("%H:%M")


# ------------------------------------------------------------------ a planted losing regime


def planted(drift_when_volatile: float, seed: int = 11) -> Market:
    """Hourly BTC bars over twelve weeks, in blocks of two days, calm and volatile in turn
    (so that each day of the week is as often volatile as calm). A calm hour drifts
    up 0.05% with a standard deviation of 0.2%; a volatile one by `drift_when_volatile`,
    with one of 2%. The moves are uniform draws, made with arithmetic only, so that the
    market is the same on every system."""
    draw, price, made = random.Random(seed), 100.0, []
    start = utc("2026-01-05T00:00:00Z")
    for n in range(42 * 48):
        volatile = (n // 48) % 2 == 1
        drift, spread = (drift_when_volatile, 0.02) if volatile else (0.0005, 0.002)
        price = price * (1 + drift + (2 * draw.random() - 1) * spread * math.sqrt(3))
        made.append(Bar("BTC", start + HOUR * (n + 1), round(price, 6), start=start + HOUR * n))
    return Market(made)


def always_long(m: Market) -> list[Row]:
    """A trader long already and staying long every hour, so that nothing is traded, scored
    by pnl_net over two hours as a user's journal is: rewards that overlap by 2."""
    journal = Journal()
    for n in range(12, 42 * 48 - 2):
        at = utc("2026-01-05T00:00:00Z") + HOUR * n
        journal.record(Decision(at, "trader", "long", asset="BTC", position=1.0))
    scored, skipped = score_journal(journal, m, [Reward(fn="pnl_net")], Env(step="1h", horizon="2h"))
    assert skipped == [], skipped[:1]
    return rows_from_journal(scored, journal)


def test_a_planted_losing_regime_is_found():
    m = planted(drift_when_volatile=-0.004)
    rows = always_long(m)
    made = report(rows, m, lookback=12, overlap=2)
    losing = [(s.dimension, s.value) for s in made.losing]
    assert ("volatility", "volatile") in losing and ("volatility", "calm") not in losing
    assert all(value.endswith("volatile") for dimension, value in losing if dimension == "regime")
    assert not any(dimension in ("hour", "weekday", "asset") for dimension, _ in losing)
    assert (made.losing[0].dimension, made.losing[0].value) == ("volatility", "volatile")  # the clearest first
    volatile = next(s for s in made.slices if (s.dimension, s.value) == ("volatility", "volatile"))
    assert volatile.z < -3 and volatile.mean < volatile.rest_mean
    weights = made.weights()
    assert all(
        w == 2.0 for w, labels in zip(weights, made.labels, strict=True) if labels.get("volatility") == "volatile"
    )
    assert "volatility = volatile" in made.text().split("Every slice:")[0]


def test_volatility_labels_match_a_plain_reading_of_the_rule():
    m = planted(drift_when_volatile=-0.004)
    rows = always_long(m)[::3]
    rows = rows + [Row(row.at, "BTC", "other", 0.0) for row in rows[::5]]  # some moments twice
    made = report(rows, m, lookback=12, history=10)
    volatility = {row.at: regime(m, "BTC", row.at, 12)[1] for row in rows}
    for row, labels in zip(rows, made.labels, strict=True):
        mine = volatility[row.at]
        earlier = sorted(volatility[other.at] for other in rows if other.at < row.at)
        expected = None if len(earlier) < 10 else "calm" if mine <= earlier[(len(earlier) - 1) // 2] else "volatile"
        assert labels.get("volatility") == expected, row


def test_without_the_plant_no_regime_is_listed():
    m = planted(drift_when_volatile=0.0005)
    made = report(always_long(m), m, lookback=12, overlap=2)
    assert made.losing == []


def test_the_report_is_written_one_way():
    made = report(rows_on({MONDAY: [-1, -2, -1, -2], TUESDAY: [1, 2, 1, 2]}), ONE_BAR, z=1, least=2)
    data = json.loads(made.lines())
    assert made.lines().count("\n") == 1 and data["losing"] == [["weekday", "Monday"]]
    assert data["settings"] == {"lookback": 24, "z": 1.0, "least": 2, "overlap": 1.0, "history": 10}
    assert len(data["slices"]) == 4 and data["rows"] == 8
    assert made.text().startswith("8 decisions, mean reward 0.\nLosing slices")


@pytest.mark.parametrize(
    "settings, says",
    [
        ({"z": 0}, "z must be above 0"),
        ({"overlap": 0.5}, "overlap must be 1 or more"),
        ({"least": 1}, "least must be a whole number of 2 or more"),
        ({"lookback": 0}, "lookback must be a whole number of 1 or more"),
        ({"history": 0}, "history must be a whole number of 1 or more"),
        ({"z": math.nan}, "z must be a finite number"),
    ],
)
def test_report_settings_are_checked(settings, says):
    with pytest.raises(MarketError, match=says):
        report(rows_on({MONDAY: [1, 2]}), ONE_BAR, **settings)


def test_a_decision_is_sliced_by_its_time_in_utc():
    row = Row("2026-03-02T23:00:00+08:00", "BTC", "trader", 0.0)  # 15:00 UTC
    assert row.at == t("15:00")
    assert report([row], ONE_BAR, least=2).labels == [{"asset": "BTC", "hour": "12-17h", "weekday": "Monday"}]
    with pytest.raises(MarketError, match="the moment of a scored decision"):
        Row("soon", "BTC", "trader", 0.0)


def test_decisions_scored_from_another_journal_are_refused():
    journal, other = Journal(), Journal()
    journal.record(Decision(t("10:00"), "trader", "long", asset="BTC"))
    scored, _ = score_journal(journal, market(), BY_TRADES, Env(step="1h", horizon="1h"))
    with pytest.raises(MarketError, match="the scored decision of trader on BTC at 2026-03-02T10:00:00Z is not in"):
        rows_from_journal(scored, other)


def test_keep_points_the_way_of_the_position_held():
    journal = Journal()
    journal.record(Decision(t("10:00"), "trader", "hold", asset="BTC", position=-0.5))
    journal.record(Decision(t("10:00"), "analyst", "bearish", asset="BTC"))
    scored, _ = score_journal(journal, market(), BY_TRADES, Env(step="1h", horizon="1h"))
    assert [row.disagree for row in rows_from_journal(scored, journal)] == [False, False]


def test_a_report_needs_a_decision_and_finite_rewards():
    with pytest.raises(MarketError, match="at least one scored decision"):
        report([], ONE_BAR)
    with pytest.raises(MarketError, match="a reward must be a finite number"):
        report([Row(utc(MONDAY), "BTC", "trader", math.inf)], ONE_BAR)
