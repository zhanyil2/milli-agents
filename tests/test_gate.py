"""The gate (RL-7): blocks, the paired bootstrap, verdicts, looks and what a window can prove.

The plan's honesty checks are here: a candidate identical to its parent is never `better`, a
planted gain is found, and one that only trades more often does not win."""

from __future__ import annotations

import json
import math
from datetime import timedelta

import pytest

from milli_agents.config import Env, Ppo, Reward
from milli_agents.gate import (
    Looks,
    answers_spread,
    compare,
    level,
    provable,
    trading_spread,
)
from milli_agents.journal import stamp, utc
from milli_agents.market import Market, MarketError
from milli_agents.sources import Bar
from milli_rl.scoring import Decision, Scores, Stretch, block_scores, block_steps, blocks_of, sequential

pytestmark = pytest.mark.portability

HOUR = timedelta(hours=1)
START = utc("2026-01-05T00:00:00Z")
OPEN = START + 4 * HOUR  # a window starts where prices are known


def wavy(hours: int = 480, by: float = 0.002) -> Market:
    """Hourly closes that rise by `by` an hour, with a wobble of a few tenths of a percent."""
    closes, price = [], 100.0
    for n in range(hours):
        price *= 1 + by + 0.003 * ((n * 7) % 5 - 2)
        closes.append(price)
    return Market([Bar("AAA", START + (n + 1) * HOUR, c, start=START + n * HOUR) for n, c in enumerate(closes)])


def slot(horizon: str = "4h", fees: float = 5.0) -> Ppo:
    env = Env(step="1h", horizon=horizon, fees_bps=fees, slippage_bps=2, bars_shown=3)
    return Ppo(algo="ppo", reward=[Reward(fn="pnl_net")], env=env)


def scored(decide, market: Market, start, end, on: Ppo):
    """As a round scores a slot that trades: one paper account through the window, in blocks."""
    blocks = blocks_of(start, end, on.env.step, on.env.horizon)
    replay = sequential(decide, Stretch(market, "AAA", start, end), on, accounts=1)
    return block_scores([replay], blocks)


def always(share: float):
    return lambda cases: [share] * len(cases)


# -------------------------------------------------------------------------- blocks


def test_a_block_is_a_horizon_rounded_up_to_whole_steps():
    assert block_steps("1h", "4h") == 4
    assert block_steps("1h", "90m") == 2
    assert block_steps("4h", "1h") == 1  # never less than a step
    blocks = blocks_of(START, START + 30 * HOUR, "1h", "4h")
    assert len(blocks) == 7  # 30 steps hold 7 blocks of 4; the 2 left over go to the first two
    assert blocks[0] == (START, START + 5 * HOUR) and blocks[1] == (START + 5 * HOUR, START + 10 * HOUR)
    assert blocks[-1][1] == START + 30 * HOUR
    assert all(b - a >= 4 * HOUR for a, b in blocks)
    with pytest.raises(MarketError, match="no whole block of 4h"):
        blocks_of(START, START + 3 * HOUR, "1h", "4h")


def test_a_replayed_block_adds_its_step_rewards_and_a_single_states_block_takes_its_mean():
    # One paper account through the window, cut into blocks: a block's score is the step rewards
    # of the decisions made in it, every asset's together, and 0 once the account trades no more.
    blocks = blocks_of(START, START + 12 * HOUR, "1h", "4h")

    def replay(rewards):
        decisions = [Decision(stamp(START + n * HOUR), 0.0, 1.0, 1.0, reward) for n, reward in enumerate(rewards)]
        row = {"start": stamp(START), "end": stamp(START + 12 * HOUR), "reward": sum(rewards)}
        return Scores("sequential replay", [sum(rewards)], decisions, [row])

    one = replay([0.25, 0.25, 0.0, -0.5, 0.125, 0.125, 0.125, 0.125])  # its account ends after 8 steps
    two = replay([0.5] * 12)
    assert block_scores([one], blocks) == [0.0, 0.5, 0.0]
    assert block_scores([one, two], blocks) == [2.0, 2.5, 2.0]
    decisions = [
        Decision("2026-01-05T00:00:00Z", 0.0, "long", 1.0, 1.0),
        Decision("2026-01-05T03:00:00Z", 0.0, "long", 1.0, 0.0),
        Decision("2026-01-05T13:00:00Z", 0.0, "long", 1.0, 5.0),  # after the window: in no block
    ]
    assert block_scores([Scores("single states", [1.0, 0.0, 5.0], decisions)], blocks) == [0.5, None, None]
    with pytest.raises(MarketError, match="cannot be mixed"):
        block_scores([one, Scores("single states", [1.0], decisions[:1])], blocks)


def test_a_replay_that_is_not_one_account_through_the_window_is_refused():
    blocks = blocks_of(START, START + 12 * HOUR, "1h", "4h")

    def replay(hours, start=START, end=START + 12 * HOUR):
        decisions = [Decision(stamp(START + n * HOUR), 0.0, 1.0, 1.0, 0.1) for n in hours]
        row = {"start": stamp(start), "end": stamp(end), "reward": 0.1 * len(decisions)}
        return Scores("sequential replay", [row["reward"]], decisions, [row])

    with pytest.raises(MarketError, match="is one paper account from 2026-01-05T00:00:00Z to 2026-01-05T12:00:00Z"):
        block_scores([replay(range(8), end=START + 8 * HOUR)], blocks)
    with pytest.raises(MarketError, match="does not decide at the window's start"):
        block_scores([replay(range(1, 12))], blocks)
    with pytest.raises(MarketError, match="left a block without a decision and then decided again"):
        block_scores([replay([0, 1, 2, 3, 8, 9])], blocks)
    assert block_scores([replay(range(6))], blocks) == pytest.approx([0.4, 0.2, 0.0])  # it stopped in block 2


# ------------------------------------------------------------------------ verdicts


def test_every_look_is_at_five_hundredths_over_ten():
    assert level() == pytest.approx(0.995)
    assert level(5) == pytest.approx(0.99)


def test_a_candidate_identical_to_its_parent_is_never_better():
    parent = [0.01 * ((n * 3) % 7 - 3) for n in range(40)]
    verdict = compare(parent, list(parent), 0.0)
    assert verdict.verdict == "no_clear_difference"
    assert (verdict.mean, verdict.low, verdict.high) == (0.0, 0.0, 0.0)
    assert "not shown above 0" in verdict.why
    # Nor through a real replay: the same policy on both sides.
    market, on = wavy(), slot()
    end = OPEN + 120 * HOUR
    same = scored(always(0.5), market, OPEN, end, on)
    assert compare(same, scored(always(0.5), market, OPEN, end, on), 0.0).verdict == "no_clear_difference"


def test_a_planted_gain_is_found():
    parent = [0.01 * ((n * 3) % 7 - 3) for n in range(40)]
    candidate = [p + 0.004 + 0.001 * ((n * 5) % 3 - 1) for n, p in enumerate(parent)]
    verdict = compare(parent, candidate, 0.002)
    assert verdict.verdict == "better" and verdict.blocks == 40
    assert verdict.mean == pytest.approx(0.004, abs=1e-4) and verdict.low > 0
    # Through a replay: in a market that rises, holding long beats holding nothing.
    market, on = wavy(), slot()
    end = OPEN + 120 * HOUR
    flat, long = scored(always(0.0), market, OPEN, end, on), scored(always(1.0), market, OPEN, end, on)
    assert compare(flat, long, 0.001).verdict == "better"
    assert compare(long, flat, 0.001).verdict == "worse"


def test_a_candidate_that_only_trades_more_often_does_not_win():
    # The parent holds half the worth; the candidate holds the same on average, but moves
    # between a quarter and three quarters at every step, and pays for every move.
    market, on = wavy(), slot(fees=10.0)
    end = OPEN + 120 * HOUR
    parent = scored(always(0.5), market, OPEN, end, on)
    steps = {"n": 0}

    def busy(cases):  # asked once a step
        steps["n"] += 1
        return [0.25 if steps["n"] % 2 else 0.75] * len(cases)

    verdict = compare(parent, scored(busy, market, OPEN, end, on), 0.0)
    assert verdict.verdict != "better"
    assert verdict.mean < 0  # its fees cost it


def test_a_gain_below_the_smallest_asked_for_is_no_clear_difference():
    parent = [0.0] * 30
    candidate = [0.0005 + 0.0001 * (n % 3) for n in range(30)]
    verdict = compare(parent, candidate, 0.001)
    assert verdict.verdict == "no_clear_difference"
    assert verdict.low > 0 and "less than the smallest gain asked for, 0.001" in verdict.why


def test_a_comparison_on_other_blocks_or_too_few_is_not_comparable():
    assert compare([0.1, 0.2], [0.1], 0.0).verdict == "not_comparable"
    said = compare([0.1, None, 0.3], [0.1, 0.2, 0.3], 0.0)
    assert said.verdict == "not_comparable" and "one side only" in said.why
    assert compare([0.1, None], [0.2, None], 0.0).verdict == "not_comparable"  # one block to compare
    assert compare([0.1, math.nan], [0.2, 0.3], 0.0).verdict == "not_comparable"
    used = compare([0.1, 0.2, 0.3], [0.2, 0.3, 0.4], 0.0, look=None)
    assert used.verdict == "not_comparable" and "looks are used" in used.why
    # Blocks with no score on either side are left out, not refused.
    assert compare([0.0, None, 0.0, 0.0], [0.01, None, 0.01, 0.01], 0.005).blocks == 3


def test_the_same_scores_give_the_same_verdict():
    parent = [0.01 * ((n * 3) % 7 - 3) for n in range(25)]
    candidate = [p + 0.001 * ((n * 5) % 4 - 1) for n, p in enumerate(parent)]
    first, again = compare(parent, candidate, 0.0), compare(parent, candidate, 0.0)
    assert first == again
    assert first.low <= first.mean <= first.high


def test_the_interval_is_the_bootstraps_quantiles_at_the_looks_level():
    # Differences of 0 and 1, half each: a resampled mean of 40 is binomial(40, 1/2) / 40. At
    # 99.5% the interval is about 0.5 +- 2.81 * 0.079 (0.28 to 0.72), and narrows with more looks spent elsewhere.
    parent = [0.0] * 40
    candidate = [float(n % 2) for n in range(40)]
    verdict = compare(parent, candidate, 0.0)
    assert verdict.mean == 0.5
    assert 0.25 <= verdict.low <= 0.31 and 0.69 <= verdict.high <= 0.75
    wider = compare(parent, candidate, 0.0, looks=1)  # 95%: about 0.5 +- 1.96 * 0.079
    assert verdict.low < wider.low and wider.high < verdict.high


# ------------------------------------------------------------------- what can be proved


def test_what_a_window_can_prove_follows_rule_seven():
    # (z(1 - 0.0025) + z(0.8)) * spread / sqrt(blocks) = (2.807 + 0.842) * 1 / 10
    assert provable(1.0, 100) == pytest.approx(0.3649, abs=1e-4)
    assert provable(2.0, 25) == pytest.approx(2 * 0.3649 * 2, abs=1e-3)
    assert provable(1.0, 1) == math.inf
    assert provable(1.0, 100, looks=1) < provable(1.0, 100)


def test_how_two_versions_would_spread_is_read_from_the_market_alone():
    assert trading_spread([1.0, 2.0, 3.0]) == pytest.approx(math.sqrt(0.08) * 1.0)
    assert trading_spread([1.0, None, 3.0], disagreement=0.25) == pytest.approx(0.5 * math.sqrt(2.0))
    assert trading_spread([1.0]) == math.inf
    # Two blocks of two episodes whose answers' rewards range by 1: sqrt(0.08 * 2 / 4) = 0.2
    assert answers_spread([[1.0, 1.0], [1.0, 1.0]]) == pytest.approx(0.2)
    assert answers_spread([[1.0, 1.0], []]) == math.inf  # one block with episodes


def test_a_window_is_judged_by_a_full_long_scored_as_the_gate_scores():
    from milli_agents.config import Gate
    from milli_agents.rounds import can_prove

    market, on = wavy(), slot()
    window = (OPEN, OPEN + 168 * HOUR)
    could, blocks = can_prove(market, "AAA", on, window, Gate(), "trader")
    long = scored(always(1.0), market, *window, on)
    assert blocks == len(long) == 42
    assert could == pytest.approx(provable(trading_spread(long), 42))


# ----------------------------------------------------------------------- looks


def test_rounds_run_at_once_lose_no_look(tmp_path):
    # Four processes take 25 looks each from one file, as rounds of four slots run at once would.
    import subprocess
    import sys

    take = (
        "import sys; from milli_agents.gate import Looks; looks = Looks(sys.argv[1], 1000)\n"
        "for _ in range(25): looks.take('trader', 'base', 'a', 'b')"
    )
    running = [subprocess.Popen([sys.executable, "-c", take, str(tmp_path / "looks.json")]) for _ in range(4)]
    assert [p.wait(120) for p in running] == [0, 0, 0, 0]
    assert Looks(tmp_path / "looks.json", 1000).used("trader", "base", "a", "b") == 100
    assert sorted(p.name for p in tmp_path.iterdir()) == ["looks.json"]  # no lock or half-written file left


def test_looks_are_read_only_under_the_lock(tmp_path):
    # Windows refuses to replace a file another process is reading: a read waits for the lock.
    import threading
    import time

    from milli_agents.gate import _locked

    looks = Looks(tmp_path / "looks.json")
    looks.take("trader", "base", "a", "b")
    seen = []
    with _locked(tmp_path / "looks.json.lock"):
        reader = threading.Thread(target=lambda: seen.append(looks.used("trader", "base", "a", "b")))
        reader.start()
        time.sleep(0.3)
        assert reader.is_alive() and seen == []
    reader.join(10)
    assert seen == [1]


def test_a_lock_left_by_a_process_that_died_is_taken_after_a_while(tmp_path):
    import os
    import time

    lock = tmp_path / "looks.json.lock"
    lock.write_text("12345")
    os.utime(lock, (time.time() - 600, time.time() - 600))
    assert Looks(tmp_path / "looks.json").take("trader", "base", "a", "b") == 1
    assert not lock.exists()


def test_a_window_has_ten_looks_and_a_new_window_starts_a_new_count(tmp_path):
    looks = Looks(tmp_path / "looks.json")
    window = ("trader", "base:abc", "2026-01-19T00:00:00Z", "2026-01-24T00:00:00Z")
    assert [looks.take(*window) for _ in range(10)] == list(range(1, 11))
    assert looks.take(*window) is None  # an eleventh is refused
    assert Looks(tmp_path / "looks.json").used(*window) == 10  # kept in the file
    later = ("trader", "base:abc", "2026-01-24T00:00:00Z", "2026-01-29T00:00:00Z")
    assert looks.take(*later) == 1
    assert looks.take("trader", "base:other", *window[2:]) == 1  # another lineage
    data = json.loads((tmp_path / "looks.json").read_text(encoding="utf-8"))
    assert data["format"] == "milli-agents looks, version 1"
    (tmp_path / "other.json").write_text('{"format": "something else", "used": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="is not a file of looks"):
        Looks(tmp_path / "other.json").used(*window)
