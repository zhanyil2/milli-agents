"""The made-up market the trainers' tests learn on holds the signal it is said to hold, and the
noise holds none: a policy that reads the note earns about 200 basis points a decision where
the notes are right, loses that where they are wrong, and earns nothing where they are noise."""

from __future__ import annotations

import pytest
from planted import POSITIONS, market, notes, round_of, slot

from milli_rl.scoring import paired, sequential, single

pytestmark = pytest.mark.portability


def reading(made, way: int):
    """A policy that holds the side the note says (`way` 1) or the other side (`way` -1)."""
    said = notes(made)
    names = {1: "long", -1: "short"}

    def decide(cases):
        return [names[way * said[state["at"]]] for state, _ in cases]

    return decide


def flat(cases):
    return ["flat"] * len(cases)


@pytest.mark.parametrize(
    "right, way, low, high", [(1.0, 1, 0.017, 0.022), (0.0, -1, 0.017, 0.022), (0.5, 1, -0.004, 0.004)]
)
def test_reading_the_note_earns_what_the_market_plants(right, way, low, high):
    made = market(3, right)
    train, check, score, stretch = round_of(made, 3)
    trader = slot()
    assert len(train) > 250 and len(check) > 50 and len(score) > 100
    assert {row.position for row in train} == set(POSITIONS)
    # Every decision is at a note, and a note is all a state shows besides the last bar.
    assert all(len(row.state["items"]) == 1 and row.state["items"][0]["at"] == row.state["at"] for row in train)
    assert low < single(reading(made, way), score, trader).mean < high
    replay = sequential(reading(made, way), stretch, trader, accounts=20)
    never = sequential(flat, stretch, trader, accounts=20)
    assert never.units == [0.0] * 20
    gain = paired(never.units, replay.units)
    if right == 0.5:
        assert gain.low < 0 < gain.high or gain.high < 0  # nothing to earn: at best no clear difference
    else:
        assert gain.low > 0.08  # each account of about six decisions earns more than 8% of its cash


def test_the_wrong_side_of_a_planted_signal_loses():
    made = market(3, 1.0)
    *_, score, _ = round_of(made, 3)
    assert single(reading(made, -1), score, slot()).mean < -0.019
