"""The numbers a policy is shown for one decision."""

from __future__ import annotations

import pytest
from hand_market import market, t

from milli_rl.features import VERSION, size, vector

pytestmark = pytest.mark.portability


def test_the_moves_of_the_latest_closes_then_the_position():
    state = market().view(t("13:30")).state("BTC", bars=3)  # closes 110, 105, 120
    assert vector(state, 0.5, 3) == [105.0 / 110.0 - 1.0, 120.0 / 105.0 - 1.0, 0.5]
    assert len(vector(state, 0.5, 3)) == size(3) == 3


def test_fewer_bars_than_shown_are_padded_at_the_front_and_none_held_is_zero():
    state = market().view(t("11:00")).state("BTC", bars=4)  # closes 100, 110
    assert vector(state, None, 4) == [0.0, 0.0, 110.0 / 100.0 - 1.0, 0.0]
    assert vector(market().view(t("09:00")).state("BTC"), -1.0, 2) == [0.0, -1.0]


def test_only_the_latest_bars_count_and_one_bar_shows_the_position_alone():
    state = market().view(t("14:00")).state("BTC", bars=5)
    assert vector(state, 0.0, 2) == [90.0 / 120.0 - 1.0, 0.0]
    assert vector(state, 0.25, 1) == [0.25]
    with pytest.raises(ValueError, match="at least one bar"):
        size(0)


def test_a_position_past_ten_either_way_is_shown_as_ten_and_the_definition_has_a_version():
    state = market().view(t("09:00")).state("BTC")
    assert vector(state, 1e9, 1) == [10.0]
    assert vector(state, -250.0, 1) == [-10.0]
    assert vector(state, 9.5, 1) == [9.5]
    assert VERSION == 1
