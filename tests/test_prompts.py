"""The prompt a language-model slot is asked with: built from a state and the share held only."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest
from hand_market import ITEMS, bars, market, t

from milli_agents.market import Market
from milli_rl.prompts import age_text, default_prompt, held, position_text

pytestmark = pytest.mark.portability

ANSWERS = ["long", "flat", "short"]


def test_the_default_prompt_matches_a_hand_worked_case():
    # At 12:00 on Monday 2 March, B (known 11:00) and C (known 12:00) are the last two bars of
    # BTC, and n1 (about BTC, 10:30) and n2 (about no one asset, 11:15) the last two items;
    # n3 is about ETH.
    state = market().view(t("12:00")).state("BTC", bars=2, items=2)
    assert default_prompt(state, 0.5, ANSWERS) == [
        {"role": "system", "content": "You are a trading agent. Reply with exactly one word: long, flat or short."},
        {
            "role": "user",
            "content": "asset: BTC\n"
            "time: Monday 12:00\n"
            "position: 0.50\n"
            "bars:\n"
            "1h ago close 110.0\n"
            "0m ago close 105.0\n"
            "news:\n"
            "90m ago wire: BTC up\n"
            "45m ago wire: Markets quiet",
        },
    ]


def test_the_system_line_lists_the_answers_or_asks_for_a_decision():
    state = market().view(t("12:00")).state("BTC")
    assert default_prompt(state, 0.0, ["up", "down"])[0]["content"].endswith("one word: up or down.")
    assert default_prompt(state, 0.0, ["yes"])[0]["content"].endswith("one word: yes.")
    assert default_prompt(state, 0.0, None)[0]["content"] == "You are a trading agent. Reply with your decision."


def test_a_prompt_writes_no_date_so_the_same_week_day_and_hour_read_the_same():
    """A model that can read the date can fit two stretches of history two ways. A week later,
    the same bars and items give the same prompt; a day later, only the day of the week differs."""
    week, day = timedelta(days=7), timedelta(days=1)

    def moved(by):
        moved_bars = [replace(bar, at=bar.at + by, start=bar.start + by) for bar in bars()]
        moved_items = [replace(item, at=item.at + by) for item in ITEMS]
        return Market(moved_bars, moved_items).view(t("12:00") + by).state("BTC")

    here = default_prompt(market().view(t("12:00")).state("BTC"), 1.0, ANSWERS)
    assert default_prompt(moved(week), 1.0, ANSWERS) == here
    later = default_prompt(moved(day), 1.0, ANSWERS)[1]["content"]
    assert later == here[1]["content"].replace("Monday", "Tuesday") and "2026" not in later


def test_ages_and_positions_are_written_one_way():
    now = "2026-03-02T12:00:00Z"
    assert [age_text(at, now) for at in ("2026-03-02T12:00:00Z", "2026-03-01T12:00:00Z")] == ["0m", "1d"]
    assert [age_text(at, now) for at in ("2026-03-02T09:00:00Z", "2026-03-02T11:15:00Z")] == ["3h", "45m"]
    assert age_text("2026-03-02T11:59:30Z", now) == "30s"
    assert [position_text(p) for p in (1.0, -0.0, -0.001, 0.999, -0.5, None)] == [
        "1.00",
        "0.00",
        "0.00",
        "1.00",
        "-0.50",
        "none",
    ]


def test_what_a_meaning_holds():
    assert held("keep", 0.25) == 0.25 and held(-1.0, 0.25) == -1.0 and held(None, 0.25) is None
    assert held(0, 0.25) == 0.0 and isinstance(held(0, 0.25), float)
