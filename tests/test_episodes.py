"""One-decision episodes: the state known at a moment, and later prices only rewards read."""

from __future__ import annotations

import json
from collections import Counter
from importlib import resources

import pytest
from hand_market import market, t

from milli_agents.config import Env, load_config
from milli_agents.journal import canon, digest_of
from milli_agents.market import Market, MarketError
from milli_agents.sources import open_sources
from milli_rl.episodes import FORMAT, build

pytestmark = pytest.mark.portability

TWO_HOURS = Env(step="1h", horizon="2h")


def test_episodes_match_a_hand_worked_case():
    made = build(market(), "BTC", t("09:00"), t("14:00"), TWO_HOURS)
    first, second = made.rows
    # At 10:00 only A is known. An order then fills at B, which opened at 10:00 and closed
    # at 110 at 11:00. Two hours on, at 12:00, an order fills at D: 120 at 13:00. The closes
    # known in between are B's, C's and D's.
    assert first.as_data() == {
        "id": "BTC@2026-03-02T10:00:00Z",
        "at": "2026-03-02T10:00:00Z",
        "asset": "BTC",
        "position": 0.0,
        "state": market().view(t("10:00")).state("BTC"),
        "later": {
            "entry": {"at": "2026-03-02T11:00:00Z", "close": 110.0},
            "exit": {"at": "2026-03-02T13:00:00Z", "close": 120.0},
            "closes": [
                ["2026-03-02T11:00:00Z", 110.0],
                ["2026-03-02T12:00:00Z", 105.0],
                ["2026-03-02T13:00:00Z", 120.0],
            ],
        },
    }
    assert [bar["close"] for bar in first.state["bars"]] == [100.0] and first.state["items"] == []
    assert second.later["entry"] == {"at": "2026-03-02T12:00:00Z", "close": 105.0}
    assert second.later["exit"] == {"at": "2026-03-02T14:00:00Z", "close": 90.0}
    # At 09:00 nothing is known. At 12:00 and 13:00 a horizon later is 14:00 and 15:00, and
    # no bar opened then: the data ends first.
    assert [(moment, why[:16]) for moment, why in made.left_out] == [
        (t("09:00"), "no price is know"),
        (t("12:00"), "the data ends be"),
        (t("13:00"), "the data ends be"),
    ]


def test_an_episode_s_state_is_what_was_known_then_and_its_later_prices_are_not():
    made = build(market(), "BTC", t("10:00"), t("12:00"), TWO_HOURS)
    for row in made.rows:
        assert row.state == market().view(row.at).state("BTC", bars=24, items=10)
        assert all(at > row.state["at"] for at, _ in row.later["closes"])  # stamps written one way order as times
        assert row.later["entry"]["at"] > row.state["at"]


def test_positions_are_drawn_the_same_way_on_every_system():
    sample = sample_market()
    shares = (-1.0, -0.5, 0.0, 0.5, 1.0)
    made = build(sample, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", positions=shares, seed=3)
    drawn = [row.position for row in made.rows]
    assert set(Counter(drawn)) == set(shares) and min(Counter(drawn).values()) > 30
    again = build(sample, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", positions=shares, seed=3)
    other = build(sample, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", positions=shares, seed=4)
    assert [row.position for row in again.rows] == drawn != [row.position for row in other.rows]


def test_episodes_are_written_one_way_with_a_line_that_says_how_they_were_made(tmp_path):
    made = build(market(), "BTC", t("09:00"), t("14:00"), TWO_HOURS, positions=(0.0, 1.0), seed=2)
    digest = made.write(tmp_path / "episodes.jsonl")
    text = (tmp_path / "episodes.jsonl").read_bytes().decode("ascii")
    assert digest == digest_of(text) and text == made.lines() and "\r" not in text
    header, *rows = [json.loads(line) for line in text.splitlines()]
    assert header == {
        "format": FORMAT,
        "asset": "BTC",
        "start": "2026-03-02T09:00:00Z",
        "end": "2026-03-02T14:00:00Z",
        "settings": {
            "fees_bps": 5.0,
            "slippage_bps": 2.0,
            "horizon": "2h",
            "step": "1h",
            "cash": 10_000.0,
            "bars_shown": 24,
            "items_shown": 10,
        },
        "positions": [0.0, 1.0],
        "seed": 2,
        "market": market().digest(),
        "episodes": 2,
    }
    assert [row["id"] for row in rows] == ["BTC@2026-03-02T10:00:00Z", "BTC@2026-03-02T11:00:00Z"]
    assert all(canon(row) == line for row, line in zip(rows, text.splitlines()[1:], strict=True))


SAMPLE_EPISODES = "sha256:9aa64665eab1666243743b59df352ae6d44dd2df2b3fbc5ed8f275685afe92e6"


def sample_market() -> Market:
    return Market.pull(open_sources(load_config(resources.files("milli_agents") / "templates" / "milli-agents.yaml")))


def test_the_sample_s_episodes_are_the_same_on_every_system():
    made = build(sample_market(), "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", positions=(-1.0, 0.0, 1.0))
    assert len(made.rows) == 14 * 24 and made.left_out == []
    assert digest_of(made.lines()) == SAMPLE_EPISODES


@pytest.mark.parametrize(
    "start, end, asset, settings, says",
    [
        ("12:00", "12:00", "BTC", {}, "the episodes end at 2026-03-02T12:00:00Z, no later than they start"),
        ("10:00", "12:00", "ETH", {}, "there are no prices of ETH in the market"),
        ("10:00", "12:00", "BTC", {"positions": ()}, "positions must name at least one position"),
        ("10:00", "12:00", "BTC", {"positions": (2.0,)}, "a position is a share of the account, from -1 to 1: not 2.0"),
        ("10:00", "12:00", "BTC", {"positions": (True,)}, "a position must be a number, not true or false"),
        ("10:00", "12:00", "BTC", {"seed": -1}, "the seed must be a whole number of 0 or more, not -1"),
    ],
)
def test_episodes_that_cannot_be_made_are_refused(start, end, asset, settings, says):
    with pytest.raises(MarketError) as error:
        build(market(), asset, t(start), t(end), TWO_HOURS, **settings)
    assert str(error.value) == says
