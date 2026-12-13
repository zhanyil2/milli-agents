"""A made-up market with a planted signal, for the trainers' tests: the package's own synthetic
source, with notes.

Every three hours a note says the price looks up or down over the next three hours, and the
price is then pushed that way (`right` 1), the other way (`right` 0, a changed signal) or
either way at random (`right` 0.5, noise) by 300 basis points over the three bars, on top of
a chance move of up to 20 basis points a bar. A decision is made at each note, sees the note
and the last bar, fills at the close of the bar the note opens (whose push is in that price
already) and holds over the next two bars: following the note earns about 200 basis points,
against 14 for a change from long to short and back.
"""

from __future__ import annotations

from datetime import timedelta

from milli_agents.config import AllAnswers, Env, Reward, parse_config
from milli_agents.journal import stamp
from milli_agents.market import Market
from milli_agents.sources import open_sources
from milli_rl.episodes import build
from milli_rl.scoring import Stretch, slices

ASSET = "AAA"
THREE_HOURS = timedelta(hours=3)
ENV = Env(step="3h", horizon="3h", bars_shown=1, items_shown=1)
TRADER = {"answers": ["long", "flat", "short"], "reward": [Reward(fn="pnl_net")], "env": ENV}
POSITIONS = (-1.0, 0.0, 1.0)


def slot(**params) -> AllAnswers:
    return AllAnswers(algo="all_answers", params=params, **TRADER)


def market(seed: int, right: float, start: str = "2026-01-05T00:00:00Z", bars: int = 1500) -> Market:
    data = {
        "adapter": "synthetic",
        "seed": seed,
        "start": start,
        "bars": bars,
        "assets": {ASSET: 100.0},
        "swing_bps": 20,
        "notes": {"every": "3h", "lasts": "3h", "move_bps": 300, "right": right},
    }
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": {"market": data}})
    source = open_sources(config)["market"]
    return Market(source.bars(), source.items())


def round_of(made: Market, seed: int, validation: float = 0.15, scoring: float = 0.25):
    """The made-up market cut into a round's parts: training, validation and scoring
    episodes, and the scoring stretch for a sequential replay. The first note has no price
    known before it, so the round starts at the second; it ends a horizon and a bar before the
    data does, so that every episode's later prices are there."""
    bars = made.view(made.last(ASSET)).bars(ASSET)
    first = bars[0].start + THREE_HOURS
    last = made.last(ASSET) - THREE_HOURS - timedelta(hours=1)
    (a, b), (c, d), (e, f) = slices(first, last, ENV.step, ENV.horizon, validation, scoring)

    def rows(start, end):
        return build(made, ASSET, start, end, ENV, POSITIONS, seed, rewards=TRADER["reward"]).rows

    return rows(a, b), rows(c, d), rows(e, f), Stretch(made, ASSET, e, f)


def notes(made: Market) -> dict[str, int]:
    """Which way each note says the price will go, 1 up and -1 down, by the moment it is known."""
    found = {}
    for item in made.view(made.last(ASSET)).items(ASSET):
        found[stamp(item.at)] = 1 if item.title.endswith(" up") else -1
    return found


def following(decisions, said: dict[str, int], way: int = 1) -> float:
    """The share of decisions that hold the side their moment's note says (`way` 1), or the
    other side (`way` -1)."""
    return sum(1 for d in decisions if d.holds is not None and d.holds == way * said[d.at]) / len(decisions)
