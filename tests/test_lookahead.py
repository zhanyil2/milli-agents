"""No look-ahead, on every data source: nothing known after a moment changes what is shown at it.

For each adapter the test makes the source's own records (a file's rows, an API's answer,
an exchange's candles, the made-up generator's draws), works out by itself when each became
known, and changes every one that became known after a moment. Then the state at the moment,
the environment's observations up to it and the episodes made up to it must stay the same,
byte for byte. Each case also checks that the change reached the market, so a case that
changed nothing cannot pass.

The test decides what is known from the record as the source wrote it, not from the time a
source stamped on it. A source that stamped a bar by its opening time would show that bar
before its close, the test would change it, and the state would differ.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import test_sources_exchanges as exchanges

from milli_agents.config import Env, parse_config, seconds
from milli_agents.journal import canon, stamp, utc
from milli_agents.market import Market
from milli_agents.sources import ADAPTERS, open_sources, synthetic
from milli_rl.env import ReplayEnv
from milli_rl.episodes import build

pytestmark = pytest.mark.portability

HOUR = timedelta(hours=1)
MICRO = timedelta(microseconds=1)
T0 = utc("2026-01-05T00:00:00Z")
SETTINGS = Env(step="1h", horizon="6h", bars_shown=48, items_shown=48)
ACTIONS = (1.0, 0.5, -1.0, 0.0, -0.25, 0.75)


def changed(value: float) -> float:
    return value * 1.5 + 7  # keeps a bar's high above its low


def system(data: dict, folder: Path | None = None):
    return parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}, folder=folder)


@dataclass
class Case:
    pull: Callable[
        [Path, pytest.MonkeyPatch, datetime | None], Market
    ]  # a market where every record known after the moment is changed
    start: datetime  # where the environment and the episodes start
    moments: list[datetime]


# ---------------------------------------------------------------- made-up data

REAL_DRAW = synthetic._draw
MADE_UP = {"adapter": "synthetic", "seed": 11, "bars": 60, "assets": {"AAA": 100.0, "BBB": 7.5}, "notes": {}}


def made_up(folder: Path, monkeypatch: pytest.MonkeyPatch, after: datetime | None) -> Market:
    settings = system({"prices": MADE_UP}).data["prices"]
    bar = timedelta(seconds=seconds(settings.bar))
    every = seconds(settings.notes.every) // seconds(settings.bar)

    def known(n: int, kind: str) -> datetime:
        if kind == "says":  # which way note n says the price goes: known when it is published
            return T0 + n * every * bar
        if kind == "right":  # whether note n comes true: known when the first bar it pushes closes
            return T0 + (n * every + 1) * bar
        return T0 + (n + 1) * bar  # a move, high, low or volume of bar n: known when it closes

    def draw(seed, asset, n, kind):
        if after is not None and known(n, kind) > after:
            return REAL_DRAW(seed + 1000, asset, n, kind)
        return REAL_DRAW(seed, asset, n, kind)

    monkeypatch.setattr(synthetic, "_draw", draw)
    return Market.pull(open_sources(system({"prices": MADE_UP})))


# ---------------------------------------------------------------- files


def hourly(n: int, change: bool) -> list[float]:
    """Open, high, low, close and volume of the n-th made-up bar, changed or not."""
    o, c = 100.0 + n, 100.5 + n % 4
    values = [o, max(o, c) + 1, min(o, c) - 1, c, 10.0 + n]
    return [changed(v) for v in values] if change else values


def news(after: datetime | None, delay: timedelta, assets: tuple[str, ...]) -> list[dict]:
    """An item every 50 minutes, about each asset in turn and about none; known at its time plus `delay`."""
    rows = []
    for k in range(40):
        published = T0 + k * timedelta(minutes=50)
        change = after is not None and published + delay > after
        about = (*assets, "")[k % (len(assets) + 1)]
        row = {"id": f"n{k}", "time": stamp(published), "source": "wire", "asset": about}
        row["title"] = f"{'changed ' if change else ''}item {k}"
        row["text"] = f"{'changed ' if change else ''}what item {k} said"
        rows.append(row)
    return rows


def files(folder: Path, monkeypatch: pytest.MonkeyPatch, after: datetime | None) -> Market:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["time,open,high,low,close,volume"]
    for n in range(40):  # stamped by their open, an hour long, and known to you 15 minutes after they close
        change = after is not None and T0 + (n + 1) * HOUR + timedelta(minutes=15) > after
        lines.append(",".join([stamp(T0 + n * HOUR), *(repr(v) for v in hourly(n, change))]))
    (folder / "aaa.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, delay in [("bbb", 30), ("ccc", 20)]:
        rows = []
        for n in range(40):  # stamped by their close, and known to you `delay` minutes later
            change = after is not None and T0 + (n + 1) * HOUR + timedelta(minutes=delay) > after
            o, h, low, c, v = hourly(n + delay, change)
            rows.append({"time": stamp(T0 + (n + 1) * HOUR), "open": o, "high": h, "low": low, "close": c, "volume": v})
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    items = news(after, timedelta(minutes=5), ("AAA", "BBB", "CCC"))
    (folder / "news.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items), encoding="utf-8")
    data = {
        "aaa": {"adapter": "file", "path": "aaa.csv", "asset": "AAA", "time_is": "open", "bar": "1h", "delay": "15m"},
        "bbb": {
            "adapter": "file",
            "path": "bbb.jsonl",
            "asset": "BBB",
            "time_is": "close",
            "bar": "1h",
            "delay": "30m",
        },
        # Bars that do not say when they opened: shown, but no order fills on them.
        "ccc": {"adapter": "file", "path": "ccc.jsonl", "asset": "CCC", "time_is": "close", "delay": "20m"},
        "news": {"adapter": "file", "path": "news.jsonl", "holds": "items", "delay": "5m"},
    }
    return Market.pull(open_sources(system(data, folder), folder))


# ---------------------------------------------------------------- your own API


def api(folder: Path, monkeypatch: pytest.MonkeyPatch, after: datetime | None) -> Market:
    bars = []
    for n in range(40):  # stamped by their open, an hour long, known 10 minutes after they close
        change = after is not None and T0 + (n + 1) * HOUR + timedelta(minutes=10) > after
        o, h, low, c, v = hourly(n, change)
        bars.append({"time": stamp(T0 + n * HOUR), "open": o, "high": h, "low": low, "close": c, "volume": v})
    answers = {"/v1/bars": bars, "/v1/news": {"items": news(after, timedelta(minutes=2), ("AAA",))}}

    def fetch(url: str, headers: dict[str, str]) -> bytes:
        return json.dumps(answers[urlsplit(url).path]).encode()

    data = {
        "bars": {
            "adapter": "api",
            "url": "https://data.example.com/v1/bars",
            "asset": "AAA",
            "time_is": "open",
            "bar": "1h",
            "delay": "10m",
        },
        "news": {
            "adapter": "api",
            "url": "https://data.example.com/v1/news",
            "holds": "items",
            "records": "items",
            "delay": "2m",
        },
    }
    sources = open_sources(system(data), fetch=fetch, now=lambda: utc("2026-02-01T00:00:00Z"))
    return Market.pull(sources, T0, T0 + 3 * 24 * HOUR)


# ---------------------------------------------------------------- named exchanges

REAL_CANDLE = exchanges.candle
SINCE = exchanges.NOW - 40 * HOUR


def exchange(name: str):
    def pull(folder: Path, monkeypatch: pytest.MonkeyPatch, after: datetime | None) -> Market:
        def candle(opens: datetime, now: datetime = exchanges.NOW):
            values = REAL_CANDLE(opens, now)
            if after is not None and opens + exchanges.BAR > after:  # a candle is known when it closes
                return tuple(changed(v) for v in values)
            return values

        monkeypatch.setattr(exchanges, "candle", candle)
        source, _, _ = exchanges.exchange(name)
        return Market(source.bars(SINCE, exchanges.NOW))

    return pull


def around(moment: datetime) -> list[datetime]:
    return [moment - MICRO, moment, moment + MICRO]


DAY = utc("2026-01-10T00:00:00Z")


def h(hours: int, minutes: int = 0) -> datetime:
    return T0 + timedelta(hours=hours, minutes=minutes)


# The moments fall on, just before and just after the times that records become known, and
# within a delay: a bar's close and its close plus the delay, an item's publication and its
# publication plus the delay. For the made-up notes, one is published every 6 hours.
CASES = {
    "synthetic": Case(made_up, h(2), [*around(h(13)), h(18), h(23, 30), *around(h(24)), h(30, 20)]),
    "file": Case(files, h(2), [*around(h(10, 15)), h(10, 2), h(10, 5), *around(h(11, 20)), *around(h(12, 30)), h(20)]),
    "api": Case(api, h(2), [*around(h(10, 10)), h(10, 1), *around(h(10, 2)), h(25, 3)]),
    **{
        name: Case(exchange(name), SINCE + 2 * HOUR, [*around(DAY + 2 * HOUR), DAY - timedelta(hours=3, minutes=20)])
        for name in exchanges.FAKES
    },
}


def test_every_adapter_has_a_look_ahead_case():
    assert set(CASES) == set(ADAPTERS)


POSITIONS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def observations(market: Market, asset: str, start: datetime, until: datetime) -> list[str]:
    """What the environment gives up to `until` under the same fixed actions: each step's
    observation, reward, ends and info, and the orders it placed by then. An order is sized
    from what was known when it was placed; its size shows in a step only once it has filled."""
    env = ReplayEnv(market, asset, start, until + 6 * HOUR, SETTINGS)
    seen = [canon(env.reset())]
    n = 0
    while True:
        step = env.step(ACTIONS[n % len(ACTIONS)])
        n += 1
        if utc(step[4]["at"]) > until:
            break
        seen.append(canon(step))
        if step[2] or step[3]:
            break
    return seen + [canon([stamp(order.at), order.quantity]) for order in env.broker.orders if order.at <= until]


def fills(market: Market, asset: str) -> bool:
    """Whether orders fill on the bars of `asset`: whether they say when they opened."""
    return market.view(datetime.max.replace(tzinfo=UTC)).bars(asset)[0].start is not None


@pytest.mark.parametrize("adapter", sorted(CASES))
def test_nothing_known_after_a_moment_changes_what_is_shown_at_it(adapter, tmp_path, monkeypatch):
    case = CASES[adapter]
    plain = case.pull(tmp_path / "plain", monkeypatch, None)
    assert plain.assets
    tradable = [asset for asset in plain.assets if fills(plain, asset)]
    assert tradable == [asset for asset in plain.assets if asset != "CCC"]
    for n, moment in enumerate(case.moments):
        other = case.pull(tmp_path / str(n), monkeypatch, moment)
        assert other.digest() != plain.digest(), "the case changed nothing"
        for asset in plain.assets:
            assert canon(other.view(moment).state(asset, bars=48, items=48)) == canon(
                plain.view(moment).state(asset, bars=48, items=48)
            ), (adapter, stamp(moment), asset)
            later = moment + 6 * HOUR
            assert canon(other.view(later).state(asset)) != canon(plain.view(later).state(asset)), (
                "nothing later changed"
            )
            if asset not in tradable:
                continue
            assert observations(other, asset, case.start, moment) == observations(plain, asset, case.start, moment)
            mine, theirs = (build(m, asset, case.start, moment + MICRO, SETTINGS, POSITIONS) for m in (plain, other))
            assert [canon((row.at.isoformat(), row.position, row.state)) for row in theirs.rows] == [
                canon((row.at.isoformat(), row.position, row.state)) for row in mine.rows
            ]
            assert [row.later for row in theirs.rows] != [row.later for row in mine.rows], (
                "the later prices did not change"
            )
