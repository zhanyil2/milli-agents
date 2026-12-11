"""Makes the sample day that the package bundles: one recorded day of three agents on two
made-up price paths. Nothing in it is market data.

Every number comes from whole-number arithmetic, so the files are the same bytes on every
system, and a test holds the bundled copies to what this module makes.

    python tests/sample_day_maker.py     rewrites src/milli_agents/templates/sample_day/
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from milli_agents.journal import decision_id, stamp

FOLDER = Path(__file__).resolve().parent.parent / "src" / "milli_agents" / "templates" / "sample_day"
START = datetime(2026, 1, 5, tzinfo=UTC)
BARS = 31  # one an hour, from 00:00 on the day to 06:00 on the next
OPEN_CENTS = {"BTC-USD": 9_500_000, "ETH-USD": 320_000}
UNIT_THOUSANDTHS = {"BTC-USD": 10, "ETH-USD": 100}  # one unit of position: 0.010 BTC, 0.100 ETH
JUMP_BPS = {("ETH-USD", 14): 500}  # planted: the bar that closes at 14:00 jumps 5%
FLAGGED = {("BTC-USD", 8), ("ETH-USD", 12), ("BTC-USD", 18)}  # where the news agent says "an event"
ITEMS = [  # id, hour, minute, source, asset
    ("n-001", 3, 10, "blog", "BTC-USD"),
    ("n-002", 9, 30, "exchange_notice", "BTC-USD"),
    ("n-003", 21, 5, "exchange_notice", "ETH-USD"),
]
VERSION = "sample-1"
DAY_YAML = """\
# One recorded day of a sample system: what three agents decided, hour by hour, on two
# made-up price paths, and what became known afterwards. No market data is bundled.
#   milli-agents replay              replays this day and prints the journal's digest
start: "2026-01-05T00:00:00Z"
end: "2026-01-06T06:00:00Z"          # six hours past the day, so its last outcomes can be known
step: 1h                             # how often the replay looks at the clock

returns:                             # the market's move from each decision to a horizon
  - {horizon: 4h, agents: [sentiment, news]}
  - {horizon: 24h, agents: [trader]}

events:                              # what counts as a confirmed event: the user's own rule
  - name: confirmed
    horizon: 4h
    sources: [exchange_notice]       # a later item from a named source,
    move: 0.03                       # or a price move of 3% or more
    agents: [news]
"""


def _at(hour: int, minute: int = 0, second: int = 0, micro: int = 0) -> datetime:
    return START + timedelta(hours=hour, minutes=minute, seconds=second, microseconds=micro)


def _dollars(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _paths() -> dict[str, list[int]]:
    """Each asset's closing price in cents, bar by bar: a small walk, and one planted jump."""
    state = 20260105
    paths: dict[str, list[int]] = {}
    for asset, cents in OPEN_CENTS.items():
        path = [cents]
        for bar in range(1, BARS):
            state = (state * 1103515245 + 12345) % 2**31
            bps = JUMP_BPS.get((asset, bar), (state >> 8) % 81 - 40)
            path.append(path[-1] * (10_000 + bps) // 10_000)
        paths[asset] = path
    return paths


def _mood(change_bps: int, band: int) -> str:
    return "positive" if change_bps > band else "negative" if change_bps < -band else "neutral"


def _lines(records: list[dict]) -> str:
    return "".join(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records)


def files() -> dict[str, str]:
    """The sample day's files: name to text."""
    paths = _paths()
    decisions: list[dict] = []
    fills: list[dict] = []
    labels: list[dict] = []
    position = dict.fromkeys(paths, 0)
    for hour in range(0, 24, 2):
        for asset, path in paths.items():
            last = _dollars(path[hour])
            known = [
                name for name, h, m, _, about in ITEMS if about == asset and _at(hour - 4) < _at(h, m) <= _at(hour)
            ]
            decisions.append(
                {
                    "at": stamp(_at(hour)),
                    "agent": "news",
                    "asset": asset,
                    "version": VERSION,
                    "answer": {"event": (asset, hour) in FLAGGED},
                    "seen": {"last": last, "items": known},
                }
            )
            if hour % 4:
                continue
            change = 0 if hour == 0 else (path[hour] - path[hour - 1]) * 10_000 // path[hour - 1]
            mood = _mood(change, band=10)
            decisions.append(
                {
                    "at": stamp(_at(hour)),
                    "agent": "sentiment",
                    "asset": asset,
                    "version": VERSION,
                    "answer": mood,
                    "seen": {"last": last, "change_bps": change},
                }
            )
            target = {"positive": 1, "neutral": 0, "negative": -1}[mood]
            decisions.append(
                {
                    "at": stamp(_at(hour)),
                    "agent": "trader",
                    "asset": asset,
                    "version": VERSION,
                    "answer": {1: "long", 0: "flat", -1: "short"}[target],
                    "position": position[asset],
                    "seen": {"last": last, "sentiment": mood},
                }
            )
            # One fill for each unit the position moves, a little worse than the last close.
            way = 1 if target > position[asset] else -1
            for part in range(abs(target - position[asset])):
                price_cents = path[hour] * (10_000 + way * (2 + part)) // 10_000
                thousandths = UNIT_THOUSANDTHS[asset]
                fee_millionths = price_cents * thousandths * 10 * 5 // 10_000  # 5 basis points of what was traded
                fills.append(
                    {
                        "id": f"f-{len(fills) + 1:03d}",
                        "decision": decision_id("trader", asset, _at(hour)),
                        "at": stamp(_at(hour, second=1 + 2 * part, micro=250_000 * part)),
                        "quantity": way * thousandths / 1000,
                        "price": price_cents / 100,
                        "fee": fee_millionths / 1_000_000,
                    }
                )
            position[asset] = target
            # What the four hours after a sentiment call turned out to be, known when they are over.
            later = (path[hour + 4] - path[hour]) * 10_000 // path[hour]
            labels.append(
                {
                    "name": "sentiment",
                    "value": _mood(later, band=20),
                    "at": stamp(_at(hour + 4)),
                    "asset": asset,
                    "agent": "sentiment",
                    "start": stamp(_at(hour)),
                    "end": stamp(_at(hour + 4)),
                }
            )
    labels.append(
        {
            "name": "review",
            "value": {"verdict": "kept", "by": "Zo\u00eb"},
            "at": stamp(_at(24)),
            "decision": decision_id("trader", "BTC-USD", _at(0)),
        }
    )
    decisions.sort(key=lambda d: (d["at"], d["agent"], d["asset"]))
    prices = "asset,at,price\n" + "".join(
        f"{asset},{stamp(_at(bar))},{_dollars(path[bar])}\n" for bar in range(BARS) for asset, path in paths.items()
    )
    items = [
        {"id": name, "at": stamp(_at(hour, minute)), "source": source, "asset": asset}
        for name, hour, minute, source, asset in ITEMS
    ]
    return {
        "day.yaml": DAY_YAML,
        "decisions.jsonl": _lines(decisions),
        "prices.csv": prices,
        "items.jsonl": _lines(items),
        "fills.jsonl": _lines(fills),
        "labels.jsonl": _lines(labels),
    }


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, text in files().items():
        (FOLDER / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {FOLDER / name}")
