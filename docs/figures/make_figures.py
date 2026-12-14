"""The figures of the pages in docs/, drawn from the code and from the tests' own markets, so that they
cannot drift from either.

    python docs/figures/make_figures.py      # writes docs/figures/*.svg and planted-report.txt

Each figure comes in a light and a dark version, and the page shows the one that matches
the reader's GitHub theme. `tests/test_figures.py` checks that the files are what this
script draws. Run it with the package installed (`pip install -e .`).
"""

from __future__ import annotations

import functools
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))  # the hand-worked and planted markets

from hand_market import CLOSES, market, t  # noqa: E402
from test_patterns import always_long, planted  # noqa: E402

from milli_agents.config import Env, Reward  # noqa: E402
from milli_agents.journal import utc  # noqa: E402
from milli_rl.episodes import later_of  # noqa: E402
from milli_rl.patterns import report  # noqa: E402
from milli_rl.rewards import REWARDS, Judged  # noqa: E402

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
# Two categorical slots, validated for GitHub's light (#ffffff) and dark (#0d1117) pages.
THEMES = {
    "light": {
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "one": "#257de0",
        "two": "#f47230",
        "band": "#257de0",
        "shade": "#0000000d",
    },
    "dark": {
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "one": "#338ced",
        "two": "#e76624",
        "band": "#338ced",
        "shade": "#ffffff12",
    },
}
COSTS = {"fees_bps": 10, "slippage_bps": 20}
START = utc("2026-01-05T00:00:00Z")  # where the planted market begins
BLOCK = 48  # hours in each of its calm and volatile blocks


def n(x: float) -> str:
    """A coordinate, written the same way on every system."""
    return f"{x:.1f}"


def text(x: float, y: float, said: str, fill: str, size: int = 12, anchor: str = "start", weight: str = "") -> str:
    bold = f' font-weight="{weight}"' if weight else ""
    return (
        f'<text x="{n(x)}" y="{n(y)}" fill="{fill}" font-size="{size}" text-anchor="{anchor}"{bold}>'
        f"{escape(said)}</text>"
    )


def svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}" role="img">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(desc)}</desc>",
            *body,
            "</svg>",
            "",
        ]
    )


def percent(x: float) -> str:
    """A share as a signed percentage with a true minus sign: −5.3%."""
    if round(x * 100, 1) == 0:
        return "0%"
    return f"{x * 100:+.1f}%".replace("-", "−")


# ------------------------------------------------------------------ when a decision is judged


@functools.cache
def judged() -> dict[str, object]:
    """The hand-worked decision at 10:00, judged over two hours and over one."""
    two = Env(step="1h", horizon="2h", **COSTS)
    one = Env(step="1h", horizon="1h", **COSTS)
    c = Judged.of(t("10:00"), 0.0, later_of(market(), "BTC", t("10:00"), two)[0], two)
    short = Judged.of(t("10:00"), 0.0, later_of(market(), "BTC", t("10:00"), one)[0], one)
    assert c.unpriced() == "" and short.unpriced() != ""
    pnl = REWARDS["pnl_net"]
    return {
        "fill": c.entry,
        "valued": c.closes[-1],
        "long": pnl(c, 1.0, Reward(fn="pnl_net")),
        "flat": pnl(c, 0.0, Reward(fn="pnl_net")),
        "short": pnl(c, -1.0, Reward(fn="pnl_net")),
        "left out": short.unpriced(),
    }


def timeline(theme: str) -> str:
    c = THEMES[theme]
    got = judged()
    hours = (9.0, 14.0)
    x0, x1 = 120.0, 770.0

    def x(at: datetime) -> float:
        h = at.hour + at.minute / 60
        return x0 + (h - hours[0]) / (hours[1] - hours[0]) * (x1 - x0)

    def y(price: float) -> float:
        return 175 - (price - 85) / 40 * 130

    body = []
    for price in (90, 100, 110, 120):
        body.append(f'<line x1="{n(x0)}" x2="{n(x1)}" y1="{n(y(price))}" y2="{n(y(price))}" stroke="{c["grid"]}"/>')
        body.append(text(x0 - 10, y(price) + 4, f"{price}", c["muted"], 11, "end"))
    body.append(text(20, y(122) - 14, "price", c["muted"], 11))
    body.append(f'<line x1="{n(x0)}" x2="{n(x1)}" y1="187" y2="187" stroke="{c["axis"]}"/>')
    for hour in range(9, 15):
        at = t(f"{hour:02d}:00")
        body.append(text(x(at), 203, f"{hour:02d}:00", c["muted"], 11, "middle"))
    # Each bar from its open to its close, known only at its close (the dot).
    for letter, (clock, close) in zip("ABCDE", CLOSES.items(), strict=True):
        end = t(clock)
        left, right = x(end - timedelta(hours=1)), x(end)
        body.append(
            f'<line x1="{n(left + 6)}" x2="{n(right - 6)}" y1="{n(y(close))}" y2="{n(y(close))}" '
            f'stroke="{c["axis"]}" stroke-width="2" stroke-linecap="round"/>'
        )
        body.append(f'<circle cx="{n(right)}" cy="{n(y(close))}" r="4" fill="{c["muted"]}"/>')
        body.append(text((left + right) / 2, y(close) - 9, f"{letter} {close:g}", c["muted"], 11, "middle"))
    # The decision, the bar its order fills at, and the price it is valued at two hours on.
    decided = x(t("10:00"))
    for y1, y2 in ((26, 187), (226, 312)):  # not through the time labels
        body.append(
            f'<line x1="{n(decided)}" x2="{n(decided)}" y1="{y1}" y2="{y2}" stroke="{c["ink"]}" '
            'stroke-dasharray="4 4"/>'
        )
    body.append(text(decided + 8, 22, "decision at 10:00: the last price known is A's 100", c["ink"], 12))
    fill_at, fill_price = got["fill"]
    valued_at, valued_price = got["valued"]
    for at, price in ((fill_at, fill_price), (valued_at, valued_price)):
        body.append(
            f'<circle cx="{n(x(at))}" cy="{n(y(price))}" r="7" fill="none" stroke="{c["one"]}" stroke-width="2"/>'
        )
    body.append(text(x(fill_at) - 12, y(fill_price) + 18, "fills at B's close", c["ink"], 11, "end"))
    body.append(text(x(valued_at) + 12, y(valued_price) + 22, "valued at C's close", c["ink"], 11))
    # Two horizons: two hours judges the position; one hour ends as the order fills.
    rows = [
        (
            240,
            "horizon 2h",
            t("12:00"),
            f"long {percent(got['long'])}   flat {percent(got['flat'])}   short {percent(got['short'])}",
            "after fees of 10 bps and slippage of 20 bps",
        ),
        (
            290,
            "horizon 1h",
            t("11:00"),
            "no price after the fill: left out of",
            "pnl_net, drawdown_penalty and risk_adjusted",
        ),
    ]
    for top, label, end, first, second in rows:
        body.append(text(20, top + 13, label, c["ink"], 12, weight="600"))
        body.append(
            f'<rect x="{n(decided)}" y="{n(top)}" width="{n(x(end) - decided)}" height="18" rx="4" '
            f'fill="{c["band"]}" fill-opacity="0.16" stroke="{c["band"]}"/>'
        )
        body.append(
            f'<line x1="{n(x(fill_at))}" x2="{n(x(fill_at))}" y1="{n(top)}" y2="{n(top + 18)}" '
            f'stroke="{c["one"]}" stroke-width="2"/>'
        )
        body.append(text(x(end) + 12, top + 8, first, c["ink"], 12))
        body.append(text(x(end) + 12, top + 24, second, c["muted"], 11))
    desc = (
        "Five hourly bars, A to E, closing at 100, 110, 105, 120 and 90; each is known only at its close. "
        "A decision at 10:00 sees A's close. Its order fills at B's close at 11:00. Over a two-hour horizon "
        f"the position is valued at C's close at 12:00: long {percent(got['long'])}, flat {percent(got['flat'])}, "
        f"short {percent(got['short'])}. Over one hour the horizon ends as the order fills, so the rewards that "
        "value the position leave the decision out."
    )
    return svg(800, 330, "When a decision is judged", desc, body)


# ------------------------------------------------------------------ the planted losing regime


@functools.cache
def planted_report():
    m = planted(drift_when_volatile=-0.004)
    return m, report(always_long(m), m, lookback=12, overlap=2)


def planted_price(theme: str) -> str:
    c = THEMES[theme]
    m, _ = planted_report()
    bars = m.between("BTC", START - timedelta(hours=1), START + timedelta(hours=42 * BLOCK))
    width, height = 800, 270
    x0, x1, top, bottom = 60.0, 780.0, 44.0, 220.0
    hours = 42 * BLOCK
    low, high = math.log(min(b.close for b in bars)), math.log(max(b.close for b in bars))

    def x(at: datetime) -> float:
        return x0 + (at - START) / timedelta(hours=hours) * (x1 - x0)

    def y(price: float) -> float:
        return bottom - (math.log(price) - low) / (high - low) * (bottom - top)

    body = []
    for block in range(1, 42, 2):  # the volatile blocks
        left = x(START + timedelta(hours=block * BLOCK))
        right = x(START + timedelta(hours=(block + 1) * BLOCK))
        body.append(
            f'<rect x="{n(left)}" y="{n(top)}" width="{n(right - left)}" height="{n(bottom - top)}" '
            f'fill="{c["shade"]}"/>'
        )
    for price in (1, 2, 5, 10, 20, 50, 100, 200):
        if low <= math.log(price) <= high:
            body.append(f'<line x1="{n(x0)}" x2="{n(x1)}" y1="{n(y(price))}" y2="{n(y(price))}" stroke="{c["grid"]}"/>')
            body.append(text(x0 - 8, y(price) + 4, f"{price}", c["muted"], 11, "end"))
    body.append(f'<line x1="{n(x0)}" x2="{n(x1)}" y1="{n(bottom)}" y2="{n(bottom)}" stroke="{c["axis"]}"/>')
    for week in range(0, 12, 2):
        at = START + timedelta(days=7 * week)
        body.append(text(x(at), bottom + 18, f"{at.day} {at:%b}", c["muted"], 11, "middle"))
    points = " ".join(f"{n(x(b.at))},{n(y(b.close))}" for b in bars)
    body.append(
        f'<polyline points="{points}" fill="none" stroke="{c["one"]}" stroke-width="1.5" stroke-linejoin="round"/>'
    )
    body.append(text(x0, 20, "price (log scale)", c["muted"], 11))
    key = x1 - 300
    body.append(f'<line x1="{n(key)}" x2="{n(key + 18)}" y1="16" y2="16" stroke="{c["one"]}" stroke-width="2"/>')
    body.append(text(key + 24, 20, "price", c["ink"], 11))
    body.append(
        f'<rect x="{n(key + 80)}" y="9" width="14" height="14" rx="2" fill="{c["shade"]}" stroke="{c["axis"]}"/>'
    )
    body.append(text(key + 100, 20, "volatile two-day block", c["ink"], 11))
    desc = (
        "Hourly prices of the planted market over twelve weeks, on a log scale. Calm and volatile two-day "
        "blocks alternate; the volatile blocks, shaded, drift down, so a trader who stays long loses in them."
    )
    return svg(width, height, "The planted market", desc, body)


def order_of(dimension: str, value: str) -> int:
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    return days.index(value) if dimension == "weekday" else 0


def slices_chart(theme: str) -> str:
    c = THEMES[theme]
    _, made = planted_report()
    shown = [s for s in made.slices if s.z is not None]
    groups: dict[str, list] = {}
    for s in shown:
        groups.setdefault(s.dimension, []).append(s)
    for dimension, members in groups.items():
        members.sort(key=lambda s: order_of(dimension, s.value))
    names = {"hour": "time of day (UTC)", "weekday": "day of the week"}
    width = 800
    label_right, x0, x1 = 205.0, 230.0, 770.0
    most = 7.0

    def x(z: float) -> float:
        return x0 + (z + most) / (2 * most) * (x1 - x0)

    body, top = [], 56.0
    rows: list[tuple[float, object]] = []
    heads: list[tuple[float, str]] = []
    for dimension, members in groups.items():
        heads.append((top + 14, names.get(dimension, dimension)))
        top += 22
        for s in members:
            rows.append((top, s))
            top += 22
    bottom = top + 6
    zero, threshold = x(0.0), x(-float(made.settings["z"]))
    for z in (-6, -3, 0, 3, 6):
        stroke = c["axis"] if z == 0 else c["grid"]
        body.append(f'<line x1="{n(x(z))}" x2="{n(x(z))}" y1="48" y2="{n(bottom)}" stroke="{stroke}"/>')
        body.append(text(x(z), bottom + 16, f"{z:+d}".replace("-", "−") if z else "0", c["muted"], 11, "middle"))
    body.append(
        f'<line x1="{n(threshold)}" x2="{n(threshold)}" y1="40" y2="{n(bottom)}" stroke="{c["ink"]}" '
        'stroke-dasharray="4 4"/>'
    )
    body.append(text(threshold - 6, 36, "listed at z ≤ −3", c["ink"], 11, "end"))
    body.append(
        text(
            (x0 + x1) / 2,
            bottom + 34,
            "Welch's z against the rest, standard errors widened by √overlap (2)",
            c["muted"],
            11,
            "middle",
        )
    )
    for at, said in heads:
        body.append(text(20, at, said, c["ink"], 12, weight="600"))
    for at, s in rows:
        colour = c["two"] if s.losing else c["one"]
        end = x(s.z)
        left, right = min(zero, end), max(zero, end)
        middle = at + 7
        if right - left >= 4:  # rounded at the data end, square at zero
            if end < zero:
                path = (
                    f"M{n(zero)},{n(at)} H{n(left + 4)} Q{n(left)},{n(at)} {n(left)},{n(at + 4)} "
                    f"V{n(at + 10)} Q{n(left)},{n(at + 14)} {n(left + 4)},{n(at + 14)} H{n(zero)} Z"
                )
            else:
                path = (
                    f"M{n(zero)},{n(at)} H{n(right - 4)} Q{n(right)},{n(at)} {n(right)},{n(at + 4)} "
                    f"V{n(at + 10)} Q{n(right)},{n(at + 14)} {n(right - 4)},{n(at + 14)} H{n(zero)} Z"
                )
            body.append(f'<path d="{path}" fill="{colour}"/>')
        else:
            body.append(
                f'<rect x="{n(left)}" y="{n(at)}" width="{n(max(right - left, 1))}" height="14" fill="{colour}"/>'
            )
        body.append(text(label_right, middle + 4, s.value, c["ink"], 12, "end"))
        value = f"{s.z:+.2f}".replace("-", "−")
        said = f"{value}  losing" if s.losing else value
        # beside the zero line on the side without the bar, so that a long bar never meets its row's name
        if end < zero:
            body.append(text(zero + 6, middle + 4, said, c["ink"], 11))
        else:
            body.append(text(zero - 6, middle + 4, said, c["ink"], 11, "end"))
    body.append(f'<rect x="20" y="9" width="14" height="14" rx="2" fill="{c["one"]}"/>')
    body.append(text(40, 20, "not listed", c["ink"], 11))
    body.append(f'<rect x="120" y="9" width="14" height="14" rx="2" fill="{c["two"]}"/>')
    body.append(text(140, 20, "listed as losing: z ≤ −3, mean below 0, 30 decisions or more", c["ink"], 11))
    listed = ", ".join(f"{s.dimension} = {s.value} (z {s.z:.2f})" for s in made.losing)
    desc = (
        "Each slice of the planted report as a bar of its z against the rest. Listed as losing: "
        f"{listed}. No calm slice, time of day or weekday is listed."
    )
    return svg(width, int(bottom + 46), "The pattern report on the planted market", desc, body)


# ------------------------------------------------------------------ writing them


def figures() -> dict[str, str]:
    """Every file this script writes, by name."""
    made = {}
    for draw, name in (
        (timeline, "decision-timeline"),
        (planted_price, "planted-market"),
        (slices_chart, "planted-report"),
    ):
        for theme in THEMES:
            made[f"{name}-{theme}.svg"] = draw(theme)
    made["planted-report.txt"] = planted_report()[1].text()
    return made


def main() -> None:
    for name, content in figures().items():
        (HERE / name).write_text(content, encoding="utf-8", newline="\n")
        print("wrote", HERE / name)


if __name__ == "__main__":
    main()
