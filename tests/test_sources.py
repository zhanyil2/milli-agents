"""Where a system's data comes from: what an adapter hands over, the terms it relies on,
and the made-up data that the sample runs on.

Step RL-2a has to show two things here: the sample runs on made-up data (the same bytes on
Linux, macOS and Windows), and an adapter that states no terms fails.
"""

from __future__ import annotations

import hashlib
import importlib
import pkgutil
import re
from datetime import timedelta
from pathlib import Path

import pytest

import milli_agents.sources
from milli_agents.config import ADAPTER_NAMES, ConfigError, parse_config
from milli_agents.journal import Refused, canon, digest_of, stamp, utc
from milli_agents.outcomes import Item, Price
from milli_agents.sources import ADAPTERS, Bar, NewsItem, Source, Terms, adapter, open_sources, written

pytestmark = pytest.mark.portability

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"
T0 = "2026-01-05T00:00:00Z"
SAMPLE_DIGEST = "sha256:156f59886e324c3ddc9233d1386d60dbb722ad6894d07c9eb59b79c4d3d5b3db"


def system(data: dict, folder: Path | None = None) -> dict[str, Source]:
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}, folder=folder)
    return open_sources(config, folder)


def made_up(**settings) -> Source:
    return system({"market": {"adapter": "synthetic", **settings}})["market"]


def refused(data: dict, folder: Path | None = None) -> dict[str, str]:
    with pytest.raises(ConfigError) as error:
        system(data, folder)
    return {problem.field: problem.message for problem in error.value.problems}


def at(hours: float) -> str:
    return stamp(utc(T0) + timedelta(hours=hours))


# ------------------------------------------------------------------- a bar


def a_bar(**changed) -> Bar:
    settings = {
        "asset": "BTC-USD",
        "at": at(1),
        "close": 101.0,
        "start": T0,
        "open": 100.0,
        "high": 102.0,
        "low": 99.5,
        "volume": 12.0,
    }
    return Bar(**{**settings, **changed})


def test_a_bar_is_known_at_its_close_and_gives_the_price_known_then():
    bar = a_bar()
    assert (bar.at, bar.start) == (utc(at(1)), utc(T0))
    assert bar.price() == Price("BTC-USD", at(1), 101.0)


def test_a_bar_may_be_a_price_and_the_time_it_became_known():
    bar = Bar("BTC-USD", at(1), 101.0)
    assert (bar.start, bar.open, bar.high, bar.low, bar.volume) == (None, None, None, None, None)
    assert bar.as_data() == {"asset": "BTC-USD", "at": at(1), "close": 101.0}


@pytest.mark.parametrize(
    "changed, field, says",
    [
        ({"asset": ""}, "asset", "empty"),
        ({"at": "2026-01-05T01:00:00"}, "at", "time zone"),
        ({"close": 0}, "close", "above 0"),
        ({"close": float("nan")}, "close", "finite"),
        ({"close": "101"}, "close", "number"),
        ({"open": -1.0}, "open", "above 0"),
        ({"high": 100.5}, "high", "close"),  # below the close
        ({"low": 100.5}, "low", "open"),  # above the open
        ({"low": 103.0, "high": 104.0, "open": None, "close": 103.5, "volume": -1.0}, "volume", "below 0"),
        ({"start": at(1)}, "start", "before"),  # a bar that takes no time
        ({"start": at(2)}, "start", "before"),
        ({"volume": True}, "volume", "number"),
    ],
)
def test_a_bar_that_cannot_be_is_refused_with_its_field(changed, field, says):
    with pytest.raises(Refused) as error:
        a_bar(**changed)
    assert error.value.field == field and says in error.value.message


def test_a_news_item_is_an_item_with_what_it_said():
    item = NewsItem("n-1", at(2), "blog", "BTC-USD", title="A title", text="Two\nlines", published=at(1.5))
    assert isinstance(item, Item)
    assert item.as_data() == {
        "asset": "BTC-USD",
        "at": at(2),
        "id": "n-1",
        "published": at(1.5),
        "source": "blog",
        "text": "Two\nlines",
        "title": "A title",
    }
    assert NewsItem("n-1", at(2), "blog").as_data() == {"at": at(2), "id": "n-1", "source": "blog"}


@pytest.mark.parametrize(
    "changed, field, says",
    [
        ({"title": "two\nlines"}, "title", "one line"),
        ({"title": 5}, "title", "text"),
        ({"text": 5}, "text", "text"),
        ({"text": "x" * 100_001}, "text", "at most 100000"),
        ({"published": at(3)}, "published", "after"),  # published after it was known
        ({"published": "soon"}, "published", "not a time"),
    ],
)
def test_a_news_item_that_cannot_be_is_refused_with_its_field(changed, field, says):
    with pytest.raises(Refused) as error:
        NewsItem(**{"id": "n-1", "at": at(2), "source": "blog", **changed})
    assert error.value.field == field and says in error.value.message


def test_what_a_source_hands_over_is_written_one_way():
    bars = [a_bar(), Bar("ETH-USD", at(1), 3.5)]
    items = [NewsItem("n-1", at(0.5), "blog", text="Zoë")]
    text = written(bars, items)
    assert text == (
        canon({"bar": bars[0].as_data()})
        + "\n"
        + canon({"bar": bars[1].as_data()})
        + "\n"
        + canon({"item": items[0].as_data()})
        + "\n"
    )
    assert text.isascii() and "Zo\\u00eb" in text
    assert written([], []) == ""


# -------------------------------------------------------------------- terms


def every_source_class() -> set[type]:
    """Every class in the package that is a source, found by importing each of its modules."""
    found: set[type] = set()
    for module in pkgutil.iter_modules(milli_agents.sources.__path__):
        loaded = importlib.import_module(f"milli_agents.sources.{module.name}")
        found |= {
            thing
            for thing in vars(loaded).values()
            if isinstance(thing, type) and issubclass(thing, Source) and thing is not Source
        }
    return found


def test_every_adapter_states_the_terms_it_relies_on():
    assert ADAPTERS, "no adapters"
    for name, source in ADAPTERS.items():
        terms = source.terms
        assert isinstance(terms, Terms), name
        assert terms.of and len(terms.relies_on) >= 60 and terms.relies_on.endswith("."), name
        if terms.of not in ("you", "no one"):  # someone else's data: say where their terms are, and when they were read
            assert terms.url.startswith("https://"), name
            assert re.fullmatch(r"20[0-9]{2}-[01][0-9]-[0-3][0-9]", terms.read), name


def test_no_source_is_left_out_of_that_check():
    # A source class that is not registered would be one whose terms nothing looks at.
    assert every_source_class() == set(ADAPTERS.values())
    assert sorted(ADAPTERS) == sorted(ADAPTER_NAMES)  # and the configuration offers exactly these


def test_an_adapter_that_states_no_terms_cannot_be_registered():
    before = dict(ADAPTERS)
    with pytest.raises(TypeError, match="states no terms"):

        @adapter("nameless")
        class Nameless(Source):
            pass

    with pytest.raises(TypeError, match="states no terms"):

        @adapter("worded")
        class Worded(Source):
            terms = "use it as you like"

    class Inherits(ADAPTERS["file"]):
        pass

    with pytest.raises(TypeError, match="states no terms"):
        adapter("inherits")(Inherits)  # the terms of another adapter are not this one's
    assert before == ADAPTERS


def test_an_adapter_is_registered_once():
    with pytest.raises(TypeError, match="already"):

        @adapter("file")
        class Again(Source):
            terms = Terms(of="you", relies_on="x" * 60 + ".")


@pytest.mark.parametrize(
    "terms, says",
    [
        ({"of": "", "relies_on": "A sentence."}, "whose"),
        ({"of": "you", "relies_on": ""}, "relies on"),
        ({"of": "An Exchange", "relies_on": "A sentence."}, "url"),
        (
            {"of": "An Exchange", "relies_on": "A sentence.", "url": "http://x.example/terms", "read": "2026-12-11"},
            "https",
        ),
        ({"of": "An Exchange", "relies_on": "A sentence.", "url": "https://x.example/terms"}, "read"),
        ({"of": "An Exchange", "relies_on": "A sentence.", "url": "https://x.example/terms", "read": "today"}, "read"),
        ({"of": "you", "relies_on": "A sentence.", "url": "ftp://x"}, "https"),
    ],
)
def test_terms_that_say_too_little_cannot_be_written(terms, says):
    with pytest.raises(ValueError, match=says):
        Terms(**terms)


def test_the_readme_shows_every_adapter_s_terms_as_the_adapter_states_them():
    readme = README.read_text(encoding="utf-8")
    for name, source in ADAPTERS.items():
        assert f"`{name}`" in readme, name
        assert source.terms.relies_on in readme, name
        if source.terms.url:
            assert source.terms.url in readme and source.terms.read in readme, name


def test_a_source_says_whose_data_it_reads_in_one_line():
    for name, source in ADAPTERS.items():
        said = source.terms.line()
        assert "\n" not in said and said.endswith(".") and source.terms.relies_on in said, name


# ------------------------------------------------------------- made-up data


def draw(seed: int, *what) -> int:
    """The made-up data's one source of chance, worked again here from its description:
    the first four bytes of the SHA-256 of the seed and what is drawn, joined by U+001F."""
    text = "\x1f".join(str(part) for part in (seed, *what))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def test_the_sample_s_made_up_data_is_the_same_on_every_system():
    source = made_up(seed=7, notes={})
    bars, items = source.bars(), source.items()
    assert (len(bars), len(items)) == (1440, 240)
    assert digest_of(written(bars, items)) == SAMPLE_DIGEST


def test_made_up_bars_follow_one_another_and_each_is_known_at_its_close():
    bars = made_up(seed=3, bars=48, assets={"AAA": 250}).bars()
    assert [bar.asset for bar in bars] == ["AAA"] * 48
    assert bars[0].open == 250.0 and bars[0].start == utc(T0)
    for n, bar in enumerate(bars):
        assert bar.start == utc(at(n)) and bar.at == utc(at(n + 1))
        assert bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
        assert bar.volume > 0
        if n:
            assert bar.open == bars[n - 1].close


def test_the_first_made_up_bars_worked_by_hand():
    # In millionths of a unit, with whole numbers only: a bar moves by a chance amount of up
    # to `swing_bps` either way, drawn in hundredths of a basis point.
    bars = made_up(seed=11, bars=3, assets={"AAA": 250}, swing_bps=40).bars()
    millionths = 250_000_000
    for n, bar in enumerate(bars):
        move = draw(11, "AAA", n, "move") % 8001 - 4000
        closed = max(1, millionths * (1_000_000 + move) // 1_000_000)
        top, bottom = max(millionths, closed), min(millionths, closed)
        high = top + top * (draw(11, "AAA", n, "high") % 2001) // 1_000_000
        low = max(1, bottom - bottom * (draw(11, "AAA", n, "low") % 2001) // 1_000_000)
        assert (bar.open, bar.close) == (millionths / 1_000_000, closed / 1_000_000)
        assert (bar.high, bar.low) == (high / 1_000_000, low / 1_000_000)
        assert bar.volume == float(100 + draw(11, "AAA", n, "volume") % 900)
        millionths = closed


def test_one_asset_s_made_up_path_does_not_depend_on_the_others_or_on_how_long_it_runs():
    alone = made_up(seed=5, bars=24, assets={"AAA": 250}).bars()
    among = made_up(seed=5, bars=240, assets={"ZZZ": 9, "AAA": 250, "BBB": 1.5}).bars()
    assert [bar for bar in among if bar.asset == "AAA"][:24] == alone
    assert made_up(seed=6, bars=24, assets={"AAA": 250}).bars() != alone


def test_made_up_bars_come_in_the_order_they_became_known():
    bars = made_up(seed=5, bars=5, assets={"ZZZ": 9, "AAA": 250}).bars()
    assert [(stamp(bar.at), bar.asset) for bar in bars] == [
        (at(n), asset) for n in range(1, 6) for asset in ("AAA", "ZZZ")
    ]


def test_a_pull_up_to_a_moment_is_what_was_known_by_then():
    source = made_up(seed=7, bars=72, notes={})
    bars, items = source.bars(), source.items()
    for hours in (0, 1, 6.5, 30, 72, 100):
        assert source.bars(end=at(hours)) == [bar for bar in bars if bar.at <= utc(at(hours))]
        assert source.items(end=at(hours)) == [item for item in items if item.at <= utc(at(hours))]
    assert source.bars(start=at(10), end=at(12)) == [bar for bar in bars if utc(at(10)) <= bar.at <= utc(at(12))]
    assert source.bars(start=at(73)) == [] and source.items(end=at(-1)) == []


def test_without_notes_the_made_up_market_has_no_items():
    assert made_up(seed=7).items() == []


def test_a_made_up_note_comes_before_the_move_it_speaks_of():
    source = made_up(seed=7, bars=48, assets={"AAA": 250}, notes={"every": "12h", "lasts": "3h"})
    items = source.items()
    assert [stamp(item.at) for item in items] == [at(0), at(12), at(24), at(36)]
    for item in items:
        assert item.source == "made_up_notes" and item.asset == "AAA" and item.published == item.at
        assert re.fullmatch(r"AAA looks (up|down)", item.title) and "made-up" in item.text
    assert len({item.id for item in items}) == 4


def followed(source: Source, lasts_bars: int) -> list[bool]:
    """For each note, whether the price then went the way the note said."""
    closes = {bar.at: bar for bar in source.bars()}
    went = []
    for item in source.items():
        first = closes[item.at + timedelta(hours=1)]
        last = closes[item.at + timedelta(hours=lasts_bars)]
        went.append((last.close > first.open) == item.title.endswith("up"))
    return went


def test_a_note_that_is_always_right_is_always_followed_and_one_that_never_is_never():
    plain = {"seed": 9, "bars": 240, "assets": {"AAA": 250}, "swing_bps": 5}
    right = made_up(**plain, notes={"every": "6h", "lasts": "4h", "move_bps": 400, "right": 1})
    wrong = made_up(**plain, notes={"every": "6h", "lasts": "4h", "move_bps": 400, "right": 0})
    assert followed(right, 4) == [True] * 40
    assert followed(wrong, 4) == [False] * 40
    assert [item.title for item in right.items()] == [item.title for item in wrong.items()]


def test_how_often_a_note_is_right_is_what_was_asked_for():
    source = made_up(
        seed=9, bars=6000, assets={"AAA": 250}, swing_bps=5, notes={"every": "6h", "move_bps": 400, "right": 0.7}
    )
    went = followed(source, 4)
    assert len(went) == 1000 and 650 <= sum(went) <= 750


def test_what_a_note_says_changes_nothing_that_was_known_before_it():
    plain = {"seed": 9, "bars": 48, "assets": {"AAA": 250}}
    quiet = made_up(**plain).bars()
    noted = made_up(**plain, notes={"every": "12h", "lasts": "3h", "move_bps": 400, "right": 1}).bars()
    # The first note's push lasts three bars; the fourth bar onwards starts from another price.
    assert [bar.close != calm.close for bar, calm in zip(noted, quiet, strict=True)][:3] == [True] * 3
    other = made_up(**plain, notes={"every": "12h", "lasts": "3h", "move_bps": 400, "right": 0}).bars()
    assert noted[:12] != other[:12]  # the first note's push goes the other way,
    late = made_up(**{**plain, "bars": 12}, notes={"every": "24h", "lasts": "3h", "move_bps": 400, "right": 1}).bars()
    assert late == noted[:12]  # and a note not yet published has moved nothing


@pytest.mark.parametrize(
    "settings, field, says",
    [
        ({"seed": -1}, "data.market.seed", "greater than or equal to 0"),
        ({"seed": 1.5}, "data.market.seed", "whole number"),
        ({"bars": 0}, "data.market.bars", "greater than or equal to 1"),
        ({"bars": 1_000_001}, "data.market.bars", "less than or equal to 1000000"),
        ({"bar": "1s"}, "data.market.bar", "like 30m"),
        ({"start": "2026-01-05"}, "data.market.start", "time zone"),
        ({"start": 5}, "data.market.start", "text"),
        ({"assets": {}}, "data.market.assets", "at least 1"),
        ({"assets": {"AAA": 0}}, "data.market.assets.AAA", "at least 0.01"),
        ({"assets": {"AAA": 0.001}}, "data.market.assets.AAA", "at least 0.01"),
        ({"assets": {"A\tA": 5}}, "data.market.assets.A\tA", "one line"),
        ({"assets": ["AAA"]}, "data.market.assets", "settings"),
        ({"swing_bps": -1}, "data.market.swing_bps", "greater than or equal to 0"),
        ({"swing_bps": 1001}, "data.market.swing_bps", "less than or equal to 1000"),
        ({"notes": {"right": 1.5}}, "data.market.notes.right", "less than or equal to 1"),
        ({"notes": {"every": "90m"}}, "data.market.notes.every", "whole number of bars"),
        ({"notes": {"lasts": "8h"}}, "data.market.notes.lasts", "longer than"),
        ({"notes": {"lasts": "30m"}}, "data.market.notes.lasts", "whole number of bars"),
        ({"notes": {"move_bps": 0}}, "data.market.notes.move_bps", "greater than 0"),
        ({"notes": {"often": "6h"}}, "data.market.notes.often", "unknown setting"),
        ({"sead": 7}, "data.market.sead", "did you mean 'seed'"),
        ({"start": "9999-12-31T00:00:00Z"}, "data.market.bars", "ends after the year 9999"),
    ],
)
def test_a_wrong_setting_of_the_made_up_data_is_refused_with_its_name(settings, field, says):
    problems = refused({"market": {"adapter": "synthetic", **settings}})
    assert field in problems and says in problems[field], problems


# -------------------------------------------------- the data: section itself


@pytest.mark.parametrize(
    "data, field, says",
    [
        ({"market": {"seed": 7}}, "data.market.adapter", "is required"),
        ({"market": {"adapter": "bloomberg"}}, "data.market.adapter", "must be one of synthetic, file, api"),
        ({"market": "synthetic"}, "data.market", "must hold settings"),
        ({"Market": {"adapter": "synthetic"}}, "data.Market", "a source's name is lower-case"),
        ({"nul": {"adapter": "synthetic"}}, "data.nul", "device name"),
        (["synthetic"], "data", "must hold settings"),
    ],
)
def test_a_wrong_data_section_is_refused_with_its_name(data, field, says):
    problems = refused(data)
    assert field in problems and says in problems[field], problems


def test_a_system_may_have_no_data_yet_and_several_sources_later():
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}})
    assert config.data == {} and open_sources(config) == {}
    both = system({"one": {"adapter": "synthetic", "seed": 1}, "two": {"adapter": "synthetic", "seed": 2}})
    assert list(both) == ["one", "two"] and both["one"].name == "one"
    assert both["one"].bars() != both["two"].bars()


def test_the_data_section_is_shown_with_every_default():
    config = parse_config(
        {
            "purpose": "a test",
            "agents": {"a": {"model": "m"}},
            "data": {"market": {"adapter": "synthetic", "notes": {}}},
        }
    )
    assert config.to_dict()["data"] == {
        "market": {
            "adapter": "synthetic",
            "seed": 0,
            "start": "2026-01-05T00:00:00Z",
            "bar": "1h",
            "bars": 720,
            "assets": {"BTC-USD": 95000.0, "ETH-USD": 3200.0},
            "swing_bps": 40.0,
            "notes": {"every": "6h", "right": 0.7, "move_bps": 60.0, "lasts": "4h"},
        }
    }
    assert parse_config(config.to_dict()) == config
