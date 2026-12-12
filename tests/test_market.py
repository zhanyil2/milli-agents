"""The replayed market: what was known at each moment, and nothing that became known later."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import pytest
from hand_market import HOUR, ITEMS, bars, market, t

from milli_agents.config import parse_config
from milli_agents.journal import canon, digest_of, stamp
from milli_agents.market import Market, MarketError
from milli_agents.sources import Bar, NewsItem, open_sources, written

pytestmark = pytest.mark.portability


def closes(records) -> list[float]:
    return [bar.close for bar in records]


def test_a_view_shows_the_bars_known_at_its_moment_that_one_included():
    view = market().view(t("12:00"))
    assert closes(view.bars("BTC")) == [100.0, 110.0, 105.0]  # A, B and C, which closed at 12:00
    assert closes(view.bars("BTC", last=2)) == [110.0, 105.0]
    assert view.price("BTC").close == 105.0 and view.at == t("12:00")
    just_before = market().view(t("12:00") - timedelta(microseconds=1))
    assert closes(just_before.bars("BTC")) == [100.0, 110.0] and just_before.price("BTC").close == 110.0


def test_before_any_bar_a_view_has_no_price():
    view = market().view(t("09:59"))
    assert view.bars("BTC") == [] and view.price("BTC") is None and view.items("BTC") == []


def test_a_bar_that_opened_before_a_moment_and_became_known_after_it_is_not_shown():
    late = Bar("BTC", t("11:15"), 110.0, start=t("10:00"))  # it closed at 11:00 and reached you at 11:15
    view = Market([late]).view(t("11:00"))
    assert view.bars("BTC") == [] and view.price("BTC") is None
    assert Market([late]).view(t("11:15")).bars("BTC") == [late]


def test_a_view_shows_the_items_about_its_asset_or_about_none():
    view = market().view(t("12:00"))
    assert [item.id for item in view.items("BTC")] == ["n1", "n2"]
    assert [item.id for item in view.items("ETH")] == ["n2", "n3"]
    assert [item.id for item in view.items("BTC", last=1)] == ["n2"]
    assert [item.id for item in view.items("BTC", last=3)] == ["n1", "n2"]  # fewer known than asked: all
    assert [item.id for item in view.items(last=4)] == ["n1", "n2", "n3"]
    assert [item["id"] for item in view.state("ETH", items=3)["items"]] == ["n2", "n3"]
    assert [item.id for item in view.items()] == ["n1", "n2", "n3"]
    assert [item.id for item in market().view(t("11:00")).items()] == ["n1"]


def test_the_state_at_a_moment_is_what_was_known_then_written_one_way():
    state = market().view(t("11:15")).state("BTC", bars=1, items=5)
    assert state == {
        "at": "2026-03-02T11:15:00Z",
        "asset": "BTC",
        "bars": [{"asset": "BTC", "at": "2026-03-02T11:00:00Z", "close": 110.0, "start": "2026-03-02T10:00:00Z"}],
        "items": [
            {"id": "n1", "at": "2026-03-02T10:30:00Z", "source": "wire", "asset": "BTC", "title": "BTC up"},
            {"id": "n2", "at": "2026-03-02T11:15:00Z", "source": "wire", "title": "Markets quiet"},
        ],
    }
    assert market().view(t("11:15")).state("BTC", bars=24, items=0)["items"] == []


def test_nothing_known_after_a_moment_changes_the_state_at_it():
    # Every bar and item that became known after the moment is changed: the state is the same, byte for byte.
    plain = market()
    for moment in [t("09:00"), t("10:00"), t("10:30"), t("11:15"), t("12:00"), t("13:59"), t("14:00")]:
        changed = Market(
            [dataclasses.replace(bar, close=bar.close * 3) if bar.at > moment else bar for bar in bars()],
            [dataclasses.replace(item, title="changed") if item.at > moment else item for item in ITEMS],
        )
        for asset in ("BTC", "ETH"):
            assert canon(changed.view(moment).state(asset)) == canon(plain.view(moment).state(asset)), moment
        assert changed.digest() != plain.digest() or moment == t("14:00")


def test_the_market_gives_the_bar_an_order_fills_at():
    m = market()
    assert m.fill("BTC", t("10:00")).at == t("11:00")  # B: the first that opened at or after 10:00
    assert m.fill("BTC", t("10:00") + timedelta(microseconds=1)).at == t("12:00")
    assert m.fill("BTC", t("13:00")).at == t("14:00") and m.fill("BTC", t("13:01")) is None
    assert m.fill("BTC", t("06:00")).at == t("10:00")
    assert m.last("BTC") == t("14:00")


NO_OPENING = (
    "the bars of BTC do not say when they opened, so the bar an order fills at cannot be told: "
    "give their source the length of a bar (bar:)"
)


def test_an_order_is_not_filled_on_bars_that_do_not_say_when_they_opened():
    # Known 30 minutes after their close, with no opening time: at 10:20 the first bar known
    # after the order is the one that closed at 10:00, before the order. Its close is not a fill.
    late = [
        Bar("BTC", t(clock) + timedelta(minutes=30), close) for clock, close in [("10:00", 100.0), ("11:00", 150.0)]
    ]
    with pytest.raises(MarketError) as error:
        Market(late).fill("BTC", t("10:20"))
    assert str(error.value) == NO_OPENING
    assert Market(late).view(t("10:30")).price("BTC").close == 100.0  # they are still shown as they became known


def test_the_market_gives_the_bars_that_became_known_between_two_moments():
    assert closes(market().between("BTC", t("10:00"), t("12:00"))) == [110.0, 105.0]
    assert market().between("BTC", t("14:00"), t("15:00")) == []


def test_the_same_bar_from_two_pulls_counts_once_and_two_that_differ_are_refused():
    twice = Market([*bars(), *bars()])
    assert closes(twice.view(t("14:00")).bars("BTC")) == [100.0, 110.0, 105.0, 120.0, 90.0]
    with pytest.raises(MarketError) as error:
        Market([Bar("BTC", t("10:00"), 100.0), Bar("BTC", t("10:00"), 101.0)])
    assert str(error.value) == "two bars of BTC became known at 2026-03-02T10:00:00Z, and they differ"
    with pytest.raises(MarketError) as error:
        Market([], [NewsItem("n1", t("10:00"), "wire"), NewsItem("n1", t("10:00"), "wire", title="other")])
    assert str(error.value) == "two items n1 from wire became known at 2026-03-02T10:00:00Z, and they differ"


def test_bars_that_do_not_open_one_after_another_are_refused():
    # Fifteen-minute bars that reach you an hour late open before the one before them is known: that is fine.
    late = [Bar("BTC", t("11:15"), 100.0, start=t("10:00")), Bar("BTC", t("11:30"), 101.0, start=t("10:15"))]
    assert Market(late).fill("BTC", t("10:05")).close == 101.0
    with pytest.raises(MarketError) as error:
        Market([Bar("BTC", t("11:00"), 100.0, start=t("10:00")), Bar("BTC", t("11:30"), 101.0, start=t("10:00"))])
    assert str(error.value) == (
        "the bar of BTC known at 2026-03-02T11:30:00Z opened at 2026-03-02T10:00:00Z, no later than the one known "
        "before it: which bar an order fills at could not be told"
    )
    with pytest.raises(MarketError) as error:
        Market([Bar("BTC", t("11:00"), 100.0, start=t("10:00")), Bar("BTC", t("12:00"), 101.0)])
    assert str(error.value) == "some bars of BTC say when they opened and some do not"


def test_the_digest_of_a_market_does_not_depend_on_the_order_its_records_came_in():
    assert Market(reversed(bars()), reversed(ITEMS)).digest() == market().digest()
    assert market().digest() == digest_of(written(bars(), ITEMS))
    assert market().assets == ("BTC",) and Market([]).assets == ()


def made_up(**more) -> dict:
    return {"adapter": "synthetic", "seed": 4, "bars": 48, "assets": {"AAA": 100.0}, **more}


def system(data: dict):
    return parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})


def test_a_market_is_pulled_from_the_sources_of_a_configuration():
    sources = open_sources(system({"prices": made_up(notes={})}))
    whole = Market.pull(sources)
    assert whole.digest() == Market(sources["prices"].bars(), sources["prices"].items()).digest()
    part = Market.pull(sources, "2026-01-05T10:00:00Z", "2026-01-05T20:00:00Z")
    assert [stamp(bar.at) for bar in part.view("2026-01-06T00:00:00Z").bars("AAA")][:2] == [
        "2026-01-05T10:00:00Z",
        "2026-01-05T11:00:00Z",
    ]


def test_an_asset_s_prices_come_from_one_source():
    sources = open_sources(system({"first": made_up(), "second": made_up(seed=5)}))
    with pytest.raises(MarketError) as error:
        Market.pull(sources)
    assert (
        str(error.value) == "first and second both give bars of AAA: a market takes an asset's prices from one source"
    )


def test_a_view_is_asked_for_a_moment_written_with_a_zone():
    assert market().view("2026-03-02T12:00:00+01:00").price("BTC").close == 110.0
    with pytest.raises(MarketError) as error:
        market().view("2026-03-02T12:00:00")
    assert str(error.value).startswith("the moment of a view has no time zone")


def test_a_state_s_sizes_are_counts():
    view = market().view(t("12:00"))
    for bad in (0, -1, True, 2.5):
        with pytest.raises(MarketError):
            view.state("BTC", bars=bad)
    with pytest.raises(MarketError):
        view.state("BTC", items=-1)
    assert len(view.state("BTC", bars=1)["bars"]) == 1 and HOUR == timedelta(hours=1)
