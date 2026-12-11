"""The user's own files as a source of data: CSV and JSON lines, read as bars or as items.

The files in these tests are written the way real tools write them (a spreadsheet's export,
pandas, an exchange's download, a finance site's download), with made-up numbers.
"""

from __future__ import annotations

import codecs
from datetime import timedelta
from pathlib import Path

import pytest
import sample_day_maker

from milli_agents.config import ConfigError, parse_config
from milli_agents.journal import stamp, utc
from milli_agents.replay import sample_day
from milli_agents.sources import Bar, NewsItem, Source, open_sources, written

pytestmark = pytest.mark.portability

T0 = "2026-01-05T00:00:00Z"
BARS = """\
time,open,high,low,close,volume
2026-01-05T00:00:00Z,100,102,99.5,101,12
2026-01-05T01:00:00Z,101,103,100,102.5,8
2026-01-05T02:00:00Z,102.5,104,102,103,0
"""
HOURLY = {"asset": "AAA", "time_is": "open", "bar": "1h"}


def at(hours: float) -> str:
    return stamp(utc(T0) + timedelta(hours=hours))


def write(folder: Path, name: str, content: str | bytes) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="")
    return path


def source(folder: Path, content: str | bytes, name: str = "data.csv", **settings) -> Source:
    write(folder, name, content)
    data = {"mine": {"adapter": "file", "path": name, **settings}}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}, folder=folder)
    return open_sources(config, folder)["mine"]


def refused(folder: Path, content: str | bytes, name: str = "data.csv", **settings) -> ConfigError:
    with pytest.raises(ConfigError) as error:
        mine = source(folder, content, name, **settings)
        mine.bars() if settings.get("holds", "bars") == "bars" else mine.items()
    return error.value


def problems(error: ConfigError) -> dict[str, str]:
    return {problem.field: problem.message for problem in error.problems}


# --------------------------------------------------------------------- bars


def test_a_file_of_bars_stamped_by_their_open_is_known_a_bar_later(tmp_path):
    bars = source(tmp_path, BARS, **HOURLY).bars()
    assert bars == [
        Bar("AAA", at(1), 101.0, T0, 100.0, 102.0, 99.5, 12.0),
        Bar("AAA", at(2), 102.5, at(1), 101.0, 103.0, 100.0, 8.0),
        Bar("AAA", at(3), 103.0, at(2), 102.5, 104.0, 102.0, 0.0),
    ]


def test_a_file_of_bars_stamped_by_their_close_is_known_then(tmp_path):
    closes = source(tmp_path, BARS, asset="AAA", time_is="close").bars()
    assert [(stamp(bar.at), bar.start) for bar in closes] == [(at(0), None), (at(1), None), (at(2), None)]
    with_length = source(tmp_path, BARS, asset="AAA", time_is="close", bar="1h").bars()
    assert [(stamp(bar.at), stamp(bar.start)) for bar in with_length] == [(at(n), at(n - 1)) for n in range(3)]


def test_a_delay_is_added_to_the_time_a_bar_became_known(tmp_path):
    bars = source(tmp_path, BARS, **HOURLY, delay="5m").bars()
    assert [stamp(bar.at) for bar in bars] == ["2026-01-05T01:05:00Z", "2026-01-05T02:05:00Z", "2026-01-05T03:05:00Z"]
    assert stamp(bars[0].start) == T0


def test_the_sample_day_s_prices_read_as_a_file_are_the_prices_of_the_day(tmp_path):
    text = sample_day_maker.files()["prices.csv"]
    bars = source(tmp_path, text, "prices.csv", columns={"time": "at", "close": "price"}, time_is="close").bars()
    day = sample_day()
    assert [bar.price() for bar in bars] == sorted(day.prices, key=lambda price: (price.at, price.asset))
    assert len(bars) == 62


def test_a_file_names_its_assets_or_the_source_does(tmp_path):
    text = "symbol,time,close\nAAA,2026-01-05T00:00:00Z,5\nBBB,2026-01-05T00:00:00Z,7\n"
    bars = source(tmp_path, text, columns={"asset": "symbol"}, time_is="close").bars()
    assert [(bar.asset, bar.close) for bar in bars] == [("AAA", 5.0), ("BBB", 7.0)]


def test_columns_the_source_does_not_ask_for_are_left_alone(tmp_path):
    text = "time,close,trades,note\n2026-01-05T00:00:00Z,5,17,hello\n"
    [bar] = source(tmp_path, text, asset="AAA", time_is="close").bars()
    assert bar == Bar("AAA", T0, 5.0)


def test_a_pull_up_to_a_moment_is_what_was_known_by_then(tmp_path):
    mine = source(tmp_path, BARS, **HOURLY)
    assert [stamp(bar.at) for bar in mine.bars(end=at(2))] == [at(1), at(2)]
    assert [stamp(bar.at) for bar in mine.bars(start=at(2), end=at(9))] == [at(2), at(3)]
    # The bar that opens at 02:00 is in the file, and it is not known at 02:00 or at 02:59.
    assert mine.bars(end="2026-01-05T02:59:59.999999Z") == mine.bars(end=at(2))
    assert mine.bars(end=at(0)) == [] and mine.items() == []


def test_what_became_known_later_changes_nothing_known_before(tmp_path):
    before = written(source(tmp_path, BARS, **HOURLY).bars(end=at(2)), [])
    later = BARS.replace("102.5,104,102,103,0", "9,9999,1,5000,77") + "2026-01-05T03:00:00Z,1,2,1,2,1\n"
    assert later != BARS
    assert written(source(tmp_path, later, **HOURLY).bars(end=at(2)), []) == before
    # Read by their close, the same rows are known an hour earlier each: the last row's close
    # would be in a pull up to 02:00. That is why the source must say which it is.
    leaking = written(source(tmp_path, later, asset="AAA", time_is="close").bars(end=at(2)), [])
    assert "5000" in leaking and "5000" not in before


def test_bars_come_in_the_order_they_became_known_whatever_the_file_s_order(tmp_path):
    lines = BARS.splitlines(keepends=True)
    shuffled = lines[0] + lines[3] + lines[1] + lines[2]
    assert source(tmp_path, shuffled, **HOURLY).bars() == source(tmp_path, BARS, **HOURLY).bars()


def test_the_same_row_twice_is_one_bar_and_two_different_rows_for_one_bar_are_refused(tmp_path):
    again = BARS + BARS.splitlines(keepends=True)[2]
    assert source(tmp_path, again, **HOURLY).bars() == source(tmp_path, BARS, **HOURLY).bars()
    other = BARS + "2026-01-05T01:00:00Z,101,103,100,102.6,8\n"
    said = problems(refused(tmp_path, other, **HOURLY))
    assert said == {
        "line 5": "is a second bar of AAA known at 2026-01-05T02:00:00Z, and not the same as the one on line 3"
    }


# ------------------------------------------------- files as real tools write them


def test_a_spreadsheet_s_export_is_read(tmp_path):
    # A byte-order mark, CRLF line ends, a quoted cell, and a comma left at the end of each line.
    text = 'time,open,high,low,close,volume,\r\n"2026-01-05T00:00:00Z",100,102,99.5,101,12,\r\n\r\n'
    assert source(tmp_path, codecs.BOM_UTF8 + text.encode(), **HOURLY).bars() == [
        Bar("AAA", at(1), 101.0, T0, 100.0, 102.0, 99.5, 12.0)
    ]


def test_a_file_from_powershell_is_read(tmp_path):
    raw = codecs.BOM_UTF16_LE + BARS.replace("\n", "\r\n").encode("utf-16-le")
    assert source(tmp_path, raw, **HOURLY).bars() == source(tmp_path, BARS, **HOURLY).bars()


def test_a_file_separated_by_semicolons_or_tabs_is_read(tmp_path):
    for separator in (";", "\t"):
        text = BARS.replace(",", separator)
        assert source(tmp_path, text, **HOURLY, separator=separator).bars() == source(tmp_path, BARS, **HOURLY).bars()


def test_a_finance_site_s_daily_download_is_read(tmp_path):
    # Dates without a time or a zone, names with capitals and a space, and a column that is not asked for.
    text = (
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2026-01-05,100.00,102.00,99.50,101.00,100.80,1200300\n"
        "2026-01-06,101.00,103.00,100.00,102.50,102.30,900100\n"
    )
    columns = {"time": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    bars = source(tmp_path, text, asset="AAA", columns=columns, time_is="open", bar="1d", zone="-05:00").bars()
    assert [(stamp(bar.start), stamp(bar.at), bar.close) for bar in bars] == [
        ("2026-01-05T05:00:00Z", "2026-01-06T05:00:00Z", 101.0),
        ("2026-01-06T05:00:00Z", "2026-01-07T05:00:00Z", 102.5),
    ]
    assert bars[0].volume == 1200300.0


def test_an_exchange_s_download_without_column_names_is_read(tmp_path):
    # No line of names; times counted from 1970, in milliseconds in older files and in
    # microseconds in newer ones; the close time given as the last moment before the close.
    names = "open_time open high low close volume close_time quote_volume count taker_base taker_quote ignore".split()
    rows = (
        "1767571200000,100.00,102.00,99.50,101.00,12.5,1767574799999,1250.0,17,6.0,600.0,0\n"
        "1767574800000,101.00,103.00,100.00,102.50,8.0,1767578399999,820.0,11,4.0,410.0,0\n"
    )
    settings = {"asset": "AAA", "header": names, "columns": {"time": "open_time"}, "time_is": "open", "bar": "1h"}
    bars = source(tmp_path, rows, **settings, times="milliseconds").bars()
    assert bars == [
        Bar("AAA", at(1), 101.0, T0, 100.0, 102.0, 99.5, 12.5),
        Bar("AAA", at(2), 102.5, at(1), 101.0, 103.0, 100.0, 8.0),
    ]
    in_micro = rows.replace("000,1", "000000,1").replace("999,", "999999,")
    assert "1767571200000000,100.00" in in_micro
    assert source(tmp_path, in_micro, **settings, times="microseconds").bars() == bars


def test_a_table_written_by_pandas_is_read(tmp_path):
    # `DataFrame.to_csv()` of a frame indexed by time: the index has its own column, times
    # are written with a space and +00:00, and whole floats end in .0.
    text = (
        "timestamp,asset,open,high,low,close,volume\n"
        "2026-01-05 00:00:00+00:00,AAA,100.0,102.0,99.5,101.0,12.0\n"
        "2026-01-05 01:00:00+00:00,AAA,101.0,103.0,100.0,102.5,8.0\n"
    )
    bars = source(tmp_path, text, columns={"time": "timestamp"}, time_is="open", bar="1h").bars()
    assert [(stamp(bar.at), bar.close) for bar in bars] == [(at(1), 101.0), (at(2), 102.5)]


def test_json_lines_written_by_pandas_are_read(tmp_path):
    # `to_json(orient="records", lines=True)`: times as milliseconds since 1970, and no
    # line end after the last record.
    text = (
        '{"timestamp":1767571200000,"asset":"AAA","open":100.0,"high":102.0,"low":99.5,"close":101.0,"volume":12.0}\n'
        '{"timestamp":1767574800000,"asset":"AAA","open":101.0,"high":103.0,"low":100.0,"close":102.5,"volume":null}'
    )
    settings = {"columns": {"time": "timestamp"}, "time_is": "open", "bar": "1h", "times": "milliseconds"}
    bars = source(tmp_path, text, "bars.jsonl", **settings).bars()
    assert bars == [
        Bar("AAA", at(1), 101.0, T0, 100.0, 102.0, 99.5, 12.0),
        Bar("AAA", at(2), 102.5, at(1), 101.0, 103.0, 100.0),
    ]


def test_json_lines_with_numbers_written_as_text_are_read(tmp_path):
    text = '{"time": "2026-01-05T00:00:00Z", "close": "101.50", "volume": "1e3"}\n'
    [bar] = source(tmp_path, text, "bars.jsonl", asset="AAA", time_is="close").bars()
    assert (bar.close, bar.volume) == (101.5, 1000.0)


@pytest.mark.parametrize(
    "written_as, times",
    [
        ("1767571200", "seconds"),
        ("1767571200.0", "seconds"),
        ("1767571200000", "milliseconds"),
        ("1767571200000000", "microseconds"),
        ("2026-01-05T00:00:00Z", "iso"),
        ("2026-01-05 00:00:00+00:00", "iso"),
        ("2026-01-05T01:00:00+01:00", "iso"),
        ("2026-01-05T00:00:00.000000Z", "iso"),
    ],
)
def test_a_time_is_read_as_the_source_says_it_is_written(tmp_path, written_as, times):
    [bar] = source(tmp_path, f"time,close\n{written_as},5\n", asset="AAA", time_is="close", times=times).bars()
    assert stamp(bar.at) == T0


def test_a_fraction_of_a_second_is_kept_to_the_microsecond(tmp_path):
    text = "time,close\n1767571200.123456,5\n1767571201.5,6\n"
    bars = source(tmp_path, text, asset="AAA", time_is="close", times="seconds").bars()
    assert [stamp(bar.at) for bar in bars] == ["2026-01-05T00:00:00.123456Z", "2026-01-05T00:00:01.500000Z"]


def test_a_zone_is_for_times_written_without_one(tmp_path):
    text = "time,close\n2026-01-05 09:30:00,5\n2026-01-05T16:30:00+01:00,6\n2026-01-06 00:00,7\n"
    bars = source(tmp_path, text, asset="AAA", time_is="close", zone="-05:00").bars()
    assert [stamp(bar.at) for bar in bars] == ["2026-01-05T14:30:00Z", "2026-01-05T15:30:00Z", "2026-01-06T05:00:00Z"]


@pytest.mark.parametrize("zone", [".5Z", ".999999+00:00", "+0", "UTC", "+25:00", "Z "])
def test_a_zone_is_hours_and_minutes_from_utc_and_nothing_else(tmp_path, zone):
    with pytest.raises(ConfigError) as error:
        source(tmp_path, BARS, zone=zone, **HOURLY)
    assert problems(error.value) == {
        "data.mine.zone": "must be Z, or hours and minutes from UTC such as +00:00 or -05:00"
    }


# A finance site's daily download: one row a day, named by the day alone.
DAILY = "Date,Open,High,Low,Close,Volume\n2026-01-05,100,110,90,105,1000\n2026-01-06,105,111,95,97,900\n"
DAILY_NAMES = {"time": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}


def test_a_day_without_a_time_is_not_taken_as_the_moment_its_bar_closed(tmp_path):
    # Read as the first moment of the day, Monday's close would be known before Monday traded.
    error = refused(tmp_path, DAILY, asset="X", time_is="close", zone="+00:00", columns=DAILY_NAMES)
    says = (
        "is a day without a time, and with time_is: close the bar would be known when its day began: "
        "write the time of the close, or say time_is: open with bar: 1d"
    )
    assert problems(error) == {"line 2: Date": says, "line 3: Date": says}
    again = refused(tmp_path, DAILY, asset="X", time_is="close", bar="1d", zone="+00:00", columns=DAILY_NAMES)
    assert problems(again) == problems(error)


def test_a_day_is_when_a_daily_bar_opens(tmp_path):
    bars = source(tmp_path, DAILY, asset="X", time_is="open", bar="1d", zone="-05:00", columns=DAILY_NAMES).bars()
    assert [(stamp(bar.at), bar.close) for bar in bars] == [
        ("2026-01-06T05:00:00Z", 105.0),
        ("2026-01-07T05:00:00Z", 97.0),
    ]
    assert [stamp(bar.start) for bar in bars] == ["2026-01-05T05:00:00Z", "2026-01-06T05:00:00Z"]


def test_an_item_dated_by_its_day_alone_is_refused(tmp_path):
    news = '{"time": "2026-01-05", "source": "blog", "title": "t"}\n'
    said = problems(refused(tmp_path, news, "news.jsonl", holds="items", zone="+00:00"))
    assert said == {
        "line 1: time": "is a day without a time: write when the item was known, such as 2026-01-05T21:30:00Z"
    }


# -------------------------------------------------------------------- items

NEWS = (
    '{"id": "n-1", "time": "2026-01-05T03:10:00Z", "source": "blog", "asset": "AAA", "title": "A title", '
    '"text": "First line\\nSecond line, with \\u2028 inside"}\n'
    '{"id": 17, "time": "2026-01-05T09:30:00Z", "source": "exchange_notice"}\n'
)


def test_a_file_of_news_items_is_read(tmp_path):
    items = source(tmp_path, NEWS, "news.jsonl", holds="items").items()
    assert items == [
        NewsItem(
            "n-1",
            "2026-01-05T03:10:00Z",
            "blog",
            "AAA",
            title="A title",
            text="First line\nSecond line, with   inside",
            published="2026-01-05T03:10:00Z",
        ),
        NewsItem("17", "2026-01-05T09:30:00Z", "exchange_notice", published="2026-01-05T09:30:00Z"),
    ]


def test_an_item_is_known_at_its_publication_plus_the_feed_s_delay(tmp_path):
    mine = source(tmp_path, NEWS, "news.jsonl", holds="items", delay="15m")
    assert [(stamp(item.published), stamp(item.at)) for item in mine.items()] == [
        ("2026-01-05T03:10:00Z", "2026-01-05T03:25:00Z"),
        ("2026-01-05T09:30:00Z", "2026-01-05T09:45:00Z"),
    ]
    assert [item.id for item in mine.items(end="2026-01-05T03:24:59Z")] == []
    assert [item.id for item in mine.items(end="2026-01-05T03:25:00Z")] == ["n-1"]
    assert mine.bars() == []


def test_items_in_a_csv_file_with_one_feed_and_no_ids(tmp_path):
    text = (
        "published,headline,body\n"
        '2026-01-05T03:10:00Z,"A title, with a comma","Two\nlines"\n'
        "2026-01-05T04:00:00Z,Another,\n"
    )
    settings = {"holds": "items", "feed": "my_feed", "asset": "AAA"}
    columns = {"time": "published", "title": "headline", "text": "body"}
    items = source(tmp_path, text, **settings, columns=columns).items()
    assert [(item.source, item.asset, item.title, item.text) for item in items] == [
        ("my_feed", "AAA", "A title, with a comma", "Two\nlines"),
        ("my_feed", "AAA", "Another", ""),
    ]
    # An item without an id gets one from what it says, so the same file gives the same ids.
    assert all(item.id.startswith("item-") and len(item.id) == 29 for item in items)
    assert len({item.id for item in items}) == 2
    assert [item.id for item in source(tmp_path, text, **settings, columns=columns).items()] == [
        item.id for item in items
    ]


def test_two_different_items_with_one_id_are_refused(tmp_path):
    text = (
        NEWS + '{"id": "n-1", "time": "2026-01-05T05:00:00Z", "source": "blog"}\n' + NEWS.splitlines(keepends=True)[1]
    )
    said = problems(refused(tmp_path, text, "news.jsonl", holds="items"))
    assert said == {"line 3: id": "is a second item n-1, and not the same as the one on line 1"}


# ----------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "old, new, field, says",
    [
        ("101,12", "abc,12", "line 2: close", "must be a number, not 'abc'"),
        ("101,12", ",12", "line 2: close", "is empty"),
        ("101,12", '"1,010",12', "line 2: close", "must be a number, not '1,010'"),
        ("101,12", "0,12", "line 2: close", "must be above 0"),
        ("101,12", "nan,12", "line 2: close", "must be a number, not 'nan'"),
        ("101,12", "1e999,12", "line 2: close", "finite"),
        ("100,102,99.5,101", "100,100.5,99.5,101", "line 2: high", "is below the close"),
        ("100,102,99.5,101", "100,102,100.5,101", "line 2: low", "is above the open"),
        ("101,12", "101,-1", "line 2: volume", "is below 0"),
        (
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:00:00",
            "line 3: time",
            "has no time zone: end it with Z, or with an offset such as +00:00, or give this source a zone",
        ),
        ("2026-01-05T01:00:00Z", "yesterday", "line 3: time", "is not a time"),
        ("2026-01-05T01:00:00Z", "2026-02-30T01:00:00Z", "line 3: time", "is not a time"),
        ("2026-01-05T01:00:00Z", "", "line 3: time", "is empty"),
        ("2026-01-05T01:00:00Z", "9999-12-31T23:30:00Z", "line 3: time", "after the year 9999"),
        ("101,103,100,102.5,8", "101,103,100,102.5", "line 3", "has 5 values, and there are 6 columns"),
        ("101,103,100,102.5,8", "101,103,100,102.5,8,9", "line 3", "has 7 values, and there are 6 columns"),
        ("time,open", "time,time", "line 1", "names the column 'time' twice"),
        ("time,open,high,low,close,volume", "time,open,high,low,last,volume", "line 1", "has no column 'close'"),
        ("101,103,100,102.5,8", '101,103,100,"102.5,8', "line 3", "is not valid CSV"),
    ],
)
def test_a_wrong_line_of_bars_is_refused_with_its_line_and_its_column(tmp_path, old, new, field, says):
    assert old in BARS
    error = refused(tmp_path, BARS.replace(old, new, 1), **HOURLY)
    assert error.source == tmp_path / "data.csv"
    said = problems(error)
    assert field in said and says in said[field], said


def test_a_problem_is_named_by_the_file_s_own_column(tmp_path):
    text = "Date,Last\n2026-01-05,abc\n"
    said = problems(refused(tmp_path, text, asset="AAA", columns={"time": "Date", "close": "Last"}, time_is="close"))
    assert said == {
        "line 2: Date": "is a day without a time, and with time_is: close the bar would be known when its day began: "
        "write the time of the close, or say time_is: open with bar: 1d",
        "line 2: Last": "must be a number, not 'abc'",
    }


def test_a_missing_column_says_which_columns_the_file_has(tmp_path):
    said = problems(refused(tmp_path, "when,price\n2026-01-05T00:00:00Z,5\n", asset="AAA", time_is="close"))
    assert said == {
        "line 1": "has no column 'time' and no column 'close' (it has: when, price): "
        "say which column each is under columns, such as columns: {time: when}"
    }
    named = problems(
        refused(tmp_path, BARS, asset="AAA", time_is="close", columns={"volume": "Volume"}),
    )
    assert named == {"line 1": "has no column 'Volume' (it has: time, open, high, low, close, volume)"}
    no_asset = problems(refused(tmp_path, BARS, time_is="close"))
    assert no_asset == {
        "line 1": "has no column 'asset' (it has: time, open, high, low, close, volume): "
        "say which column it is under columns, or give this source an asset"
    }


def test_every_wrong_line_is_reported_up_to_twenty(tmp_path):
    text = "time,close\n" + "".join(f"2026-01-05T00:{n:02d}:00Z,x{n}\n" for n in range(30))
    error = refused(tmp_path, text, asset="AAA", time_is="close")
    assert len(error.problems) == 21
    assert (error.problems[0].field, error.problems[19].field) == ("line 2: close", "line 21: close")
    assert error.problems[20].message == "and 10 more"


@pytest.mark.parametrize(
    "times, written_as, says",
    [
        ("seconds", "1767571200000", "is too far from 1970 to be seconds: is it written in milliseconds?"),
        ("milliseconds", "1767571200000000", "is too far from 1970 to be milliseconds: is it written in microseconds?"),
        ("microseconds", "9" * 30, "is too far from 1970 to be microseconds"),
        # What gawk prints for 1767571200000.5: twenty minutes before the time it stands for.
        (
            "milliseconds",
            "1.76757e+12",
            "is written with an exponent, which keeps only its first digits: write the number out",
        ),
        ("seconds", "1E9", "is written with an exponent, which keeps only its first digits: write the number out"),
        (
            "seconds",
            "1e-999999999",
            "is written with an exponent, which keeps only its first digits: write the number out",
        ),
        (
            "microseconds",
            "1e30",
            "is written with an exponent, which keeps only its first digits: write the number out",
        ),
        ("milliseconds", "1767571200", "is within three years of 1970 as milliseconds: is it written in seconds?"),
        (
            "microseconds",
            "1767571200000",
            "is within three years of 1970 as microseconds: is it written in milliseconds?",
        ),
        ("milliseconds", "0", "is within three years of 1970 as milliseconds: is it written in seconds?"),
        ("milliseconds", "-5", "is within three years of 1970 as milliseconds: is it written in seconds?"),
        ("seconds", "7" * 65, "must be a number of seconds since 1970, not '" + "7" * 64 + "'"),
        ("seconds", "2026-01-05T00:00:00Z", "must be a number of seconds since 1970, not '2026-01-05T00:00:00Z'"),
        ("seconds", "1767571200.1234567", "has more digits than a microsecond"),
        ("microseconds", "1767571200000000.5", "has more digits than a microsecond"),
        ("milliseconds", "nan", "must be a number of milliseconds since 1970, not 'nan'"),
    ],
)
def test_a_counted_time_that_cannot_be_one_is_refused(tmp_path, times, written_as, says):
    said = problems(refused(tmp_path, f"time,close\n{written_as},5\n", asset="AAA", time_is="close", times=times))
    assert said == {"line 2: time": says}


@pytest.mark.parametrize(
    "written_as, says",
    [
        ("9" * 400, "is too far from 1970 to be seconds: is it written in milliseconds?"),
        ("-" + "9" * 400, "is too far from 1970 to be seconds: is it written in milliseconds?"),
        ("NaN", "must be a number of seconds since 1970, not NaN"),
        ("-Infinity", "must be a number of seconds since 1970, not Infinity"),
        ("true", "must be a number of seconds since 1970, not true or false"),
    ],
)
def test_a_counted_time_in_json_that_cannot_be_one_is_refused(tmp_path, written_as, says):
    line = f'{{"time": {written_as}, "close": 1}}\n'
    said = problems(refused(tmp_path, line, "data.jsonl", asset="AAA", time_is="close", times="seconds"))
    assert said == {"line 1: time": says}


def test_a_counted_time_is_read_as_it_is_written_not_as_a_double_keeps_it(tmp_path):
    # 1767571200.1 is kept by a double as 1767571200.0999999046...: the file says a tenth.
    line = '{"time": 1767571200.1, "close": 1}\n{"time": 1767571201, "close": 2}\n'
    bars = source(tmp_path, line, "data.jsonl", asset="AAA", time_is="close", times="seconds").bars()
    assert [bar.at for bar in bars] == [utc("2026-01-05T00:00:00.1Z"), utc("2026-01-05T00:00:01Z")]


def test_a_whole_number_too_large_to_keep_exactly_is_refused_in_a_csv_file_as_in_json(tmp_path):
    exact = "cannot be kept exactly: a whole number may be at most 2^53 either way"
    text = "time,close,volume\n2026-01-05T00:00:00Z,5,9007199254740993\n2026-01-05T01:00:00Z,5,-" + "1" * 40 + "\n"
    assert problems(refused(tmp_path, text, asset="A", time_is="close")) == {
        "line 2: volume": exact,
        "line 3: volume": exact,
    }
    line = '{"time": "2026-01-05T00:00:00Z", "close": 5, "volume": 9007199254740993}\n'
    assert problems(refused(tmp_path, line, "data.jsonl", asset="A", time_is="close")) == {"line 1: volume": exact}
    kept = "time,close,volume\n2026-01-05T00:00:00Z,5,9007199254740992\n2026-01-05T01:00:00Z,5,000000000000000000012\n"
    assert [bar.volume for bar in source(tmp_path, kept, asset="A", time_is="close").bars()] == [2.0**53, 12.0]


@pytest.mark.parametrize("setting, length", [("bar", "142857143w"), ("delay", "9" * 23 + "w"), ("bar", "5201w")])
def test_a_bar_or_a_delay_of_more_than_a_hundred_years_is_refused(tmp_path, setting, length):
    with pytest.raises(ConfigError) as error:
        source(tmp_path, BARS, **{**HOURLY, setting: length})
    assert problems(error.value) == {f"data.mine.{setting}": "is longer than 5200w, which is a hundred years"}
    assert len(source(tmp_path, BARS, **{**HOURLY, "delay": "5200w"}).bars()) == 3


@pytest.mark.parametrize("name", ["DATA.CSV", ".csv", "data.Csv", "sub/x.y.csv"])
def test_a_csv_file_is_one_by_the_end_of_its_name_however_it_is_written(tmp_path, name):
    assert len(source(tmp_path, BARS, name, **HOURLY).bars()) == 3


def test_a_header_given_for_a_file_must_name_what_is_needed(tmp_path):
    error = refused(tmp_path, "2026-01-05T00:00:00Z,5\n", header=["time", "price"], asset="A", time_is="close")
    assert "the header given for it has no column 'close' (it has: time, price)" in str(error)


def test_values_in_json_are_read_without_the_spaces_around_them(tmp_path):
    line = '{"time": " 2026-01-05T00:00:00Z ", "close": " 5 ", "asset": " AAA "}\n'
    assert source(tmp_path, line, "data.jsonl", time_is="close").bars() == [Bar("AAA", T0, 5.0)]


def test_an_item_without_an_id_gets_one_from_all_that_it_says(tmp_path):
    one = '{"time": "2026-01-05T03:00:00Z", "source": "blog", "title": "Up", "text": "b"}\n'
    other = one.replace("Up", "Down")
    ids = [source(tmp_path, text, "n.jsonl", holds="items").items()[0].id for text in (one, other, one)]
    assert ids[0] == ids[2] != ids[1] and ids[0].startswith("item-")


@pytest.mark.parametrize("ident", ["true", "false", "1.5", "[1]"])
def test_an_item_s_id_is_text_or_a_whole_number(tmp_path, ident):
    line = f'{{"id": {ident}, "time": "2026-01-05T03:00:00Z", "source": "blog"}}\n'
    said = problems(refused(tmp_path, line, "n.jsonl", holds="items"))
    assert list(said) == ["line 1: id"] and said["line 1: id"].startswith("must be text or a whole number, not ")


def test_a_time_that_leaves_the_years_there_are_is_refused_in_words(tmp_path):
    late = '{"time": "9999-12-31T23:30:00Z", "source": "blog"}\n'
    said = problems(refused(tmp_path, late, "n.jsonl", holds="items", delay="1h"))
    assert said == {"line 1: time": "is a time that is known after the year 9999"}
    early = "time,close\n0001-01-01T00:30:00Z,5\n"
    said = problems(refused(tmp_path, early, asset="A", time_is="close", bar="1h"))
    assert said == {
        "line 2: time": "is the time of a bar that begins before the year 1 or is known after the year 9999"
    }


def test_a_high_below_the_open_is_refused_as_one_below_the_close_is(tmp_path):
    text = "time,open,high,low,close\n2026-01-05T00:00:00Z,10,7,4,5\n2026-01-05T01:00:00Z,5,7,4,10\n"
    assert problems(refused(tmp_path, text, **HOURLY)) == {
        "line 2: high": "is below the open",
        "line 3: high": "is below the close",
    }


def test_a_utf_16_file_without_its_mark_is_said_to_be_one(tmp_path):
    error = refused(tmp_path, BARS.encode("utf-16-le"), **HOURLY)
    assert "the file is not UTF-8 text (every other byte is empty, as in UTF-16): save it as UTF-8" in str(error)
    assert "\x00" not in str(error)


def test_a_whole_number_of_thousands_of_digits_is_refused_in_words_about_the_file(tmp_path):
    line = '{"time": "2026-01-05T00:00:00Z", "close": ' + "7" * 5000 + "}\n"
    said = problems(refused(tmp_path, line, "data.jsonl", asset="A", time_is="close"))
    assert said == {"line 1": "is not valid JSON (it holds a whole number of more than 4300 digits)"}


@pytest.mark.parametrize(
    "line, field, says",
    [
        ('{"time": "2026-01-05T00:00:00Z"}', "line 2: close", "is missing"),
        ('{"time": "2026-01-05T00:00:00Z", "close": null}', "line 2: close", "is empty"),
        ('{"time": "2026-01-05T00:00:00Z", "close": true}', "line 2: close", "must be a number, not true or false"),
        ('{"time": "2026-01-05T00:00:00Z", "close": [5]}', "line 2: close", "must be a number, not a list"),
        ('{"time": 20260105, "close": 5}', "line 2: time", "must be text such as 2026-01-05T04:00:00Z, not a number"),
        ('{"time": "2026-01-05T00:00:00Z", "close": 5, "close": 6}', "line 2: close", "is given twice"),
        ('{"time": "2026-01-05T00:00:00Z", "close": 5', "line 2", "is not valid JSON"),
        ("[1, 2]", "line 2", "must be one {...}"),
        ('{"time": "2026-01-05T00:00:00Z", "close": 1e999}', "line 2: close", "finite"),
        ('{"time": "2026-01-05T00:00:00Z", "close": 5, "asset": 7}', "line 2: asset", "must be text, not a number"),
    ],
)
def test_a_wrong_line_of_json_is_refused_with_its_line_and_its_name(tmp_path, line, field, says):
    text = '{"time": "2026-01-04T00:00:00Z", "close": 4, "asset": "AAA"}\n' + line + "\n"
    settings = {"time_is": "close"} if '"asset": 7' in line else {"time_is": "close", "asset": "AAA"}
    if "asset" in settings:
        text = text.replace(', "asset": "AAA"', "")
    said = problems(refused(tmp_path, text, "bars.jsonl", **settings))
    assert field in said and says in said[field], said


@pytest.mark.parametrize(
    "line, field, says",
    [
        ('{"id": "n-1", "source": "blog"}', "line 1: time", "is missing"),
        ('{"id": "n-1", "time": "2026-01-05T00:00:00Z"}', "line 1: source", "is missing"),
        (
            '{"id": "", "time": "2026-01-05T00:00:00Z", "source": "blog", "title": "two\\nlines"}',
            "line 1: title",
            "one line",
        ),
        (
            '{"id": 1.5, "time": "2026-01-05T00:00:00Z", "source": "blog"}',
            "line 1: id",
            "must be text or a whole number",
        ),
        ('{"id": "n-1", "time": "2026-01-05T00:00:00Z", "source": "blog", "text": 5}', "line 1: text", "must be text"),
        ('{"id": "n-1", "time": "2026-01-05T00:00:00Z", "source": 5}', "line 1: source", "must be text, not a number"),
    ],
)
def test_a_wrong_item_is_refused_with_its_line_and_its_name(tmp_path, line, field, says):
    said = problems(refused(tmp_path, line + "\n", "news.jsonl", holds="items"))
    assert field in said and says in said[field], said


def test_a_file_that_is_not_text_is_refused_by_name(tmp_path):
    error = refused(tmp_path, b"time,close\n\xff\xfe\xfa,5\n", **HOURLY)
    assert error.source == tmp_path / "data.csv" and "not UTF-8" in str(error)


def test_an_empty_file_has_no_bars_and_a_file_of_names_alone_has_none_either(tmp_path):
    said = problems(refused(tmp_path, "", **HOURLY))
    assert said == {"": "the file is empty: a CSV file starts with a line that names its columns"}
    assert source(tmp_path, "time,close\n", **HOURLY).bars() == []
    assert source(tmp_path, "", "bars.jsonl", **HOURLY).bars() == []


# ------------------------------------------------------- where the file is


def config_problems(folder: Path, **settings) -> dict[str, str]:
    data = {"mine": {"adapter": "file", **settings}}
    with pytest.raises(ConfigError) as error:
        parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}, folder=folder)
    return {problem.field: problem.message for problem in error.value.problems}


def test_a_file_is_named_from_the_configuration_s_folder_or_by_its_whole_path(tmp_path):
    system = tmp_path / "system"
    system.mkdir()
    write(tmp_path, "system/data/bars.csv", BARS)
    write(tmp_path, "elsewhere/bars.csv", BARS)
    for path in ("data/bars.csv", "../elsewhere/bars.csv", str(tmp_path / "elsewhere" / "bars.csv")):
        data = {"mine": {"adapter": "file", "path": path, **HOURLY}}
        config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}, folder=system)
        assert len(open_sources(config, system)["mine"].bars()) == 3, path


def test_a_file_that_is_not_there_is_refused_when_the_configuration_is_checked(tmp_path):
    write(tmp_path, "data/Bars.csv", BARS)
    assert "file not found" in config_problems(tmp_path, path="data/prices.csv", **HOURLY)["data.mine.path"]
    assert "file not found" in config_problems(tmp_path, path=str(tmp_path / "nowhere.csv"), **HOURLY)["data.mine.path"]
    write(tmp_path, "sub/inner.csv", BARS)
    write(tmp_path, "ok.csv", BARS)
    assert config_problems(tmp_path, path="sub/../ok.csv", **HOURLY) == {
        "data.mine.path": "goes down into a folder and up again (..): write the path without that step"
    }
    # Spelt as on disk, so that the configuration reads the same file on every system.
    assert config_problems(tmp_path, path="data/bars.csv", **HOURLY) == {
        "data.mine.path": "is named 'Bars.csv' on disk: write it with the same capitals"
    }
    assert "write / between folders" in config_problems(tmp_path, path="data\\Bars.csv", **HOURLY)["data.mine.path"]
    assert config_problems(tmp_path, path="data", **HOURLY)["data.mine.path"].startswith("must end in .csv or .jsonl")
    for other in ("data/Bars.json", "data/Bars.txt", "data/Bars.csv.gz", "data/Bars.jsonl.bak"):
        assert config_problems(tmp_path, path=other, **HOURLY)["data.mine.path"].startswith(
            "must end in .csv or .jsonl"
        )
    assert config_problems(tmp_path, path="data/Bars.xlsx", **HOURLY)["data.mine.path"].startswith(
        "must end in .csv or"
    )


def test_a_file_removed_after_the_check_is_refused_by_name_when_it_is_read(tmp_path):
    mine = source(tmp_path, BARS, **HOURLY)
    (tmp_path / "data.csv").unlink()
    with pytest.raises(ConfigError) as error:
        mine.bars()
    assert error.value.source == tmp_path / "data.csv" and "was not found" in str(error.value)


@pytest.mark.parametrize(
    "settings, field, says",
    [
        ({"asset": "AAA"}, "data.mine.time_is", "is required: say whether the time of a bar is its open or its close"),
        ({"asset": "AAA", "time_is": "open"}, "data.mine.bar", "is required with time_is: open"),
        ({"asset": "AAA", "time_is": "middle"}, "data.mine.time_is", "must be 'open' or 'close'"),
        ({**HOURLY, "feed": "blog"}, "data.mine.feed", "is for items"),
        ({"holds": "items", "time_is": "close"}, "data.mine.time_is", "is for bars"),
        ({"holds": "items", "bar": "1h"}, "data.mine.bar", "is for bars"),
        (
            {"holds": "items", "feed": "blog", "columns": {"source": "feed"}},
            "data.mine.columns.source",
            "one or the other",
        ),
        ({**HOURLY, "columns": {"asset": "symbol"}}, "data.mine.columns.asset", "one or the other"),
        (
            {**HOURLY, "columns": {"price": "last"}},
            "data.mine.columns.price",
            "the columns of bars are asset, time, open",
        ),
        ({"holds": "items", "columns": {"close": "c"}}, "data.mine.columns.close", "the columns of items are id, time"),
        ({**HOURLY, "columns": {"close": ""}}, "data.mine.columns.close", "is empty"),
        (
            {**HOURLY, "times": "nanoseconds"},
            "data.mine.times",
            "must be 'iso', 'seconds', 'milliseconds' or 'microseconds'",
        ),
        ({**HOURLY, "times": "seconds", "zone": "Z"}, "data.mine.zone", "is for times written as iso"),
        ({**HOURLY, "zone": "EST"}, "data.mine.zone", "must be Z, or hours and minutes from UTC"),
        ({**HOURLY, "zone": "+25:00"}, "data.mine.zone", "must be Z, or hours and minutes from UTC"),
        ({**HOURLY, "delay": "5s"}, "data.mine.delay", "like 30m"),
        ({**HOURLY, "separator": ";;"}, "data.mine.separator", "must be one character"),
        ({**HOURLY, "separator": '"'}, "data.mine.separator", "must be one character"),
        ({**HOURLY, "header": []}, "data.mine.header", "at least 1"),
        ({**HOURLY, "header": ["time", "time"]}, "data.mine.header", "names 'time' twice"),
        ({**HOURLY, "asset": "A\nA"}, "data.mine.asset", "one line"),
        ({**HOURLY, "colums": {}}, "data.mine.colums", "did you mean 'columns'"),
        ({**HOURLY, "holds": "prices"}, "data.mine.holds", "must be 'bars' or 'items'"),
    ],
)
def test_a_wrong_setting_of_a_file_source_is_refused_with_its_name(tmp_path, settings, field, says):
    write(tmp_path, "data.csv", BARS)
    said = config_problems(tmp_path, path="data.csv", **settings)
    assert field in said and says in said[field], said


def test_a_header_is_for_a_csv_file(tmp_path):
    write(tmp_path, "bars.jsonl", "")
    said = config_problems(tmp_path, path="bars.jsonl", **HOURLY, header=["time", "close"])
    assert said == {"data.mine.header": "is for a CSV file: a line of JSON names its own values"}
    said = config_problems(tmp_path, path="bars.jsonl", **HOURLY, separator=";")
    assert said == {"data.mine.separator": "is for a CSV file: a line of JSON names its own values"}
