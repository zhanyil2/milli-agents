"""The user's own API as a source of data: one GET that answers with JSON records.

No test here leaves the machine. The adapter is given a stand-in for the request, and the
request itself is tested against a server that this file starts on 127.0.0.1.
"""

from __future__ import annotations

import html
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, quote, quote_plus, urlsplit

import pytest

from milli_agents.config import ConfigError, Problem, parse_config
from milli_agents.journal import stamp, utc
from milli_agents.sources import Bar, DataError, Source, open_sources, web, written

pytestmark = pytest.mark.portability

T0 = "2026-01-05T00:00:00Z"
URL = "https://data.example.com/v1/bars"
HOURLY = {"asset": "AAA", "time_is": "open", "bar": "1h"}
SECRET = "s3cr3t-key-value"


def at(hours: float) -> str:
    return stamp(utc(T0) + timedelta(hours=hours))


def rows(count: int = 3, **changed) -> list[dict]:
    """Hourly bars from T0, each named by its opening time."""
    return [
        {"time": at(n), "open": 100 + n, "high": 102 + n, "low": 99 + n, "close": 101 + n, **changed}
        for n in range(count)
    ]


class Asked:
    """A stand-in for the request: remembers what was asked, and answers with what it was given."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, url: str, headers: dict[str, str]) -> bytes:
        self.calls.append((url, dict(headers)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer if isinstance(self.answer, bytes) else json.dumps(self.answer).encode()

    @property
    def params(self) -> dict[str, str]:
        return dict(parse_qsl(urlsplit(self.calls[-1][0]).query, keep_blank_values=True))

    @property
    def headers(self) -> dict[str, str]:
        return self.calls[-1][1]


def source(answer, now: str = "2026-02-01T00:00:00Z", **settings) -> tuple[Source, Asked]:
    asked = answer if isinstance(answer, Asked) else Asked(answer)
    data = {"mine": {"adapter": "api", "url": URL, **settings}}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})
    return open_sources(config, fetch=asked, now=lambda: utc(now))["mine"], asked


def refused(answer, start=T0, end=None, **settings) -> DataError:
    mine, _ = source(answer, **settings)
    with pytest.raises(DataError) as error:
        mine.bars(start, end or at(10)) if settings.get("holds", "bars") == "bars" else mine.items(start, end or at(10))
    assert error.value.source == "mine" and str(error.value).startswith("data.mine: ")
    return error.value


# ------------------------------------------------------------------ a pull


def test_an_api_s_records_are_read_as_bars(tmp_path):
    mine, asked = source(rows(), **HOURLY)
    assert mine.bars(T0, at(10)) == [
        Bar("AAA", at(1), 101.0, T0, 100.0, 102.0, 99.0),
        Bar("AAA", at(2), 102.0, at(1), 101.0, 103.0, 100.0),
        Bar("AAA", at(3), 103.0, at(2), 102.0, 104.0, 101.0),
    ]
    assert asked.calls == [(URL, {})] and mine.items(T0, at(10)) == []


def test_the_api_is_asked_as_the_settings_say(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    settings = {"params": {"symbol": "AAA/USD", "interval": 60, "adjusted": "true"}, "key_env": "MY_DATA_KEY"}
    mine, asked = source(rows(), **HOURLY, **settings, window={"start": "from", "end": "to"})
    mine.bars(at(2), at(3))
    # A bar named by its open is known a bar later, so the API is asked from a bar before the
    # start. And a second wider at each end, for an API that leaves out what falls on the ends.
    stretch = {"from": "2026-01-05T00:59:59Z", "to": "2026-01-05T03:00:01Z"}
    assert asked.params == {"symbol": "AAA/USD", "interval": "60", "adjusted": "true", **stretch}
    assert asked.calls[-1][0].startswith(URL + "?symbol=AAA%2FUSD&interval=60&adjusted=true&from=2026-01-05T00")
    assert asked.headers == {"Authorization": f"Bearer {SECRET}"}


@pytest.mark.parametrize(
    "written_as, start, end",
    [("seconds", "1767574799", "1767582001"), ("milliseconds", "1767574799999", "1767582000001")],
)
def test_the_stretch_of_time_is_written_as_the_api_takes_it(written_as, start, end):
    window = {"start": "start", "end": "end", "written": written_as}
    mine, asked = source(rows(), asset="AAA", time_is="close", window=window)
    mine.bars(at(1), at(3))
    assert asked.params == {"start": start, "end": end}


def test_a_stretch_that_does_not_fall_on_a_second_is_asked_for_whole(tmp_path):
    window = {"start": "start", "end": "end", "written": "seconds"}
    mine, asked = source(rows(), asset="AAA", time_is="close", window=window)
    mine.bars("2026-01-05T01:00:00.900000Z", "2026-01-05T03:00:00.100000Z")
    assert asked.params == {"start": "1767574799", "end": "1767582002"}  # the whole seconds around it, and one more


def test_a_delay_moves_the_stretch_that_is_asked_for(tmp_path):
    mine, asked = source(rows(), **HOURLY, delay="30m", window={"start": "from", "end": "to"})
    bars = mine.bars(at(2), at(3))
    assert asked.params == {"from": "2026-01-05T00:29:59Z", "to": "2026-01-05T03:00:01Z"}
    assert [stamp(bar.at) for bar in bars] == ["2026-01-05T02:30:00Z"]


@pytest.mark.parametrize(
    "settings, headers, param",
    [
        ({"auth": "bearer"}, {"Authorization": f"Bearer {SECRET}"}, None),
        ({}, {"Authorization": f"Bearer {SECRET}"}, None),
        ({"auth": "header", "key_name": "X-Api-Key"}, {"X-Api-Key": SECRET}, None),
        ({"auth": "query", "key_name": "apikey"}, {}, "apikey"),
    ],
)
def test_the_key_is_sent_the_one_way_the_settings_say(monkeypatch, settings, headers, param):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    mine, asked = source(rows(), **HOURLY, key_env="MY_DATA_KEY", **settings)
    mine.bars(T0, at(10))
    assert asked.headers == headers
    assert asked.params == ({param: SECRET} if param else {})


def test_without_its_key_the_api_is_not_asked(monkeypatch):
    monkeypatch.delenv("MY_DATA_KEY", raising=False)
    mine, asked = source(rows(), **HOURLY, key_env="MY_DATA_KEY")
    with pytest.raises(DataError) as error:
        mine.bars(T0, at(10))
    assert str(error.value) == (
        "data.mine: the environment variable MY_DATA_KEY is not set: it holds the key of this API"
    )
    monkeypatch.setenv("MY_DATA_KEY", "")
    with pytest.raises(DataError, match="MY_DATA_KEY is not set"):
        mine.bars(T0, at(10))
    assert asked.calls == []


def test_a_key_with_a_character_that_a_request_cannot_carry_is_not_sent(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", "cl\u00e9-secr\u00e8te")
    mine, asked = source(rows(), **HOURLY, key_env="MY_DATA_KEY")
    with pytest.raises(DataError) as error:
        mine.bars(T0, at(10))
    assert str(error.value) == (
        "data.mine: the environment variable MY_DATA_KEY holds a character that a request cannot carry"
    )
    assert asked.calls == []


def test_an_answer_that_starts_with_a_byte_order_mark_is_read():
    mine, _ = source(b"\xef\xbb\xbf" + json.dumps(rows()).encode(), **HOURLY)
    assert len(mine.bars(T0, at(10))) == 3


def test_a_stretch_that_reaches_the_first_or_the_last_moment_there_is_is_asked_for_as_far_as_time_goes():
    first, last = "0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"
    for end in (last, "9999-12-31T23:59:59.999999Z"):
        for window in ({}, {"most": 100_000, "pause": 0}):  # in one request, and in parts of eleven years
            window = {"start": "from", "end": "to", **window}
            mine, asked = source(
                Asked(rows()), now=end, **HOURLY, delay="1h", window=window
            )  # asked at the end of time
            assert len(mine.bars(first, end)) == 3
            assert dict(parse_qsl(urlsplit(asked.calls[0][0]).query))["from"] == first
            assert asked.params["to"] == last and len(asked.calls) == (877 if "most" in window else 1)


def test_a_record_with_more_values_than_names_is_refused_as_one_with_fewer_is():
    error = refused([[at(0), 101, 5], [at(1), 102]], asset="AAA", time_is="close", fields=["time", "close"])
    assert error.message == "1 of its 2 records cannot be read"
    assert [(p.field, p.message) for p in error.problems] == [("record 1", "has 3 values, and fields names 2")]


def test_the_records_that_cannot_be_read_are_counted_and_not_their_problems():
    error = refused([{"time": "soon", "close": "high"}, {"time": at(1), "close": 5}], asset="AAA", time_is="close")
    assert error.message == "1 of its 2 records cannot be read" and len(error.problems) == 2


@pytest.mark.parametrize("key", ["two\nlines", "tail ", "a\rb", "bell\x07"])
def test_a_key_that_cannot_be_a_key_is_not_sent(monkeypatch, key):
    monkeypatch.setenv("MY_DATA_KEY", key)
    mine, asked = source(rows(), **HOURLY, key_env="MY_DATA_KEY")
    with pytest.raises(DataError) as error:
        mine.bars(T0, at(10))
    assert "MY_DATA_KEY holds a line end, a control character or a space at its end" in str(error.value)
    assert key not in str(error.value) and asked.calls == []


def test_the_key_is_in_no_message(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    echo = web.Unanswered(f"answered 403 Forbidden: the key {SECRET} is not allowed here")
    for auth in ({}, {"auth": "query", "key_name": "apikey"}):
        mine, _ = source(Asked(echo), **HOURLY, key_env="MY_DATA_KEY", **auth)
        with pytest.raises(DataError) as error:
            mine.bars(T0, at(10))
        said = str(error.value)
        assert SECRET not in said and "apikey=" not in said
        assert said == f"data.mine: {URL} answered 403 Forbidden: the key *** is not allowed here"


# A key with characters that an address, JSON, HTML and a program each write their own way.
ODD = 'k3y/w+th=odd&ch"rs<9>\\z'
ODDER = "sp ce/q&'o\"te\\k3y"  # with a space, and with both kinds of quote


def said_back(key: str) -> dict[str, str]:
    """The ways a server may say a key back, each worked here from what the notation is."""
    in_an_address, in_json = quote(key, safe=""), json.dumps(key)[1:-1]
    return {
        "as it is": key,
        "in an address": in_an_address,
        "in an address, with small letters": re.sub("%[0-9A-F]{2}", lambda found: found[0].lower(), in_an_address),
        "in an address, with its slashes": quote(key),
        "in a form": quote_plus(key),
        "in JSON": in_json,
        "in JSON, with its slashes escaped": in_json.replace("/", "\\/"),
        "in HTML": html.escape(key),
        "in HTML, with its quotes left": html.escape(key, quote=False),
        "as a program writes it": repr(key)[1:-1],
    }


def pieces(key: str, length: int = 5) -> set[str]:
    """Every stretch of `length` characters of the key in any of its forms: none may be shown."""
    return {form[n : n + length] for form in said_back(key).values() for n in range(len(form) - length + 1)}


def shows(text: str, key: str) -> list[str]:
    return sorted(piece for piece in pieces(key) if piece in text)


def test_the_ways_a_key_is_said_back_differ_for_a_key_with_such_characters():
    assert len(set(said_back(ODD).values())) >= 8 and len(set(said_back(SECRET).values())) == 1
    assert len(set(said_back(ODDER).values())) == 10  # each notation writes this one its own way


@pytest.mark.parametrize("how", sorted(said_back(ODD)))
def test_a_key_that_a_refusal_says_back_is_not_shown_however_it_is_written(server, how):
    form = said_back(ODD)[how]
    server.answer = (403, {"Retry-After": f"never, {form}"}, f"the key {form} is not allowed here".encode())
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {"Authorization": f"Bearer {ODD}"}, hide=ODD)
    assert str(error.value) == "answered 403 Forbidden (it asks to wait never, ***): the key *** is not allowed here"
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})  # with nothing to hide, what the server said is shown as it is
    assert form in " ".join(str(error.value).split()) or how == "as a program writes it"
    form = said_back(ODDER)[how]
    server.answer = (403, {"Retry-After": f"never, {form}"}, f"the key {form} is not allowed here".encode())
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {"Authorization": f"Bearer {ODDER}"}, hide=ODDER)
    assert str(error.value) == "answered 403 Forbidden (it asks to wait never, ***): the key *** is not allowed here"


def test_a_key_is_taken_out_in_its_longest_form_first(server):
    # HTML writes a key that ends in & with amp; after it. Taken out as it is first, that would be left.
    key = "tok3n-that-ends-in-&"
    server.answer = (403, {}, f"the key {html.escape(key)} is not allowed here".encode())
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {}, hide=key)
    assert str(error.value) == "answered 403 Forbidden: the key *** is not allowed here"


def test_a_key_said_over_and_over_is_not_shown_in_part_where_the_reading_stops(server):
    # Only the start of a refusal is read. With the key taken out, all that was read fits in
    # the message: so the last of it, where a key may have begun, is left off.
    for key in (SECRET, ODD):
        for lead in range(len(key) + 1):
            server.answer = (400, {}, ("x" * lead + key * 200).encode())
            with pytest.raises(web.Unanswered) as error:
                web.get(server.url, {}, hide=key)
            assert shows(str(error.value), key) == [] and "***" in str(error.value), lead


def test_the_adapter_has_the_key_taken_out_of_a_refusal_before_it_is_cut_to_length(server, monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", ODD)
    data = {"adapter": "api", "url": f"{server.url}/bars", **HOURLY, "key_env": "MY_DATA_KEY"}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": {"mine": data}})
    for before in range(180, 204):  # the cut falls through the key, wherever the key begins
        server.answer = (400, {}, ("e" * before + ODD + " f" * 50).encode())
        with pytest.raises(DataError) as error:
            open_sources(config)["mine"].bars(T0, at(3))
        assert shows(str(error.value), ODD) == [], before


def test_what_is_wrong_with_a_record_cannot_steer_the_terminal_either():
    error = DataError("mine", "1 of its 2 records cannot be read", [Problem("record 1: cl\x1bose", "is \x07 wrong")])
    assert [(p.field, p.message) for p in error.problems] == [("record 1: cl\\x1bose", "is \\x07 wrong")]
    assert all(line.isprintable() for line in str(error).splitlines())


def test_a_short_key_is_taken_out_of_the_name_of_a_column_too(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", "demo")
    error = refused(
        [{"time": at(0), "demo": "x"}], asset="AAA", time_is="close", columns={"close": "demo"}, key_env="MY_DATA_KEY"
    )
    assert [(p.field, p.message) for p in error.problems] == [("record 1: ***", "must be a number, not 'x'")]


def test_a_key_is_not_shown_in_part_where_a_refusal_is_cut_to_length(server):
    # What a server says is cut to 200 characters, and no more than the start of it is read.
    # Wherever the key falls, across the cut or across the end of what is read, none of it shows.
    for key in (SECRET, ODD):
        for form in sorted(set(said_back(key).values())):
            for before in [*range(160, 204), *range(790 - len(form), 815)]:
                server.answer = (
                    400,
                    {"Retry-After": "x" * (before - 150) + form},
                    ("e" * before + form + " f" * 50).encode(),
                )
                with pytest.raises(web.Unanswered) as error:
                    web.get(server.url, {}, hide=key)
                assert shows(str(error.value), key) == [], (form, before)
                assert str(error.value).count("e") >= min(before, 200) - 35  # and what is not the key is still said


def test_a_key_in_the_address_a_redirect_names_is_not_shown(server):
    server.answer = (302, {"Location": f"https://{SECRET}.example.com/next?key={SECRET}"}, b"")
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {}, hide=SECRET)
    assert str(error.value).startswith(
        "answered 302, which sends the request on to ***.example.com: it is not followed"
    )


@pytest.mark.parametrize(
    "auth", [{}, {"auth": "header", "key_name": "X-Api-Key"}, {"auth": "query", "key_name": "apikey"}]
)
@pytest.mark.parametrize("how", sorted(said_back(ODD)))
def test_a_key_that_an_answer_says_back_reaches_no_message(monkeypatch, how, auth):
    monkeypatch.setenv("MY_DATA_KEY", ODD)
    form = said_back(ODD)[how]
    long = "v" * 70 + form  # a value is quoted up to a length: the cut must not leave part of the key
    answers = [
        f'[{{"time": "{at(1)}", "close": 5, "{form}": 1}}, {{"time": "{at(2)}", "close": "{form}"}}]',
        f'[{{"time": "{at(1)}", "close": "{long}"}}, {{"time": "{long}", "close": 1}}, ["{form}"], "{long}"]',
        f'{{"error": "the key {form} is not allowed", "{form}": []}}',
        f'{{"rows": "{long}"}}',
        f'{{"rows": {{"{long}": 1}}}}',
        f"not JSON: {form}",
        f"{form} {form} {form}",
        f'[{{"time": "{at(1)}", "close": 5, "{form}": 1, "{form}": 2}}]',
    ]
    for answer in answers:
        for settings in ({}, {"records": "rows"}, {"records": "rows.inner"}, {"fields": ["time", "close"]}):
            mine, _ = source(answer.encode(), **HOURLY, key_env="MY_DATA_KEY", **auth, **settings)
            with pytest.raises(DataError) as error:
                mine.bars(T0, at(10))
            assert shows(str(error.value), ODD) == [], (answer, settings, str(error.value))
            assert shows(" ".join(f"{p.field} {p.message}" for p in error.value.problems), ODD) == []
            assert "apikey=" not in str(error.value)


def test_a_key_too_short_to_be_looked_for_in_the_data_still_shows_in_no_message(monkeypatch):
    # A key of a few characters is not taken out of the answer before it is read: "demo" may
    # well be a word in it. Whole, it is still taken out of every message.
    monkeypatch.setenv("MY_DATA_KEY", "demo")
    answer = [{"time": at(0), "close": 5, "note": "a demo row"}, {"time": at(1), "close": "demo"}]
    error = refused(answer, asset="AAA", time_is="close", key_env="MY_DATA_KEY", auth="query", key_name="apikey")
    assert [(p.field, p.message) for p in error.problems] == [("record 2: close", "must be a number, not '***'")]
    monkeypatch.setenv("MY_DATA_KEY", "1")  # and a key that the data is full of leaves the data as it is
    mine, _ = source(rows(), **HOURLY, key_env="MY_DATA_KEY")
    assert [bar.close for bar in mine.bars(T0, at(10))] == [101.0, 102.0, 103.0]


@pytest.mark.parametrize(
    "answer, settings",
    [
        ({"demo": []}, {"records": "rows"}),  # an answer without the records' name names what it has
        ({"rows": {"demo": []}}, {"records": "rows.inner"}),
        ("a demo", {}),  # and one that is not a list says what it is
        ({"rows": "a demo"}, {"records": "rows"}),
        ({"demo": 1}, {}),
    ],
)
def test_a_short_key_said_back_where_the_records_should_be_is_not_shown(monkeypatch, answer, settings):
    monkeypatch.setenv("MY_DATA_KEY", "demo")
    error = refused(answer, **HOURLY, key_env="MY_DATA_KEY", **settings)
    assert "demo" not in str(error) and "***" in str(error), str(error)


def test_a_key_of_some_length_is_taken_out_of_an_answer_before_it_is_read(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    answer = [{"time": at(0), "close": 5, "source": f"feed {SECRET}"}, {"time": at(1), "close": 6, "source": "feed"}]
    mine, _ = source(answer, holds="items", key_env="MY_DATA_KEY")
    assert [item.source for item in mine.items(T0, at(10))] == ["feed ***", "feed"]


@pytest.mark.parametrize(
    "name",
    [
        "Host",
        "host",
        "Content-Length",
        "User-Agent",
        "Connection",
        "Accept",
        "Accept-Encoding",
        "Transfer-Encoding",
        "TE",
    ],
)
def test_a_key_is_not_sent_under_a_header_that_says_how_a_request_travels(name):
    said = config_problems(url=URL, **HOURLY, key_env="K", auth="header", key_name=name)
    assert said == {
        "data.mine.key_name": "is a header that every request carries for something else: "
        "name the header your API reads its key from"
    }
    data = {"mine": {"adapter": "api", "url": URL, **HOURLY, "key_env": "K", "auth": "query", "key_name": name}}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})
    assert config.data["mine"].key_name == name  # a parameter may have any name


@pytest.mark.parametrize("name", ["Authorization", "X-Api-Key", "apikey", "X-Host", "Cookie", "Hosts"])
def test_a_key_may_be_sent_under_any_other_header(monkeypatch, name):
    monkeypatch.setenv("K", SECRET)
    mine, asked = source(rows(), **HOURLY, key_env="K", auth="header", key_name=name)
    mine.bars(T0, at(10))
    assert asked.headers == {name: SECRET}


def test_a_name_given_twice_in_one_record_is_refused_and_neither_value_is_taken():
    answer = b'[{"time": "2026-01-05T00:00:00Z", "close": 100, "close": 0.01}]'
    error = refused(answer, asset="AAA", time_is="close")
    assert error.message == "its answer gives 'close' twice in one {...}" and error.problems == []
    nested = b'{"rows": [], "meta": {"page": 1, "page": 2}}'
    assert refused(nested, asset="AAA", time_is="close", records="rows").message == (
        "its answer gives 'page' twice in one {...}"
    )
    once = b'[{"time": "2026-01-05T00:00:00Z", "close": 100}, {"time": "2026-01-05T01:00:00Z", "close": 101}]'
    assert len(source(once, asset="AAA", time_is="close")[0].bars(T0, at(10))) == 2


def test_an_answer_that_is_not_json_is_said_so_in_words_about_the_answer():
    assert refused(b"<html>busy</html>", **HOURLY).message == (
        "its answer is not JSON (Expecting value at character 1): it starts '<html>busy</html>'"
    )
    huge = b'[{"time": "2026-01-05T00:00:00Z", "close": ' + b"7" * 5000 + b"}]"
    assert refused(huge, **HOURLY).message.startswith(
        "its answer is not JSON (it holds a whole number of more than 4300 digits): it starts '[{"
    )
    deep = b"[" * 100_000
    assert refused(deep, **HOURLY).message == "its answer is not JSON: it is nested too deeply"


def test_the_bars_on_both_edges_of_a_stretch_are_asked_for_and_handed_over():
    # An API that picks bars by the time they opened, gives what opened from `from` up to but
    # not at `to`, and names each bar by its close: the first bar of the stretch opened before
    # the stretch began, and the last closes on its very end.
    def api(url, headers):
        asked = dict(parse_qsl(urlsplit(url).query))
        return json.dumps(
            [{"time": at(n + 1), "close": 100 + n} for n in range(24) if asked["from"] <= at(n) < asked["to"]]
        ).encode()

    data = {"adapter": "api", "url": URL, "asset": "AAA", "time_is": "close", "bar": "1h"}
    config = parse_config(
        {
            "purpose": "a test",
            "agents": {"a": {"model": "m"}},
            "data": {"mine": {**data, "window": {"start": "from", "end": "to"}}},
        }
    )
    mine = open_sources(config, fetch=api, now=lambda: utc("2026-02-01T00:00:00Z"))["mine"]
    assert [stamp(bar.at) for bar in mine.bars(at(5), at(8))] == [at(5), at(6), at(7), at(8)]
    # Without the length of a bar there is nothing to go back by, and docs/data.md says to give it.
    config = parse_config(
        {
            "purpose": "a test",
            "agents": {"a": {"model": "m"}},
            "data": {
                "mine": {**{k: v for k, v in data.items() if k != "bar"}, "window": {"start": "from", "end": "to"}}
            },
        }
    )
    mine = open_sources(config, fetch=api, now=lambda: utc("2026-02-01T00:00:00Z"))["mine"]
    assert [stamp(bar.at) for bar in mine.bars(at(5), at(8))] == [at(6), at(7), at(8)]


def test_the_records_may_lie_inside_the_answer():
    answer = {"status": "ok", "data": {"rows": rows(), "next": None}}
    mine, _ = source(answer, **HOURLY, records="data.rows")
    assert len(mine.bars(T0, at(10))) == 3


@pytest.mark.parametrize(
    "answer, records, says",
    [
        ({"data": rows()}, None, "its answer is not a list of records: say where they are with records (it has: data)"),
        ({"data": rows()}, "rows", "its answer has no 'rows' (it has: data)"),
        ({"data": {"rows": 5}}, "data.rows", "what its answer has at data.rows is not a list of records, but a number"),
        (
            {"data": [1, 2]},
            "data.rows",
            "what its answer has at data is a list: records must lead to it by names alone",
        ),
        ("ok", None, "its answer is not a list of records, but the text 'ok'"),
        (
            b"<html>busy</html>",
            None,
            "its answer is not JSON (Expecting value at character 1): it starts '<html>busy</html>'",
        ),
        (b"\xff\xfe\x00", None, "its answer is not UTF-8 text"),
        (b"", None, "its answer is empty"),
        (b"[" * 100_000, None, "its answer is not JSON: it is nested too deeply"),
    ],
)
def test_an_answer_that_is_not_records_is_refused(answer, records, says):
    settings = {**HOURLY, "records": records} if records else HOURLY
    assert refused(answer, **settings).message == says


def test_wrong_records_are_refused_with_their_place_and_the_api_s_own_names():
    answer = [
        {"t": at(0), "c": 101},
        {"t": at(1), "c": "abc"},
        {"t": "soon", "c": 5},
        [at(3), 5],
        {"t": at(0), "c": 102},
    ]
    error = refused(answer, asset="AAA", time_is="close", columns={"time": "t", "close": "c"})
    assert error.message == "4 of its 5 records cannot be read"
    assert [(p.field, p.message) for p in error.problems] == [
        ("record 2: c", "must be a number, not 'abc'"),
        ("record 3: t", "is not a time: write it like 2026-01-05T04:00:00Z"),
        ("record 4", "is a list of values: name them in their order with fields, such as fields: [time, close]"),
        ("record 5", "is a second bar of AAA known at 2026-01-05T00:00:00Z, and not the same as the one on record 1"),
    ]
    assert str(error).splitlines()[:2] == [
        "data.mine: 4 of its 5 records cannot be read",
        "  record 2: c: must be a number, not 'abc'",
    ]


def test_many_wrong_records_are_listed_up_to_twenty():
    error = refused([{"time": at(n), "close": "x"} for n in range(50)], asset="AAA", time_is="close")
    assert error.message == "50 of its 50 records cannot be read"
    assert len(error.problems) == 21 and error.problems[-1].message == "and 30 more"


def test_records_that_are_lists_are_read_by_the_names_given_for_their_values():
    # As an exchange's candles come: the time a bar opened, in seconds, and prices as text.
    candles = [[1767571200 + 3600 * n, "100", "102", "99", str(100 + n), "100.5", "7", 12] for n in range(3)]
    fields = ["time", "open", "high", "low", "close", "vwap", "volume", "count"]
    mine, _ = source(
        {"error": [], "result": {"AAAUSD": candles, "last": 0}},
        **HOURLY,
        times="seconds",
        records="result.AAAUSD",
        fields=fields,
    )
    assert [(stamp(bar.at), bar.open, bar.close, bar.volume) for bar in mine.bars(T0, at(10))] == [
        (at(1), 100.0, 100.0, 7.0),
        (at(2), 100.0, 101.0, 7.0),
        (at(3), 100.0, 102.0, 7.0),
    ]


def test_lists_that_do_not_fit_the_names_given_are_refused():
    answer = [[at(0), 101], [at(1)], "x", {"time": at(3), "close": 5}]
    error = refused(answer, asset="AAA", time_is="close", fields=["time", "close"])
    assert [(p.field, p.message) for p in error.problems] == [
        ("record 2", "has 1 values, and fields names 2"),
        ("record 3", "must be one {...} with names and values, or a list of values"),
    ]
    lacking = refused([[at(0), 101]], asset="AAA", time_is="close", fields=["time", "last"])
    assert lacking.message.startswith("the fields given for it has no column 'close' (it has: time, last)")


def test_the_names_of_a_list_s_values_are_each_given_once():
    said = config_problems(url=URL, **HOURLY, fields=["time", "close", "time"])
    assert said == {"data.mine.fields": "names 'time' twice"}
    assert "data.mine.fields" in config_problems(url=URL, **HOURLY, fields=[])


# ------------------------------------------------------- nothing from the future


def test_a_pull_gives_what_became_known_in_the_stretch_whatever_the_api_sends():
    mine, _ = source(rows(8), **HOURLY)  # the API answers with eight bars whatever it is asked
    assert [stamp(bar.at) for bar in mine.bars(at(2), at(5))] == [at(2), at(3), at(4), at(5)]
    assert mine.bars(at(2), "2026-01-05T02:59:59Z") == mine.bars(at(2), at(2))


def test_a_bar_that_has_not_closed_yet_is_not_handed_over():
    # At 03:30 the API already lists the bar that opened at 03:00, with the price so far.
    mine, _ = source(rows(4), now="2026-01-05T03:30:00Z", **HOURLY)
    assert [stamp(bar.at) for bar in mine.bars(T0, at(24))] == [at(1), at(2), at(3)]
    closed, _ = source(rows(4), now=at(4), **HOURLY)
    assert [stamp(bar.at) for bar in closed.bars(T0, at(24))] == [at(1), at(2), at(3), at(4)]


def test_what_the_api_says_about_later_changes_nothing_known_before():
    mine, _ = source(rows(8), **HOURLY)
    before = written(mine.bars(T0, at(4)), [])
    later = rows(4) + [{"time": at(n), "open": 1, "high": 9000, "low": 1, "close": 5000} for n in range(4, 9)]
    other, _ = source(later, **HOURLY)
    assert written(other.bars(T0, at(4)), []) == before and "5000" not in before


def test_an_api_needs_a_stretch_of_time():
    mine, asked = source(rows(), **HOURLY, window={"start": "from", "end": "to"})
    for start, end in ((None, at(3)), (T0, None), (None, None)):
        with pytest.raises(DataError) as error:
            mine.bars(start, end)
        assert error.value.message == "needs a start and an end: an API is asked for a stretch of time"
    with pytest.raises(DataError, match="its end, 2026-01-05T00:00:00Z, is before its start, 2026-01-05T03:00:00Z"):
        mine.bars(at(3), T0)
    assert asked.calls == []


def test_an_api_of_news_items():
    answer = {"items": [{"id": 7, "time": at(1), "source": "wire", "title": "A title", "text": "Body"}]}
    mine, _ = source(answer, holds="items", records="items", delay="5m")
    [item] = mine.items(T0, at(10))
    assert (item.id, stamp(item.at), stamp(item.published), item.source) == ("7", "2026-01-05T01:05:00Z", at(1), "wire")
    assert mine.bars(T0, at(10)) == []


def test_an_api_that_does_not_answer_is_said_by_its_address_without_what_was_asked(monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    settings = {"params": {"symbol": "AAA"}, "key_env": "MY_DATA_KEY", "auth": "query", "key_name": "apikey"}
    error = refused(web.Unanswered("could not be reached (Name or service not known)"), **HOURLY, **settings)
    assert str(error) == f"data.mine: {URL} could not be reached (Name or service not known)"


# --------------------------------------------------------- the request itself


class Server:
    """A server on 127.0.0.1 that answers as a test tells it to, and remembers what it was asked."""

    def __init__(self):
        self.asked: list[tuple[str, dict[str, str]]] = []
        self.answer = (200, {}, b"[]")
        self.wait = 0.0
        self.plain = False  # True: no headers but those the answer gives, so no Date of the server's own
        self.raw: bytes | None = None  # sent as they are, in place of an answer
        self.dripped, self.drip = b"", 0.0  # then these, one at a time, this many seconds apart
        self.hold = 0.0  # and then the line is held open this long
        self.sent = 0  # how many of them have gone out
        self.hung_up = False  # whether the other side closed the line before they all had
        self.done = threading.Event()  # set when such an answer has ended, one way or the other
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.asked.append((self.path, {name.lower(): value for name, value in self.headers.items()}))
                time.sleep(outer.wait)
                if outer.raw is not None:
                    self.close_connection = True
                    outer.sent, outer.hung_up = 0, False
                    outer.done.clear()
                    try:
                        self.wfile.write(outer.raw)
                        self.wfile.flush()
                        for n in range(len(outer.dripped)):
                            time.sleep(outer.drip)
                            self.wfile.write(outer.dripped[n : n + 1])
                            self.wfile.flush()
                            outer.sent = n + 1
                        time.sleep(outer.hold)
                    except OSError:  # the other side stopped listening
                        outer.hung_up = True
                    finally:
                        outer.done.set()
                    return
                status, headers, body = outer.answer
                (self.send_response_only if outer.plain else self.send_response)(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@pytest.fixture
def server():
    made = Server()
    yield made
    made.close()


def test_a_request_gets_the_answer_and_sends_the_headers_it_was_given(server):
    server.answer = (200, {"Content-Type": "application/json"}, b'[{"a": 1}]')
    assert web.get(f"{server.url}/v1/bars?symbol=AAA", {"X-Api-Key": SECRET}) == b'[{"a": 1}]'
    [(path, headers)] = server.asked
    assert path == "/v1/bars?symbol=AAA" and headers["x-api-key"] == SECRET
    assert headers["user-agent"].startswith("milli-agents/") and headers["accept"] == "application/json"


@pytest.mark.parametrize(
    "answer, says",
    [
        ((404, {}, b'{"error": "no such symbol"}'), 'answered 404 Not Found: {"error": "no such symbol"}'),
        ((500, {}, b""), "answered 500 Internal Server Error"),
        ((429, {"Retry-After": "30"}, b"slow down"), "answered 429 Too Many Requests (it asks to wait 30): slow down"),
        ((401, {}, b"\xff\xfe"), "answered 401 Unauthorized"),
        ((403, {}, b"x" * 5000), "answered 403 Forbidden: " + "x" * 200 + "..."),
    ],
)
def test_an_answer_that_is_a_refusal_is_said_with_what_the_api_said(server, answer, says):
    server.answer = answer
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value) == says


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_no_redirect_is_followed_so_the_key_goes_nowhere_else(server, status):
    elsewhere = Server()
    try:
        server.answer = (status, {"Location": f"{elsewhere.url}/taken?token=abc"}, b"")
        with pytest.raises(web.Unanswered) as error:
            web.get(f"{server.url}/v1/bars", {"Authorization": f"Bearer {SECRET}"})
        host = elsewhere.url.removeprefix("http://")
        assert str(error.value) == (
            f"answered {status}, which sends the request on to {host}: it is not followed, "
            "so that a key goes only to the address you gave"
        )
        assert elsewhere.asked == [] and len(server.asked) == 1
    finally:
        elsewhere.close()


@pytest.mark.parametrize(
    "status, location, says",
    [
        (302, "http://[bad/", "answered 302, which sends the request on to another address: it is not followed"),
        (307, "", "answered 307, which sends the request on to another address: it is not followed"),
        (300, "http://[bad/", "answered 300 Multiple Choices"),  # these three send a request nowhere
        (304, "http://127.0.0.1:9/x", "answered 304 Not Modified"),
        (305, "http://127.0.0.1:9/", "answered 305 Use Proxy"),
    ],
)
def test_an_answer_in_the_300s_is_refused_in_words_whatever_address_it_names(server, status, location, says):
    server.answer = (status, {"Location": location} if location else {}, b"")
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value).startswith(says) and len(server.asked) == 1


@pytest.mark.parametrize("status, says", [(201, "201 Created"), (203, "203"), (204, "204 No Content"), (206, "206")])
def test_only_a_plain_200_is_the_answer(server, status, says):
    server.answer = (status, {}, b"" if status == 204 else b"[]")
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value).startswith(f"answered {says}")


def test_the_headers_given_are_the_ones_sent(server):
    web.get(server.url, {"Accept": "text/csv", "User-Agent": "mine/1"})
    assert server.asked[0][1]["accept"] == "text/csv" and server.asked[0][1]["user-agent"] == "mine/1"


def test_a_request_that_cannot_be_made_or_read_is_refused_in_words(server):
    with pytest.raises(web.Unanswered, match=r"^cannot be asked \(Invalid header value"):
        web.get(server.url, {"X-Api-Key": "two\nlines"})
    assert server.asked == []
    server.raw = b"this is not HTTP\r\n\r\n"
    with pytest.raises(web.Unanswered, match=r"^broke off its answer \(BadStatusLine\)$"):
        web.get(server.url, {})


def test_an_answer_shorter_than_it_says_it_is_is_refused(server):
    server.raw = b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n" + b"[]" + b" " * 18
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value) == "broke off its answer after 20 of 1000 bytes"
    server.raw = b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n" + b"[]" + b" " * 18
    assert web.get(server.url, {}).strip() == b"[]"


def test_a_server_that_sends_a_byte_now_and_then_is_not_waited_for_without_end(server):
    # No single wait is long, so `timeout` never runs out: the whole answer has a limit of its own.
    server.raw, server.dripped, server.drip = b"HTTP/1.1 200 OK\r\nContent-Length: 60\r\n\r\n", b"x" * 60, 0.25
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {}, timeout=5, within=1)
    assert str(error.value) == "did not finish its answer within 1 seconds"
    # The reading stops as well: the server finds the line closed long before it has sent it all.
    assert server.done.wait(30) and server.hung_up and server.sent < 30
    server.raw, server.dripped = (
        b"",
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]" + b" " * 20,
    )  # the headers as slowly
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {}, timeout=5, within=1)
    assert str(error.value) == "did not finish its answer within 1 seconds"
    assert server.sent < 30  # said while the headers were still coming, four a second, and not once they all had


def test_of_a_refusal_only_its_start_is_read(server):
    # The server says an error is a million bytes long, sends its start and then nothing more.
    server.raw = (
        b"HTTP/1.1 500 Oh\r\nContent-Length: 1000000\r\nRetry-After: " + b"9" * 300 + b"\r\n\r\n" + b"no " * 400
    )
    server.hold = 3
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {}, timeout=1.5)
    said = str(error.value)
    assert said == f"answered 500 Internal Server Error (it asks to wait {'9' * 40}): {('no ' * 67)[:200]}..."


def test_what_a_server_says_cannot_steer_the_terminal(server):
    server.answer = (500, {}, b"\x1b[2J\x1b[31mboom\x07 \xc2\x9b0m")
    data = {"adapter": "api", "url": f"{server.url}/bars", **HOURLY}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": {"mine": data}})
    with pytest.raises(DataError) as error:
        open_sources(config)["mine"].bars(T0, at(3))
    said = str(error.value)
    assert said.isprintable() and "\\x1b[2J\\x1b[31mboom\\x07" in said and "\\x9b0m" in said


def test_this_machine_is_not_asked_through_a_proxy_which_would_be_handed_the_key(server, monkeypatch):
    proxy = Server()
    try:
        for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, proxy.url)
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        server.answer = (200, {}, b"[]")
        assert web.get(f"{server.url}/v1/bars", {"Authorization": f"Bearer {SECRET}"}) == b"[]"
        assert proxy.asked == [] and len(server.asked) == 1
    finally:
        proxy.close()


NOON = "Sat, 10 Jan 2026 11:59:00 GMT"


@pytest.mark.parametrize(
    "headers, made",
    [
        ({"Date": NOON}, "2026-01-10T11:59:00Z"),
        ({"Date": NOON, "Age": "120"}, "2026-01-10T11:57:00Z"),  # a cache's copy, two minutes old
        ({"Date": NOON, "Age": " 120 "}, "2026-01-10T11:57:00Z"),
        ({"Date": NOON, "Age": "0"}, "2026-01-10T11:59:00Z"),
        ({"Date": "Sat, 10 Jan 2026 13:59:00 +0200"}, "2026-01-10T11:59:00Z"),
        (
            {"Date": NOON, "Age": "946684800"},
            "1996-01-11T11:59:00Z",
        ),  # thirty years: not believed later, where it is read
        ({}, None),
        ({"Date": "yesterday"}, None),
        ({"Date": "Sat, 10 Jan 2026 11:59:00 -0000"}, None),  # a time that names no zone
    ],
)
def test_an_answer_carries_the_moment_it_says_it_was_made(server, headers, made):
    server.plain = True
    server.answer = (200, headers, b"[]")
    answer = web.get(server.url, {})
    assert answer == b"[]" and answer.at == (utc(made) if made else None)


@pytest.mark.parametrize(
    "headers",
    [
        {"Date": NOON, "Age": "soon"},
        {"Date": NOON, "Age": "-60"},
        {"Date": NOON, "Age": "1.5e3"},
        {"Date": NOON, "Age": "12 0"},
        {"Date": NOON, "Age": ""},
        {"Date": NOON, "Age": "9" * 11},  # more than three hundred years
        {"Date": NOON, "Age": "9" * 30},
        {"Date": NOON, "Age": "9" * 5000},
        {"Date": NOON, "Age": "\u00b2"},  # a small raised 2: a digit, and not a number
        {"Date": "Fri, 01 Jan 0100 00:00:00 GMT", "Age": "9" * 10},  # a copy made before the year 1
    ],
)
def test_a_copy_from_a_cache_that_does_not_say_how_old_it_is_is_refused(server, headers):
    # Taken as fresh, an old copy would pass a bar that was still forming off as closed.
    server.plain = True
    server.answer = (200, headers, b"[]")
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value) == "answered from a cache without saying in whole seconds how old its copy is"


@pytest.mark.parametrize("headers", [{"Age": "120"}, {"Date": "yesterday", "Age": "120"}, {"Age": "soon"}])
def test_a_copy_from_a_cache_that_does_not_say_when_it_was_handed_over_is_refused(server, headers):
    server.plain = True
    server.answer = (200, headers, b"[]")
    with pytest.raises(web.Unanswered) as error:
        web.get(server.url, {})
    assert str(error.value) == "answered from a cache without a date: when its copy was made cannot be told"


def test_a_bar_that_closed_after_a_cache_made_its_copy_is_not_taken_from_the_copy(server):
    # Asked at 12:30 by this machine's clock. The cache hands its copy over at 12:01 and says it
    # is two minutes old: made at 11:59, when the bar that opened at 11:00 had not closed.
    rows = [{"time": "2026-01-10T10:00:00Z", "close": 1}, {"time": "2026-01-10T11:00:00Z", "close": 2}]
    data = {"adapter": "api", "url": f"{server.url}/bars", "asset": "AAA", "time_is": "open", "bar": "1h"}
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": {"mine": data}})
    mine = open_sources(config, now=lambda: utc("2026-01-10T12:30:00Z"))["mine"]

    def known(headers):
        server.plain = True
        server.answer = (200, headers, json.dumps(rows).encode())
        return [stamp(bar.at) for bar in mine.bars("2026-01-10T00:00:00Z", "2026-01-10T12:30:00Z")]

    assert known({"Date": "Sat, 10 Jan 2026 12:01:00 GMT", "Age": "120"}) == ["2026-01-10T11:00:00Z"]
    assert known({"Date": "Sat, 10 Jan 2026 12:01:00 GMT"}) == ["2026-01-10T11:00:00Z", "2026-01-10T12:00:00Z"]
    assert known({}) == ["2026-01-10T11:00:00Z", "2026-01-10T12:00:00Z"]  # no date: this machine's clock
    # A date is written in whole seconds, a moment after the bars were read: so a bar counts
    # as closed only where the answer is dated two seconds after its close.
    assert known({"Date": "Sat, 10 Jan 2026 12:00:01 GMT"}) == ["2026-01-10T11:00:00Z"]
    assert known({"Date": "Sat, 10 Jan 2026 12:00:02 GMT"}) == ["2026-01-10T11:00:00Z", "2026-01-10T12:00:00Z"]
    assert known({"Date": "Sat, 10 Jan 2026 12:02:36 GMT", "Age": "156"}) == ["2026-01-10T11:00:00Z"]
    # An answer made before a bar it holds had opened says something that cannot be: by it
    # nothing has closed, and no bar would be handed over, without a word.
    assert known({"Date": "Sat, 10 Jan 2026 10:59:58 GMT"}) == []
    for date in ("Sat, 10 Jan 2026 10:59:57 GMT", "Thu, 01 Jan 1970 00:00:00 GMT", "Mon, 01 Jan 0100 00:00:00 GMT"):
        with pytest.raises(DataError) as error:
            known({"Date": date})
        assert error.value.message.startswith(f"{server.url}/bars says its answer was made at ")
        assert error.value.message.endswith(
            ", and the answer holds a bar that opened after that, at 2026-01-10T11:00:00Z: "
            "one of the two is wrong, so which bars had closed cannot be told"
        )
    with pytest.raises(DataError, match=" says its answer was made at 1996-01-11T12:01:00Z, and the answer holds"):
        known({"Date": "Sat, 10 Jan 2026 12:01:00 GMT", "Age": "946684800"})
    # A date later than this machine's clock does not make a bar known sooner.
    rows.append({"time": "2026-01-10T12:00:00Z", "close": 3})
    assert known({"Date": "Sat, 10 Jan 2026 13:01:00 GMT"}) == ["2026-01-10T11:00:00Z", "2026-01-10T12:00:00Z"]


def test_an_answer_that_is_too_long_is_not_read_to_its_end(server):
    server.answer = (200, {}, b"x" * 5000)
    with pytest.raises(web.Unanswered, match="answered with more than 4000 bytes: ask for a shorter stretch of time"):
        web.get(server.url, {}, most=4000)
    assert web.get(server.url, {}, most=5000) == b"x" * 5000


def test_an_answer_without_end_is_left_as_soon_as_it_is_too_long(server):
    # It says no length, sends more than is taken, and then keeps the line open.
    server.raw, server.hold = b"HTTP/1.1 200 OK\r\n\r\n" + b"x" * 200, 4
    began = time.monotonic()
    with pytest.raises(web.Unanswered, match="^answered with more than 50 bytes: ask for a shorter stretch of time$"):
        web.get(server.url, {}, most=50, timeout=2)
    assert time.monotonic() - began < 1.5


def test_an_address_that_takes_too_long_to_reach_is_said_to_be_slow_and_not_unreachable(monkeypatch):
    def open_(self, request, timeout=None):
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", open_)
    with pytest.raises(web.Unanswered, match="^did not answer within 7 seconds$"):
        web.get("https://data.example.com/v1", {}, timeout=7)


def test_an_api_that_takes_too_long_is_not_waited_for(server):
    server.wait = 1.0
    with pytest.raises(web.Unanswered, match="did not answer within 0.2 seconds"):
        web.get(server.url, {}, timeout=0.2)


def test_an_address_where_nothing_listens_is_said_so():
    closed = Server()
    url = closed.url
    closed.close()
    with pytest.raises(web.Unanswered, match="could not be reached"):
        web.get(url, {}, timeout=20)  # Windows takes two seconds to say that nothing listens


def test_the_adapter_and_the_request_work_together(server, monkeypatch):
    monkeypatch.setenv("MY_DATA_KEY", SECRET)
    server.answer = (200, {}, json.dumps({"rows": rows()}).encode())
    data = {
        "mine": {
            "adapter": "api",
            "url": f"{server.url}/v1/bars",
            **HOURLY,
            "records": "rows",
            "key_env": "MY_DATA_KEY",
            "params": {"symbol": "AAA"},
            "window": {"start": "from", "end": "to", "written": "seconds"},
        }
    }
    config = parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})
    mine = open_sources(config, now=lambda: utc("2026-02-01T00:00:00Z"))["mine"]
    assert [stamp(bar.at) for bar in mine.bars(at(1), at(2))] == [at(1), at(2)]
    [(path, headers)] = server.asked
    assert path == "/v1/bars?symbol=AAA&from=1767571199&to=1767578401"
    assert headers["authorization"] == f"Bearer {SECRET}"
    server.answer = (503, {}, b"down for maintenance")
    with pytest.raises(DataError) as error:
        mine.bars(at(1), at(2))
    assert str(error.value) == f"data.mine: {server.url}/v1/bars answered 503 Service Unavailable: down for maintenance"


# ----------------------------------------------------------------- settings


def config_problems(**settings) -> dict[str, str]:
    data = {"mine": {"adapter": "api", **settings}}
    with pytest.raises(ConfigError) as error:
        parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})
    return {problem.field: problem.message for problem in error.value.problems}


@pytest.mark.parametrize(
    "url, says",
    [
        ("data.example.com/v1", "is not an address"),
        ("ftp://data.example.com/v1", "is not an address"),
        ("https://", "is not an address"),
        ("https://data.example.com:port/v1", "is not an address"),
        ("https://me:pw@data.example.com/v1", "must not hold a name or a password"),
        ("https://me@data.example.com/v1", "must not hold a name or a password"),
        ("http://localhost@data.example.com/v1", "must not hold a name or a password"),
        ("https://data.example.com/v1?apikey=abc", "must end before any ? or #"),
        ("https://data.example.com/v1#bars", "must end before any ? or #"),
        ("https://data.example.com/v1?", "must end before any ? or #"),
        ("http://data.example.com/v1", "must start with https://"),
        ("http://192.168.1.5/v1", "must start with https://"),
        ("http://localhost.example.com/v1", "must start with https://"),
        ("http://127.0.0.1.example.com/v1", "must start with https://"),
        ("http://0.0.0.0/v1", "must start with https://"),
        ("http://[::ffff:192.168.1.5]/v1", "must start with https://"),
        ("http://2130706433/v1", "must start with https://"),  # 127.0.0.1 as one number: not written as an address
        ("https://data.example.com/v1 bars", "holds a space or a character that an address cannot carry"),
        ("https://data.example.com/v1\tbars", "holds a space or a character that an address cannot carry"),
        ("ht\ttp://localhost/v1", "holds a space or a character that an address cannot carry"),
        ("http://local\thost/v1", "holds a space or a character that an address cannot carry"),
        ("https://data.example.com/v1\x7f", "holds a space or a character that an address cannot carry"),
        ("https://d\u00e4ta.example.com/v1", "holds a space or a character that an address cannot carry"),
        ("https://data.example.com/caf\u00e9", "holds a space or a character that an address cannot carry"),
        ("https://[bad/v1", "is not an address"),
        (5, "must be text"),
    ],
)
def test_an_address_that_cannot_be_asked_safely_is_refused(url, says):
    said = config_problems(url=url, **HOURLY)
    assert list(said) == ["data.mine.url"] and says in said["data.mine.url"]


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000/bars",
        "http://LOCALHOST./bars",
        "http://127.0.0.1/bars",
        "http://127.8.9.10:81/bars",
        "http://[::1]:9/bars",
        "http://[::ffff:127.0.0.1]/bars",
        "https://data.example.com/v1/a%20b",
        URL,
    ],
)
def test_an_api_on_this_machine_may_be_read_without_https(url):
    data = {"mine": {"adapter": "api", "url": url, **HOURLY}}
    assert parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data}).data["mine"].url == url


@pytest.mark.parametrize(
    "settings, field, says",
    [
        ({}, "data.mine.url", "is required"),
        ({"url": URL, "asset": "AAA"}, "data.mine.time_is", "is required"),
        (
            {"url": URL, **HOURLY, "key_env": SECRET},
            "data.mine.key_env",
            "the key itself is never written in this file",
        ),
        (
            {"url": URL, **HOURLY, "key_env": "MY KEY"},
            "data.mine.key_env",
            "must be the name of an environment variable",
        ),
        (
            {"url": URL, **HOURLY, "auth": "header"},
            "data.mine.key_env",
            "is required: auth and key_name say how a key is sent",
        ),
        ({"url": URL, **HOURLY, "key_name": "X-Api-Key"}, "data.mine.key_env", "is required"),
        (
            {"url": URL, **HOURLY, "key_env": "K", "auth": "header"},
            "data.mine.key_name",
            "is required with auth: header",
        ),
        ({"url": URL, **HOURLY, "key_env": "K", "auth": "query"}, "data.mine.key_name", "is required with auth: query"),
        ({"url": URL, **HOURLY, "key_env": "K", "key_name": "X"}, "data.mine.key_name", "is for auth: header or query"),
        (
            {"url": URL, **HOURLY, "key_env": "K", "auth": "basic"},
            "data.mine.auth",
            "must be 'bearer', 'header' or 'query'",
        ),
        (
            {"url": URL, **HOURLY, "key_env": "K", "auth": "header", "key_name": "X Key"},
            "data.mine.key_name",
            "letters, digits",
        ),
        ({"url": URL, **HOURLY, "params": {"a": [1]}}, "data.mine.params.a", "must be text or a number"),
        ({"url": URL, **HOURLY, "params": {"a": True}}, "data.mine.params.a", "must be text or a number"),
        ({"url": URL, **HOURLY, "params": ["a"]}, "data.mine.params", "must hold settings"),
        ({"url": URL, **HOURLY, "window": {"from": "start"}}, "data.mine.window.from", "unknown setting"),
        (
            {"url": URL, **HOURLY, "window": {"start": "from", "written": "days"}},
            "data.mine.window.written",
            "must be 'iso'",
        ),
        (
            {"url": URL, **HOURLY, "window": {"start": "to", "end": "to"}},
            "data.mine.window.end",
            "the same parameter as start",
        ),
        (
            {"url": URL, **HOURLY, "params": {"to": 5}, "window": {"end": "to"}},
            "data.mine.window.end",
            "is also under params",
        ),
        ({"url": URL, **HOURLY, "records": ""}, "data.mine.records", "is empty"),
        ({"url": URL, **HOURLY, "records": "data..rows"}, "data.mine.records", "names separated by single dots"),
        ({"url": URL, **HOURLY, "path": "bars.csv"}, "data.mine.path", "unknown setting"),
        ({"url": URL, **HOURLY, "recrods": "data"}, "data.mine.recrods", "did you mean 'records'"),
    ],
)
def test_a_wrong_setting_of_an_api_source_is_refused_with_its_name(settings, field, says):
    said = config_problems(**settings)
    assert field in said and says in said[field], said


def test_a_key_sent_as_a_parameter_cannot_share_its_name_with_another():
    said = config_problems(url=URL, **HOURLY, key_env="K", auth="query", key_name="symbol", params={"symbol": "AAA"})
    assert said == {"data.mine.key_name": "is also under params: the key needs a parameter of its own"}
    for window in ({"start": "from"}, {"end": "from"}):  # where the stretch would be written over the key
        said = config_problems(url=URL, **HOURLY, key_env="K", auth="query", key_name="from", window=window)
        assert said == {"data.mine.key_name": "is also a parameter of window: the key needs a parameter of its own"}
