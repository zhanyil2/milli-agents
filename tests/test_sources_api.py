"""The user's own API as a source of data: one GET that answers with JSON records.

No test here leaves the machine. The adapter is given a stand-in for the request, and the
request itself is tested against a server that this file starts on 127.0.0.1.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import pytest

from milli_agents.config import ConfigError, parse_config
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
    # A bar named by its open is known a bar later, so the API is asked from a bar before the start.
    assert asked.params == {"symbol": "AAA/USD", "interval": "60", "adjusted": "true", "from": at(1), "to": at(3)}
    assert asked.calls[-1][0].startswith(URL + "?symbol=AAA%2FUSD&interval=60&adjusted=true&from=2026-01-05T01")
    assert asked.headers == {"Authorization": f"Bearer {SECRET}"}


@pytest.mark.parametrize(
    "written_as, start, end",
    [("seconds", "1767574800", "1767582000"), ("milliseconds", "1767574800000", "1767582000000")],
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
    assert asked.params == {"start": "1767574800", "end": "1767582001"}  # no later start, no earlier end


def test_a_delay_moves_the_stretch_that_is_asked_for(tmp_path):
    mine, asked = source(rows(), **HOURLY, delay="30m", window={"start": "from", "end": "to"})
    bars = mine.bars(at(2), at(3))
    assert asked.params == {"from": "2026-01-05T00:30:00Z", "to": at(3)}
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
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.asked.append((self.path, {name.lower(): value for name, value in self.headers.items()}))
                time.sleep(outer.wait)
                status, headers, body = outer.answer
                self.send_response(status)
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


def test_a_redirect_is_not_followed_so_the_key_goes_nowhere_else(server):
    elsewhere = Server()
    try:
        server.answer = (302, {"Location": f"{elsewhere.url}/taken?token=abc"}, b"")
        with pytest.raises(web.Unanswered) as error:
            web.get(f"{server.url}/v1/bars", {"Authorization": f"Bearer {SECRET}"})
        host = elsewhere.url.removeprefix("http://")
        assert str(error.value) == (
            f"answered 302, which sends the request on to {host}: it is not followed, "
            "so that a key goes only to the address you gave"
        )
        assert elsewhere.asked == [] and len(server.asked) == 1
    finally:
        elsewhere.close()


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


def test_an_answer_that_is_too_long_is_not_read_to_its_end(server):
    server.answer = (200, {}, b"x" * 5000)
    with pytest.raises(web.Unanswered, match="answered with more than 4000 bytes: ask for a shorter stretch of time"):
        web.get(server.url, {}, most=4000)
    assert web.get(server.url, {}, most=5000) == b"x" * 5000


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
    assert path == "/v1/bars?symbol=AAA&from=1767571200&to=1767578400"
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
        ("https://data.example.com/v1?apikey=abc", "must end before any ? or #"),
        ("https://data.example.com/v1#bars", "must end before any ? or #"),
        ("https://data.example.com/v1?", "must end before any ? or #"),
        ("http://data.example.com/v1", "must start with https://"),
        ("http://192.168.1.5/v1", "must start with https://"),
        (5, "must be text"),
    ],
)
def test_an_address_that_cannot_be_asked_safely_is_refused(url, says):
    said = config_problems(url=url, **HOURLY)
    assert list(said) == ["data.mine.url"] and says in said["data.mine.url"]


@pytest.mark.parametrize("url", ["http://localhost:8000/bars", "http://127.0.0.1/bars", "http://[::1]:9/bars", URL])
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
