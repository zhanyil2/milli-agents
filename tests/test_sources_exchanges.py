"""Named exchanges' public candles, and the paging that the `api` adapter does for them.

No test here leaves the machine. Each exchange is played by a stand-in that answers as the
exchange's documentation says it does, from one made-up market: a candle an hour from
`FIRST` on, the last of them still forming at `NOW`.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from urllib.parse import parse_qsl, unquote, urlsplit

import pytest

from milli_agents.cli import main
from milli_agents.config import EXCHANGE_BARS, EXCHANGE_NAMES, ConfigError, parse_config
from milli_agents.journal import digest_of, micro, stamp, utc
from milli_agents.sources import ADAPTERS, Bar, DataError, exchanges, open_sources, web, written

pytestmark = pytest.mark.portability

BAR = timedelta(hours=1)
FIRST = utc("2025-06-01T00:00:00Z")  # the market's first candle opens
NOW = utc("2026-01-10T12:30:00Z")  # half way through a candle
EPOCH = utc("1970-01-01T00:00:00Z")


def candle(opens: datetime, now: datetime = NOW) -> tuple[float, float, float, float, float]:
    """Open, high, low, close and volume of the candle that opens at `opens`, as seen at `now`."""
    n = (opens - FIRST) // BAR
    close = 100.125 + n if opens + BAR > now else 100.5 + n  # a candle that is still forming shows the price so far
    return 100.0 + n, 101.0 + n, 99.0 + n, close, 10.0 + n % 7


def final(bars: list[Bar]) -> bool:
    """Whether none of `bars` is a candle as it stood while it was still forming."""
    return all(bar.close % 1 == 0.5 for bar in bars)


def opening(a: datetime, b: datetime, now: datetime = NOW) -> list[datetime]:
    """When the candles open that open from `a` to `b`, both included, the forming one too."""
    first = max(a, FIRST)
    n = -((FIRST - first) // BAR)  # the first candle at or after `first`
    opens = []
    while FIRST + n * BAR <= min(b, now):
        opens.append(FIRST + n * BAR)
        n += 1
    return opens


def expected(start, end, asset: str, now: datetime = NOW) -> list[Bar]:
    """What a pull must give, worked here from the market itself: each candle that has
    closed by `now`, and whose close falls in the stretch."""
    bars = []
    for opens in opening(utc(start) - BAR, utc(end), now):
        o, h, low, c, v = candle(opens, now)
        if opens + BAR <= now and utc(start) <= opens + BAR <= utc(end):
            bars.append(Bar(asset, opens + BAR, c, opens, o, h, low, v))
    return bars


def seconds_of(moment: datetime) -> int:
    return micro(moment) // 1_000_000


class Fake:
    """An exchange played from the made-up market. Remembers what it was asked."""

    # Whether its answers carry a date. Binance and Coinbase mark no candle as still forming,
    # so theirs must: the stand-ins of the others leave it out, and are read by their marks.
    dated = False

    def __init__(self, now: datetime = NOW, made: datetime | None = None):
        self.now, self.made, self.calls = now, made, []

    def __call__(self, url: str, headers: dict[str, str]) -> bytes:
        assert headers == {}, "an exchange's public address is sent no key, and no header of the user's"
        parts = urlsplit(url)
        assert parts.scheme == "https" and parts.netloc == self.host, url
        asked = dict(parse_qsl(parts.query))
        self.calls.append((unquote(parts.path), asked))
        body = web.Answer(json.dumps(self.answer(unquote(parts.path), asked)).encode())
        # A date is written in whole seconds.
        body.at = self.now.replace(microsecond=0) if self.made is None and self.dated else self.made
        return body


class FakeBinance(Fake):
    host, symbol, dated = "data-api.binance.vision", "BTCUSDT", True

    def answer(self, path, asked):
        assert path == "/api/v3/klines" and asked["interval"] == "1h" and int(asked["limit"]) <= 1000
        if asked["symbol"] != self.symbol:
            raise web.Unanswered('answered 400 Bad Request: {"code":-1121,"msg":"Invalid symbol."}')
        a = EPOCH + timedelta(milliseconds=int(asked["startTime"]))
        b = EPOCH + timedelta(milliseconds=int(asked["endTime"]))
        rows = []
        for opens in opening(a, b, self.now)[: int(asked["limit"])]:  # oldest first, and no more than the limit
            o, h, low, c, v = candle(opens, self.now)
            ms = micro(opens) // 1000
            closes = ms + 3_600_000 - 1
            rows.append(
                [ms, f"{o:.8f}", f"{h:.8f}", f"{low:.8f}", f"{c:.8f}", f"{v:.8f}", closes, "0", 5, "0", "0", "0"]
            )
        return rows


class FakeCoinbase(Fake):
    host, symbol, dated = "api.exchange.coinbase.com", "BTC-USD", True

    def answer(self, path, asked):
        if path != f"/products/{self.symbol}/candles":
            raise web.Unanswered('answered 404 Not Found: {"message":"NotFound"}')
        assert asked["granularity"] == "3600"
        a, b = utc(asked["start"]), utc(asked["end"])
        if (b - a) / BAR > 300:
            said = "granularity too small for the requested time range. Count of aggregations requested exceeds 300"
            raise web.Unanswered(f'answered 400 Bad Request: {{"message":"{said}"}}')
        rows = []
        for opens in reversed(opening(a, b, self.now)):  # newest first
            o, h, low, c, v = candle(opens, self.now)
            rows.append([seconds_of(opens), low, h, o, c, v])
        return rows


class FakeKraken(Fake):
    host, symbol = "api.kraken.com", "XBTUSD"
    gives_the_candle_at_since = False  # Kraken's guide and its reference do not say the same about this

    def answer(self, path, asked):
        assert path == "/0/public/OHLC" and asked["interval"] == "60"
        if asked["pair"] != self.symbol:
            return {"error": ["EQuery:Unknown asset pair"]}
        every = opening(FIRST, self.now, self.now)
        kept = every[-721:]  # the last 720 that are committed, and the one that is forming
        rows = []
        for opens in kept:
            if seconds_of(opens) > int(asked["since"]) - self.gives_the_candle_at_since:
                o, h, low, c, v = candle(opens, self.now)
                vwap = (o + c) / 2  # the price by volume, which is not the close
                rows.append(
                    [seconds_of(opens), f"{o:.1f}", f"{h:.1f}", f"{low:.1f}", f"{c:.1f}", f"{vwap:.2f}", f"{v:.8f}", 5]
                )
        return {"error": [], "result": {"XXBTZUSD": rows, "last": seconds_of(kept[-2])}}


class FakeOkx(Fake):
    host, symbol = "openapi.okx.com", "BTC-USDT"

    def answer(self, path, asked):
        assert path == "/api/v5/market/history-candles" and asked["bar"] == "1H" and int(asked["limit"]) <= 100
        if asked["instId"] != self.symbol:
            said = "Instrument ID, Instrument family, or Underlying does not exist."
            return {"code": "51001", "msg": said, "data": []}
        newer, older = (EPOCH + timedelta(milliseconds=int(asked[name])) for name in ("before", "after"))
        rows = []
        for opens in reversed(opening(newer, older, self.now)):  # newest first, and neither moment itself
            if newer < opens < older and len(rows) < int(asked["limit"]):
                o, h, low, c, v = candle(opens, self.now)
                confirm = "0" if opens + BAR > self.now else "1"
                ms = str(micro(opens) // 1000)
                rows.append([ms, str(o), str(h), str(low), str(c), str(v), str(v * c), str(v * c), confirm])
        return {"code": "0", "msg": "", "data": rows}


class FakeBybit(Fake):
    host, symbol = "api.bybit.com", "BTCUSDT"

    def answer(self, path, asked):
        assert path == "/v5/market/kline" and asked["category"] == "spot" and asked["interval"] == "60"
        said = {"retExtInfo": {}, "time": micro(self.now) // 1000}  # Bybit's own clock
        if asked["symbol"] != self.symbol:
            return {"retCode": 10001, "retMsg": "Not supported symbols", "result": {}, **said}
        a, b = (EPOCH + timedelta(milliseconds=int(asked[name])) for name in ("start", "end"))
        rows = []
        for opens in reversed(opening(a, b, self.now)):  # newest first: the latest of the stretch, up to the limit
            if len(rows) < int(asked["limit"]):
                o, h, low, c, v = candle(opens, self.now)
                rows.append([str(micro(opens) // 1000), str(o), str(h), str(low), str(c), str(v), str(v * c)])
        result = {"category": "spot", "symbol": self.symbol, "list": rows}
        return {"retCode": 0, "retMsg": "OK", "result": result, **said}


FAKES = {"binance": FakeBinance, "bybit": FakeBybit, "coinbase": FakeCoinbase, "kraken": FakeKraken, "okx": FakeOkx}


def system(data: dict):
    return parse_config({"purpose": "a test", "agents": {"a": {"model": "m"}}, "data": data})


def exchange(name: str, fake: Fake | None = None, now: datetime = NOW, **settings):
    fake = fake or FAKES[name]()
    given = {"adapter": name, "symbol": fake.symbol, "bar": "1h", **settings}
    waits: list[float] = []
    mine = open_sources(system({"market": given}), fetch=fake, now=lambda: now, sleep=waits.append)["market"]
    return mine, fake, waits


def hours(n: float) -> datetime:
    return NOW - n * BAR


# Where each stand-in's answer holds its candles, and how it writes the time a candle opens.
ROWS = {
    "binance": lambda found: found,
    "bybit": lambda found: found["result"]["list"],
    "coinbase": lambda found: found,
    "kraken": lambda found: found["result"]["XXBTZUSD"],
    "okx": lambda found: found["data"],
}
PER_SECOND = {"binance": 1000, "bybit": 1000, "coinbase": 1, "kraken": 1, "okx": 1000}
AS_TEXT = {"bybit", "okx"}


def changed(name: str, change, fake: Fake | None = None, **more):
    """The exchange `name`, with each answer of its stand-in passed through `change` first."""
    fake = fake or FAKES[name]()
    answer = fake.answer

    def other(path, asked):
        found = answer(path, asked)
        said = change(found)
        return found if said is None else said

    fake.answer = other
    return exchange(name, fake, **more)[0]


def answering(name: str, found, **more):
    """The exchange `name`, answering `found` whatever it is asked."""
    fake = FAKES[name]()
    fake.answer = lambda path, asked: found
    return exchange(name, fake, **more)[0]


def refusal(mine, start: datetime | None = None, end: datetime = NOW) -> str:
    with pytest.raises(DataError) as error:
        mine.bars(start or hours(10), end)
    assert str(error.value) == f"data.market: {error.value.message}"
    return error.value.message


# ------------------------------------------------------------- the exchanges


@pytest.mark.parametrize("name", sorted(FAKES))
@pytest.mark.parametrize(
    "start, end",
    [
        (hours(5.5), NOW),  # up to now: the candle that is forming is in every answer
        (hours(100), hours(40)),
        (hours(700) + timedelta(minutes=17), hours(1.5) + timedelta(seconds=1)),
        (hours(48.5), hours(48.5)),  # a moment at which a candle closed
        (hours(48), hours(48)),  # and one at which none did
        (hours(2), NOW + 5 * BAR),  # past now: nothing from the future
    ],
)
def test_an_exchange_s_bars_are_the_candles_that_closed_in_the_stretch(name, start, end):
    mine, fake, _ = exchange(name)
    bars = mine.bars(start, end)
    assert bars == expected(start, end, fake.symbol)
    assert final(bars) and mine.items(start, end) == []


@pytest.mark.parametrize("name", ["kraken", "okx"])
def test_a_candle_the_exchange_marks_as_final_is_known_at_the_moment_it_closes_and_not_before(name):
    closes = utc("2026-01-10T12:00:00Z")
    for now, last in [(closes, closes), (closes - timedelta(microseconds=1), closes - BAR)]:
        mine, fake, _ = exchange(name, FAKES[name](now=now), now=now)
        bars = mine.bars(closes - 5 * BAR, closes + BAR)
        assert (
            bars == expected(closes - 5 * BAR, closes + BAR, fake.symbol, now) and bars[-1].at == last and final(bars)
        )


@pytest.mark.parametrize("name", ["binance", "bybit", "coinbase"])
def test_a_candle_without_a_mark_is_taken_once_the_answer_is_dated_two_seconds_after_its_close(name):
    # Binance, Coinbase and Bybit give the candle that is still forming like any other. What tells
    # it apart is when the answer was made. That is said in whole seconds, and a moment after the
    # candles were read: so a candle counts as closed once the answer is dated two seconds later.
    closes, soon = utc("2026-01-10T12:00:00Z"), timedelta(seconds=2)
    for after, last in [(soon, closes), (soon - timedelta(milliseconds=1), closes - BAR)]:
        there = closes + after  # the exchange's clock. This machine's clock is an hour ahead of it.
        fake = FAKES[name](now=there, made=None if name == "bybit" else there)
        mine, _, _ = exchange(name, fake, now=there + BAR)
        bars = mine.bars(closes - 5 * BAR, closes + BAR)
        assert bars == expected(closes - 5 * BAR, last, fake.symbol, there) and bars[-1].at == last and final(bars)


@pytest.mark.parametrize(
    "name, read, dated, clock",
    [
        # Coinbase's cache made its copy at 11:59:59.9 and hands it over at 12:02:36 as 156 seconds old.
        ("coinbase", "2026-01-10T11:59:59.900000Z", "2026-01-10T12:00:00Z", "2026-01-10T12:02:36.300000Z"),
        # Binance read its candles at 11:59:59.97 and dated its answer 30 milliseconds later.
        ("binance", "2026-01-10T11:59:59.970000Z", "2026-01-10T12:00:00Z", "2026-01-10T12:00:00.020000Z"),
        ("binance", "2026-01-10T11:59:59.970000Z", "2026-01-10T12:00:01Z", "2026-01-10T13:00:00Z"),
    ],
)
def test_an_answer_dated_within_a_second_of_a_close_does_not_pass_a_forming_candle_off_as_closed(
    name, read, dated, clock
):
    mine, _, _ = exchange(name, FAKES[name](now=utc(read), made=utc(dated)), now=utc(clock))
    bars = mine.bars(hours(6), NOW)
    assert final(bars) and stamp(bars[-1].at) == "2026-01-10T11:00:00Z" and len(bars) == 5


@pytest.mark.parametrize("name", ["binance", "coinbase"])
def test_an_answer_without_a_date_is_refused_where_the_exchange_marks_no_forming_candle(name):
    # Without a date only this machine's clock says what has closed, and a clock may be wrong.
    fake = FAKES[name]()
    fake.dated = False
    mine, _, _ = exchange(name, fake)
    address = {"binance": "https://data-api.binance.vision/api/v3/klines"}.get(
        name, "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    )
    assert refusal(mine) == (
        f"{address} did not date its answer, and {EXCHANGE_NAMES[name]} does not mark a candle that is still "
        "forming: which of its candles had closed cannot be told"
    )


@pytest.mark.parametrize("name", ["binance", "bybit", "coinbase"])
def test_an_answer_that_says_it_was_made_before_its_own_candles_opened_is_refused(name):
    # A date in 1970, an age of thirty years, a clock that counts in seconds where milliseconds
    # are expected: by such an answer nothing has closed, and no bar would be handed over.
    long_ago = utc("1996-03-01T00:00:00Z")
    if name == "bybit":
        mine = changed("bybit", lambda found: found.update(time=micro(NOW) // 1_000_000))
        long_ago = EPOCH + timedelta(milliseconds=micro(NOW) // 1_000_000)
    else:
        mine, _, _ = exchange(name, FAKES[name](made=long_ago))
    said = refusal(mine)
    assert said.startswith("https://") and said.endswith(
        f" says its answer was made at {stamp(long_ago)}, and the answer holds a bar that opened after that, at "
        f"{stamp(hours(0.5))}: one of the two is wrong, so which bars had closed cannot be told"
    )
    if name == "bybit":
        # The same where the answer is dated as well, as one that was handed on is: the earlier of the two counts.
        fake = FakeBybit()
        fake.dated = True
        handed_on = changed("bybit", lambda found: found.update(time=micro(NOW) // 1_000_000), fake)
        assert refusal(handed_on) == said


def test_a_market_is_written_into_coinbase_s_address_as_one_part_of_it():
    seen = []

    def fetch(url, headers):
        seen.append(url)
        body = web.Answer(b"[]")
        body.at = NOW
        return body

    given = {"adapter": "coinbase", "symbol": "BTC/USD", "bar": "1h"}
    mine = open_sources(system({"market": given}), fetch=fetch, now=lambda: NOW)["market"]
    assert mine.bars(hours(5), NOW) == []
    assert seen[0].startswith("https://api.exchange.coinbase.com/products/BTC%2FUSD/candles?granularity=3600&")


@pytest.mark.parametrize("name, most", [("binance", 1000), ("bybit", 1000), ("coinbase", 300), ("okx", 100)])
def test_a_long_stretch_is_asked_in_parts_no_larger_than_the_exchange_gives(name, most):
    mine, fake, waits = exchange(name)
    start, end = hours(3000) - timedelta(minutes=30), hours(3)
    bars = mine.bars(start, end)
    assert bars == expected(start, end, fake.symbol) and len(bars) == 2998
    parts = -(-2999 // most)
    assert len(fake.calls) in (parts, parts + 1)
    assert waits == [0.25] * (len(fake.calls) - 1)


def test_a_stretch_from_before_the_market_began_gives_what_there_is():
    mine, fake, _ = exchange("binance")
    start = FIRST - 400 * BAR
    assert mine.bars(start, FIRST + 3 * BAR) == expected(start, FIRST + 3 * BAR, "BTCUSDT")
    assert len(mine.bars(start, FIRST + 3 * BAR)) == 3


def test_binance_is_asked_as_its_documentation_says():
    mine, fake, _ = exchange("binance")
    mine.bars(hours(10), hours(2))
    [(path, asked)] = fake.calls
    assert path == "/api/v3/klines"
    assert asked == {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "limit": "1000",
        # A candle is named by its open, an hour before it is known. And a millisecond more at
        # each end, in case Binance leaves out what falls on the moments it is given.
        "startTime": str(micro(hours(11)) // 1000 - 1),
        "endTime": str(micro(hours(2)) // 1000 + 1),
    }


def test_coinbase_is_asked_as_its_documentation_says():
    mine, fake, _ = exchange("coinbase")
    mine.bars(hours(10), hours(2))
    [(path, asked)] = fake.calls
    assert path == "/products/BTC-USD/candles"
    second = timedelta(seconds=1)
    assert asked == {"granularity": "3600", "start": stamp(hours(11) - second), "end": stamp(hours(2) + second)}


def test_okx_is_asked_as_its_documentation_says():
    mine, fake, _ = exchange("okx")
    mine.bars(hours(10), hours(2))
    [(path, asked)] = fake.calls
    assert path == "/api/v5/market/history-candles"
    assert asked == {
        "instId": "BTC-USDT",
        "bar": "1H",
        # OKX's guide says 300 at most and 100 unless asked. 100 is asked for: were the guide
        # wrong about the most, a longer part would come back short without a word.
        "limit": "100",
        "before": str(micro(hours(11)) // 1000 - 1),  # newer than this, and older than that: neither moment itself
        "after": str(micro(hours(2)) // 1000 + 1),
    }


def test_bybit_is_asked_as_its_documentation_says():
    mine, fake, _ = exchange("bybit")
    mine.bars(hours(10), hours(2))
    [(path, asked)] = fake.calls
    assert path == "/v5/market/kline"
    assert asked == {
        "category": "spot",
        "symbol": "BTCUSDT",
        "interval": "60",
        "limit": "1000",
        "start": str(micro(hours(11)) // 1000 - 1),
        "end": str(micro(hours(2)) // 1000 + 1),
    }


@pytest.mark.parametrize("name", sorted(FAKES))
def test_a_clock_that_runs_ahead_gets_no_candle_that_is_still_forming(name):
    # The clock of this machine is an hour ahead: by it the forming candle has closed. Kraken says
    # which candle it committed last, OKX marks each candle, Bybit says what time it is there,
    # and the answers of Binance and Coinbase are dated.
    mine, fake, _ = exchange(name, now=NOW + BAR)
    bars = mine.bars(hours(10), NOW + BAR)
    assert bars == expected(hours(10), NOW, fake.symbol) and final(bars) and len(bars) == 10


def test_kraken_is_asked_once():
    mine, fake, waits = exchange("kraken")
    assert mine.bars(hours(10), NOW) == expected(hours(10), NOW, "XBTUSD") and waits == []
    [(path, asked)] = fake.calls
    assert path == "/0/public/OHLC" and asked["pair"] == "XBTUSD" and asked["interval"] == "60"
    assert int(asked["since"]) < seconds_of(hours(11))


def test_kraken_does_not_pass_off_its_last_720_bars_as_the_whole_stretch():
    mine, fake, _ = exchange("kraken")
    with pytest.raises(DataError) as error:
        mine.bars(hours(1000), NOW)
    oldest = opening(FIRST, NOW)[-721]
    assert error.value.message == (
        f"Kraken gives the last 720 bars only, and they start at {stamp(oldest)}: the stretch asked for starts "
        f"before them. Ask from {stamp(oldest + BAR)} on, or read older bars from a file"
    )
    assert mine.bars(oldest + BAR, NOW) == expected(oldest + BAR, NOW, "XBTUSD")
    assert len(mine.bars(oldest + BAR, NOW)) == 720
    # A stretch is refused only when a bar of it is missing: no bar closed in the hour before these.
    assert len(mine.bars(oldest + timedelta(microseconds=1), NOW)) == 720
    # At `oldest` one did, the bar that opened an hour earlier, and Kraken no longer gives it.
    with pytest.raises(DataError, match="Kraken gives the last 720 bars only"):
        mine.bars(oldest, NOW)


def test_kraken_s_oldest_candle_is_the_oldest_wherever_it_stands_in_the_answer():
    def newest_first(found):
        found["result"]["XXBTZUSD"].reverse()

    oldest = opening(FIRST, NOW)[-721]
    mine = changed("kraken", newest_first)
    assert mine.bars(oldest + BAR, NOW) == expected(oldest + BAR, NOW, "XBTUSD")
    with pytest.raises(DataError, match=f"Kraken gives the last 720 bars only, and they start at {stamp(oldest)}"):
        mine.bars(oldest, NOW)


def test_a_market_younger_than_720_bars_is_given_whole():
    young = FakeKraken(now=FIRST + 50.5 * BAR)
    mine, _, _ = exchange("kraken", young, now=young.now)
    assert mine.bars(FIRST - 100 * BAR, young.now) == expected(FIRST, young.now, "XBTUSD", young.now)
    assert len(mine.bars(FIRST - 100 * BAR, young.now)) == 50


@pytest.mark.parametrize(
    "name, says",
    [
        (
            "binance",
            "https://data-api.binance.vision/api/v3/klines answered 400 Bad Request: "
            '{"code":-1121,"msg":"Invalid symbol."}',
        ),
        (
            "coinbase",
            'https://api.exchange.coinbase.com/products/NOSUCH/candles answered 404 Not Found: {"message":"NotFound"}',
        ),
        ("kraken", "Kraken answered: EQuery:Unknown asset pair"),
        ("okx", "OKX answered: 51001 Instrument ID, Instrument family, or Underlying does not exist."),
        ("bybit", "Bybit answered: 10001 Not supported symbols"),
    ],
)
def test_what_an_exchange_says_about_a_wrong_market_is_said_on(name, says):
    mine, _, _ = exchange(name, symbol="NO-SUCH" if name == "okx" else "NOSUCH")
    with pytest.raises(DataError) as error:
        mine.bars(hours(10), NOW)
    assert str(error.value) == f"data.market: {says}"


def test_an_exchange_s_candles_go_by_the_name_the_system_gives_the_asset():
    mine, _, _ = exchange("coinbase", asset="BTC")
    assert {bar.asset for bar in mine.bars(hours(5), NOW)} == {"BTC"}
    late, _, _ = exchange("coinbase", delay="5m")
    assert [stamp(bar.at) for bar in late.bars(hours(2), hours(1))] == [stamp(hours(1.5) + timedelta(minutes=5))]
    # Known five minutes after its close: at 12:04 the candle that closed at 12:00 is not known yet.
    early, _, _ = exchange("coinbase", delay="5m", now=utc("2026-01-10T12:04:00Z"))
    assert [stamp(bar.at) for bar in early.bars(hours(2), NOW)] == ["2026-01-10T11:05:00Z"]


# ------------------------------- what an exchange sends in another form


def test_the_words_for_a_candle_s_length_are_the_ones_each_exchange_s_guide_gives():
    # Written out again here from the guides. A wrong word asks for candles of another length:
    # where they are longer, they would be stamped as known before they closed.
    m, h, d = 60, 3600, 86400
    assert EXCHANGE_BARS == {
        "binance": {
            m: "1m", 3 * m: "3m", 5 * m: "5m", 15 * m: "15m", 30 * m: "30m", h: "1h", 2 * h: "2h", 4 * h: "4h",
            6 * h: "6h", 8 * h: "8h", 12 * h: "12h", d: "1d", 3 * d: "3d", 7 * d: "1w",
        },
        "bybit": {
            m: "1", 3 * m: "3", 5 * m: "5", 15 * m: "15", 30 * m: "30", h: "60", 2 * h: "120", 4 * h: "240",
            6 * h: "360", 12 * h: "720", d: "D", 7 * d: "W",
        },
        "coinbase": {m: 60, 5 * m: 300, 15 * m: 900, h: 3600, 6 * h: 21600, d: 86400},
        "kraken": {m: 1, 5 * m: 5, 15 * m: 15, 30 * m: 30, h: 60, 4 * h: 240, d: 1440, 7 * d: 10080, 15 * d: 21600},
        # From six hours on, OKX's plain words open a candle by the clock of UTC+8.
        "okx": {
            m: "1m", 3 * m: "3m", 5 * m: "5m", 15 * m: "15m", 30 * m: "30m", h: "1H", 2 * h: "2H", 4 * h: "4H",
            6 * h: "6Hutc", 12 * h: "12Hutc", d: "1Dutc", 2 * d: "2Dutc", 3 * d: "3Dutc", 7 * d: "1Wutc",
        },
    }  # fmt: skip


def moved(name: str, by: timedelta, which=lambda n: True):
    """A change that moves the opening of candles, in the exchange's own way of writing time."""

    def change(found):
        for n, row in enumerate(ROWS[name](found)):
            if which(n):
                opens = int(row[0]) + int(by.total_seconds() * PER_SECOND[name])
                row[0] = str(opens) if name in AS_TEXT else opens
                if name == "binance":
                    row[6] = opens + 3_600_000 - 1

    return change


@pytest.mark.parametrize("name", sorted(FAKES))
def test_candles_that_do_not_open_where_candles_of_that_length_open_are_refused(name):
    # Asked for an hour, an exchange that gave candles of another length would have each one
    # stamped as known an hour after its open, whenever it really closed.
    for which in (lambda n: True, lambda n: n == 2):
        mine = changed(name, moved(name, timedelta(minutes=30), which))
        said = refusal(mine)
        assert said.startswith(f"{EXCHANGE_NAMES[name]} gave a candle that opens at 2026-01-10T") and said.endswith(
            ":30:00Z: candles of 1h do not open there, so it may be giving another length than was asked for"
        )


def test_binance_candles_that_close_later_than_the_length_asked_for_are_refused():
    def change(rows):
        for row in rows:
            row[6] += 4 * 3_600_000  # each says it closes four hours later: candles of five hours

    assert refusal(changed("binance", change)) == (
        f"Binance gave a candle that runs from {stamp(hours(10.5))} to "
        f"{stamp(hours(5.5) - timedelta(milliseconds=1))}, where candles of 1h were asked for"
    )
    forms = [("1768010399999", '"1768010399999"'), (1768010399999.0, "1768010399999.0"), (None, "null")]
    for wrong, shown in [*forms, (-1, "-1"), (10**30, "1" + "0" * 30)]:

        def change(rows, wrong=wrong):
            rows[1][6] = wrong

        assert refusal(changed("binance", change)) == (
            f"candle 2 of Binance's answer does not say when it closes in whole milliseconds: it says {shown}"
        )


def test_a_binance_candle_that_closes_sooner_than_the_length_asked_for_is_refused():
    def change(rows):
        rows[1][6] -= 1_800_000  # it opens where an hour's candle opens, and says it closes after half an hour

    assert refusal(changed("binance", change)) == (
        f"Binance gave a candle that runs from {stamp(hours(9.5))} to "
        f"{stamp(hours(9) - timedelta(milliseconds=1))}, where candles of 1h were asked for"
    )


def test_candles_of_a_day_open_at_midnight_by_utc():
    # Some exchanges have candles of a day that open at 16:00 UTC, midnight in Hong Kong. Asked for
    # the ones that open by UTC, such candles are a day long and a day apart, and still not the ones.
    def fetch(url, headers):
        rows = []
        for day in ("2026-01-05T16:00:00Z", "2026-01-06T16:00:00Z"):
            ms = micro(utc(day)) // 1000
            rows.append([ms, "5", "6", "4", "5.5", "1", ms + 86_400_000 - 1, "0", 5, "0", "0", "0"])
        body = web.Answer(json.dumps(rows).encode())
        body.at = NOW
        return body

    given = {"adapter": "binance", "symbol": "BTCUSDT", "bar": "1d"}
    mine = open_sources(system({"market": given}), fetch=fetch, now=lambda: NOW)["market"]
    assert refusal(mine, utc("2026-01-01T00:00:00Z"), NOW) == (
        "Binance gave a candle that opens at 2026-01-05T16:00:00Z: candles of 1d do not open there, "
        "so it may be giving another length than was asked for"
    )


def weekly(opens: list[str], now: str):
    """Binance asked for candles of a week, answering with ones that open at `opens`."""

    def fetch(url, headers):
        rows = []
        for day in opens:
            ms = micro(utc(day)) // 1000
            rows.append([ms, "5", "6", "4", "5.5", "1", ms + 7 * 86_400_000 - 1, "0", 5, "0", "0", "0"])
        body = web.Answer(json.dumps(rows).encode())
        body.at = utc(now)
        return body

    given = {"adapter": "binance", "symbol": "BTCUSDT", "bar": "1w"}
    return open_sources(system({"market": given}), fetch=fetch, now=lambda: utc(now))["market"]


def test_candles_of_a_week_open_on_the_exchange_s_day_and_all_on_the_same_one():
    # A week at Binance opens on a Monday, which is not a whole number of weeks from 1970.
    mondays = ["2025-12-08T00:00:00Z", "2025-12-15T00:00:00Z", "2025-12-22T00:00:00Z"]
    mine = weekly(mondays, "2026-01-10T12:30:00Z")
    assert [stamp(bar.at) for bar in mine.bars("2025-12-01T00:00:00Z", "2026-01-10T00:00:00Z")] == [
        "2025-12-15T00:00:00Z",
        "2025-12-22T00:00:00Z",
        "2025-12-29T00:00:00Z",
    ]
    mine = weekly([*mondays[:2], "2025-12-23T00:00:00Z"], "2026-01-10T12:30:00Z")
    assert refusal(mine, utc("2025-12-01T00:00:00Z"), utc("2026-01-10T00:00:00Z")) == (
        "Binance gave a candle that opens at 2025-12-23T00:00:00Z: candles of 1w do not open there, "
        "so it may be giving another length than was asked for"
    )


@pytest.mark.parametrize(
    "name, wrong, said",
    [
        ("binance", "1768006800000", 'in whole milliseconds: it begins with "1768006800000"'),
        ("binance", 1768006800000.0, "in whole milliseconds: it begins with 1768006800000.0"),
        ("binance", True, "in whole milliseconds: it begins with true"),
        ("binance", -5, "in whole milliseconds: it begins with -5"),
        ("binance", 10**15, "in whole milliseconds: it begins with 1000000000000000"),
        ("coinbase", "2026-01-10T01:00:00Z", 'in whole seconds: it begins with "2026-01-10T01:00:00Z"'),
        ("coinbase", 1768006800.5, "in whole seconds: it begins with 1768006800.5"),
        ("kraken", 1768006800.0, "in whole seconds: it begins with 1768006800.0"),
        ("kraken", None, "in whole seconds: it begins with null"),
        ("okx", 1768006800000, "in whole milliseconds as text: it begins with 1768006800000"),
        ("okx", "1768006800000.0", 'in whole milliseconds as text: it begins with "1768006800000.0"'),
        ("okx", " 1768006800000", 'in whole milliseconds as text: it begins with " 1768006800000"'),
        ("bybit", 1768006800000, "in whole milliseconds as text: it begins with 1768006800000"),
        ("bybit", "٣", 'in whole milliseconds as text: it begins with "٣"'),
        ("bybit", "9" * 16, f'in whole milliseconds as text: it begins with "{"9" * 16}"'),
        ("bybit", "9" * 5000, f'in whole milliseconds as text: it begins with "{"9" * 79}'),
        ("okx", "0" * 8 + "1768006800000", 'in whole milliseconds as text: it begins with "000000001768006800000"'),
        ("coinbase", 1768006800000, "in whole seconds: it begins with 1768006800000"),  # milliseconds, not seconds
        ("kraken", 1768006800000, "in whole seconds: it begins with 1768006800000"),
    ],
)
def test_a_candle_whose_time_is_not_written_as_the_exchange_writes_it_is_refused(name, wrong, said):
    # Read in any other way, such a candle would slip past what tells a forming candle from the rest.
    def change(found):
        ROWS[name](found)[1][0] = wrong

    assert refusal(changed(name, change)) == (
        f"candle 2 of {EXCHANGE_NAMES[name]}'s answer does not begin with its time {said}"
    )


@pytest.mark.parametrize("name", sorted(FAKES))
def test_a_candle_that_is_not_a_list_of_values_is_refused(name):
    for wrong, kind in (({"t": 5}, "names and values"), ([], "an empty list"), ("candle", "text"), (None, "nothing")):

        def change(found, wrong=wrong):
            ROWS[name](found)[2] = wrong

        assert refusal(changed(name, change)) == (
            f"candle 3 of {EXCHANGE_NAMES[name]}'s answer is {kind}, and not a list of values"
        )


@pytest.mark.parametrize("name, gives", [("binance", 12), ("bybit", 7), ("coinbase", 6), ("kraken", 8), ("okx", 9)])
def test_a_candle_with_a_value_too_few_or_too_many_is_refused_and_not_left_out(name, gives):
    for change, has in ((lambda row: row.pop(), gives - 1), (lambda row: row.append("0"), gives + 1)):

        def other(found, change=change):
            change(ROWS[name](found)[1])

        assert refusal(changed(name, other)) == (
            f"candle 2 of {EXCHANGE_NAMES[name]}'s answer has {has} values, where its guide gives {gives}"
        )


@pytest.mark.parametrize(
    "confirm, shown", [(1, "1"), (0, "0"), (" 1", '" 1"'), ("2", '"2"'), ("", '""'), (None, "null"), (True, "true")]
)
def test_okx_s_mark_for_a_complete_candle_is_read_only_as_okx_writes_it(confirm, shown):
    def change(found):
        found["data"][0][8] = confirm

    assert refusal(changed("okx", change)) == (
        f'candle 1 of OKX\'s answer does not say whether it is complete: its ninth value is {shown}, and not "0" or "1"'
    )


@pytest.mark.parametrize(
    "last, shown",
    [
        ("1768039200", 'last: "1768039200"'),
        (1768039200.0, "last: 1768039200.0"),
        (None, "last: null"),
        (True, "last: true"),
        ("9" * 300, 'last: "' + "9" * 79),  # shown up to a length
    ],
)
def test_kraken_s_last_committed_candle_is_read_only_as_a_whole_number(last, shown):
    def change(found):
        found["result"]["last"] = last

    said = "so the candle that is still forming cannot be told from the rest"
    assert refusal(changed("kraken", change)) == (
        f"Kraken's answer does not say which candle it committed last ({shown}), {said}"
    )
    assert refusal(changed("kraken", lambda found: found["result"].pop("last") and None)) == (
        f"Kraken's answer does not say which candle it committed last (no last), {said}"
    )


@pytest.mark.parametrize(
    "time, shown",
    [("1768048200000", 'time: "1768048200000"'), (1768048200000.0, "time: 1768048200000.0")]
    + [
        (None, "time: null"),
        (True, "time: true"),
        (0, "time: 0"),
        (-5, "time: -5"),
        (10**15, "time: 1000000000000000"),
    ],
)
def test_bybit_s_clock_is_read_only_as_a_whole_number_of_milliseconds(time, shown):
    said = "and Bybit does not mark a candle that is still forming: which of its candles had closed cannot be told"
    assert refusal(changed("bybit", lambda found: found.update(time=time))) == (
        f"Bybit's answer does not say when it was made ({shown}), {said}"
    )
    assert refusal(changed("bybit", lambda found: found.pop("time") and None)) == (
        f"Bybit's answer does not say when it was made (no time), {said}"
    )


NO_PAIR = "Kraken's answer does not hold the candles of one pair under result"
NO_LIST = "Bybit's answer does not hold a list of candles under result.list"
NOT_A_LIST = "Coinbase's answer is names and values, and not the list of candles its guide gives"


@pytest.mark.parametrize(
    "name, found, says",
    [
        ("binance", {"code": -1121, "msg": "Invalid symbol."}, "Binance answered: -1121 Invalid symbol."),
        ("binance", {"code": -1003}, "Binance answered: -1003"),
        ("binance", {"msg": "Way too many requests"}, "Binance answered: Way too many requests"),
        ("binance", {"code": None, "msg": {"a": [1, None]}}, 'Binance answered: {"a": [1, null]}'),
        ("binance", {"rows": []}, "Binance's answer is names and values, and not the list of candles its guide gives"),
        ("binance", None, "Binance's answer is nothing, and not the list of candles its guide gives"),
        ("binance", "soon", "Binance's answer is text, and not the list of candles its guide gives"),
        ("coinbase", {"message": "NotFound"}, "Coinbase answered: NotFound"),
        ("coinbase", {"message": None}, "Coinbase answered: null"),
        ("coinbase", {"error": "x"}, NOT_A_LIST),
        ("coinbase", 5, "Coinbase's answer is a number, and not the list of candles its guide gives"),
        ("coinbase", True, "Coinbase's answer is true or false, and not the list of candles its guide gives"),
        ("kraken", None, "Kraken's answer is nothing, and not the names and values its guide gives"),
        ("kraken", [], "Kraken's answer is a list, and not the names and values its guide gives"),
        ("kraken", {"error": "EGeneral:Too many requests"}, "Kraken answered: EGeneral:Too many requests"),
        ("kraken", {"error": ["EAPI:Rate limit", "EService:Busy"]}, "Kraken answered: EAPI:Rate limit; EService:Busy"),
        ("kraken", {"error": [1, None, {"a": 1}]}, 'Kraken answered: 1; null; {"a": 1}'),
        ("kraken", {"error": ["E" * 500]}, "Kraken answered: " + "E" * 200),
        ("kraken", {"error": ["E" * 150, "F" * 150]}, "Kraken answered: " + "E" * 150 + "; " + "F" * 48),
        ("kraken", {"error": []}, NO_PAIR),
        ("kraken", {"error": [], "result": None}, NO_PAIR),
        ("kraken", {"result": {"last": 5}}, NO_PAIR),
        ("kraken", {"result": {"A": [], "B": [], "last": 5}}, NO_PAIR),
        ("kraken", {"result": {"A": {}, "last": 5}}, NO_PAIR),
        ("okx", [], "OKX's answer is a list, and not the names and values its guide gives"),
        ("okx", {"code": 0, "data": []}, "OKX's answer does not say whether it went well (code: 0)"),
        ("okx", {"code": None, "data": []}, "OKX's answer does not say whether it went well (code: null)"),
        ("okx", {"data": []}, "OKX's answer does not say whether it went well (no code)"),
        ("okx", {"code": "50011", "msg": None}, "OKX answered: 50011"),
        ("okx", {"code": "50011"}, "OKX answered: 50011"),
        ("okx", {"code": "50011", "msg": ["a"]}, 'OKX answered: 50011 ["a"]'),
        ("okx", {"code": "5" * 300, "msg": "m" * 300}, "OKX answered: " + "5" * 200 + " " + "m" * 200),
        ("okx", {"code": "1", "msg": "Operation failed.", "data": []}, "OKX answered: 1 Operation failed."),
        ("okx", {"code": "0"}, "OKX's answer does not hold a list of candles under data"),
        ("okx", {"code": "0", "data": {"a": 1}}, "OKX's answer does not hold a list of candles under data"),
        ("bybit", [], "Bybit's answer is a list, and not the names and values its guide gives"),
        ("bybit", {"retCode": "0", "retMsg": "OK"}, 'Bybit\'s answer does not say whether it went well (retCode: "0")'),
        ("bybit", {"retCode": False}, "Bybit's answer does not say whether it went well (retCode: false)"),
        ("bybit", {"retCode": 0.0}, "Bybit's answer does not say whether it went well (retCode: 0.0)"),
        ("bybit", {"retMsg": "OK"}, "Bybit's answer does not say whether it went well (no retCode)"),
        ("bybit", {"retCode": 10006, "retMsg": None}, "Bybit answered: 10006"),
        ("bybit", {"retCode": 10006, "retMsg": "m" * 300}, "Bybit answered: 10006 " + "m" * 200),
        ("bybit", {"retCode": 0, "time": 5}, NO_LIST),
        ("bybit", {"retCode": 0, "result": [], "time": 5}, NO_LIST),
        ("bybit", {"retCode": 0, "result": {"list": None}}, NO_LIST),
        ("bybit", {"retCode": 0, "result": {"list": {"a": 1}}, "time": 5}, NO_LIST),
        ("bybit", {"retCode": 0, "result": {"list": "soon"}, "time": 5}, NO_LIST),
    ],
)  # fmt: skip
def test_an_answer_in_another_form_than_the_exchange_s_guide_gives_is_refused_in_the_exchange_s_terms(
    name, found, says
):
    assert refusal(answering(name, found)) == says


def test_kraken_s_advice_on_where_to_start_holds_for_a_source_with_a_delay():
    mine, _, _ = exchange("kraken", delay="5m")
    oldest = opening(FIRST, NOW)[-721]
    advised = oldest + BAR + timedelta(minutes=5)
    assert refusal(mine, hours(1000)) == (
        f"Kraken gives the last 720 bars only, and they start at {stamp(oldest)}: the stretch asked for starts "
        f"before them. Ask from {stamp(advised)} on, or read older bars from a file"
    )
    bars = mine.bars(advised, NOW)
    assert len(bars) == 720 and bars[0].at == advised and bars[0].start == oldest


def test_kraken_is_read_the_same_whether_or_not_it_gives_the_candle_that_opens_at_since():
    fake = FakeKraken()
    fake.gives_the_candle_at_since = True
    mine, _, _ = exchange("kraken", fake)
    for start in (hours(10), hours(10.5), hours(10.5) + timedelta(seconds=1)):
        assert mine.bars(start, NOW) == expected(start, NOW, "XBTUSD")


def test_a_kraken_market_one_candle_short_of_a_full_answer_is_given_whole():
    # Kraken's guide says up to 720, and 721 were seen: 720 committed and the one forming. An
    # answer of 720 is taken for a full one too, so that no cut answer passes for a whole market.
    young = FakeKraken(now=FIRST + 718.5 * BAR)  # 718 candles have closed, and one is forming
    mine, _, _ = exchange("kraken", young, now=young.now)
    assert len(mine.bars(FIRST - 100 * BAR, young.now)) == 718
    grown = FakeKraken(now=FIRST + 719.5 * BAR)
    mine, _, _ = exchange("kraken", grown, now=grown.now)
    assert "Kraken gives the last 720 bars only" in refusal(mine, FIRST - 100 * BAR, grown.now)
    assert len(mine.bars(FIRST + BAR, grown.now)) == 719


def test_coinbase_may_give_candles_from_before_the_stretch_and_none_for_an_hour_without_a_trade():
    quiet = {seconds_of(hours(7.5)), seconds_of(hours(4.5))}  # no trade in the hours that opened then
    fake = FakeCoinbase()
    answer = fake.answer

    def as_its_guide_warns(path, asked):
        rows = [row for row in answer(path, asked) if row[0] not in quiet]
        oldest = seconds_of(utc(asked["start"])) // 3600 * 3600
        for back in (1, 2):  # and two candles from before what was asked for
            o, h, low, c, v = candle(EPOCH + timedelta(seconds=oldest - back * 3600))
            rows.append([oldest - back * 3600, low, h, o, c, v])
        return rows

    fake.answer = as_its_guide_warns
    mine, _, _ = exchange("coinbase", fake)
    start, end = hours(650) + timedelta(minutes=30), NOW  # three parts of 300
    wanted = [bar for bar in expected(start, end, "BTC-USD") if seconds_of(bar.start) not in quiet]
    assert mine.bars(start, end) == wanted and len(wanted) == 648 and len(fake.calls) == 3


def test_a_market_that_an_exchange_s_address_cannot_carry_is_refused_in_words(monkeypatch):
    preset = exchanges.Binance.preset
    monkeypatch.setattr(exchanges.Binance, "preset", lambda self, given: {**preset(self, given), "times": "days"})
    with pytest.raises(DataError) as error:
        exchange("binance")
    assert str(error.value).startswith("data.market: Binance cannot be asked that way: times: ")


# --------------------------------------------- no more is asked than can be known


@pytest.mark.parametrize("name", sorted(FAKES))
def test_an_exchange_is_not_asked_for_what_has_not_happened_yet(name):
    mine, fake, waits = exchange(name)
    assert mine.bars(hours(2), NOW + 5000 * BAR) == expected(hours(2), NOW, fake.symbol)
    assert len(fake.calls) == 1 and waits == []
    assert mine.bars(NOW + timedelta(microseconds=1), NOW + 5000 * BAR) == [] and len(fake.calls) == 1
    assert len(mine.bars(NOW, NOW + 5000 * BAR)) == 0 and len(fake.calls) == 2  # at this very moment it is asked


# ------------------------------------------ an answer that was made earlier


def test_a_copy_of_an_answer_made_earlier_says_nothing_about_what_closed_since():
    # An exchange may answer from a cache. This copy was made at 11:59, when the candle that
    # opened at 11:00 was still forming; by this machine's clock, 12:30, that candle has closed.
    made = utc("2026-01-10T11:59:00Z")
    mine, fake, _ = exchange("coinbase", FakeCoinbase(now=made, made=made))
    bars = mine.bars(hours(6), NOW)
    assert bars == expected(hours(6), NOW, "BTC-USD", now=made)
    assert stamp(bars[-1].at) == "2026-01-10T11:00:00Z" and final(bars)


def test_an_answer_dated_after_this_machine_s_clock_does_not_move_the_clock():
    ahead = utc("2026-01-10T14:59:00Z")
    mine, fake, _ = exchange("coinbase", FakeCoinbase(now=NOW, made=ahead))
    assert mine.bars(hours(6), ahead) == expected(hours(6), NOW, "BTC-USD")


# --------------------------------------------- the same, set up by hand


def test_an_exchange_can_be_set_up_by_hand_with_the_api_adapter():
    by_hand = {
        "adapter": "api",
        "url": "https://data-api.binance.vision/api/v3/klines",
        "params": {"symbol": "BTCUSDT", "interval": "1h", "limit": 1000},
        "window": {"start": "startTime", "end": "endTime", "written": "milliseconds", "most": 1000},
        "fields": ["time", "open", "high", "low", "close", "volume", "t", "q", "n", "tb", "tq", "x"],
        "times": "milliseconds",
        "time_is": "open",
        "bar": "1h",
        "asset": "BTCUSDT",
    }
    own = open_sources(system({"market": by_hand}), fetch=FakeBinance(), now=lambda: NOW, sleep=lambda wait: None)
    built_in, _, _ = exchange("binance")
    start, end = hours(2500), NOW
    mine = own["market"].bars(start, end)
    assert mine == built_in.bars(start, end) == expected(start, end, "BTCUSDT")
    assert digest_of(written(mine, [])) == digest_of(written(expected(start, end, "BTCUSDT"), []))


class Counted:
    """An API of hourly bars that gives at most `most` records, and remembers each stretch it was asked for."""

    def __init__(self, most: int, ignores_the_stretch: bool = False, leaves_out_the_ends: bool = False):
        self.most, self.ignores, self.strict, self.asked = most, ignores_the_stretch, leaves_out_the_ends, []

    def __call__(self, url, headers):
        asked = dict(parse_qsl(urlsplit(url).query))
        a, b = EPOCH + timedelta(seconds=int(asked["from"])), EPOCH + timedelta(seconds=int(asked["to"]))
        self.asked.append((a, b))
        opens = opening(hours(30), NOW) if self.ignores else opening(a, b)
        if self.strict:  # an API that gives what is after the start and before the end
            opens = [o for o in opens if a < o < b]
        assert len(opens) <= self.most or self.ignores, "asked for more than the API gives at once"
        return json.dumps([{"time": stamp(o), "close": candle(o)[3]} for o in opens]).encode()


def api(fake, most, **window):
    data = {
        "adapter": "api",
        "url": "https://data.example.com/bars",
        "asset": "AAA",
        "time_is": "open",
        "bar": "1h",
        "window": {"start": "from", "end": "to", "written": "seconds", "most": most, **window},
    }
    waits: list[float] = []
    return open_sources(system({"mine": data}), fetch=fake, now=lambda: NOW, sleep=waits.append)["mine"], waits


@pytest.mark.parametrize("most", [1, 2, 7, 100])
def test_the_parts_of_a_stretch_leave_nothing_out_and_none_holds_more_than_the_api_gives(most):
    fake = Counted(most)  # which fails a request that would get more than `most` bars
    mine, waits = api(fake, most)
    start, end = hours(60) + timedelta(minutes=7, microseconds=3), hours(3) - timedelta(seconds=1, microseconds=5)
    closes = [bar.close for bar in mine.bars(start, end)]
    assert closes == [bar.close for bar in expected(start, end, "AAA")] and len(closes) == 57
    second = timedelta(seconds=1)
    for (_, before), (after, _) in zip(fake.asked, fake.asked[1:], strict=False):
        # Each part is asked a second wider at each end, so two that follow share two moments
        # and no more: a bar that opens on either is given by both, and counted once.
        assert after == before - second
    # Whole seconds, as this API reads time: from a bar before the start and a second more,
    # to the end and a second more.
    assert fake.asked[0][0] == hours(61) + timedelta(minutes=7) - second and fake.asked[-1][1] == hours(3)
    assert all(b - a < most * BAR for a, b in fake.asked) and len(waits) == len(fake.asked) - 1


@pytest.mark.parametrize("leaves_out_the_ends", [True, False])
@pytest.mark.parametrize("most", [1, 3, 24])
def test_no_bar_is_lost_whether_the_api_gives_the_moments_it_is_asked_for_or_leaves_them_out(most, leaves_out_the_ends):
    start, end = hours(60.5), hours(3.5)  # both on the hour, where a bar opens and closes
    fake = Counted(most, leaves_out_the_ends=leaves_out_the_ends)
    mine, _ = api(fake, most)
    bars = mine.bars(start, end)
    assert [bar.at for bar in bars] == [bar.at for bar in expected(start, end, "AAA")] and len(bars) == 58
    assert fake.asked[0][0] == start - BAR - timedelta(seconds=1) and fake.asked[-1][1] == end + timedelta(seconds=1)


@pytest.mark.parametrize("leaves_out_the_ends", [True, False])
def test_a_stretch_asked_in_one_request_loses_no_bar_at_its_ends_either(leaves_out_the_ends):
    start, end = hours(10.5), hours(3.5)
    fake = Counted(1000, leaves_out_the_ends=leaves_out_the_ends)
    data = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "open", "bar": "1h"}
    config = system({"mine": {**data, "window": {"start": "from", "end": "to", "written": "seconds"}}})
    mine = open_sources(config, fetch=fake, now=lambda: NOW)["mine"]
    assert [bar.at for bar in mine.bars(start, end)] == [bar.at for bar in expected(start, end, "AAA")]
    assert fake.asked == [(start - BAR - timedelta(seconds=1), end + timedelta(seconds=1))]


class JustBeforeTheHour:
    """An API of hourly bars, each named by a close that falls a millisecond before the hour.
    It reads time as text, and gives at most `most` records."""

    def __init__(self, most: int, leaves_out_the_ends: bool):
        self.most, self.strict, self.asked = most, leaves_out_the_ends, 0
        self.closes = [opens + BAR - timedelta(milliseconds=1) for opens in opening(hours(150), NOW - BAR)]

    def __call__(self, url, headers):
        asked = dict(parse_qsl(urlsplit(url).query))
        a, b = utc(asked["from"]), utc(asked["to"])
        inside = [c for c in self.closes if (a < c < b if self.strict else a <= c <= b)]
        assert len(inside) <= self.most, "asked for more than the API gives at once"
        self.asked += 1
        return json.dumps([{"time": stamp(c), "close": 5 + self.closes.index(c)} for c in inside]).encode()


@pytest.mark.parametrize("leaves_out_the_ends", [True, False])
@pytest.mark.parametrize("most", [1, 2, 10, 50, 1000])
def test_bars_whose_time_is_not_on_a_whole_second_are_not_lost_between_two_parts(most, leaves_out_the_ends):
    fake = JustBeforeTheHour(most, leaves_out_the_ends)
    data = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "close", "bar": "1h"}
    config = system({"mine": {**data, "window": {"start": "from", "end": "to", "most": most}}})
    mine = open_sources(config, fetch=fake, now=lambda: NOW, sleep=lambda wait: None)["mine"]
    start, end = hours(120.5), hours(20)
    wanted = [close for close in fake.closes if start <= close <= end]
    assert [bar.at for bar in mine.bars(start, end)] == wanted and len(wanted) == 100
    assert fake.asked >= 100 / most


class HalfPastTheSecond:
    """An API of one-minute bars, each named by a close that falls half a second after the
    minute. It reads time in milliseconds, and gives at most `most` records."""

    def __init__(self, most: int, leaves_out_the_ends: bool):
        self.most, self.strict, self.asked = most, leaves_out_the_ends, 0
        self.closes = [hours(3) - n * timedelta(minutes=1) + timedelta(milliseconds=500) for n in range(200, 0, -1)]

    def __call__(self, url, headers):
        asked = dict(parse_qsl(urlsplit(url).query))
        a, b = (EPOCH + timedelta(milliseconds=int(asked[name])) for name in ("from", "to"))
        inside = [c for c in self.closes if (a < c < b if self.strict else a <= c <= b)]
        assert len(inside) <= self.most, "asked for more than the API gives at once"
        self.asked += 1
        return json.dumps([{"time": micro(c) // 1000, "close": 5 + self.closes.index(c)} for c in inside]).encode()


@pytest.mark.parametrize("leaves_out_the_ends", [True, False])
@pytest.mark.parametrize("most", [1, 7])
def test_bars_between_two_whole_seconds_are_not_lost_where_time_is_counted_in_milliseconds(most, leaves_out_the_ends):
    data = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "close", "bar": "1m"}
    window = {"start": "from", "end": "to", "written": "milliseconds", "most": most}
    for late in (0, 1, 2):  # wherever the parts fall against the minute
        fake = HalfPastTheSecond(most, leaves_out_the_ends)
        config = system({"mine": {**data, "times": "milliseconds", "window": window}})
        mine = open_sources(config, fetch=fake, now=lambda: NOW, sleep=lambda wait: None)["mine"]
        start, end = hours(3) - timedelta(minutes=150, seconds=late), hours(3)
        wanted = [close for close in fake.closes if start <= close <= end]
        assert [bar.at for bar in mine.bars(start, end)] == wanted and len(wanted) == 150


def test_a_pull_makes_two_thousand_requests_and_not_one_more():
    # With one bar a part, each part is an hour less two seconds: the seconds it is asked wider.
    step = timedelta(seconds=3598)
    end = hours(3)
    fake = Counted(1)
    mine, waits = api(fake, 1)
    start = end - 2000 * step + BAR  # asked from a bar before the start, which makes 2001 parts
    with pytest.raises(DataError) as error:
        mine.bars(start, end)
    assert error.value.message == (
        f"the stretch from {stamp(start - BAR)} to {stamp(end)} would take 2001 requests of 1 bars each, "
        "and one pull makes at most 2000: ask for a shorter stretch"
    )
    assert fake.asked == [] and waits == []
    start += timedelta(seconds=1)  # a second less, and the last part is not needed
    assert len(mine.bars(start, end)) == len(expected(start, end, "AAA")) and len(fake.asked) == 2000


def test_an_api_is_not_asked_for_what_has_not_happened_yet():
    fake = Counted(10)
    mine, waits = api(fake, 10)
    assert len(mine.bars(hours(15), NOW + 5000 * BAR)) == 15
    assert len(fake.asked) == 2 and fake.asked[-1][1] == NOW + timedelta(seconds=1)
    assert mine.bars(NOW + timedelta(microseconds=1), NOW + 5000 * BAR) == [] and len(fake.asked) == 2


def test_an_api_that_gives_the_same_bars_whatever_it_is_asked_gives_each_once():
    fake = Counted(5, ignores_the_stretch=True)
    mine, _ = api(fake, 5)
    assert [bar.close for bar in mine.bars(hours(20), NOW)] == [bar.close for bar in expected(hours(20), NOW, "AAA")]
    assert len(fake.asked) > 2


def test_two_parts_that_disagree_about_a_bar_are_refused():
    answers = iter([[{"time": stamp(hours(5)), "close": 1}], [{"time": stamp(hours(5)), "close": 2}]])
    mine, _ = api(lambda url, headers: json.dumps(next(answers)).encode(), 3)
    with pytest.raises(DataError) as error:
        mine.bars(hours(6), hours(2))  # five hours with the bar before the start: two parts of three
    assert (
        error.value.message == f"it gave the bar of AAA known at {stamp(hours(4))} twice, and not the same both times"
    )


def test_a_part_that_cannot_be_read_is_named_by_its_stretch():
    def fetch(url, headers):
        a = EPOCH + timedelta(seconds=int(dict(parse_qsl(urlsplit(url).query))["from"]))
        return json.dumps([{"time": stamp(a), "close": "many" if a > hours(20) else 5}]).encode()

    mine, _ = api(fetch, 10)
    end = hours(5) + timedelta(microseconds=300)
    with pytest.raises(DataError) as error:
        mine.bars(hours(30), end)  # asked from 31 hours ago, in parts of ten hours: the third is the wrong one
    # The stretch is named as it was wanted, not as it was rounded to whole seconds for the API.
    assert error.value.message == (
        f"1 of the 1 records it gave for {stamp(hours(11) - timedelta(seconds=4))} to {stamp(end)} cannot be read"
    )
    assert "record 1: close:" in str(error.value)


def test_the_pause_between_two_requests_is_the_one_the_settings_give():
    mine, waits = api(Counted(10), 10, pause=1.5)
    mine.bars(hours(40), hours(3))
    assert waits == [1.5, 1.5, 1.5]
    unhurried, waits = api(Counted(10), 10)
    unhurried.bars(hours(40), hours(3))
    assert waits == [0.25, 0.25, 0.25]
    at_once, waits = api(Counted(10), 10, pause=0)  # and none at all where they say none
    at_once.bars(hours(40), hours(3))
    assert waits == [0, 0, 0]


def test_a_stretch_that_would_take_too_many_requests_is_refused_before_the_first():
    fake = Counted(2)
    mine, waits = api(fake, 2)
    with pytest.raises(DataError) as error:
        mine.bars("2020-01-01T00:00:00Z", NOW)
    assert "requests of 2 bars each, and one pull makes at most 2000: ask for a shorter stretch" in error.value.message
    assert fake.asked == [] and waits == []


def problems(data: dict) -> dict[str, str]:
    with pytest.raises(ConfigError) as error:
        system({"mine": data})
    return {problem.field: problem.message for problem in error.value.problems}


@pytest.mark.parametrize(
    "window, field, says",
    [
        ({"start": "from", "most": 100}, "data.mine.window.most", "needs window.start, window.end and bar"),
        ({"end": "to", "most": 100}, "data.mine.window.most", "needs window.start, window.end and bar"),
        ({"start": "from", "end": "to", "most": 0}, "data.mine.window.most", "greater than or equal to 1"),
        ({"start": "from", "end": "to", "most": 1.5}, "data.mine.window.most", "whole number"),
        ({"start": "from", "end": "to", "most": True}, "data.mine.window.most", "not true or false"),
        (
            {"start": "from", "end": "to", "most": 5, "pause": -1},
            "data.mine.window.pause",
            "greater than or equal to 0",
        ),
        ({"start": "from", "end": "to", "most": 5, "pause": "soon"}, "data.mine.window.pause", "number"),
        ({"start": "from", "end": "to", "ends": "excluded"}, "data.mine.window.ends", "unknown setting"),
        ({"start": "from", "end": "to", "most": 100_001}, "data.mine.window.most", "less than or equal to 100000"),
        (
            {"start": "from", "end": "to", "most": 5, "pause": 60.5},
            "data.mine.window.pause",
            "less than or equal to 60",
        ),
        (
            {"start": "from", "end": "to", "pause": 2},
            "data.mine.window.pause",
            "is the wait between the parts of a long stretch: it needs window.most",
        ),
        (
            {"start": "from", "end": "to", "pause": 0.25},
            "data.mine.window.pause",
            "is the wait between the parts of a long stretch: it needs window.most",
        ),
    ],
)
def test_parts_need_to_know_how_a_stretch_is_asked_for(window, field, says):
    base = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "open", "bar": "1h"}
    said = problems({**base, "window": window})
    assert field in said and says in said[field], said
    no_bar = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "close"}
    said = problems({**no_bar, "window": {"start": "from", "end": "to", "most": 100}})
    assert "needs window.start, window.end and bar" in said["data.mine.window.most"]
    news = {"adapter": "api", "url": "https://data.example.com/news", "holds": "items"}
    said = problems({**news, "window": {"start": "from", "end": "to", "most": 100}})
    assert said == {"data.mine.window.most": "is for bars: a source of items is asked for its stretch in one request"}


def test_the_largest_part_and_the_longest_pause_are_taken_and_a_file_written_out_again_reads_back():
    base = {"adapter": "api", "url": "https://data.example.com/bars", "asset": "AAA", "time_is": "open", "bar": "1h"}
    config = system({"mine": {**base, "window": {"start": "from", "end": "to", "most": 100_000, "pause": 60}}})
    assert config.data["mine"].window.pause == 60 and config.data["mine"].window.most == 100_000
    for window in ({"start": "from", "end": "to"}, {"start": "from", "end": "to", "most": 5}, {}):
        config = system({"mine": {**base, "window": window}})
        assert parse_config(config.to_dict()) == config  # every setting written out, and none of them refused


# ----------------------------------------------------------------- settings


@pytest.mark.parametrize(
    "name, changed, field, says",
    [
        (
            "binance",
            {"bar": "7m"},
            "bar",
            "Binance has no bars of 7m: it has 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w",
        ),
        ("coinbase", {"bar": "30m"}, "bar", "Coinbase has no bars of 30m: it has 1m, 5m, 15m, 1h, 6h, 1d"),
        ("kraken", {"bar": "2h"}, "bar", "Kraken has no bars of 2h: it has 1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 15d"),
        ("coinbase", {"bar": "1w"}, "bar", "Coinbase has no bars of 1w"),
        (
            "okx",
            {"bar": "8h"},
            "bar",
            "OKX has no bars of 8h: it has 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 2d, 3d, 1w",
        ),
        (
            "bybit",
            {"bar": "3d"},
            "bar",
            "Bybit has no bars of 3d: it has 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 1w",
        ),
        ("binance", {"symbol": "BTC/../x"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "B" * 41}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": ""}, "symbol", "is empty"),
        ("binance", {"symbol": "BTC USDT"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "ＢＴＣＵＳＤＴ"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": "ВТС-USD"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "BTC²"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "BTC?"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "BTC&USDT"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "BTC%20"}, "symbol", "must be the market as the exchange writes it"),
        ("binance", {"symbol": "BTC#1"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": "-BTC"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": ".BTC"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": "BTC-"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": "BTC--USD"}, "symbol", "must be the market as the exchange writes it"),
        ("okx", {"symbol": "BTC-USDT-SWAP"}, "symbol", "must be a spot market as OKX writes it, such as BTC-USDT"),
        ("okx", {"symbol": "BTC-USD-251226"}, "symbol", "must be a spot market as OKX writes it, such as BTC-USDT"),
        ("okx", {"symbol": "BTCUSDT"}, "symbol", "must be a spot market as OKX writes it, such as BTC-USDT"),
        ("okx", {"symbol": "BTC/USDT"}, "symbol", "must be a spot market as OKX writes it, such as BTC-USDT"),
        ("coinbase", {"symbol": "../../accounts"}, "symbol", "must be the market as the exchange writes it"),
        ("coinbase", {"symbol": "BTC-USD?x=1"}, "symbol", "must be the market as the exchange writes it"),
        ("kraken", {"symbol": 5}, "symbol", "must be text"),
        ("kraken", {"key_env": "KRAKEN_KEY"}, "key_env", "unknown setting"),
        ("kraken", {"url": "https://example.com"}, "url", "unknown setting"),
        ("kraken", {"delay": "soon"}, "delay", "whole number and a unit"),
        ("kraken", {"asset": "two\nlines"}, "asset", ""),
    ],
)
def test_a_wrong_setting_of_an_exchange_is_refused_with_its_name(name, changed, field, says):
    said = problems({"adapter": name, "symbol": "BTCUSD", "bar": "1h", **changed})
    assert list(said) == [f"data.mine.{field}"] and says in said[f"data.mine.{field}"], said


@pytest.mark.parametrize("symbol", ["BTC:USD", "BTC.USD", "BTC_USD", "BTC/USD", "BTC-USD", "1INCHUSDT", "t.BTC:USD_1"])
def test_a_market_may_be_written_with_the_marks_exchanges_use(symbol):
    assert system({"mine": {"adapter": "kraken", "symbol": symbol, "bar": "1h"}}).data["mine"].symbol == symbol


def test_an_exchange_needs_a_market_and_a_bar():
    assert problems({"adapter": "kraken"}) == {"data.mine.symbol": "is required", "data.mine.bar": "is required"}
    assert "kraken" in problems({"adapter": "krakken", "symbol": "XBTUSD", "bar": "1h"})["data.mine.adapter"]


def test_a_bar_may_be_written_in_any_unit_the_exchange_has_it_in():
    mine, fake, _ = exchange("binance", bar="60m")
    assert mine.bars(hours(5), NOW) == expected(hours(5), NOW, "BTCUSDT") and fake.calls[0][1]["interval"] == "1h"


@pytest.mark.parametrize("name", sorted(FAKES))
def test_an_exchange_states_whose_terms_it_relies_on_and_when_they_were_read(name):
    terms = ADAPTERS[name].terms
    assert terms.of not in ("you", "no one") and terms.url.startswith("https://") and terms.read >= "2026-12-11"
    assert "for you to check" in terms.relies_on or "Get that consent" in terms.relies_on
    assert terms.of in terms.line() and terms.url in terms.line() and terms.read in terms.line()


def test_the_command_says_which_exchange_and_under_which_terms(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(web, "get", FakeCoinbase())
    path = tmp_path / "milli-agents.yaml"
    path.write_text(
        'purpose: "a test"\nagents: {a: {model: m}}\n'
        "data:\n  btc: {adapter: coinbase, symbol: BTC-USD, bar: 1h, asset: BTC}\n",
        encoding="utf-8",
    )
    assert main(["data", str(path), "--start", stamp(hours(30)), "--end", stamp(hours(20))]) == 0
    out = capsys.readouterr().out
    assert "  btc (coinbase)" in out and "    terms: Coinbase's data, under its terms at https://" in out
    assert "    bars: 10, known from 2026-01-09T07:00:00Z to 2026-01-09T16:00:00Z" in out
    assert f"    digest: {digest_of(written(expected(hours(30), hours(20), 'BTC'), []))}" in out
    assert main(["data", str(path)]) == 2
    assert "needs a start and an end" in capsys.readouterr().err
