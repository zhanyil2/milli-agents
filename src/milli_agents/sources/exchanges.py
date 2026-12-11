"""Named exchanges' public candles.

Each is the `api` adapter with its settings filled in: where to ask, how a stretch of time
and a candle's length are written, how many candles come at once, and how the answer is
read. What an exchange does in its own way is read here too: an error it reports inside an
answer, and the candles it marks as not final.

No key is sent: these are the exchanges' public market-data addresses. Each adapter states
the exchange's terms as they were read on the day it names. They change, and whether your
use is allowed under them is for you to check.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from urllib.parse import quote

from pydantic import ValidationError

from ..config import EXCHANGE_BARS, EXCHANGE_NAMES, ApiData, seconds
from ..journal import from_micro, micro, stamp
from . import DataError, Terms, adapter
from .api import Api
from .tables import Table

# Kraken gives its latest bars, whatever is asked. Its guide says up to 720, and 721 were seen:
# 720 committed and the one forming. An answer of 720 is taken for a full one too, so that no
# answer that was cut passes for a whole market.
_KRAKEN_GIVES = 720
_FAR = 100_000_000_000  # seconds from 1970: beyond the year 5000, so not a time in seconds


def _kind(value: Any) -> str:
    """What an answer or a part of it is, where it is not what the exchange's guide gives."""
    if value is None:
        return "nothing"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, int | float):
        return "a number"
    if isinstance(value, str):
        return "text"
    return "a list" if isinstance(value, list) else "names and values"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _said(value: Any) -> str:
    """What an exchange says, short enough for a message: its words as they are, and anything
    else as JSON writes it."""
    return (value if isinstance(value, str) else _json(value))[:200]


def _under(found: dict, name: str) -> str:
    """What an answer has under `name`, for a message that says it is not what was expected."""
    return f"{name}: {_json(found[name])[:80]}" if name in found else f"no {name}"


class _Preset:
    """Mixed into `Api` for one exchange: the `api` settings for one of its markets. It is
    not a source itself, so that every source class here is one that states its own terms.

    What an exchange sends is read in the form its guide gives and in no other. A candle's
    time, or a mark that says a candle is final, read by a looser rule would let a candle
    that is still forming through wherever the exchange wrote it another way."""

    marks = True  # whether an answer tells, by a mark or a time of its own, which candle is still forming
    per_second = 1000  # how it counts the time a candle opens: in milliseconds, or in seconds
    as_text = False  # and whether it writes that number as text

    def __init__(self, name: str, given: Any, folder: Any = None, **more: Any):
        try:
            settings = ApiData(**self.preset(given))
        except ValidationError as error:  # a market or a length that the exchange's address cannot carry
            said = error.errors()[0]
            where = ".".join(str(part) for part in said["loc"])
            raise DataError(
                name, f"{EXCHANGE_NAMES[given.adapter]} cannot be asked that way: {where}: {said['msg']}"
            ) from None
        super().__init__(name, settings, folder, **more)
        self.adapter, self.given, self.exchange = given.adapter, given, EXCHANGE_NAMES[given.adapter]
        self.table = Table(settings)

    def preset(self, given: Any) -> dict:
        raise NotImplementedError

    @staticmethod
    def _candles(given: Any, **settings: Any) -> dict:
        """Settings that hold for every exchange here: a candle is named by its open."""
        asset = given.asset or given.symbol
        return {"adapter": "api", "asset": asset, "time_is": "open", "bar": given.bar, "delay": given.delay, **settings}

    @staticmethod
    def _word(given: Any) -> Any:
        """The exchange's word for the length of a candle."""
        return EXCHANGE_BARS[given.adapter][seconds(given.bar)]

    def _undated(self, key: str | None) -> None:
        if not self.marks:
            raise self._refused(
                key,
                f"{self.settings.url} did not date its answer, and {self.exchange} does not mark a candle that "
                "is still forming: which of its candles had closed cannot be told",
            )

    def _shaped(self, key: str | None, found: Any, kind: type, what: str) -> None:
        if not isinstance(found, kind):
            raise self._refused(key, f"{self.exchange}'s answer is {_kind(found)}, and not the {what} its guide gives")

    def _opens(self, key: str | None, rows: list) -> list[int]:
        """When each candle of an answer opened, as the exchange counts time.

        Refuses a candle that is not written as the exchange's guide gives it, and candles
        that do not open where candles of the length asked for do: an exchange that gave
        longer candles than it was asked for would have each one stamped as known before
        it closed."""
        form = ("milliseconds" if self.per_second == 1000 else "seconds") + (" as text" if self.as_text else "")
        gives, opens = len(self.settings.fields), []
        for number, row in enumerate(rows, start=1):
            where = f"candle {number} of {self.exchange}'s answer"
            if not isinstance(row, list) or not row:
                kind = "an empty list" if row == [] else _kind(row)
                raise self._refused(key, f"{where} is {kind}, and not a list of values")
            first = row[0]
            if self.as_text:
                whole = isinstance(first, str) and first.isascii() and first.isdigit() and len(first) <= 15
            else:
                whole = type(first) is int
            if not whole or not 0 <= int(first) < _FAR * self.per_second:
                raise self._refused(
                    key, f"{where} does not begin with its time in whole {form}: it begins with {_json(first)[:80]}"
                )
            if len(row) != gives:
                raise self._refused(key, f"{where} has {len(row)} values, where its guide gives {gives}")
            opens.append(int(first))
        bar, day = seconds(self.given.bar) * self.per_second, 86400 * self.per_second
        for opened in opens:
            # A candle of up to a day opens a whole number of its length from midnight, UTC. A
            # longer one opens on the exchange's own day, and all of them on the same one.
            if (opened - opens[0]) % bar or (bar <= day and opened % bar):
                raise self._refused(
                    key,
                    f"{self.exchange} gave a candle that opens at {self._moment(opened)}: candles of "
                    f"{self.given.bar} do not open there, so it may be giving another length than was asked for",
                )
        return opens

    def _moment(self, counted: int) -> str:
        """A time as the exchange counts it, written out."""
        return stamp(from_micro(counted * (1_000_000 // self.per_second)))


@adapter("binance")
class Binance(_Preset, Api):
    marks = False
    terms = Terms(
        of="Binance",
        relies_on=(
            "Binance's API Market Data Terms (version 1.0, last updated 4 December 2026) license this data under "
            "CC BY-NC-SA 4.0 for non-commercial use, and name research, education and backtesting for your own "
            "non-production research as allowed. Commercial use needs Binance's written licence. The terms do not "
            "name the training of models, and what is derived from the data stays under them. Binance.com is not "
            "offered in some countries, the United States among them. Whether your use is allowed is for you to check."
        ),
        url="https://www.binance.com/en/about-legal/terms-market-data",
        read="2026-12-11",
    )

    def preset(self, given: Any) -> dict:
        return self._candles(
            given,
            url="https://data-api.binance.vision/api/v3/klines",
            params={"symbol": given.symbol, "interval": self._word(given), "limit": 1000},
            window={"start": "startTime", "end": "endTime", "written": "milliseconds", "most": 1000},
            fields=["time", "open", "high", "low", "close", "volume", "closes", "quote", "trades", "b", "q", "x"],
            times="milliseconds",
        )

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        if isinstance(found, dict) and ("code" in found or "msg" in found):  # as Binance writes what is wrong
            said = [_said(found[name]) for name in ("code", "msg") if found.get(name) is not None]
            raise self._refused(key, " ".join(["Binance answered:", *said]))
        self._shaped(key, found, list, "list of candles")
        bar = seconds(self.given.bar) * 1000
        for number, (opened, row) in enumerate(zip(self._opens(key, found), found, strict=True), start=1):
            closes = row[6]  # the last millisecond of the candle
            if type(closes) is not int or not 0 <= closes < _FAR * 1000:
                raise self._refused(
                    key,
                    f"candle {number} of Binance's answer does not say when it closes in whole milliseconds: "
                    f"it says {_json(closes)[:80]}",
                )
            if closes - opened + 1 != bar:
                raise self._refused(
                    key,
                    f"Binance gave a candle that runs from {self._moment(opened)} to {self._moment(closes)}, "
                    f"where candles of {self.given.bar} were asked for",
                )
        return found, None


@adapter("coinbase")
class Coinbase(_Preset, Api):
    marks, per_second = False, 1
    terms = Terms(
        of="Coinbase",
        relies_on=(
            "Coinbase's Market Data Terms of Use (last updated 7 August 2026) license market data for personal or "
            "research purposes inside your own organisation. Without Coinbase's prior written consent they bar using "
            "it to train, fine-tune, validate or benchmark an artificial-intelligence or machine-learning model, and "
            "bar showing it, or works made from it, to anyone outside. Get that consent before you train a model on "
            "this data."
        ),
        url="https://www.coinbase.com/legal/market_data",
        read="2026-12-11",
    )

    def preset(self, given: Any) -> dict:
        return self._candles(
            given,
            url=f"https://api.exchange.coinbase.com/products/{quote(given.symbol, safe='')}/candles",
            params={"granularity": self._word(given)},
            window={"start": "start", "end": "end", "written": "iso", "most": 300},
            fields=["time", "low", "high", "open", "close", "volume"],
            times="seconds",
        )

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        if isinstance(found, dict) and "message" in found:  # as Coinbase writes what is wrong
            raise self._refused(key, f"Coinbase answered: {_said(found['message'])}")
        self._shaped(key, found, list, "list of candles")
        self._opens(key, found)
        return found, None


@adapter("kraken")
class Kraken(_Preset, Api):
    per_second = 1
    terms = Terms(
        of="Kraken",
        relies_on=(
            "Kraken publishes no terms for market data from its API. Its Terms of Service (last updated "
            "2 December 2026) allow its content for your own benefit, bar selling it or passing it on, and bar "
            "automated collection of its content without saying whether that covers this API, which Kraken's own "
            "guide describes for backtesting and research. People in some countries are under other terms. Whether "
            "your use is allowed is for you to check, with Kraken where it is not clear."
        ),
        url="https://www.kraken.com/legal/global-terms",
        read="2026-12-11",
    )

    def preset(self, given: Any) -> dict:
        return self._candles(
            given,
            url="https://api.kraken.com/0/public/OHLC",
            params={"pair": given.symbol, "interval": self._word(given)},
            window={"start": "since", "written": "seconds"},
            records="rows",
            fields=["time", "open", "high", "low", "close", "vwap", "volume", "count"],
            times="seconds",
        )

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        self._shaped(key, found, dict, "names and values")
        if found.get("error"):  # Kraken answers 200 and says what is wrong inside
            errors = found["error"] if isinstance(found["error"], list) else [found["error"]]
            raise self._refused(key, f"Kraken answered: {'; '.join(_said(error) for error in errors)[:200]}")
        result = found.get("result")
        pairs = [name for name in result if name != "last"] if isinstance(result, dict) else []
        if len(pairs) != 1 or not isinstance(result[pairs[0]], list):
            raise self._refused(key, "Kraken's answer does not hold the candles of one pair under result")
        rows = result[pairs[0]]
        opens = self._opens(key, rows)
        # If the oldest candle of a full answer opens a bar or more after the stretch begins,
        # bars of the stretch are missing before it.
        if len(rows) >= _KRAKEN_GIVES and (min(opens) - seconds(self.given.bar)) * 1_000_000 >= micro(a):
            starts = from_micro(min(opens) * 1_000_000)
            raise DataError(
                self.name,
                f"Kraken gives the last {_KRAKEN_GIVES} bars only, and they start at {stamp(starts)}: the stretch "
                f"asked for starts before them. Ask from {stamp(starts + self.table.bar + self.table.delay)} on, "
                "or read older bars from a file",
            )
        # `last` is when the last candle that Kraken has committed opened: a later one is still forming.
        last = result.get("last")
        if type(last) is not int:
            raise self._refused(
                key,
                f"Kraken's answer does not say which candle it committed last ({_under(result, 'last')}), "
                "so the candle that is still forming cannot be told from the rest",
            )
        return {"rows": [row for opened, row in zip(opens, rows, strict=True) if opened <= last]}, None


@adapter("okx")
class Okx(_Preset, Api):
    as_text = True
    terms = Terms(
        of="OKX",
        relies_on=(
            "OKX's API Agreement (last updated 28 July 2026) covers market data from its public addresses, with or "
            "without an account, and says that using the API is agreeing to it. Its section 9.4 allows the data "
            "for your own personal, non-commercial trading and account management only, and does not name research "
            "or backtesting. It bars passing the data on or publishing it without OKX's written consent, and bars "
            "using it to train, fine-tune or evaluate a machine-learning model or AI system that is meant to be "
            "sold or made available to others. Collecting more than your own trading reasonably needs wants a "
            "data licence from OKX. OKX restricts its services in some places, Canada, Hong Kong, India, Japan "
            "and parts of the United States among them. Whether your use is allowed is for you to check."
        ),
        url="https://www.okx.com/help/okx-api-agreement",
        read="2026-12-11",
    )

    def preset(self, given: Any) -> dict:
        return self._candles(
            given,
            url="https://openapi.okx.com/api/v5/market/history-candles",
            # OKX's guide says 300 candles at most, and 100 unless asked. 100 are asked for: were the
            # guide wrong about the most, a longer part would come back short without a word.
            params={"instId": given.symbol, "bar": self._word(given), "limit": 100},
            # OKX gives what is newer than `before` and older than `after`, and neither moment itself:
            # every request is asked a millisecond wider at each end, as for any API.
            window={"start": "before", "end": "after", "written": "milliseconds", "most": 100},
            records="data",
            fields=["time", "open", "high", "low", "close", "volume", "in_currency", "in_quote", "confirm"],
            times="milliseconds",
        )

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        self._shaped(key, found, dict, "names and values")
        code, said = found.get("code"), found.get("msg")
        if not isinstance(code, str):
            raise self._refused(key, f"OKX's answer does not say whether it went well ({_under(found, 'code')})")
        if code != "0":  # OKX says what is wrong inside its answer
            raise self._refused(key, f"OKX answered: {code[:200]} {'' if said is None else _said(said)}".rstrip())
        rows = found.get("data")
        if not isinstance(rows, list):
            raise self._refused(key, "OKX's answer does not hold a list of candles under data")
        self._opens(key, rows)
        complete = []
        for number, row in enumerate(rows, start=1):
            # The last value of a candle is "1" once it is complete, and "0" while it is forming.
            if not (isinstance(row[8], str) and row[8] in ("0", "1")):
                raise self._refused(
                    key,
                    f"candle {number} of OKX's answer does not say whether it is complete: its ninth value is "
                    f'{_json(row[8])[:80]}, and not "0" or "1"',
                )
            if row[8] == "1":
                complete.append(row)
        return {**found, "data": complete}, None


@adapter("bybit")
class Bybit(_Preset, Api):
    as_text = True
    terms = Terms(
        of="Bybit",
        relies_on=(
            "Bybit's API Terms (last updated 16 January 2026) apply to anyone who uses its API. They are written "
            "around an account and its key, and neither name market data from the public addresses nor set it "
            "apart. They license the API for developing, testing and supporting what you do with it for your own "
            "account. They bar repackaging or reselling the data it gives, using the API to monitor or benchmark "
            "it or its data, and exploiting the API commercially, and name neither research, backtesting nor the "
            "training of models. Bybit's Platform Terms (in effect 24 November 2026) bar commercial use of the "
            "platform and automated collection of its contents, without saying whether that covers this API, and "
            "say Bybit serves no one in the United States, mainland China, Hong Kong, Singapore, Canada, "
            "Australia, France and some other places. Its guide says the API refuses requests from the United "
            "States and mainland China. Whether your use is allowed is for you to check, with Bybit where it is "
            "not clear."
        ),
        url="https://www.bybit.com/en/legal/service-specific-terms/API-Terms",
        read="2026-12-11",
    )

    def preset(self, given: Any) -> dict:
        return self._candles(
            given,
            url="https://api.bybit.com/v5/market/kline",
            params={"category": "spot", "symbol": given.symbol, "interval": self._word(given), "limit": 1000},
            window={"start": "start", "end": "end", "written": "milliseconds", "most": 1000},
            records="result.list",
            fields=["time", "open", "high", "low", "close", "volume", "turnover"],
            times="milliseconds",
        )

    def _found(self, found: Any, key: str | None, a: datetime, b: datetime) -> tuple[Any, datetime | None]:
        self._shaped(key, found, dict, "names and values")
        code, said = found.get("retCode"), found.get("retMsg")
        if type(code) is not int:
            raise self._refused(key, f"Bybit's answer does not say whether it went well ({_under(found, 'retCode')})")
        if code != 0:  # Bybit says what is wrong inside its answer
            raise self._refused(key, f"Bybit answered: {code} {'' if said is None else _said(said)}".rstrip())
        result = found.get("result")
        rows = result.get("list") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            raise self._refused(key, "Bybit's answer does not hold a list of candles under result.list")
        self._opens(key, rows)
        # `time` is Bybit's clock, in milliseconds, when it made the answer. Bybit gives the candle
        # that is still forming like any other: one that had not closed by then is forming in it.
        made = found.get("time")
        if type(made) is not int or not 0 < made < _FAR * 1000:
            raise self._refused(
                key,
                f"Bybit's answer does not say when it was made ({_under(found, 'time')}), and Bybit does not mark "
                "a candle that is still forming: which of its candles had closed cannot be told",
            )
        return found, from_micro(made * 1000)
