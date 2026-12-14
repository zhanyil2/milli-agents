# Data

A `data:` section names where bars and news come from. No market data comes with the package: what the sample runs on is made up. Every source hands over the same two kinds of record whatever it reads: a **bar** (an asset's open, high, low, close and volume over a stretch of time) and a **news item**. Each is stamped with the time it became known, and that is the only time anything later may use it from.

```yaml
data:
  market: {adapter: synthetic, seed: 7, notes: {}}
  mine:   {adapter: file, path: data/btc-1h.csv, asset: BTC-USD, time_is: open, bar: 1h}
  btc:    {adapter: coinbase, symbol: BTC-USD, bar: 1h}
```

```bash
milli-agents data                                # the sample's made-up data: how much, from when to when, and its digest
milli-agents data my-system/milli-agents.yaml    # the same for your sources
milli-agents data my.yaml --start 2026-01-05T00:00:00Z --end 2026-01-12T00:00:00Z
```

Each adapter states whose data it reads and the terms it relies on, and `data` prints them. An adapter without that statement cannot be registered, and the tests fail for a source in the package that is not registered, and for an adapter whose row in this table does not say what its statement says.

| Adapter | Whose data | What it relies on |
|---|---|---|
| `synthetic` | No one's | The data is made up by this package from the seed you give. It is not market data, and no one else's data is in it. |
| `file` | Yours | The file is yours, or you have the right to use it to test and to train your own models. This package cannot check that. It reads the file where it is, on your machine. |
| `api` | Yours | The API is yours, or you have the right to use what it answers to test and to train your own models. This package cannot check that. It asks the address you give, from your machine, and sends the key you name to that address and nowhere else. |
| `binance` | Binance's, under [its terms](https://www.binance.com/en/about-legal/terms-market-data) as read on 2026-12-11 | Binance's API Market Data Terms (version 1.0, last updated 4 December 2026) license this data under CC BY-NC-SA 4.0 for non-commercial use, and name research, education and backtesting for your own non-production research as allowed. Commercial use needs Binance's written licence. The terms do not name the training of models, and what is derived from the data stays under them. Binance.com is not offered in some countries, the United States among them. Whether your use is allowed is for you to check. |
| `coinbase` | Coinbase's, under [its terms](https://www.coinbase.com/legal/market_data) as read on 2026-12-11 | Coinbase's Market Data Terms of Use (last updated 7 August 2026) license market data for personal or research purposes inside your own organisation. Without Coinbase's prior written consent they bar using it to train, fine-tune, validate or benchmark an artificial-intelligence or machine-learning model, and bar showing it, or works made from it, to anyone outside. Get that consent before you train a model on this data. |
| `kraken` | Kraken's, under [its terms](https://www.kraken.com/legal/global-terms) as read on 2026-12-11 | Kraken publishes no terms for market data from its API. Its Terms of Service (last updated 2 December 2026) allow its content for your own benefit, bar selling it or passing it on, and bar automated collection of its content without saying whether that covers this API, which Kraken's own guide describes for backtesting and research. People in some countries are under other terms. Whether your use is allowed is for you to check, with Kraken where it is not clear. |
| `okx` | OKX's, under [its terms](https://www.okx.com/help/okx-api-agreement) as read on 2026-12-11 | OKX's API Agreement (last updated 28 July 2026) covers market data from its public addresses, with or without an account, and says that using the API is agreeing to it. Its section 9.4 allows the data for your own personal, non-commercial trading and account management only, and does not name research or backtesting. It bars passing the data on or publishing it without OKX's written consent, and bars using it to train, fine-tune or evaluate a machine-learning model or AI system that is meant to be sold or made available to others. Collecting more than your own trading reasonably needs wants a data licence from OKX. OKX restricts its services in some places, Canada, Hong Kong, India, Japan and parts of the United States among them. Whether your use is allowed is for you to check. |
| `bybit` | Bybit's, under [its terms](https://www.bybit.com/en/legal/service-specific-terms/API-Terms) as read on 2026-12-11 | Bybit's API Terms (last updated 16 January 2026) apply to anyone who uses its API. They are written around an account and its key, and neither name market data from the public addresses nor set it apart. They license the API for developing, testing and supporting what you do with it for your own account. They bar repackaging or reselling the data it gives, using the API to monitor or benchmark it or its data, and exploiting the API commercially, and name neither research, backtesting nor the training of models. Bybit's Platform Terms (in effect 24 November 2026) bar commercial use of the platform and automated collection of its contents, without saying whether that covers this API, and say Bybit serves no one in the United States, mainland China, Hong Kong, Singapore, Canada, Australia, France and some other places. Its guide says the API refuses requests from the United States and mainland China. Whether your use is allowed is for you to check, with Bybit where it is not clear. |

<details>
<summary><b>Each adapter's settings</b>: <code>synthetic</code>, <code>file</code>, <code>api</code> and the exchanges by name</summary>

- **`synthetic`** makes up prices from `seed`, by whole-number arithmetic and SHA-256 only, so one seed gives the same bars, to the bit, on every system. `notes` adds made-up news notes, each saying which way a price will lean: something for an agent to learn from in a test. After the share `right` of the notes the price is pushed the way the note said, by `move_bps` spread over `lasts`, and after the rest it is pushed the other way. Each bar's own chance move, of up to `swing_bps`, comes on top, so where the push is small beside the swing, the price ends the way the note said less often than `right`.
- **`file`** reads a `.csv` file with a line of column names, or a `.jsonl` file of records. `columns` says which of the file's names is which (`columns: {time: Date, close: Close}`), `header` names the columns of a file that has no such line, and `separator` is for a file that uses `;` or a tab. `holds: items` reads news items in place of bars.
- **`api`** asks the address you give, with the parameters under `params` and the stretch of time under the names that `window` gives, and reads the JSON it answers: `records` says where the list is (`data.rows`), and `fields` names the values of records that are lists. Where the API gives only so many bars at once, `window.most` says how many, and a longer stretch is asked in parts short enough to hold no more than that many bars, `window.pause` seconds apart (0.25 unless you say; `pause` is for a source with `most`). One pull makes at most 2000 requests, and a longer stretch is refused. Each request is asked one unit of the API's time wider at each end than the part it is for (a second, or a millisecond where the time is written in milliseconds), so that no bar is lost whether the API gives what falls on the very moments it is asked from and to, or leaves it out. Two requests that follow each other overlap by that much, and a bar that both give counts once. Nothing is asked past the moment of asking: a stretch that ends later is asked up to now, and one that starts later is not asked at all. If `most` is more than the API gives, bars are missing from every part and nothing shows it, so take the number from the API's documentation. The key is read from the environment variable that `key_env` names and is never written in a file or a message. It is sent only to the address given: a redirect is not followed.
- **An exchange by name** (`binance`, `bybit`, `coinbase`, `kraken`, `okx`) reads one spot market's candles from that exchange's public market-data address: `symbol` is the market as the exchange writes it (`BTCUSDT` at Binance and Bybit, `BTC-USD` at Coinbase, `XBTUSD` at Kraken, `BTC-USDT` at OKX), `bar` is one of the lengths the exchange has, `asset` is what your system calls it (left out, the symbol), and `delay` is as below. No key is asked for and none is sent. The terms in the table are the exchange's as they were read on the day given. They change, an exchange does not serve every country, and whether your use is allowed is for you to check before you pull. A long stretch is asked in parts: of 1000 bars at Binance and Bybit, 300 at Coinbase, and 100 at OKX, whose guide gives two numbers and this is the smaller. Kraken gives its last 720 closed bars and the one that is forming, and nothing older: a stretch that starts before them is refused, and is not handed over with a gap. An answer of exactly 720 bars is taken for a full one as well, so a stretch that starts before the first bar of a market that young is refused too. OKX's bars of six hours and longer are the ones it opens by UTC. A candle that does not open where candles of the length asked for open is refused, since the exchange may be giving another length, and so is an answer in another form than the exchange's guide gives: nothing is read by guessing.

</details>

## Your own exchange, or any other API

A named exchange is the `api` adapter with its settings filled in, and you can write the same by hand for an exchange that is not in the table. This is `binance` written out:

```yaml
data:
  btc:
    adapter: api
    url: https://data-api.binance.vision/api/v3/klines
    params: {symbol: BTCUSDT, interval: 1h, limit: 1000}
    window: {start: startTime, end: endTime, written: milliseconds, most: 1000}
    fields: [time, open, high, low, close, volume, closes, quote, trades, b, q, x]   # the values of one record, in order
    times: milliseconds
    time_is: open      # a candle is named by its open, and is known a bar later
    bar: 1h
    asset: BTC
```

Written by hand, the terms the source relies on are the `api` adapter's: that you have the right to use what the address answers. Add `key_env`, with `auth` and `key_name`, where the API wants a key.

## When a bar became known

A file or an API says when each bar *was*; when it *became known* has to be said. So `time_is` is required: `close` when a row's time is the bar's close, `open` when it is its open, with `bar` for its length (a bar that opened at 09:00 with `bar: 1h` is known at 10:00, and never at 09:00). `delay` adds what the feed took to publish. A row named by its day alone (`2026-01-05`) is a daily bar named by its open: say `time_is: open` and `bar: 1d`, and the bar is known when the day is over. With `time_is: close` such a row is refused, since the close would count as known when its day began, and so is a news item dated by its day alone. Times are written with a zone, or the source says one (`zone: "+00:00"`), or they are counted since 1970 (`times: seconds`, `milliseconds`, `microseconds`). A bar that has not closed by the time an API is asked is not handed over, whatever the API sends. Closed is closed by this machine's clock and, where the answer says when it was made, closed two seconds before that: an answer is dated in whole seconds (its `Date`, less its `Age` when it is a copy from a cache; at Bybit, the time the answer names), and a candle takes a moment to settle. So a pull made within two seconds of a close does not hand that bar over yet, and a later pull does. An answer that says it was made before a bar it holds had opened is refused: one of the two is wrong. Kraken and OKX mark what is still forming, and their bars are left out by that mark as well; a mark in another form than their guides give is refused. Binance, Bybit and Coinbase mark nothing, so an answer of theirs that does not say when it was made is refused. An `api` source written by hand is read by this machine's clock alone where its answers carry no date. A clock that runs behind holds back the newest bars without a word; one that runs ahead is caught only where the answer is dated or marked.

A row that cannot be read is refused with its file, its line and the file's own name for the column. Two rows for one bar that do not agree are refused; the same row twice counts once. Not read in this step: Parquet and Excel files, time zones by name (`Europe/Paris`), numbers with a decimal comma, an API that hands on a cursor from one answer to the next, and a signed request.
