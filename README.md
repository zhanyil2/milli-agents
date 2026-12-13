<h1 align="center">milli-agents</h1>

<p align="center">
  <b>Multi-agent trading systems whose models learn by reinforcement learning, in rounds.</b><br>
  Training is to run on <a href="https://milli.training">Milli</a> by default. The package runs on macOS, Windows and Linux.
</p>

<p align="center">
  <img alt="Python 3.11 to 3.13: CI runs 3.11 and 3.13 on Linux, 3.12 on macOS and Windows" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab">
  <img alt="Runs on macOS, Windows and Linux" src="https://img.shields.io/badge/runs%20on-macOS%20%7C%20Windows%20%7C%20Linux-555555">
  <img alt="Depends on pydantic and PyYAML only" src="https://img.shields.io/badge/depends%20on-pydantic%20%C2%B7%20PyYAML-555555">
  <img alt="Built: steps RL-1 to RL-7 of the plan" src="https://img.shields.io/badge/built-RL--1%20to%20RL--7-2ea44f">
</p>

> [!NOTE]
> **Status: steps RL-1 to RL-7 of the plan are built: phase 1.** What exists is the package, the configuration schema with its defaults, the decision journal with its outcome joiners, data sources, the replayed market with a paper broker, a step-by-step environment and one-decision episodes, the reward library and the pattern report, the agent runtime that runs a team in a backtest or on paper, the trainers of a round, rounds on history that walk forward with a gate on each candidate, rounds of your own code, a paper period before a candidate is released, release and roll back, and a command line. Rounds run on this machine only (Milli, Docker and the clouds come in later steps), and nothing trades for real. The repository is public; the package is not published and no licence has been chosen.

## How it fits together

```mermaid
---
config:
  flowchart:
    wrappingWidth: 260
---
flowchart TB
    subgraph KNOW["① Know only what was known"]
        direction LR
        D("📡 Data sources<br/>files · APIs · exchanges") --> M("⏪ Replayed market<br/>each record from when<br/>it became known")
    end
    subgraph ACT["② Act and record"]
        direction LR
        A("🤖 Agents decide<br/>backtest · paper") --> J("📒 Journal<br/>decisions and what<br/>became known after")
    end
    subgraph JUDGE["③ Judge"]
        direction LR
        R("🎯 Rewards<br/>nine, chosen by config") --> P("🔍 Pattern report<br/>where the policy loses")
    end
    subgraph LEARN["④ Learn in rounds ↻"]
        direction LR
        T("🧠 Trainer<br/>all-answers · GRPO<br/>PPO · SAC") --> G("🚦 Gate<br/>compare · paper · release")
    end
    KNOW ==> ACT ==> JUDGE ==> LEARN
    %% One colour per stage. A class ending in p (dashed) is for a planned step.
    classDef s1 fill:#0969da,stroke:#0969da,color:#ffffff,rx:10,ry:10
    classDef s2 fill:#5a5fd6,stroke:#5a5fd6,color:#ffffff,rx:10,ry:10
    classDef s3 fill:#7d4fd9,stroke:#7d4fd9,color:#ffffff,rx:10,ry:10
    classDef s4 fill:#a03fc8,stroke:#a03fc8,color:#ffffff,rx:10,ry:10
    classDef s4p fill:#a03fc81a,stroke:#a03fc8,stroke-width:2px,stroke-dasharray:6 4,rx:10,ry:10
    class D,M s1
    class A,J s2
    class R,P s3
    class T s4
    class G s4
    style KNOW fill:#0969da10,stroke:#0969da80,rx:16,ry:16
    style ACT fill:#5a5fd610,stroke:#5a5fd680,rx:16,ry:16
    style JUDGE fill:#7d4fd910,stroke:#7d4fd980,rx:16,ry:16
    style LEARN fill:#a03fc810,stroke:#a03fc880,rx:16,ry:16
    linkStyle default stroke:#8b949e,stroke-width:2px
```

One round, top to bottom: each starts from the best model so far, and a candidate the gate calls better is released to the agents after a paper period, by its owner. A language-model slot practises most where its parent lost in the round's training episodes.

| Step | What it adds | |
|---|---|---|
| RL-1 | The package, the configuration schema with its defaults, the command line, CI on three systems | ✅ built |
| RL-2 | The decision journal and its outcome joiners | ✅ built |
| RL-2a | Data adapters, each stating the terms it relies on | ✅ built |
| RL-3 | The replayed market, the paper broker, the environment and one-decision episodes | ✅ built |
| RL-4 | The reward library and the pattern report | ✅ built |
| RL-5 | The agent runtime: roles, model slots, backtest and paper | ✅ built |
| RL-6 | The trainers: the all-answers update, GRPO, PPO and SAC | ✅ built |
| RL-7a | Rounds on history and the gate: walk forward, stop rules, what a window can prove, looks, lineage; the `local` target | ✅ built |
| RL-7b | The paper period, release and roll back; rounds of your own code | ✅ built |

**Contents:** [Install](#install) · [Commands](#commands) · [The configuration](#the-configuration) · [Data](#data) · [The replayed market](#the-replayed-market) · [Running agents](#running-agents) · [Rewards](#rewards) · [The pattern report](#the-pattern-report) · [Training a round](#training-a-round) · [Rounds and the gate](#rounds-and-the-gate) · [The journal](#the-journal) · [Development](#development)

## Install

Python 3.11 or later.

```bash
python -m pip install .
```

Agents whose models are rules or an outside LLM need nothing more. The others need an extra:

```bash
python -m pip install ".[run-onnx]"   # an agent whose model is an .onnx file (onnxruntime, numpy)
python -m pip install ".[run-llm]"    # an agent whose model is a folder of weights or an adapter (torch, transformers, peft)
```

The trainers need an extra: `rl-llm` for a language-model slot (`all_answers`, `grpo`) and `rl-policy` for a policy slot (`ppo`, `sac`). Both bring torch, as `run-llm` does; without a GPU, its CPU wheel is a quarter of the size:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install ".[rl-llm,rl-policy]"
```

## Commands

```bash
milli-agents init my-system                      # writes a sample configuration and its own-code example
milli-agents init team --sample two-agents       # writes a team of two that runs at once, with nothing to download
milli-agents backtest team/milli-agents.yaml     # runs the agents over the data, a step at a time
milli-agents paper team/milli-agents.yaml --as-of 2026-01-20T00:00:00Z --for 1d   # a paper day, as if it were then
milli-agents check my-system/milli-agents.yaml   # says what is wrong, setting by setting
milli-agents show my-system/milli-agents.yaml    # prints every setting with its default filled in
milli-agents data                                # says what the sample's data sources give, and under which terms
milli-agents replay                              # replays the sample day into a journal and prints its digest
milli-agents journal my-journal.sqlite           # says what a journal file holds, and its digest
milli-agents init learn --sample learning        # a team whose trader learns, from a tiny model made here (rl-llm extra)
milli-agents rounds learn/milli-agents.yaml      # trains the slot in rounds on history, each candidate past the gate
milli-agents series learn/series/trader          # says what each round did, and the best so far
milli-agents paper learn/milli-agents.yaml --candidate 3   # round 3's candidate on its own paper account
milli-agents release learn/milli-agents.yaml --round 3     # the agents run it from now on, after its paper period
milli-agents rollback learn/milli-agents.yaml              # back to what ran before it
```

`check` exits with 0 when the configuration is valid and with 2 when it is not. A refused configuration names the setting each problem is about, and lists every wrong setting together:

```text
milli-agents.yaml is not valid (2 problems):
  mode: must be 'backtest' or 'paper', not 'papr'
  optimize.slots.trader.params.lora_rank: unknown setting: did you mean 'lora_r'?
```

```mermaid
---
config:
  flowchart:
    wrappingWidth: 260
---
flowchart TB
    F(["📄 milli-agents.yaml"]) --> CHECK
    subgraph CHECK["milli-agents check"]
        direction LR
        W("① How it is written<br/>broken YAML, a name<br/>given twice") --> S("② Each setting<br/>on its own") --> X("③ Rules across<br/>settings")
    end
    CHECK --> V(["✓ Valid"])
    classDef step fill:#0969da14,stroke:#0969da,stroke-width:1.5px,rx:10,ry:10
    classDef file fill:#8b949e14,stroke:#8b949e,stroke-width:1.5px
    classDef done fill:#1a7f37,stroke:#1a7f37,color:#ffffff
    class W,S,X step
    class F file
    class V done
    style CHECK fill:#0969da0a,stroke:#0969da80,rx:16,ry:16
    linkStyle default stroke:#8b949e,stroke-width:2px
```

The check works in three steps and reports everything a step finds: how the file is written (a name given twice, broken YAML), then each setting on its own, then the rules that hold across settings. So a file with a misspelt setting and a missing budget is refused twice, once for each.

`show` prints the characters of your text as they are when it prints to a screen that can show them. Sent to a file or a pipe (`show a.yaml > b.yaml`), it writes plain ASCII with every other character as an escape, because what a redirected console does to other characters differs between systems and shells. Either form loads to the same configuration.

## The configuration

One YAML file. `milli-agents init` writes a commented sample, and `milli-agents show` prints every default.

| Part | What it says |
|---|---|
| `purpose` | What the system is for, in a sentence. Required. |
| `mode` | `backtest` (default) or `paper`. Live trading is not built yet. |
| `agents` | Each agent by name, with the `model` it answers with (see [Running agents](#running-agents)). An agent with no model needs a slot that trains it. |
| `optimize` | Leave it out and nothing learns. Otherwise: the `target`, the `rounds`, the `budget`, the `slots` and the `release` rule. |

The `optimize` part of the sample, which `milli-agents init` writes:

```yaml
optimize:
  target: milli                      # milli | local | docker | aws | azure | gcp
  rounds: {max: 12, then_every: 7d, stop_after_no_gain: 2}
  budget: {per_round_usd: 15, total_usd: 120}   # needed when a target costs money
  slots:
    sentiment:
      answers: [negative, neutral, positive]    # a fixed set of answers: trained by all_answers
      reward: [{fn: outcome_match, horizon: 4h}]
    trader:
      algo: all_answers              # grpo for a slot that writes text
      answers: [long, flat, short]
      reward: [{fn: pnl_net, weight: 1.0}, {fn: drawdown_penalty, weight: 0.5}]
      env: {fees_bps: 5, slippage_bps: 2, horizon: 24h}
      params: {lora_r: 16, learning_rate: 1.0e-4}
    sizing:
      algo: custom                   # your own RL code: local, docker or your own cloud, not Milli
      code: "./my_rl/policy.py"
      target: local
  release: {paper_days: 14}
```

<details>
<summary><b>How the file is read</b>, where it differs from what some YAML readers do</summary>

- Only `true` and `false` are true and false. `yes`, `no`, `on` and `off` are text, so they can be answers or names.
- A number is decimal: `0120` is the whole number 120, not octal, and `1:00` is not a number. `1e6` and `1_000_000` are numbers.
- Nothing is read as a date.
- Text that reads as a number, or as true or false, needs quotes where text is expected: `answers: ["1", "0", "-1"]`.
- The file is UTF-8. UTF-16 with a byte-order mark, which Windows PowerShell writes with `>`, is read too.

</details>

A slot under `optimize.slots` names an agent and says how its model learns:

| `algo` | For | Its parameters |
|---|---|---|
| `all_answers` | A language model whose answer is one of a few fixed choices, listed in `answers`. The default when `answers` is given. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `states_per_step`, `update` (see Training a round) |
| `grpo` | A language model that writes text. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `prompts_per_step`, `num_generations`, `max_completion_length` |
| `ppo`, `sac` | A policy over numbers, such as position sizing. | `learning_rate`, `total_timesteps`, `net_arch` |
| `custom` | Your own RL code, named in `code` by a path from the configuration's folder, written with `/` and with the capitals the file has on disk. It runs on `local`, `docker` or your own cloud, not on Milli. | Passed to your code as they are. They are plain data: text, finite numbers, true or false, lists and nested settings. A name is always text, so a number used as a name needs quotes: `{"0": 1.0}` |

Rules that hold across settings:

- A target that costs money (`milli`, `aws`, `azure`, `gcp`) needs a `budget` with `per_round_usd` and `total_usd`.
- A slot must name an agent, and a slot trained by `all_answers` or `grpo` needs that agent to have a model.
- Rewards come from the built-in list: `pnl_net`, `drawdown_penalty`, `turnover_penalty`, `risk_adjusted`, `outcome_match`, `event_recall`, `false_alarm`, `lateness`, `invalid_answer` (see Rewards). A reward's own `horizon` may not be longer than its slot's `env.horizon`.
- A `ppo` or `sac` slot is rewarded step by step, so only by `pnl_net`, `drawdown_penalty` and `turnover_penalty`.
- Each answer of an `all_answers` slot must mean something to its rewards: common words do (see Rewards), and `means` gives any other answer its meaning, a number from -1 to 1 or `keep`, such as `means: {buy: 1, sell: 0, trim: keep}`. A slot rewarded only by `invalid_answer` needs none.
- A setting that is unknown, or given twice, is refused. Nothing is silently ignored.

## Data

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

### Your own exchange, or any other API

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

### When a bar became known

A file or an API says when each bar *was*; when it *became known* has to be said. So `time_is` is required: `close` when a row's time is the bar's close, `open` when it is its open, with `bar` for its length (a bar that opened at 09:00 with `bar: 1h` is known at 10:00, and never at 09:00). `delay` adds what the feed took to publish. A row named by its day alone (`2026-01-05`) is a daily bar named by its open: say `time_is: open` and `bar: 1d`, and the bar is known when the day is over. With `time_is: close` such a row is refused, since the close would count as known when its day began, and so is a news item dated by its day alone. Times are written with a zone, or the source says one (`zone: "+00:00"`), or they are counted since 1970 (`times: seconds`, `milliseconds`, `microseconds`). A bar that has not closed by the time an API is asked is not handed over, whatever the API sends. Closed is closed by this machine's clock and, where the answer says when it was made, closed two seconds before that: an answer is dated in whole seconds (its `Date`, less its `Age` when it is a copy from a cache; at Bybit, the time the answer names), and a candle takes a moment to settle. So a pull made within two seconds of a close does not hand that bar over yet, and a later pull does. An answer that says it was made before a bar it holds had opened is refused: one of the two is wrong. Kraken and OKX mark what is still forming, and their bars are left out by that mark as well; a mark in another form than their guides give is refused. Binance, Bybit and Coinbase mark nothing, so an answer of theirs that does not say when it was made is refused. An `api` source written by hand is read by this machine's clock alone where its answers carry no date. A clock that runs behind holds back the newest bars without a word; one that runs ahead is caught only where the answer is dated or marked.

A row that cannot be read is refused with its file, its line and the file's own name for the column. Two rows for one bar that do not agree are refused; the same row twice counts once. Not read in this step: Parquet and Excel files, time zones by name (`Europe/Paris`), numbers with a decimal comma, an API that hands on a cursor from one answer to the next, and a signed request.

## The replayed market

What an agent learns on is the market replayed from the data sources, with every bar and item kept from the moment it became known (see Data). `milli-agents backtest` and `paper` run a team on it (see [Running agents](#running-agents)); in Python:

```python
from milli_agents.config import load_config
from milli_agents.market import Market
from milli_agents.sources import open_sources
from milli_rl.env import ReplayEnv
from milli_rl.episodes import build

config = load_config("milli-agents.yaml")
market = Market.pull(open_sources(config), "2026-01-05T00:00:00Z", "2026-02-01T00:00:00Z")
settings = config.optimize.slots["trader"].env

market.view("2026-01-10T12:00:00Z").state("BTC-USD")  # what was known then: the latest bars and items
env = ReplayEnv(market, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", settings)
episodes = build(market, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", settings)
```

- **A view** at a moment shows only what was known then: a bar from its close (plus the source's delay) and an item from its publication (plus the feed's delay). A state is the latest `bars_shown` bars of an asset and the latest `items_shown` items about it or about no one asset. Prompts and observations are built from a state and from nothing else of the market, and a test checks this on every data source: it changes every record that became known after a moment and requires the state, the observations and the episodes up to that moment to stay the same, byte for byte.
- **The paper broker** fills a market order at the close of the first bar that opened at or after the order, so never at a price the decision has already seen, nor at one older than the order. It needs bars that say when they opened: a file or an API whose times are bars' closes is given the length of a bar (`bar:`). Slippage moves the price against the order (a buyer pays more, a seller gets less), and the fee is a share of what was traded. A fill counts from the moment its bar became known. An order the data has no bar for does not fill. Shorts and negative cash are allowed; limits on them come with the risk rules.
- **The environment** (`ReplayEnv`) has Gymnasium's calls, `reset()` and `step(action)`, without needing Gymnasium. An action is the share of the account's worth to hold, from -1 to 1; orders still waiting count as held. The observation is the state and the account; the reward is the change in the account's worth over a step, as a share of the cash it began with (`pnl_net`), less the slot's `drawdown_penalty` (how much the step deepened the worst fall of the worth from its highest) and `turnover_penalty` (the share of the worth the step traded), each times its weight. The info of a step lists each reward's value. For a full step (the last of a stretch may be shorter) that starts with no order waiting, its `turnover_penalty`, and its `pnl_net` times the starting cash over the worth at the step, are what the reward library gives the same decision with a horizon of one step (a test checks this step by step); its drawdown is over the whole stretch. The stretch ends at its end (truncated) or when the account is worth nothing (terminated), and may not run past the asset's data.
- **One-decision episodes** (`build`) are made every `step`: the state at the moment, a position held before it, and, apart, what came later: the horizon they were made with, the price an order is sized by, the bar an order then fills at, every close and every item about the asset known up to a horizon later, and, to judge an alert that comes late, the closes and items of the horizon before. Only a reward function reads these. A moment is made only when the data goes on past the horizon (a bar opened a horizon later or after), and, for a slot rewarded by `pnl_net`, `drawdown_penalty` or `risk_adjusted` (`build`'s `rewards`, `pnl_net` unless given), only when a price is known after the order's fill and within the horizon; a moment left out is listed with the reason. A decision in the journal is judged from the same columns, rebuilt from the market. Episodes are written as lines of JSON with a first line that says how they were made; Parquet comes with the training extras.

The settings are a slot's `env`: `fees_bps` (5), `slippage_bps` (2), `horizon` (24h), `step` (1h), `cash` (10000), `bars_shown` (24) and `items_shown` (10). The arithmetic is the four basic operations on numbers added up one at a time in a fixed order, so a replay gives the same numbers on every system; a run over the sample's made-up market is checked against the same digest on Linux, macOS and Windows.

## Running agents

A team is the agents of a configuration. At each moment (a whole number of the team's steps since 1970, UTC), for each asset whose price is known, the agents decide one after another: each after the agents it `listens_to`, and shown their answers. Each is shown the state known then and nothing later. One agent may be the `trader`: it is also shown the share of the worth it holds, orders still waiting counted (as training shows it), and its answer sets the position. Every decision goes into the journal with the model's version, the share held before it (`position`, waiting orders not counted, as the environment and the rewards read it) and what the agent was shown (with the share it was shown, exact, when an order was still waiting: a language model reads it to two places and an ONNX policy clipped to -10 to 10), and its fills and returns are joined to it.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 260
---
flowchart TB
    V(["⏪ State at the moment · bars · items"]) --> TEAM
    subgraph TEAM["The team decides, one agent after another"]
        direction LR
        S("🗞️ sentiment<br/>rule:headline") --> T("🤖 trader<br/>rule:follow")
    end
    TEAM --> AFTER
    subgraph AFTER["Its orders, and the record"]
        direction LR
        B("🏦 Paper broker<br/>fills at the next bar") --> J("📒 Journal<br/>decisions · fills · returns")
    end
    %% The colours of the first diagram: knowing in blue, the agents in indigo, the orders and the record outlined in indigo.
    classDef know fill:#0969da,stroke:#0969da,color:#ffffff
    classDef act fill:#5a5fd6,stroke:#5a5fd6,color:#ffffff,rx:10,ry:10
    classDef box fill:#5a5fd614,stroke:#5a5fd6,stroke-width:1.5px,rx:10,ry:10
    class V know
    class S,T act
    class B,J box
    style TEAM fill:#5a5fd610,stroke:#5a5fd680,rx:16,ry:16
    style AFTER fill:#5a5fd610,stroke:#5a5fd680,rx:16,ry:16
    linkStyle default stroke:#8b949e,stroke-width:2px
```

`milli-agents init team --sample two-agents` writes that team: a sentiment agent that reads the latest made-up note about the asset, and a trader that holds what it says. Both are rules, so it runs with nothing to download:

```text
$ milli-agents backtest milli-agents.yaml
Backtest from 2026-01-05T01:00:00Z to 2026-02-03T20:00:00Z, every 1h.
  moments: 715
  decisions: 1430
  orders: 612, filled 612
  worth: 11,005.08 from 10,000.00 (+10.05%)
  outcomes: 2042, waiting for later data 0
  journal: none kept (--journal FILE keeps one)
  digest: sha256:3a75ababe6dd9d8208ac0020a3d10c16de7f661b7183524905eb25ca8cd7c989
```

The notes are made up to be right 7 times in 10, so there is something to gain; the number says nothing of a real market.

An agent's settings for running:

| Setting | What it says |
|---|---|
| `model` | What answers, from the table below. |
| `role` | `analyst` (default) or `trader`. At most one agent is the trader. |
| `answers` | What the agent may answer, such as `[long, flat, short]`; the slot's, when a slot trains it with fixed answers. Needed to run, except by a trader whose model gives a share (an ONNX policy, or own code). |
| `means` | What an answer means when its word does not say: a share from -1 to 1, or `keep`. Common words are known: `long`, `up`, `positive` mean 1; `flat`, `neutral` 0; `short`, `down`, `negative` -1; `hold` and `keep` keep what is held. Each of a trader's answers needs a meaning. |
| `listens_to` | The agents whose answers it is shown. They decide first; a circle is refused. An agent a slot trains cannot listen yet: its episodes show no other agents' answers until step RL-16. |
| `assets` | The assets it decides on; all of them when left out. |
| `env` | Its `bars_shown`, `items_shown`, and the `horizon` its returns are judged at, written one way across the team (`4h` and `240m` are refused together); a trader's also sets the `step`, the costs and the `cash`. An agent with a slot uses the slot's `env`. All agents decide at the trader's step, or with no trader at the first agent's. |
| `most_calls` | The most times an outside LLM is asked in one run (500); each ask is tried at most twice. A backtest that may ask more, once a moment about each asset, is refused before the first call. Paper cannot know which assets are still to come, so it checks the assets known at its first moment, and stops once the limit is reached. |

| `model` | What answers | Needs |
|---|---|---|
| `rule:flat` · `rule:momentum` · `rule:headline` · `rule:follow` | A fixed rule: hold nothing; the way the closes shown moved; the first word with a meaning in the latest headline about the asset; the way of the first agent it listens to. | nothing |
| `anthropic:<model>`, such as `anthropic:claude-haiku-5-5` | An outside LLM, asked at temperature 0 with your own key, from `ANTHROPIC_API_KEY`, or from the system's key store under `milli-agents` / `anthropic` when keyring is installed (`pip install keyring`). A key with a line end, a space or a control character is refused. It does not learn, so no slot can train it. A failed call is tried once more after 2 seconds, then the run stops; an error never shows the key. | your key; each call costs |
| a `.onnx` file | A policy shown the moves of the latest `bars_shown` closes and the position (clipped to -10 to 10). One output is the share to hold (clipped to -1 to 1); one output per answer picks the highest. Its metadata says which definition of those numbers it learned on, `features_version` (now `"1"`), as the trainers write it; a file without it, or learned on another, is refused. To add it to a file of your own, keeping its other metadata (`pip install onnx`): `m = onnx.load(path); onnx.helper.set_model_props(m, {**{p.key: p.value for p in m.metadata_props}, "features_version": "1"}); onnx.save(m, path)`. | `run-onnx` |
| a folder of weights, or of a LoRA adapter on its base | A language model shown the messages a slot is trained on. With fixed answers it gives the one whose first token is the most probable, which is what the all-answers update trains. A slot trained by grpo writes its decision, and the whole of it is read as one word, as its rewards read it (`long, then flat` means nothing). It is shown the messages as its trainer renders them (`milli_rl.prompts.render`: through its chat template, or, without one, joined by blank lines), and downloads nothing: an adapter names its base, and a relative name is read from the adapter's folder. | `run-llm` |
| `milli/<name>` | A version on Milli: pulling it comes with the milli target (step RL-14). Until then, download its weights and name the folder. | |

A slot with `algo: custom` runs your own code: its `load(artifact)` is given the model's path, and what it gives answers with `act(observation)`. Each decision records the model's `version`: the rule or the outside model by name, or a hash of the files (`onnx:sha256:…` with the weights files it names, `weights:sha256:…`, an adapter with its base), leaving out hidden files such as `.DS_Store` and `.cache`.

- **A backtest** pulls the stretch's data once and moves through it a step at a time. A source whose data is at hand (a file, made-up data) is pulled whole, so the first states show every bar and item they would with all of the data. A source asked for a stretch over the network (an API, an exchange) is asked once, from as far before the start as every agent's `bars_shown` bars take by the bar it states, with two bars and its delay to spare (a week when it states no bar). Its first states then show fewer items than all of its data would when its items are older, fewer bars when its market closes for longer than the two bars to spare, and fewer bars when it states no bar and a week holds fewer than `bars_shown` of them (set its `bar`). `--history` pulls every source from one length of time before the start instead. It pulls up to the longest horizon after the end, so the last decisions' returns are known. Without `--start` and `--end` it runs over the whole data, less the longest horizon; a source that pulls a stretch (an API, an exchange) needs both.
- **Paper** goes by a clock. At each moment it waits until then, and 3 seconds more for the bar to settle, pulls what has become known (from where a backtest would: data at hand whole at the first moment, and then each source from the oldest bar or item of it a state can still show, so a big file is not pulled whole every moment, unless it holds such a record from long ago: an asset whose data stopped then, or a rare item), decides and orders; an order fills once the bar after it is known. A moment the clock is already a step past (a machine that slept) is skipped, not decided late. `--as-of` runs it as if it were then, on data that exists, so a paper day takes seconds.
- **Both trade as the environment does**, each asset as `ReplayEnv` trades one. The trader holds its answer's share of the whole worth, sized at the last price known and filled at the next bar's close with the trader's costs, and is shown the share it holds the same way. So `long` in two assets holds the worth twice over, and the run says so (`leverage: the trader can hold up to 2 times the worth`): give the trader one asset, or, for a model that is not a rule, answers that mean less (`means: {long: 0.5, short: -0.5}`). Each step brings the holding back to the share when the price has moved it off (a short, or a share below 1). `keep`, or an answer that names none of the answers (an outside LLM may write one), trades nothing. A moment comes every step, as in the environment: when a market is closed, or an asset's data has stopped, the latest price is the price, and an order waits for the next bar (one that never comes never fills).
- **A run stops** once the account is worth nothing, as the environment's stretch does, and is worth then what it was worth at that moment. It also stops when a model cannot answer (an outside LLM that is not reached or asked past its `most_calls`, an ONNX or weights model that fails or runs out of memory): it says why, keeps every decision made until then in the journal (also those made earlier in the moment it failed), and the command ends with 1.
- **Each run starts a journal of its own**, and records the fills known by its end.
- **Tests hold them together:** the runtime places the same orders at the same prices as `ReplayEnv` over 120 steps, also with a step shorter than the bar, records the same position, and shows the trader that position with orders still waiting counted; a paper run as of a past day decides, fills and ends worth what the backtest of that day does, also with an asset that starts later, with a source's delay, and when the run stops; the first states of data at hand show what the whole data shows, for news items however old, a market closed at night and at weekends, and assets whose news differs; a source asked for a stretch is asked once, from the same start on paper as in a backtest; and changing what became known after a moment changes nothing an agent is shown up to it, nor the position it holds.

## Rewards

A reward judges one decision from what came after it. The same functions judge an episode in a training job, every answer to an episode at once (the all-answers update) and a decision in the journal, so all three give the same numbers. A slot names its rewards with a weight each, and its reward is their weighted sum, added in the order written.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/decision-timeline-dark.svg">
  <img alt="A decision at 10:00 sees only A's close, 100. Its order fills at B's close at 11:00. Over two hours the position is valued at C's close at 12:00: long −5.3%, flat 0%, short +4.7%, after fees of 10 bps and slippage of 20 bps. Over one hour the horizon ends as the order fills, so pnl_net, drawdown_penalty and risk_adjusted leave the decision out." src="docs/figures/decision-timeline-light.svg" width="100%">
</picture>

<sub>The hand-worked market of the tests: each bar is known only at its close (the dot). The numbers come from the reward library itself.</sub>

```python
from milli_agents.journal import Journal
from milli_rl.rewards import every_answer, score_journal

slot = config.optimize.slots["trader"]
journal = Journal("my-journal.sqlite")
every_answer(episodes.rows[0].as_data(), slot.answers, slot.reward, slot.env, slot.means)
scored, skipped = score_journal(journal, market, slot.reward, slot.env, slot.means, agent="trader")
```

What an answer means is a number from -1 to 1, or `keep`: for trading, the share of the worth to hold after the decision, and `keep` holds what was held before; for sentiment, its sign is the direction expected; for news tracking, anything but 0 is an alert, and `keep` is none. These words have a meaning, in any case:

| Meaning | Words |
|---|---|
| 1 | `long` `up` `bullish` `positive` `yes` `alert` `event` |
| 0 | `flat` `neutral` `none` `no` `quiet` |
| -1 | `short` `down` `bearish` `negative` |
| `keep` | `hold` `keep` |

`buy` and `sell` say nothing of how much, so a slot that answers them gives them a meaning. An answer that has no meaning is invalid: `invalid_answer` gives it -1 and every other reward 0. A decision in the journal is judged with its `position` as the share of the worth held before it (none is 0); after a rise it may be past 1, and past 10 it is refused as more likely a number of units. The journal does not say what orders were still waiting, so a decision made while one was (a step shorter than the bar) is judged as if none were, and its score may differ from what the account made.

| Reward | What it is | Its settings |
|---|---|---|
| `pnl_net` | The change in the worth from the decision to a horizon later, as a share of the worth at the decision, holding the answer's share of it: the trade is sized at the last price known, filled at the next bar's close with slippage and a fee, and counted once its fill is known, and the worth is valued at the last price known, as the paper broker does. A decision whose order is not filled, or filled with no later price known, by the horizon would earn only its costs, so `pnl_net`, `drawdown_penalty` and `risk_adjusted` refuse it: give them a horizon longer than the wait for a fill (with daily bars, an order fills at the next close, and a horizon of `2d` judges one day of holding). So is a decision that keeps what it held, since every answer to it would differ only by its costs. | |
| `drawdown_penalty` | Minus the largest fall of the worth from its highest so far, starting at the decision, over every close known up to a horizon later. | |
| `turnover_penalty` | Minus the share of the worth traded. | |
| `risk_adjusted` | `pnl_net` over how much the price moved on the way: the root of the sum of the squared moves from close to close, at least one basis point. | |
| `outcome_match` | 1 when the answer's direction is the one the price took by the horizon, else 0. A move of `band_bps` or less either way is no move. | `horizon`, `band_bps` (10) |
| `event_recall` | 1 for an alert that an event then confirms within the horizon, else 0. | `horizon`; `sources`, `move` or both |
| `false_alarm` | -1 for an alert that no event confirms within the horizon, else 0. | as `event_recall` |
| `lateness` | For an alert about an event already confirmed within the horizon before the decision: minus how long before, as a share of the horizon. A move is measured from the price known a horizon before. | as `event_recall` |
| `invalid_answer` | -1 for an answer that has no meaning, else 0. | |

An event is confirmed by an item about the asset from one of `sources`, or by a close that has moved by `move` (0.03 is 3%) or more from the price at the decision, whichever comes first. With no price known a horizon before, only an item can confirm an earlier event for `lateness`. A reward's `horizon` is its slot's `env.horizon` unless given, and may not be longer, since nothing later is kept; a horizon shorter than a bar sees no price become known, so `outcome_match` then finds no move. Columns made with one horizon and judged with another are refused. Bands and moves are compared exactly on the numbers as written: from 100 to 107 is a move of 0.07. The rewards of every answer to a sample of the made-up market's episodes are checked against a golden file, to within 1e-12, on Linux, macOS and Windows.

## The pattern report

The pattern report finds where a policy loses, so that the next round practises there more. It slices scored decisions by the market's regime at each decision, by asset, by six-hour stretch and day of the week (UTC), and by whether the agents disagreed, and lists a slice as losing when its mean reward is below 0 and below the rest's by `z` standard errors or more (Welch's test, 3 unless given), with at least `least` decisions in it (30). `weights()` gives each decision how much more often the next round samples it: `boost` (2) in a losing slice, 1 elsewhere.

```python
from milli_rl.patterns import report, rows_from_journal

made = report(rows_from_journal(scored, journal, slot.means), market, overlap=24)
print(made.text())  # the losing slices first, then every slice
made.weights()
```

The regime is read from what was known at the decision and nothing later: the trend is the move over the last `lookback` bars (24), up, down or flat, and the volatility, the root of their mean squared move, is calm or volatile by whether it is at most the median of the volatilities of the report's earlier decisions on the asset; the first `history` decisions on an asset (10) have none. Decisions whose rewards run at the same time share prices, so `overlap` (how many run at once: the horizon over the step, such as 24 for a horizon of 24h and a step of 1h) widens the standard errors by its square root. Even so, a slice of overlapping decisions is a pointer to where to look, not a proof. A test plants a regime where a policy loses in a made-up market, scores a journal of its decisions over two hours (an `overlap` of 2) and requires the report to find it, and the same market without the plant to list no slice at all.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/planted-market-dark.svg">
  <img alt="Hourly prices of the planted market over twelve weeks, on a log scale, falling from 100 to about 1.5. Calm and volatile two-day blocks alternate, and the volatile ones, shaded, drift down." src="docs/figures/planted-market-light.svg" width="100%">
</picture>

<sub>The planted market: calm and volatile two-day blocks in turn, the volatile ones drifting down.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/planted-report-dark.svg">
  <img alt="The report's slices as bars of z against the rest. Listed as losing: volatility = volatile (z −6.24), regime = down, volatile (z −5.47) and trend = down (z −4.54). No calm slice, time of day or weekday is listed." src="docs/figures/planted-report-light.svg" width="100%">
</picture>

<sub>What the report makes of a trader who stays long all the way: the volatile blocks are found first, and no calm slice, time of day or weekday is listed. The same report as text: <a href="docs/figures/planted-report.txt">planted-report.txt</a>.</sub>

## Training a round

A round trains one slot. It starts from a parent: the base model, or an earlier round's candidate. It trains on this round's episodes with `replay_share` of each batch drawn from earlier rounds' (0.3), keeps the checkpoint that does best on a validation slice (the parent's own weights included), writes the candidate as safetensors, loads it back from disk, and scores the parent and the candidate on a later stretch that neither saw. From Python, as below; `milli-agents rounds` runs rounds one after another, each past the gate ([Rounds and the gate](#rounds-and-the-gate)).

```python
from milli_rl.episodes import build
from milli_rl.scoring import Stretch, slices
from milli_rl.trainers import run_round

slot = config.optimize.slots["trader"]
(a, b), (c, d), (e, f) = slices("2026-01-05T00:00:00Z", "2026-03-01T00:00:00Z", slot.env.step, slot.env.horizon)
episodes = lambda start, end: build(market, "BTC-USD", start, end, slot.env, (-1.0, 0.0, 1.0), rewards=slot.reward).rows

first = run_round(
    slot,
    "rounds/1",
    train=episodes(a, b),
    validation=episodes(c, d),
    scoring_rows=episodes(e, f),
    scoring=Stretch(market, "BTC-USD", e, f),
    base="Qwen/Qwen2.5-0.5B-Instruct",
)
second = run_round(
    slot,
    "rounds/2",
    train=...,
    validation=...,
    scoring_rows=...,
    scoring=...,
    base="Qwen/Qwen2.5-0.5B-Instruct",
    parent="rounds/1/candidate",
    earlier=episodes(a, b),
)
```

To run a language-model candidate as an agent's model, give `base` as the absolute folder the base model was downloaded to. The adapter records `base` as given, and the runtime loads only a base that is a folder, reading a relative one from the adapter's folder: a candidate trained from a Hub name, as above, is refused until its `adapter_config.json` names the folder.

| Trainer | Slot | How it learns |
|---|---|---|
| `all_answers` | A language model with a fixed set of answers (the default for one) | Every answer's reward is known for a one-decision episode, so nothing is sampled. Each step reads the model's next-token scores at the last position of each prompt only, takes each answer's first token as the answer (answers that start with the same token are refused), and moves the model's choice among the answers by each answer's advantage: its reward less the mean of that episode's answers, over the batch's standard deviation. `update: advantage` (the default) moves each answer's log-probability by its advantage; `update: expected` raises the expected reward over the answers, as spike RL-S1 did, which barely moves a model already sure of one answer. A second term keeps the model's probability on the allowed answers. LoRA on every linear layer. |
| `grpo` | A language model that writes text (an option, not a default) | TRL's GRPO trainer: `num_generations` answers to each prompt, rewarded by the slot's rewards, each compared with the others to the same prompt. A step whose answers all earned the same has no gradient. |
| `ppo` (default), `sac` | A policy over numbers | Stable-Baselines3 on the replayed market's environment. The observation is `milli_rl.features.vector`: the moves from close to close of the bars shown, and the share held, orders still waiting counted, as scoring shows it; the action is the share to hold. |

Every round writes `round.json`: the slot, its parent (`base`, or the parent's folder and the digest of its files), the candidate's digest, the seed, the libraries' versions, and the training record: the validation score at each check, the step chosen and what the weights written score there, the curve, and the health of those weights on the validation slice, each moment asked with the share its own answers hold. The health is the **turnover** of its answers (the share of the worth traded per decision), the **spread** of its answers (the share of each answer and their entropy, or the mean and deviation of a number) and, for GRPO and the all-answers update, the **share of steps without a gradient**. Parent and candidate are each scored two ways:

- **single states**: each scoring episode on its own, the answer's reward as the slot's rewards give it;
- **sequential replay**: the scoring stretch cut into 20 paper accounts that start from cash, each run step by step through the environment, the model asked with the position its own decisions left, so that costs and turnover count. Answers that keep, or that mean nothing, hold what is held.

The record lists the candidate's gain on each, per episode or account, with a 95% interval by resampling (none from a single account, as `rounds` replays one through the window: its gate's blocks give the interval). It is a diagnosis: the gate that decides is in [Rounds and the gate](#rounds-and-the-gate). A candidate is written as safetensors (an adapter for a language model; for a policy, `policy.safetensors`, with SAC's learned entropy coefficient, and `policy.json`), and a policy also as `policy.onnx`; never as a pickle. `policy.onnx` is what the agent runtime runs: its input is a state's `milli_rl.features.vector`, float32 `[1, size]`, its output the share, `[1, 1]`, its opset 18, and its metadata names the features' version (`features_version`). It is checked with onnxruntime against the policy on made-up states, small and large; a file that answers otherwise is removed and the round stops.

A round refuses parts that do not follow one another in time: validation must start a horizon after the last training episode (and the last replayed one), and scoring a horizon after the last validation episode, as `slices` cuts them, since an episode's reward reads the prices of a horizon after it. Pattern-report `weights` are for a language-model slot; a policy slot refuses them. A round also refuses a `role` the agent runtime would not run the slot in: a policy for an analyst, or grpo for the trader. A step whose loss is no longer a finite number stops the round, with the step.

A language-model slot is asked as the agent runtime asks it, with the same messages (`milli_rl.prompts.messages`) rendered into the same text (`milli_rl.prompts.render`). The messages hold its agent's name (`agent`, `trader` unless given), the moment, and each bar and news item known then. They hold the account's position, to two places, only when the agent's `role` is `trader`, as only the trader is shown it at run time; an analyst's slot learns without it. A slot with answers is read by the first token of each (`milli_rl.prompts.first_tokens`), as the runtime reads it; a slot without answers is asked for its decision. A policy sees `milli_rl.features.vector`, as the runtime shows it, and `policy.json` records the definition it learned on (`features_version`): a parent saved under another is refused. A slot can be given a prompt of its own (`prompt_of`).

The tests train a tiny model, a two-layer Llama made inside the test with a tokenizer of the prompts' own words, on a made-up market whose notes say which way the price will go. In each of five seeds the all-answers update learns to follow the notes (95% or more of the decisions, and its paper accounts beat the parent's), does not learn on notes that are noise, and round 2, from round 1's candidate as written, follows notes that have turned wrong. PPO learns to stay long in a rising market. GRPO turns a tiny base that writes nothing meaningful into one that answers a word, and starts round 2 from round 1; SAC's round 2 starts from round 1. On two CPU threads, the trainers' tests take about three minutes.

## Rounds and the gate

`milli-agents rounds` trains one slot in rounds on its configuration's data, each round's candidate judged against its parent before it can replace it. The learning sample runs three rounds in about half a minute on the CPU it was tested on (it needs the rl-llm extra):

```bash
milli-agents init learn --sample learning   # its configuration, and tiny-base/: a tiny model made from its own prompts
milli-agents rounds learn/milli-agents.yaml
milli-agents series learn/series/trader
```

```text
round 1: scored 2026-01-19T03:00:00Z to 2026-01-26T03:00:00Z, from base
  no_clear_difference: the gain 0.00845877 a block could be -0.00756511 at 99.5%: not shown above 0
  56 blocks, look 1; smallest gain 0.006, the window could prove 0.00508986
round 2: scored 2026-01-26T03:00:00Z to 2026-02-02T03:00:00Z, from base
  no_clear_difference: the gain 0 a block could be 0 at 99.5%: not shown above 0
  56 blocks, look 1; smallest gain 0.006, the window could prove 0.00412561
round 3: scored 2026-02-02T03:00:00Z to 2026-02-09T03:00:00Z, from base
  better: gains 0.019341 a block, at least 0.00357727 at 99.5%
  56 blocks, look 1; smallest gain 0.006, the window could prove 0.00440084
best so far: round 3, rounds/003/job/out/candidate
stopped: rounds.max: 3 rounds have run
```

Round 2 kept its parent's weights (no checkpoint did better on its validation slice), so its candidate decided as the base did in every block, and the gate said so.

**Walk forward.** The first round trains on `rounds.first` of the data (14 days unless given) and is scored on the next `rounds.window` (7 days); each later round trains on what came since the last round's window began, replays everything older as `replay_share` of each batch, and is scored on the next window. The last `rounds.validation` (0.2) of a round's new time chooses the checkpoint. A gap of one horizon, rounded up to whole steps, comes before the validation part and before the window, so no reward a part learns from reads a later part's prices. Each round starts from the best so far: the base, until a candidate is `better`.

**The gate.** Parent and candidate are scored on the same blocks of the window: each block a horizon long, rounded up to whole steps. A slot that trades is scored by sequential replay on one paper account through the window, so its own turnover, fees and drawdown count, and a block's score is the account's step rewards in it added up (0 once the account is worth nothing). A slot that does not trade is scored by the mean reward of its decisions in each block. A paired bootstrap of the blocks' differences (10,000 resamples, `gate.resamples`) gives the verdict:

| Verdict | When |
|---|---|
| `better` | the interval's lower bound is above 0 and the mean gain a block reaches the slot's `smallest_gain` |
| `worse` | its upper bound is below 0 |
| `not_comparable` | the two were not scored on the same blocks, fewer than two blocks have scores, or the window's looks are used |
| `no_clear_difference` | anything else |

A window allows ten comparisons (`gate.looks`), each at 0.05/10, so that trying again until something looks better does not pass the gate: the looks are counted per slot, base model and window in `series/looks.json` beside the configuration, for every series of it (a new series on the same windows does not start the count again; rounds of two slots may run at once), and an eleventh is refused. `smallest_gain` is set on the slot, in the units of its score: 0.001 a block (a tenth of a percent of the account) for a slot that trades unless given, 0.02 for one that does not. A candidate identical to its parent differs by 0 in every block and is never `better`. One that only trades more often pays its fees in its blocks' scores: on the sample's data, holding a quarter and three quarters in turn against a parent that holds half is not `better` in the week that rose most or in the one that fell most (Milestone 1's test).

**Before a round trains**, it works out from the market alone the smallest gain its window could show at 80% power, if the two versions disagreed on `gate.disagreement` (8%) of their decisions. When that is more than `smallest_gain`, the series stops with "collect more data first": make `rounds.window` longer, or `smallest_gain` larger. The series also stops at `rounds.max` rounds, after `stop_after_no_gain` rounds in a row without `better` (2), when the data ends before the next window and a horizon after it, and when a round's job fails, with the job's own error.

**The series folder** (`series/<slot>` beside the configuration unless `--series` names one) keeps `series.json` (what is trained, from which base, on which asset), `lineage.json` (each round's times, its data's digest, parent, candidate with its digest, verdict, and what its window could prove; the best so far; why the series stopped; failed rounds), and each round's job under `rounds/`. Running `rounds` again continues after the last round, so raising `rounds.max` adds rounds to a series; a round whose job failed is run again, its failure kept under `failed` and its job folder as `rounds/NNN/failed-1`, and `series` says so. A folder that holds another series (another slot, algorithm, base or asset) is refused, and so is a series continued on other times (`rounds.first`, `window` or `validation`, the slot's step or horizon, or where the data starts changed) or other data for a round it ran, or whose best candidate changed since the gate judged it. Stopping `rounds` (Ctrl+C) stops the running job too.

**Each round is a job**, the contract every compute target runs: a folder with `job.json` (the slot's settings, the parts of time, the base, the parent by path and digest, the seed and the blocks) and `market.jsonl` (the market up to the window's end and a horizon after, nothing later, checked against its digest), run as `python -m milli_rl.job <folder>`. It writes `out/round.json` and `out/candidate` as a round from Python does, `out/blocks.json` with the parent's and the candidate's score in each block, and, for a language-model slot, `out/patterns.json`: the parent's pattern report on the training episodes, whose losing slices the round sampled twice as often. A job that fails writes `out/failed.json`. The `local` target runs it as a process of its own beside your own; a target can be asked to `submit`, give a job's `status` and `logs`, `stop` it and `fetch` what it wrote. The other targets (`milli`, `docker`, `aws`, `azure`, `gcp`) come in later steps, and naming one refuses the rounds with the step that builds it.

For now rounds train one asset a slot (name it in the agent's `assets` when the data has more), and a slot that learns cannot listen to another agent (RL-16).

### Paper period, release and roll back

A candidate the gate calls `better` becomes the parent of the next round at once, but the agents go on running what they ran until its owner releases it, after a paper period on time it was not judged on:

```bash
milli-agents paper learn/milli-agents.yaml --candidate 3     # 14 days as time passes (release.paper_days)
milli-agents paper learn/milli-agents.yaml --candidate 3 --as-of 2026-02-10T00:00:00Z --for 14d   # or on data you have
milli-agents release learn/milli-agents.yaml --round 3
milli-agents rollback learn/milli-agents.yaml
```

`paper --candidate N` runs the team with the slot's agent on round N's candidate (and the other agents on their own releases, if any), trading a paper account of its own, into a new journal in the series folder (`paper/round-NNN-K.sqlite`). Each run is recorded in `paper.json`: its journal and the journal's digest, its first and last moment, its clock (as time passed, or replayed as of a moment), and the version the candidate's decisions carry. A run replayed as of a moment must start after the candidate's scoring window and the horizon after it.

`release --round N` refuses a candidate the gate did not call `better`, and one whose paper runs together cover fewer than `release.paper_days` days (14). A run counts when it ran to its end without skipping a moment (a machine that slept skips them), while its journal is unchanged, and when every decision of the slot's agent in it carries the candidate's version, one version for all its runs. It counts only the moments, a step each, at which every asset the agent decided on had new market data (a bar less than a step old, or less than the time between its bars). Past the data's end, or in a hole in it, the agents decide on the last price known, which is no time on paper. So a run on a file or made-up data that has ended counts nothing, and a source that stalls costs the time it stalls past a step (or past the time between its bars). Overlapping runs count their time once, and `release` says why each run that does not count, or counts less than it ran, does so. Released, the candidate is what `backtest` and `paper` run for the slot's agent, and each says so; `rollback` returns to what the agents ran before the current release: the release before it, or the configuration's own model. A candidate whose files changed since the gate judged it is not released, and a release whose files changed is not run. `releases.json` in the series folder keeps every release and roll back. The agents run the releases of the series in the default folder (`series/<slot>`), not of one named with `--series`.

### Your own code

A slot with `algo: custom` learns in rounds by your own code, a Python file with two functions:

```python
def train(context):     # learn from the round, write what to keep at context.artifact, return its path
    ...

def load(artifact):     # what act(observation) answers with: one of the agent's answers, or a share
    ...
```

`context` holds the round's episodes (`context.episodes`: each with its `state`, the `position` held and what came `later`), its validation and replayed episodes, `context.reward(episode, answer)` by the slot's rewards, `context.replay(start, end)` (the replayed market, a step at a time, as the policy trainers learn on it), the parent's artifact (`context.parent`), the slot's `params`, `seed` and the round's budget. The file travels in the job (`code/`, checked by its digest), and the round scores the parent's and the candidate's `act` as it scores any slot, with what the agent runtime gives `act` and reading its answers as the runtime reads them (text for a slot with answers, a share from -1 to 1 otherwise; anything else stops the round), so the gate judges your code as it judges the built-in trainers. `train` sees nothing known at or after the scoring window's start, and `context.replay` ends by the validation part's end. Each way of scoring loads the policy afresh, in a module that never trained, as the runtime loads it. An artifact folder may hold no hidden files (named with a leading dot), since a model's digest and version leave those out. A candidate on paper or released runs by the copy of the code the gate judged it with, not by the file beside the configuration now. Own code runs in the round's process, so it is trusted code: these checks keep out lookahead by mistake, not code written to read the job's files. A first round with no artifact to start from (no `model` on the agent) is compared with holding nothing; one that does not trade needs an artifact to start from. `milli-agents init` writes an example, `my_rl/policy.py`: a bandit that learns which answer earned most after each kind of news item or move, with nothing but Python. Own code imports only what is installed where its round runs: a file beside it is not taken into the job yet (the Docker target will pack it, RL-20).

## The journal

The journal is the record that learning starts from: what each agent decided, and what became known afterwards. One journal is one sequence of decisions, such as a paper account or one backtest. It is one SQLite file.

A **decision** has a time, an agent, an answer, and optionally the asset it is about, the model version that answered, the position held before it and what the agent was shown. Its id is made from the agent, the asset and the time, so a broker can carry it out with an order and bring it back with the fills.

An **outcome** is something that became known later about a decision. There are four kinds, each added by its own joiner:

```mermaid
---
config:
  flowchart:
    wrappingWidth: 260
---
flowchart LR
    D("🗳️ A decision<br/>time · agent · answer") --> R("📈 return · from prices") & F("🧾 fill · from a broker") & L("🏷️ label · from labels") & E("📰 event · from items or moves")
    classDef dec fill:#5a5fd6,stroke:#5a5fd6,color:#ffffff,rx:10,ry:10
    classDef box fill:#5a5fd614,stroke:#5a5fd6,stroke-width:1.5px,rx:10,ry:10
    class D dec
    class R,F,L,E box
    linkStyle default stroke:#8b949e,stroke-width:2px
```

| Kind | What it is | Joined from |
|---|---|---|
| `return` | The market's move from the decision to a horizon such as `4h`: the last price known at the horizon over the last price known at the decision, less one | Prices, each with the time it became known |
| `fill` | What a broker executed for the decision: quantity, price and fee | Fills that carry the decision's id |
| `label` | What the decision was later labelled as | Labels for one decision, or for an asset and a stretch of time |
| `event` | Whether an event was confirmed within a horizon, and by what | Your own rule: a later item from a named source, a price that has moved by a stated share or more, or either |

Rules the journal keeps:

- **Nothing is rewritten.** A decision is recorded once and an outcome is added once. The same thing again changes nothing. Something else in its place is refused, and a joiner that finds the data now gives another outcome than the one recorded reports it and keeps the record.
- **Nothing from the future.** Every value has the time it became known, and is used only from then on. The price at a decision is the last one known at or before it. An outcome is dated when it became known, never before its decision.
- **Nothing guessed.** An outcome that later data could still change is left waiting. A price as old as the horizon is not used, so an asset that stopped trading does not show a return of 0. A joiner judges a decision from the data it is given, so it is told which decisions that data covers.
- **An outcome does not depend on the answer.** It is a fact about what happened next, so a reward can be worked out from it for every answer the agent could have given.
- **No account.** A fill has an id, a decision, a time, a quantity, a price and a fee. A field that names an account is refused.
- **The same everywhere.** Times are UTC, kept as whole microseconds, and read by one fixed pattern. Numbers are doubles, as JSON's are: a number written with more digits than a double keeps (about 17) is kept as the nearest double, and a whole number too large to keep (above 2^53) is refused where a number is measured. The arithmetic is the four basic operations, which give the same bits on every system. Whether a price has moved by the stated share is worked in exact decimal arithmetic on the numbers as they are kept: from 10 to 12 is a move of 0.2. A return or a move too large to be a number is listed as could not be joined.
- **Every refusal names the file.** A file that is not a journal, one that cannot be read or written, one that another program is writing and one that another program changed are each refused with the file's name.

### Replaying a recorded day

`milli-agents replay` moves a clock through a recorded day. At each look it records the decisions made by then and joins the outcomes that can be known by then. The journal comes out the same however often the clock is looked at, and on every system. Its digest shows that in one line:

```text
$ milli-agents replay
Replayed the sample day, 2026-01-05T00:00:00Z to 2026-01-06T06:00:00Z.
  decisions: 48
  outcomes: 84 (returns 40, fills 7, labels 13, events 24)
  new this time: 48 decisions, 84 outcomes
  waiting for later data: 8
  digest: sha256:f8832c85710861db8e876f58876f1e09a49b9a5868be3f13e5242c6a2630da49
```

The sample day comes with the package: three agents on two made-up price paths. No market data is bundled. The eight outcomes that wait are day-long returns whose horizon lies past the end of the recorded data.

`milli-agents replay my-day --journal my-journal.sqlite` replays a day of your own into a file. Replaying the same day into the same file again adds nothing. It exits with 1 when the day's data gives other outcomes than the journal already holds, and with 2 when the day or the journal cannot be read, or the day's decisions are not the journal's; in that last case nothing is written. `milli-agents journal my-journal.sqlite --export lines.jsonl` writes the journal as lines of JSON; the digest is the SHA-256 of that file.

One journal takes one day after another. A replay judges the returns and events of its own folder's decisions only, because its prices and items say nothing about another day's. So an outcome whose horizon runs past the folder's `end` waits, and it is joined when a folder that covers both the decision and the horizon is replayed. A folder may cover any stretch of time, and may overlap what was replayed before.

Replay folders in the order of their days. A fill or a label joins a decision that the journal already holds, so one that is about a decision in a folder replayed later is not joined then (a fill, and a label that names its decision, are listed as could not be joined). Replaying its folder once more joins it, and no order writes an outcome that the days do not give. One horizon has one name in a journal: a day that writes `240m` where the journal holds `4h` is refused before anything is written.

A recorded day is a folder:

| File | What it holds |
|---|---|
| `day.yaml` | `start`, `end`, the `step` between looks at the clock, and which outcomes to join: `returns` (a `horizon`, and optionally the `agents` it is for) and `events` (a `name`, a `horizon`, and `sources`, a `move`, or both) |
| `decisions.jsonl` | One decision a line: `at`, `agent`, `answer`, and optionally `asset`, `version`, `position`, `seen` |
| `prices.csv` | The columns `asset`, `at` and `price`. `at` is when the price became known: a bar's close, not its open |
| `items.jsonl` | News items: `id`, `at`, `source`, and optionally `asset` |
| `fills.jsonl` | `id`, `decision`, `at`, `quantity` (below zero for a sale), `price`, and optionally `fee` |
| `labels.jsonl` | `name`, `value`, `at`, and either `decision` or `asset` with `start` and `end` (and optionally `agent`) |

Only `day.yaml` and `decisions.jsonl` are required. The records of a file may come in any order, and a record dated after the day's `end` is not used. Every time is written with its zone (`Z`, `+00:00`, `+0000` or `+00`), like `2026-01-05T04:00:00Z`, and to the microsecond at most: any digits after the sixth must be zeros. A wrong line is refused with its file, its line and its field named, and an unknown field or a name given twice is refused too. So is a file in the folder whose name is nearly one of the six (`Prices.csv`, `fill.jsonl`), or any other `.csv`, `.jsonl`, `.json`, `.yaml` or `.yml` file: left alone, it would be read on one system and silently left out on another. What systems and editors leave beside a file is not refused (names that start with a dot or with `~$`, such as the `._prices.csv` that a Mac's `tar` adds), nor is a folder inside the folder. One of the six that is there but cannot be a file, such as a link whose target is missing, is refused and not left out.

The replay is a check of the journal and its joiners. It does not run agents against a market: that is the simulator, in a later step. It does the whole join again at every look at the clock, so a long recording with a short `step` is slow; at most 100,000 looks are made.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check . && ruff format --check .
```

The README's figures are drawn from the code and the tests' own markets by `python docs/figures/make_figures.py`, and a test fails when a file differs from what it draws.

CI runs the full suite on Linux for every pull request, and the tests marked `portability` on macOS and Windows. Today every test has the mark. Tests that need an extra skip without it, so more jobs install extras, with torch's CPU wheel: on Linux, one `run-onnx` and `run-llm` for the agent runtime's models, another `rl-llm` and `rl-policy` for the trainers; on macOS and Windows, `rl-llm` for Milestone 1, the learning sample's three rounds (`tests/test_milestone1.py`). There, a test that needs an extra the job installs fails if it will not import, instead of skipping (`MILLI_EXTRAS`). CI installs the package as a wheel, not in place, so a file missing from the package fails there.

Rules that keep the code portable: paths through `pathlib`, text read and written as UTF-8, no shell commands, no POSIX-only calls, and heavy libraries only as extras.
