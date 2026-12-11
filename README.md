# milli-agents

A framework for multi-agent trading systems whose models learn by reinforcement learning in rounds, with [Milli](https://milli.training) as the default training backend. It runs on macOS, Windows and Linux.

**Status: step RL-2 of the plan.** What exists is the package, the configuration schema with its defaults, the decision journal with its outcome joiners, and a command line for both. Nothing trades and nothing trains yet. The repository is private and not published; no licence has been chosen.

## Install

Python 3.11 or later.

```bash
python -m pip install .
```

## Commands

```bash
milli-agents init my-system                      # writes a sample configuration and its own-code file
milli-agents check my-system/milli-agents.yaml   # says what is wrong, setting by setting
milli-agents show my-system/milli-agents.yaml    # prints every setting with its default filled in
milli-agents data                                # says what the sample's data sources give, and under which terms
milli-agents replay                              # replays the sample day into a journal and prints its digest
milli-agents journal my-journal.sqlite           # says what a journal file holds, and its digest
```

`check` exits with 0 when the configuration is valid and with 2 when it is not. A refused configuration names the setting each problem is about, and lists every wrong setting together:

```text
milli-agents.yaml is not valid (2 problems):
  mode: must be 'backtest' or 'paper', not 'papr'
  optimize.slots.trader.params.lora_rank: unknown setting: did you mean 'lora_r'?
```

The check works in three steps and reports everything a step finds: how the file is written (a name given twice, broken YAML), then each setting on its own, then the rules that hold across settings. So a file with a misspelt setting and a missing budget is refused twice, once for each.

`show` prints the characters of your text as they are when it prints to a screen that can show them. Sent to a file or a pipe (`show a.yaml > b.yaml`), it writes plain ASCII with every other character as an escape, because what a redirected console does to other characters differs between systems and shells. Either form loads to the same configuration.

## The configuration

One YAML file. `milli-agents init` writes a commented sample, and `milli-agents show` prints every default.

| Part | What it says |
|---|---|
| `purpose` | What the system is for, in a sentence. Required. |
| `mode` | `backtest` (default) or `paper`. Live trading is not built yet. |
| `agents` | Each agent by name, with the `model` its weights come from. An agent with no model needs a slot that trains it. |
| `optimize` | Leave it out and nothing learns. Otherwise: the `target`, the `rounds`, the `budget`, the `slots` and the `release` rule. |

How the file is read, where it differs from what some YAML readers do:

- Only `true` and `false` are true and false. `yes`, `no`, `on` and `off` are text, so they can be answers or names.
- A number is decimal: `0120` is the whole number 120, not octal, and `1:00` is not a number. `1e6` and `1_000_000` are numbers.
- Nothing is read as a date.
- Text that reads as a number, or as true or false, needs quotes where text is expected: `answers: ["1", "0", "-1"]`.
- The file is UTF-8. UTF-16 with a byte-order mark, which Windows PowerShell writes with `>`, is read too.

A slot under `optimize.slots` names an agent and says how its model learns:

| `algo` | For | Its parameters |
|---|---|---|
| `all_answers` | A language model whose answer is one of a few fixed choices, listed in `answers`. The default when `answers` is given. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `states_per_step` |
| `grpo` | A language model that writes text. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `prompts_per_step`, `num_generations`, `max_completion_length` |
| `ppo`, `sac` | A policy over numbers, such as position sizing. | `learning_rate`, `total_timesteps`, `net_arch` |
| `custom` | Your own RL code, named in `code` by a path from the configuration's folder, written with `/` and with the capitals the file has on disk. It runs on `local`, `docker` or your own cloud, not on Milli. | Passed to your code as they are. They are plain data: text, finite numbers, true or false, lists and nested settings. A name is always text, so a number used as a name needs quotes: `{"0": 1.0}` |

Rules that hold across settings:

- A target that costs money (`milli`, `aws`, `azure`, `gcp`) needs a `budget` with `per_round_usd` and `total_usd`.
- A slot must name an agent, and a slot trained by `all_answers` or `grpo` needs that agent to have a model.
- Rewards come from the built-in list: `pnl_net`, `drawdown_penalty`, `turnover_penalty`, `risk_adjusted`, `outcome_match`, `event_recall`, `false_alarm`, `lateness`, `invalid_answer`.
- A setting that is unknown, or given twice, is refused. Nothing is silently ignored.

## Data

A `data:` section names where bars and news come from. No data comes with the package, and every source hands over the same two kinds of record whatever it reads: a **bar** (an asset's open, high, low, close and volume over a stretch of time) and a **news item**. Each is stamped with the time it became known, and that is the only time anything later may use it from.

```yaml
data:
  market: {adapter: synthetic, seed: 7, notes: {}}
  mine:   {adapter: file, path: data/btc-1h.csv, asset: BTC-USD, time_is: open, bar: 1h}
```

```bash
milli-agents data                                # the sample's made-up data: how much, from when to when, and its digest
milli-agents data my-system/milli-agents.yaml    # the same for your sources
milli-agents data my.yaml --start 2026-01-05T00:00:00Z --end 2026-01-12T00:00:00Z
```

Each adapter states whose data it reads and the terms it relies on, and `data` prints them. An adapter without that statement cannot be registered, and a test fails for one that is left out of this table.

| Adapter | Whose data | What it relies on |
|---|---|---|
| `synthetic` | No one's | The data is made up by this package from the seed you give. It is not market data, and no one else's data is in it. |
| `file` | Yours | The file is yours, or you have the right to use it to test and to train your own models. This package cannot check that. It reads the file where it is, on your machine. |
| `api` | Yours | The API is yours, or you have the right to use what it answers to test and to train your own models. This package cannot check that. It asks the address you give, from your machine, and sends the key you name to that address and nowhere else. |

An adapter for one named exchange's market-data API is not in this step: which exchange's terms it can rely on is still open.

- **`synthetic`** makes up prices from `seed`, by whole-number arithmetic and SHA-256 only, so one seed gives the same bars, to the bit, on every system. `notes` adds made-up news notes that say which way a price will lean, right as often as `right` says: something for an agent to learn from in a test.
- **`file`** reads a `.csv` file with a line of column names, or a `.jsonl` file of records. `columns` says which of the file's names is which (`columns: {time: Date, close: "Adj Close"}`), `header` names the columns of a file that has no such line, and `separator` is for a file that uses `;` or a tab. `holds: items` reads news items in place of bars.
- **`api`** asks one address once for each pull, with the parameters under `params` and the stretch of time under the names that `window` gives, and reads the JSON it answers: `records` says where the list is (`data.rows`), and `fields` names the values of records that are lists. The key is read from the environment variable that `key_env` names and is never written in a file or a message. It is sent only to the address given: a redirect is not followed.

**When a bar became known.** A file or an API says when each bar *was*; when it *became known* has to be said. So `time_is` is required: `close` when a row's time is the bar's close, `open` when it is its open, with `bar` for its length (a bar that opened at 09:00 with `bar: 1h` is known at 10:00, and never at 09:00). `delay` adds what the feed took to publish. Times are written with a zone, or the source says one (`zone: "+00:00"`), or they are counted since 1970 (`times: seconds`, `milliseconds`, `microseconds`). A bar that has not closed by the time an API is asked is not handed over, whatever the API sends.

A row that cannot be read is refused with its file, its line and the file's own name for the column. Two rows for one bar that do not agree are refused; the same row twice counts once. Not read in this step: Parquet and Excel files, time zones by name (`Europe/Paris`), numbers with a decimal comma, and an API that needs more than one request or a signed request.

## The journal

The journal is the record that learning starts from: what each agent decided, and what became known afterwards. One journal is one sequence of decisions, such as a paper account or one backtest. It is one SQLite file.

A **decision** has a time, an agent, an answer, and optionally the asset it is about, the model version that answered, the position held before it and what the agent was shown. Its id is made from the agent, the asset and the time, so a broker can carry it out with an order and bring it back with the fills.

An **outcome** is something that became known later about a decision. There are four kinds, each added by its own joiner:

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

CI runs the full suite on Linux for every pull request, and the tests marked `portability` on macOS and Windows. Today every test has the mark. CI installs the package as a wheel, not in place, so a file missing from the package fails there.

Rules that keep the code portable: paths through `pathlib`, text read and written as UTF-8, no shell commands, no POSIX-only calls, and heavy libraries only as extras.
