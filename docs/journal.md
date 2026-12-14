# The journal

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

## Replaying a recorded day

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

The replay is a check of the journal and its joiners. It does not run agents against a market: `milli-agents backtest` and `paper` do (see [Running agents](agents.md)). It does the whole join again at every look at the clock, so a long recording with a short `step` is slow; at most 100,000 looks are made.
