# Running agents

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
