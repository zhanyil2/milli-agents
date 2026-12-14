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
> **Status: phase 1 is built, steps RL-1 to RL-7.** Rounds run on this machine only: Milli, Docker and the clouds come in later steps. Nothing trades for real. The repository is public; the package is not published and no licence has been chosen.

A team of agents, analysts and a trader, decides on a replayed market, at each moment seeing only what was known then. Each decision goes into a journal with the fills and returns that followed. The agents' models learn by reinforcement learning, in rounds, on the replayed history: a round's candidate must do better than its parent on time it did not train on, then run on paper, before its owner releases it to the agents.

## Try it

A team of two rules, a sentiment agent that reads made-up news notes and a trader that follows it, needs nothing to download:

```bash
python -m pip install .
milli-agents init team --sample two-agents
milli-agents backtest team/milli-agents.yaml
```

```text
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

The learning sample's trader learns, from a tiny model made on your machine, and three rounds take about half a minute on a CPU. It needs the `rl-llm` extra (on Linux without a GPU, install torch's CPU wheel first, as [Install](#install) says):

```bash
python -m pip install ".[rl-llm]"
milli-agents init learn --sample learning
milli-agents rounds learn/milli-agents.yaml
```

```text
round 1: trains to 2026-01-19T00:00:00Z, scored 2026-01-19T03:00:00Z to 2026-01-26T03:00:00Z, from the base
round 1: no_clear_difference: the gain 0.00845877 a block could be -0.00756511 at 99.5%: not shown above 0
round 2: trains to 2026-01-26T00:00:00Z, scored 2026-01-26T03:00:00Z to 2026-02-02T03:00:00Z, from the base
round 2: no_clear_difference: the gain 0 a block could be 0 at 99.5%: not shown above 0
round 3: trains to 2026-02-02T00:00:00Z, scored 2026-02-02T03:00:00Z to 2026-02-09T03:00:00Z, from the base
round 3: better: gains 0.019341 a block, at least 0.00357727 at 99.5%
stopped: rounds.max: 3 rounds have run
series: learn/series/trader
best so far: round 3, rounds/003/job/out/candidate
```

Round 3's candidate is the one the gate called `better`. Run it on paper for the 14 days a release needs, here replayed on data you have, then release it:

```bash
milli-agents paper learn/milli-agents.yaml --candidate 3 --as-of 2026-02-10T00:00:00Z --for 14d
milli-agents release learn/milli-agents.yaml --round 3
```

```text
Paper as of 2026-02-10T00:00:00Z, from 2026-02-10T00:00:00Z to 2026-02-24T00:00:00Z, every 3h.
  …
  paper period of round 3: 14.00 of the 14 days it needs before release
released round 3 of trader: rounds/003/job/out/candidate, after 14.00 days on paper
backtest and paper now run it for trader
```

`milli-agents rollback learn/milli-agents.yaml` goes back to what ran before.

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

## The parts

Each part has a page of its own in [the reference](docs/README.md):

| Part | What it does |
|---|---|
| [The configuration](docs/configuration.md) | One YAML file: the agents, their models, and which of them learn, how. `check` says what is wrong, setting by setting. |
| [Data](docs/data.md) | Files, your own APIs and five exchanges' public candles, each record from when it became known. Each source states whose data it reads and the terms it relies on. |
| [The replayed market](docs/market.md) | What an agent may see at a moment, a paper broker, a step-by-step environment and one-decision episodes. |
| [Running agents](docs/agents.md) | A team in a backtest or on paper. A model is a rule, an outside LLM, an ONNX policy, weights or an adapter, or your own code. |
| [Rewards](docs/rewards.md) | Nine rewards that judge a decision the same way in training and in the journal, and the pattern report that finds where a policy loses. |
| [Training a round](docs/training.md) | The trainers: the all-answers update and GRPO for language models, PPO and SAC for policies over numbers. |
| [Rounds and the gate](docs/rounds.md) | Rounds that walk forward through history, the gate on each candidate, the paper period, release and roll back, and rounds of your own code. |
| [The journal](docs/journal.md) | The SQLite record of each decision and what became known after it, and the replay of a recorded day that checks it. |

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

The trainers need an extra: `rl-llm` for a language-model slot (`all_answers`, `grpo`) and `rl-policy` for a policy slot (`ppo`, `sac`). Both bring torch, as `run-llm` does. On Linux without a GPU, install torch's CPU wheel first, since the default one brings CUDA and is several times the size; on macOS and Windows the default wheel brings no CUDA:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install ".[rl-llm,rl-policy]"
```

## What is built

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

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check . && ruff format --check .
```

The figures in `docs/` are drawn from the code and the tests' own markets by `python docs/figures/make_figures.py`, and a test fails when a file differs from what it draws. Another fails when a link in the README or in `docs/` leads to no file or heading.

CI runs the full suite on Linux for every pull request, and the tests marked `portability` on macOS and Windows. Today every test has the mark. Tests that need an extra skip without it, so more jobs install extras, with torch's CPU wheel: on Linux, one `run-onnx` and `run-llm` for the agent runtime's models, another `rl-llm` and `rl-policy` for the trainers; on macOS and Windows, `rl-llm` for Milestone 1, the learning sample's three rounds (`tests/test_milestone1.py`). There, a test that needs an extra the job installs fails if it will not import, instead of skipping (`MILLI_EXTRAS`). CI installs the package as a wheel, not in place, so a file missing from the package fails there.

Rules that keep the code portable: paths through `pathlib`, text read and written as UTF-8, no shell commands, no POSIX-only calls, and heavy libraries only as extras.
