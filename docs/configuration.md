# The configuration

One YAML file. `milli-agents init` writes a commented sample, and `milli-agents show` prints every default.

| Part | What it says |
|---|---|
| `purpose` | What the system is for, in a sentence. Required. |
| `mode` | `backtest` (default) or `paper`. Live trading is not built yet. |
| `agents` | Each agent by name, with the `model` it answers with (see [Running agents](agents.md)). An agent with no model needs a slot that trains it. |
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
| `all_answers` | A language model whose answer is one of a few fixed choices, listed in `answers`. The default when `answers` is given. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `states_per_step`, `update` (see [Training a round](training.md)) |
| `grpo` | A language model that writes text. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `prompts_per_step`, `num_generations`, `max_completion_length` |
| `ppo`, `sac` | A policy over numbers, such as position sizing. | `learning_rate`, `total_timesteps`, `net_arch` |
| `custom` | Your own RL code, named in `code` by a path from the configuration's folder, written with `/` and with the capitals the file has on disk. It runs on `local`, `docker` or your own cloud, not on Milli. | Passed to your code as they are. They are plain data: text, finite numbers, true or false, lists and nested settings. A name is always text, so a number used as a name needs quotes: `{"0": 1.0}` |

Rules that hold across settings:

- A target that costs money (`milli`, `aws`, `azure`, `gcp`) needs a `budget` with `per_round_usd` and `total_usd`.
- A slot must name an agent, and a slot trained by `all_answers` or `grpo` needs that agent to have a model.
- Rewards come from the built-in list: `pnl_net`, `drawdown_penalty`, `turnover_penalty`, `risk_adjusted`, `outcome_match`, `event_recall`, `false_alarm`, `lateness`, `invalid_answer` (see [Rewards](rewards.md)). A reward's own `horizon` may not be longer than its slot's `env.horizon`.
- A `ppo` or `sac` slot is rewarded step by step, so only by `pnl_net`, `drawdown_penalty` and `turnover_penalty`.
- Each answer of an `all_answers` slot must mean something to its rewards: common words do (see [Rewards](rewards.md)), and `means` gives any other answer its meaning, a number from -1 to 1 or `keep`, such as `means: {buy: 1, sell: 0, trim: keep}`. A slot rewarded only by `invalid_answer` needs none.
- A setting that is unknown, or given twice, is refused. Nothing is silently ignored.

## `check` and `show`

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
