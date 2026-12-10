# milli-agents

A framework for multi-agent trading systems whose models learn by reinforcement learning in rounds, with [Milli](https://milli.training) as the default training backend. It runs on macOS, Windows and Linux.

**Status: step RL-1 of the plan.** What exists is the package, the configuration schema with its defaults, and the command line that checks a configuration. Nothing trades and nothing trains yet. The repository is private and not published; no licence has been chosen.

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
```

`check` exits with 0 when the configuration is valid and with 2 when it is not. A refused configuration lists every problem with the setting it is about:

```text
milli-agents.yaml is not valid (2 problems):
  mode: must be 'backtest' or 'paper', not 'papr'
  optimize.slots.trader.params.lora_rank: unknown setting: did you mean 'lora_r'?
```

## The configuration

One YAML file. `milli-agents init` writes a commented sample, and `milli-agents show` prints every default.

| Part | What it says |
|---|---|
| `purpose` | What the system is for, in a sentence. Required. |
| `mode` | `backtest` (default) or `paper`. Live trading is not built yet. |
| `agents` | Each agent by name, with the `model` its weights come from. An agent with no model needs a slot that trains it. |
| `optimize` | Leave it out and nothing learns. Otherwise: the `target`, the `rounds`, the `budget`, the `slots` and the `release` rule. |

A slot under `optimize.slots` names an agent and says how its model learns:

| `algo` | For | Its parameters |
|---|---|---|
| `all_answers` | A language model whose answer is one of a few fixed choices, listed in `answers`. The default when `answers` is given. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `states_per_step` |
| `grpo` | A language model that writes text. | `lora_r`, `lora_alpha`, `learning_rate`, `steps`, `prompts_per_step`, `num_generations`, `max_completion_length` |
| `ppo`, `sac` | A policy over numbers, such as position sizing. | `learning_rate`, `total_timesteps`, `net_arch` |
| `custom` | Your own RL code, named in `code`. It runs on `local`, `docker` or your own cloud, not on Milli. | Passed to your code as they are |

Rules that hold across settings:

- A target that costs money (`milli`, `aws`, `azure`, `gcp`) needs a `budget` with `per_round_usd` and `total_usd`.
- A slot must name an agent, and a slot trained by `all_answers` or `grpo` needs that agent to have a model.
- Rewards come from the built-in list: `pnl_net`, `drawdown_penalty`, `turnover_penalty`, `risk_adjusted`, `outcome_match`, `event_recall`, `false_alarm`, `lateness`, `invalid_answer`.
- A setting that is unknown, or given twice, is refused. Nothing is silently ignored.

## Development

```bash
python -m pip install ".[dev]"
python -m pytest
ruff check . && ruff format --check .
```

CI runs the full suite on Linux for every pull request, and the tests marked `portability` on macOS and Windows. The full suite runs on all three each night.

Rules that keep the code portable: paths through `pathlib`, text read and written as UTF-8, no shell commands, no POSIX-only calls, and heavy libraries only as extras.
