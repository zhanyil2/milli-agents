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

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check . && ruff format --check .
```

CI runs the full suite on Linux for every pull request, and the tests marked `portability` on macOS and Windows. Today every test has the mark. CI installs the package as a wheel, not in place, so a file missing from the package fails there.

Rules that keep the code portable: paths through `pathlib`, text read and written as UTF-8, no shell commands, no POSIX-only calls, and heavy libraries only as extras.
