# Rounds and the gate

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

## Paper period, release and roll back

A candidate the gate calls `better` becomes the parent of the next round at once, but the agents go on running what they ran until its owner releases it, after a paper period on time it was not judged on:

```bash
milli-agents paper learn/milli-agents.yaml --candidate 3     # 14 days as time passes (release.paper_days)
milli-agents paper learn/milli-agents.yaml --candidate 3 --as-of 2026-02-10T00:00:00Z --for 14d   # or on data you have
milli-agents release learn/milli-agents.yaml --round 3
milli-agents rollback learn/milli-agents.yaml
```

`paper --candidate N` runs the team with the slot's agent on round N's candidate (and the other agents on their own releases, if any), trading a paper account of its own, into a new journal in the series folder (`paper/round-NNN-K.sqlite`). Each run is recorded in `paper.json`: its journal and the journal's digest, its first and last moment, its clock (as time passed, or replayed as of a moment), and the version the candidate's decisions carry. A run replayed as of a moment must start after the candidate's scoring window and the horizon after it.

`release --round N` refuses a candidate the gate did not call `better`, and one whose paper runs together cover fewer than `release.paper_days` days (14). A run counts when it ran to its end without skipping a moment (a machine that slept skips them), while its journal is unchanged, and when every decision of the slot's agent in it carries the candidate's version, one version for all its runs. It counts only the moments, a step each, at which every asset the agent decided on had new market data (a bar less than a step old, or less than the time between its bars). Past the data's end, or in a hole in it, the agents decide on the last price known, which is no time on paper. So a run on a file or made-up data that has ended counts nothing, and a source that stalls costs the time it stalls past a step (or past the time between its bars). Overlapping runs count their time once, and `release` says why each run that does not count, or counts less than it ran, does so. Released, the candidate is what `backtest` and `paper` run for the slot's agent, and each says so; `rollback` returns to what the agents ran before the current release: the release before it, or the configuration's own model. A candidate whose files changed since the gate judged it is not released, and a release whose files changed is not run. `releases.json` in the series folder keeps every release and roll back. The agents run the releases of the series in the default folder (`series/<slot>`), not of one named with `--series`.

## Your own code

A slot with `algo: custom` learns in rounds by your own code, a Python file with two functions:

```python
def train(context):  # learn from the round, write what to keep at context.artifact, return its path
    ...


def load(artifact):  # what act(observation) answers with: one of the agent's answers, or a share
    ...
```

`context` holds the round's episodes (`context.episodes`: each with its `state`, the `position` held and what came `later`), its validation and replayed episodes, `context.reward(episode, answer)` by the slot's rewards, `context.replay(start, end)` (the replayed market, a step at a time, as the policy trainers learn on it), the parent's artifact (`context.parent`), the slot's `params`, `seed` and the round's budget. The file travels in the job (`code/`, checked by its digest), and the round scores the parent's and the candidate's `act` as it scores any slot, with what the agent runtime gives `act` and reading its answers as the runtime reads them (text for a slot with answers, a share from -1 to 1 otherwise; anything else stops the round), so the gate judges your code as it judges the built-in trainers. `train` sees nothing known at or after the scoring window's start, and `context.replay` ends by the validation part's end. Each way of scoring loads the policy afresh, in a module that never trained, as the runtime loads it. An artifact folder may hold no hidden files (named with a leading dot), since a model's digest and version leave those out. A candidate on paper or released runs by the copy of the code the gate judged it with, not by the file beside the configuration now. Own code runs in the round's process, so it is trusted code: these checks keep out lookahead by mistake, not code written to read the job's files. A first round with no artifact to start from (no `model` on the agent) is compared with holding nothing; one that does not trade needs an artifact to start from. `milli-agents init` writes an example, `my_rl/policy.py`: a bandit that learns which answer earned most after each kind of news item or move, with nothing but Python. Own code imports only what is installed where its round runs: a file beside it is not taken into the job yet (the Docker target will pack it, RL-20).
