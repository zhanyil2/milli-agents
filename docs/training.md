# Training a round

A round trains one slot. It starts from a parent: the base model, or an earlier round's candidate. It trains on this round's episodes with `replay_share` of each batch drawn from earlier rounds' (0.3), keeps the checkpoint that does best on a validation slice (the parent's own weights included), writes the candidate as safetensors, loads it back from disk, and scores the parent and the candidate on a later stretch that neither saw. From Python, as below; `milli-agents rounds` runs rounds one after another, each past the gate ([Rounds and the gate](rounds.md)).

```python
from milli_agents.config import load_config
from milli_agents.market import Market
from milli_agents.sources import open_sources
from milli_rl.episodes import build
from milli_rl.scoring import Stretch, slices
from milli_rl.trainers import run_round

config = load_config("milli-agents.yaml")
# the market up to at least a horizon after the round's time ends
market = Market.pull(open_sources(config), "2026-01-05T00:00:00Z", "2026-03-02T00:00:00Z")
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

To follow the curve while a round trains, set `MILLI_PROGRESS=1`: the all-answers update and GRPO then print `milli-progress` and a line of JSON on standard output, with the step, the round's steps, the batch's reward and, where the round looked at the validation slice, its score. A round prints at most about a hundred such lines besides its looks. Milli's job reads them to chart the curve.

The record lists the candidate's gain on each, per episode or account, with a 95% interval by resampling (none from a single account, as `rounds` replays one through the window: its gate's blocks give the interval). It is a diagnosis: the gate that decides is in [Rounds and the gate](rounds.md). A candidate is written as safetensors (an adapter for a language model; for a policy, `policy.safetensors`, with SAC's learned entropy coefficient, and `policy.json`), and a policy also as `policy.onnx`; never as a pickle. `policy.onnx` is what the agent runtime runs: its input is a state's `milli_rl.features.vector`, float32 `[1, size]`, its output the share, `[1, 1]`, its opset 18, and its metadata names the features' version (`features_version`). It is checked with onnxruntime against the policy on made-up states, small and large; a file that answers otherwise is removed and the round stops.

A round refuses parts that do not follow one another in time: validation must start a horizon after the last training episode (and the last replayed one), and scoring a horizon after the last validation episode, as `slices` cuts them, since an episode's reward reads the prices of a horizon after it. Pattern-report `weights` are for a language-model slot; a policy slot refuses them. A round also refuses a `role` the agent runtime would not run the slot in: a policy for an analyst, or grpo for the trader. A step whose loss is no longer a finite number stops the round, with the step.

A language-model slot is asked as the agent runtime asks it, with the same messages (`milli_rl.prompts.messages`) rendered into the same text (`milli_rl.prompts.render`). The messages hold its agent's name (`agent`, `trader` unless given), the moment, and each bar and news item known then. They hold the account's position, to two places, only when the agent's `role` is `trader`, as only the trader is shown it at run time; an analyst's slot learns without it. A slot with answers is read by the first token of each (`milli_rl.prompts.first_tokens`), as the runtime reads it; a slot without answers is asked for its decision. A policy sees `milli_rl.features.vector`, as the runtime shows it, and `policy.json` records the definition it learned on (`features_version`): a parent saved under another is refused. A slot can be given a prompt of its own (`prompt_of`).

The tests train a tiny model, a two-layer Llama made inside the test with a tokenizer of the prompts' own words, on a made-up market whose notes say which way the price will go. In each of five seeds the all-answers update learns to follow the notes (95% or more of the decisions, and its paper accounts beat the parent's), does not learn on notes that are noise, and round 2, from round 1's candidate as written, follows notes that have turned wrong. PPO learns to stay long in a rising market. GRPO turns a tiny base that writes nothing meaningful into one that answers a word, and starts round 2 from round 1; SAC's round 2 starts from round 1. On two CPU threads, the trainers' tests take about three minutes.
