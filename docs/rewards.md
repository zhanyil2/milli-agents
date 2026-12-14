# Rewards

A reward judges one decision from what came after it. The same functions judge an episode in a training job, every answer to an episode at once (the all-answers update) and a decision in the journal, so all three give the same numbers. A slot names its rewards with a weight each, and its reward is their weighted sum, added in the order written.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/decision-timeline-dark.svg">
  <img alt="A decision at 10:00 sees only A's close, 100. Its order fills at B's close at 11:00. Over two hours the position is valued at C's close at 12:00: long −5.3%, flat 0%, short +4.7%, after fees of 10 bps and slippage of 20 bps. Over one hour the horizon ends as the order fills, so pnl_net, drawdown_penalty and risk_adjusted leave the decision out." src="figures/decision-timeline-light.svg" width="100%">
</picture>

<sub>The hand-worked market of the tests: each bar is known only at its close (the dot). The numbers come from the reward library itself.</sub>

In Python, going on from the example in [The replayed market](market.md):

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
  <source media="(prefers-color-scheme: dark)" srcset="figures/planted-market-dark.svg">
  <img alt="Hourly prices of the planted market over twelve weeks, on a log scale, falling from 100 to about 1.5. Calm and volatile two-day blocks alternate, and the volatile ones, shaded, drift down." src="figures/planted-market-light.svg" width="100%">
</picture>

<sub>The planted market: calm and volatile two-day blocks in turn, the volatile ones drifting down.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/planted-report-dark.svg">
  <img alt="The report's slices as bars of z against the rest. Listed as losing: volatility = volatile (z −6.24), regime = down, volatile (z −5.47) and trend = down (z −4.54). No calm slice, time of day or weekday is listed." src="figures/planted-report-light.svg" width="100%">
</picture>

<sub>What the report makes of a trader who stays long all the way: the volatile blocks are found first, and no calm slice, time of day or weekday is listed. The same report as text: <a href="figures/planted-report.txt">planted-report.txt</a>.</sub>
