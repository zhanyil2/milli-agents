# The replayed market

What an agent learns on is the market replayed from the data sources, with every bar and item kept from the moment it became known (see [Data](data.md)). `milli-agents backtest` and `paper` run a team on it (see [Running agents](agents.md)); in Python:

```python
from milli_agents.config import load_config
from milli_agents.market import Market
from milli_agents.sources import open_sources
from milli_rl.env import ReplayEnv
from milli_rl.episodes import build

config = load_config("milli-agents.yaml")
market = Market.pull(open_sources(config), "2026-01-05T00:00:00Z", "2026-02-01T00:00:00Z")
settings = config.optimize.slots["trader"].env

market.view("2026-01-10T12:00:00Z").state("BTC-USD")  # what was known then: the latest bars and items
env = ReplayEnv(market, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", settings)
episodes = build(market, "BTC-USD", "2026-01-06T00:00:00Z", "2026-01-20T00:00:00Z", settings)
```

- **A view** at a moment shows only what was known then: a bar from its close (plus the source's delay) and an item from its publication (plus the feed's delay). A state is the latest `bars_shown` bars of an asset and the latest `items_shown` items about it or about no one asset. Prompts and observations are built from a state and from nothing else of the market, and a test checks this on every data source: it changes every record that became known after a moment and requires the state, the observations and the episodes up to that moment to stay the same, byte for byte.
- **The paper broker** fills a market order at the close of the first bar that opened at or after the order, so never at a price the decision has already seen, nor at one older than the order. It needs bars that say when they opened: a file or an API whose times are bars' closes is given the length of a bar (`bar:`). Slippage moves the price against the order (a buyer pays more, a seller gets less), and the fee is a share of what was traded. A fill counts from the moment its bar became known. An order the data has no bar for does not fill. Shorts and negative cash are allowed; limits on them come with the risk rules.
- **The environment** (`ReplayEnv`) has Gymnasium's calls, `reset()` and `step(action)`, without needing Gymnasium. An action is the share of the account's worth to hold, from -1 to 1; orders still waiting count as held. The observation is the state and the account; the reward is the change in the account's worth over a step, as a share of the cash it began with (`pnl_net`), less the slot's `drawdown_penalty` (how much the step deepened the worst fall of the worth from its highest) and `turnover_penalty` (the share of the worth the step traded), each times its weight. The info of a step lists each reward's value. For a full step (the last of a stretch may be shorter) that starts with no order waiting, its `turnover_penalty`, and its `pnl_net` times the starting cash over the worth at the step, are what the reward library gives the same decision with a horizon of one step (a test checks this step by step); its drawdown is over the whole stretch. The stretch ends at its end (truncated) or when the account is worth nothing (terminated), and may not run past the asset's data.
- **One-decision episodes** (`build`) are made every `step`: the state at the moment, a position held before it, and, apart, what came later: the horizon they were made with, the price an order is sized by, the bar an order then fills at, every close and every item about the asset known up to a horizon later, and, to judge an alert that comes late, the closes and items of the horizon before. Only a reward function reads these. A moment is made only when the data goes on past the horizon (a bar opened a horizon later or after), and, for a slot rewarded by `pnl_net`, `drawdown_penalty` or `risk_adjusted` (`build`'s `rewards`, `pnl_net` unless given), only when a price is known after the order's fill and within the horizon; a moment left out is listed with the reason. A decision in the journal is judged from the same columns, rebuilt from the market. Episodes are written as lines of JSON with a first line that says how they were made.

The settings are a slot's `env`: `fees_bps` (5), `slippage_bps` (2), `horizon` (24h), `step` (1h), `cash` (10000), `bars_shown` (24) and `items_shown` (10). The arithmetic is the four basic operations on numbers added up one at a time in a fixed order, so a replay gives the same numbers on every system; a run over the sample's made-up market is checked against the same digest on Linux, macOS and Windows.
