"""A team that decides together, run in a backtest and on paper.

The backtest is worked by hand on the hand market; then the runtime is held to the
environment that slots are trained in, paper to the backtest, and both to showing an agent
nothing that was not known at the moment it decides.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import yaml
from hand_market import ITEMS, bars, market, t

from milli_agents.broker import PaperBroker
from milli_agents.config import load_config
from milli_agents.journal import Journal, utc
from milli_agents.market import Market, MarketError
from milli_agents.runtime.models import Ask, ModelError, Rule, load_model, meaning_of
from milli_agents.runtime.run import ReplayClock, WallClock, backtest, first_moment, moments, paper
from milli_agents.runtime.team import RunError, Team
from milli_agents.sources import Source, known
from milli_rl.env import ReplayEnv

pytestmark = pytest.mark.portability

LFS = ["long", "flat", "short"]
SENTIMENT = {"model": "rule:headline", "answers": ["negative", "neutral", "positive"]}
TRADER = {"model": "rule:follow", "role": "trader", "answers": LFS, "listens_to": ["sentiment"]}
MADE_UP = {"adapter": "synthetic", "seed": 3, "bars": 240, "assets": {"BTC-USD": 95000.0}, "notes": {}}
BEGINS = utc("2026-01-05T00:00:00Z")  # where the made-up data starts


def loads(tmp_path, agents, data=None):
    file = tmp_path / "c.yaml"
    body = {"purpose": "Testing a team of agents", "agents": agents, "data": {"market": data or MADE_UP}}
    file.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return load_config(file)


class Hand(Source):
    """A source that gives the bars and items it is made with."""

    def __init__(self, given_bars, given_items=()):
        super().__init__("hand", None)
        self._bars, self._items = list(given_bars), list(given_items)

    def bars(self, start=None, end=None):
        return known(self._bars, start, end)

    def items(self, start=None, end=None):
        return known(self._items, start, end)


def hand(**changed):
    return {"hand": Hand(bars(**changed), ITEMS)}


def trader(**settings):
    return {"model": "rule:momentum", "role": "trader", "answers": LFS, **settings}


# ------------------------------------------------------------------ the team at one moment


def test_the_agents_decide_in_turn_and_each_is_shown_what_it_listens_to(tmp_path):
    team = Team(loads(tmp_path, {"trader": TRADER, "sentiment": SENTIMENT}), tmp_path)
    assert team.names == ["sentiment", "trader"]
    account = PaperBroker(market()).account(t("11:00"))
    made = team.decide(market().view(t("11:00")), ("BTC",), account)
    (said, _, meant_s), (traded, _, meant_t) = made
    assert (said.agent, said.answer, said.version, said.position, meant_s) == (
        "sentiment",
        "positive",
        "rule:headline",
        None,
        1.0,
    )
    assert said.seen == {"bars": 2, "items": ["n1"]}  # A and B; "BTC up" (n2 and n3 come later)
    assert (traded.agent, traded.answer, traded.position, meant_t) == ("trader", "long", 0.0, 1.0)
    assert traded.seen == {"bars": 2, "items": ["n1"], "others": {"sentiment": "positive"}}


def test_follow_follows_the_first_agent_it_listens_to_not_the_first_to_decide(tmp_path):
    news = {"model": "rule:flat", "answers": ["quiet", "alert"]}
    trader_ = {**TRADER, "listens_to": ["sentiment", "news"]}
    config = loads(tmp_path, {"news": news, "sentiment": SENTIMENT, "trader": trader_})
    made = Team(config, tmp_path).decide(market().view(t("11:00")), ("BTC",), PaperBroker(market()).account(t("11:00")))
    assert [(d.agent, d.answer) for d, _, _ in made] == [
        ("news", "quiet"),
        ("sentiment", "positive"),
        ("trader", "long"),
    ]
    assert list(made[2][0].seen["others"]) == ["sentiment", "news"]


def test_an_asset_with_no_price_yet_is_not_decided_on_and_an_agent_keeps_to_its_assets(tmp_path):
    team = Team(loads(tmp_path, {"sentiment": {**SENTIMENT, "assets": ["ETH"]}, "trader": trader()}), tmp_path)
    account = PaperBroker(market()).account(t("09:30"))
    assert team.decide(market().view(t("09:30")), ("BTC",), account) == []
    made = team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00")))
    assert [decision.agent for decision, _, _ in made] == ["trader"]


def test_a_team_that_cannot_run_says_every_reason_before_it_starts(tmp_path):
    agents = {
        "news": {"model": "rule:flat"},  # no answers
        "sentiment": {**SENTIMENT, "model": "models/sentiment"},  # no such folder
        "trader": {"model": "rule:flat", "role": "trader"},  # nor answers
    }
    with pytest.raises(RunError) as caught:
        Team(loads(tmp_path, agents), tmp_path)
    assert caught.value.problems == [
        "agents.news.answers: is required to run: say what this agent may answer",
        "agents.trader.answers: is required to run: say what this agent may answer",
    ]
    agents["news"]["model"] = "models/news.onnx"  # an ONNX file answers without answers only as the trader
    with pytest.raises(RunError) as caught:
        Team(loads(tmp_path, agents), tmp_path)
    assert caught.value.problems[0] == "agents.news.answers: is required to run: say what this agent may answer"
    agents["news"]["model"] = "rule:flat"
    agents["news"]["answers"] = agents["trader"]["answers"] = ["quiet", "alert"]
    with pytest.raises(RunError) as caught:
        Team(loads(tmp_path, agents), tmp_path)
    assert caught.value.problems == ["agents.sentiment.model: no folder models/sentiment beside the configuration"]


def test_a_slot_s_kind_of_answer_fits_its_agent_s_role(tmp_path):
    def slotted(agent, algo):
        config = {"purpose": "Testing a team of agents", "agents": {"x": agent}, "data": {"market": MADE_UP}}
        config["optimize"] = {"target": "local", "slots": {"x": {"algo": algo, "reward": [{"fn": "pnl_net"}]}}}
        file = tmp_path / "c.yaml"
        file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        with pytest.raises(RunError) as caught:
            Team(load_config(file), tmp_path)
        return caught.value.problems

    assert slotted({"model": "m.onnx"}, "ppo") == [
        "agents.x.role: a slot trained by ppo gives a share of the worth to hold: its agent is the trader"
    ]
    assert slotted({"model": "models/writer", "role": "trader"}, "grpo") == [
        "agents.x.role: a slot trained by grpo writes text, and a trader answers with a position"
    ]


def test_a_policy_must_give_a_share_and_a_chooser_text(tmp_path):
    class Gives:
        def __init__(self, value):
            self.value, self.version = value, "test"

        def answer(self, ask):
            return self.value

    for value, said in [(1.5, "gave 1.5: a policy gives the share"), (True, "gave True"), ("long", "gave 'long'")]:
        team = Team(loads(tmp_path, {"trader": trader()}), tmp_path, load=lambda *a, value=value, **k: Gives(value))
        team.members[0].answers = None
        with pytest.raises(ModelError, match=said):
            team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00")))
    team = Team(loads(tmp_path, {"trader": trader()}), tmp_path, load=lambda *a, **k: Gives(1.0))
    with pytest.raises(ModelError, match="answered 1.0, which is not text"):
        team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00")))


# ------------------------------------------------------------------ moments


def test_the_team_decides_at_whole_steps_since_1970():
    assert first_moment(t("10:20"), "1h") == t("11:00")
    assert first_moment(t("11:00"), "1h") == t("11:00")
    assert first_moment(t("10:20"), "4h") == t("12:00")
    assert list(moments(t("10:00"), t("13:00"), "1h")) == [t("10:00"), t("11:00"), t("12:00")]
    assert list(moments(t("10:30"), t("11:00"), "1h")) == []


# ------------------------------------------------------------------ a backtest by hand


def test_a_backtest_trades_as_worked_by_hand(tmp_path):
    env = {"fees_bps": 0, "slippage_bps": 0, "cash": 1000, "horizon": "1h", "bars_shown": 2}
    config = loads(tmp_path, {"trader": trader(env=env)})
    journal = Journal()
    ran = backtest(config, tmp_path, journal, t("10:00"), t("14:00"), sources=hand())
    # 10:00 one bar: flat. 11:00 100 to 110: long. 12:00 110 to 105: short. 13:00 105 to 120: long.
    assert [d.answer for d in journal.decisions()] == ["flat", "long", "short", "long"]
    q1 = 1000 / 110  # sized at 110, the price known at 11:00; filled at C's close, 105
    cash = 1000 - q1 * 105
    q2 = -1000 / 105 - q1  # worth 1000 at 12:00; to short all of it at 105, filled at D, 120
    cash -= q2 * 120
    worth = cash + (q1 + q2) * 120
    q3 = worth / 120 - (q1 + q2)  # filled at E, 90
    cash -= q3 * 90
    fills = [o.value for o in sorted(journal.outcomes(kind="fill"), key=lambda o: o.at)]
    assert [(f["quantity"], f["price"], f["fee"]) for f in fills] == [
        pytest.approx((q1, 105, 0)),
        pytest.approx((q2, 120, 0)),
        pytest.approx((q3, 90, 0)),
    ]
    assert ran.worth == pytest.approx(cash + (q1 + q2 + q3) * 90)
    # the share of the worth held before each decision, at the price known then
    held = [d.position for d in journal.decisions()]
    assert held == pytest.approx([0.0, 0.0, q1 * 105 / 1000, (q1 + q2) * 120 / worth])
    assert ran.worth == pytest.approx(1422.077922)
    assert (ran.moments, ran.decisions, ran.orders, ran.filled, ran.outcomes, ran.waiting) == (4, 4, 3, 3, 7, 0)
    returns = {o.decision: o.value["return"] for o in journal.outcomes(kind="return")}
    assert sorted(returns.values()) == pytest.approx(
        sorted([110 / 100 - 1, 105 / 110 - 1, 120 / 105 - 1, 90 / 120 - 1])
    )


def test_two_assets_each_hold_an_equal_part_of_the_worth(tmp_path):
    env = {"fees_bps": 0, "slippage_bps": 0, "cash": 1000, "horizon": "1h", "bars_shown": 2}
    config = loads(tmp_path, {"trader": trader(env=env)})
    sources = {"hand": Hand(bars("BTC") + bars("ETH"))}
    journal = Journal()
    backtest(config, tmp_path, journal, t("11:00"), t("12:00"), sources=sources)
    fills = sorted(o.value["quantity"] for o in journal.outcomes(kind="fill"))
    assert fills == pytest.approx([500 / 110, 500 / 110])


def test_keep_and_an_answer_that_is_none_of_the_answers_trade_nothing(tmp_path):
    # an outside LLM's answer that names none of the answers is kept as written, and means nothing
    for answers, says in [([*LFS, "hold"], "hold"), (LFS, "I would rather not say")]:
        config = loads(tmp_path, {"trader": trader(answers=answers)})
        team = Team(config, tmp_path)
        team.members[0].model = type("Says", (), {"version": "t", "answer": lambda self, ask, says=says: says})()
        ran = backtest(config, tmp_path, Journal(), t("11:00"), t("14:00"), team=team, sources=hand())
        assert (ran.decisions, ran.orders) == (3, 0)


# ------------------------------------------------------------------ held to the environment


def test_the_runtime_trades_as_the_environment_a_slot_learns_in(tmp_path):
    env = {"fees_bps": 7, "slippage_bps": 3, "cash": 5000, "bars_shown": 6, "horizon": "4h"}
    config = loads(tmp_path, {"trader": trader(env=env)})
    start, end = BEGINS + timedelta(hours=30), BEGINS + timedelta(hours=150)
    journal = Journal()
    ran = backtest(config, tmp_path, journal, start, end)
    from milli_agents.sources import open_sources

    whole = Market.pull(open_sources(config, tmp_path))
    replayed = ReplayEnv(whole, "BTC-USD", start, end, config.agents["trader"].env)
    observation, _ = replayed.reset()
    rule, done, worth = Rule("momentum"), False, None
    while not done:
        asked = Ask("trader", observation["state"], tuple(LFS), {}, observation["account"]["position"])
        observation, _, terminated, truncated, info = replayed.step(meaning_of(rule.answer(asked), {}))
        done, worth = terminated or truncated, info["equity"]
    by_env = [(o.quantity, o.fill.price, o.fill.fee, o.fill.at) for o in replayed.broker.orders]
    filled = sorted(journal.outcomes(kind="fill"), key=lambda o: o.at)
    by_run = [(f.value["quantity"], f.value["price"], f.value["fee"], f.at) for f in filled]
    assert len(by_env) > 20
    assert by_run == by_env
    assert ran.worth == worth


# ------------------------------------------------------------------ paper held to the backtest


def _decided(journal):
    return [(d.id, d.answer, d.version, d.position, d.seen) for d in journal.decisions()]


def test_paper_as_of_a_past_day_decides_and_fills_as_the_backtest(tmp_path):
    config = loads(tmp_path, {"trader": {**TRADER, "env": {"horizon": "3h"}}, "sentiment": SENTIMENT})
    start, end = BEGINS + timedelta(hours=40), BEGINS + timedelta(hours=88)
    tested, papered = Journal(), Journal()
    by_test = backtest(config, tmp_path, tested, start, end)
    told: list[str] = []
    clock = ReplayClock(start)
    by_paper = paper(config, tmp_path, papered, start, end, clock=clock, told=told.append)
    assert _decided(papered) == _decided(tested)
    assert len(_decided(papered)) == 96  # two agents, 48 hours
    assert {d.answer for d in papered.decisions(agent="trader")} == {"long", "short"}  # it traded both ways
    fills = [(o.decision, o.name, o.at, o.value) for o in papered.outcomes(kind="fill")]
    assert fills == [(o.decision, o.name, o.at, o.value) for o in tested.outcomes(kind="fill")]
    held = {(o.decision, o.name): o.value for o in tested.outcomes(kind="return")}
    papered_returns = papered.outcomes(kind="return")
    assert papered_returns and all(held[(o.decision, o.name)] == o.value for o in papered_returns)
    assert by_paper.worth == by_test.worth and clock.now() == end
    assert len(told) == 48 and told[0].startswith(f"{start:%Y-%m-%dT%H:%M:%SZ}: 2 decisions")
    assert by_paper.waiting > 0 and by_test.waiting == 0  # a backtest pulls past the end; paper cannot


def test_paper_waits_for_each_moment_and_starts_a_journal_of_its_own(tmp_path):
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})

    class Watched(ReplayClock):
        def __init__(self, at):
            super().__init__(at)
            self.waited = []

        def wait_until(self, moment):
            self.waited.append(moment)
            super().wait_until(moment)

    clock, journal = Watched(t("09:40")), Journal()
    paper(config, tmp_path, journal, t("10:00"), t("13:00"), clock=clock, sources=hand())
    assert clock.waited == [t("10:00"), t("11:00"), t("12:00"), t("13:00")]
    with pytest.raises(MarketError, match="holds decisions already: a paper run starts a journal of its own"):
        paper(config, tmp_path, journal, t("10:00"), t("13:00"), clock=ReplayClock(t("10:00")), sources=hand())


def test_the_wall_clock_waits_until_a_little_after_the_moment():
    now, slept = [1_000.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    clock = WallClock(settle=3.0, sleep=sleep, read=lambda: now[0])
    clock.wait_until(utc("1970-01-01T00:20:00Z"))  # 1200 s since 1970
    assert slept == [60.0, 60.0, 60.0, 23.0] and now[0] == 1203.0
    clock.wait_until(utc("1970-01-01T00:10:00Z"))
    assert len(slept) == 4


# ------------------------------------------------------------------ nothing from later


class _Recorder:
    def __init__(self, seen):
        self.seen, self.version = seen, "recorder"

    def answer(self, ask):
        self.seen.append(ask)
        return "flat"


def test_no_agent_is_shown_anything_from_after_the_moment_it_decides(tmp_path):
    config = loads(
        tmp_path, {"trader": trader(listens_to=["news"]), "news": {"model": "x", "answers": ["quiet", "alert"]}}
    )
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    start, end = BEGINS + timedelta(hours=30), BEGINS + timedelta(hours=60)
    backtest(config, tmp_path, Journal(), start, end, team=team)
    assert len(asks) == 60
    for at, ask in zip(moments(start, end, "1h"), asks[::2], strict=True):
        moment = f"{at:%Y-%m-%dT%H:%M:%SZ}"
        assert ask.state["at"] == moment
        assert all(bar["at"] <= moment for bar in ask.state["bars"]) and ask.state["bars"][-1]["at"] == moment
        assert all(item["at"] <= moment for item in ask.state["items"])


def test_changing_what_comes_later_changes_nothing_before(tmp_path):
    config = loads(tmp_path, {"trader": trader()})
    turn = t("12:00")

    def run(closes):
        asks: list[Ask] = []
        team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
        sources = {"hand": Hand(bars(closes=closes), ITEMS)}
        backtest(config, tmp_path, Journal(), t("10:00"), t("14:00"), team=team, sources=sources)
        return asks

    plain = run({"10:00": 100.0, "11:00": 110.0, "12:00": 105.0, "13:00": 120.0, "14:00": 90.0})
    later = run({"10:00": 100.0, "11:00": 110.0, "12:00": 105.0, "13:00": 999.0, "14:00": 1.0})
    for one, other in zip(plain, later, strict=True):
        if one.state["at"] <= f"{turn:%Y-%m-%dT%H:%M:%SZ}":
            assert one.state == other.state
    assert plain[-1].state != later[-1].state  # and the change is seen once it is known


def test_a_run_must_end_after_it_starts(tmp_path):
    config = loads(tmp_path, {"trader": trader()})
    with pytest.raises(MarketError, match="not after it starts"):
        backtest(config, tmp_path, Journal(), t("12:00"), t("12:00"), sources=hand())


def test_loading_takes_the_agent_s_settings(tmp_path):
    asked = []

    def load(model, folder, agent, **options):
        asked.append((model, agent, options))
        return load_model("rule:flat", folder, agent)

    config = loads(
        tmp_path,
        {
            "trader": trader(env={"bars_shown": 6}, most_calls=9),
            "news": {"model": "anthropic:claude-haiku-5-5", "answers": ["quiet", "alert"]},
        },
    )
    Team(config, tmp_path, load=load)
    assert asked == [
        ("rule:momentum", "trader", {"bars": 6, "code": None, "most_calls": 9, "most_tokens": 64}),
        ("anthropic:claude-haiku-5-5", "news", {"bars": 24, "code": None, "most_calls": 500, "most_tokens": 64}),
    ]
