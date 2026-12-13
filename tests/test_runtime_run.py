"""A team that decides together, run in a backtest and on paper.

The backtest is worked by hand on the hand market; then the runtime is held to the
environment that slots are trained in, paper to the backtest, and both to showing an agent
nothing that was not known at the moment it decides.
"""

from __future__ import annotations

from datetime import timedelta

import extras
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
    """A source that gives the bars and items it is made with: its data is at hand."""

    at_hand = True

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
    made = list(team.decide(market().view(t("11:00")), ("BTC",), account))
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
    made = list(
        Team(config, tmp_path).decide(market().view(t("11:00")), ("BTC",), PaperBroker(market()).account(t("11:00")))
    )
    assert [(d.agent, d.answer) for d, _, _ in made] == [
        ("news", "quiet"),
        ("sentiment", "positive"),
        ("trader", "long"),
    ]
    assert list(made[2][0].seen["others"]) == ["sentiment", "news"]


def test_an_asset_with_no_price_yet_is_not_decided_on_and_an_agent_keeps_to_its_assets(tmp_path):
    team = Team(loads(tmp_path, {"sentiment": {**SENTIMENT, "assets": ["ETH"]}, "trader": trader()}), tmp_path)
    account = PaperBroker(market()).account(t("09:30"))
    assert list(team.decide(market().view(t("09:30")), ("BTC",), account)) == []
    made = list(team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00"))))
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


def _slotted_config(tmp_path, agents, slots):
    config = {"purpose": "Testing a team of agents", "agents": agents, "data": {"market": MADE_UP}}
    config["optimize"] = {
        "target": "local",
        "slots": {name: {"algo": algo, "reward": [{"fn": "pnl_net"}]} for name, algo in slots.items()},
    }
    file = tmp_path / "c.yaml"
    file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return load_config(file)


def test_an_agent_a_slot_trains_cannot_listen_yet(tmp_path):
    agents = {"news": {"model": "models/writer"}, "sentiment": SENTIMENT}
    agents["news"]["listens_to"] = ["sentiment"]
    with pytest.raises(RunError) as caught:
        Team(_slotted_config(tmp_path, agents, {"news": "grpo"}), tmp_path, load=lambda *a, **k: Rule("flat"))
    assert caught.value.problems == [
        "agents.news.listens_to: a slot trains news on episodes that show no other agents' answers yet "
        "(step RL-16), so its model would be asked what it never saw: leave listens_to out"
    ]
    trading = {"trader": {"model": "m.onnx", "role": "trader", "listens_to": ["sentiment"]}, "sentiment": SENTIMENT}
    Team(_slotted_config(tmp_path, trading, {"trader": "ppo"}), tmp_path, load=lambda *a, **k: Rule("flat"))


def test_a_slot_trained_by_grpo_means_its_whole_answer_as_one_word_as_its_rewards_read_it(tmp_path):
    agents = {"news": {"model": "models/writer"}, "trader": {**TRADER, "listens_to": ["news"]}}
    config = _slotted_config(tmp_path, agents, {"news": "grpo"})
    for written, meant in [("  Long ", 1.0), ("long, then flat", None), ("Short", -1.0)]:
        writer = type("Writer", (), {"version": "w", "answer": lambda self, ask, written=written: written})()
        team = Team(
            config, tmp_path, load=lambda *a, writer=writer, **k: writer if a[0] == "models/writer" else Rule("follow")
        )
        (said, _, said_meant), (traded, _, _) = team.decide(
            market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00"))
        )
        assert (said.answer, said_meant) == (written, meant)
        assert traded.answer == {1.0: "long", -1.0: "short", None: "flat"}[meant]


def test_the_trader_is_shown_its_share_with_orders_still_waiting_counted(tmp_path):
    config = loads(
        tmp_path, {"trader": {**trader(env={"step": "30m", "horizon": "1h", "fees_bps": 0, "slippage_bps": 0})}}
    )
    team = Team(config, tmp_path)
    team.members[0].model = type("Long", (), {"version": "t", "answer": lambda self, ask: "long"})()
    journal = Journal()
    backtest(config, tmp_path, journal, t("10:00"), t("11:00"), team=team, sources=hand())
    at_10, at_10_30 = journal.decisions()
    assert (at_10.position, at_10.seen) == (0.0, {"bars": 1, "items": []})
    assert at_10_30.position == 0.0  # bought at 10:00, filling only with the bar of 11:00
    assert at_10_30.seen["position"] == pytest.approx(1.0)  # what the trader was shown


def test_a_policy_must_give_a_share_and_a_chooser_text(tmp_path):
    class Gives:
        def __init__(self, value):
            self.value, self.version = value, "test"

        def answer(self, ask):
            return self.value

    huge = 10**5000  # past any float, and too long to print: refused as a share, said in words
    cases = [
        (1.5, "gave 1.5: a policy gives the share"),
        (True, "gave True"),
        ("long", "gave 'long'"),
        (huge, "gave an integer of 16610 bits"),
        (-(10**400), "gave an integer of 1329 bits"),
    ]
    for value, said in cases:
        team = Team(loads(tmp_path, {"trader": trader()}), tmp_path, load=lambda *a, value=value, **k: Gives(value))
        team.members[0].answers = None
        with pytest.raises(ModelError, match=said):
            list(team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00"))))
    team = Team(loads(tmp_path, {"trader": trader()}), tmp_path, load=lambda *a, **k: Gives(1.0))
    with pytest.raises(ModelError, match="answered 1.0, which is not text"):
        list(team.decide(market().view(t("12:00")), ("BTC",), PaperBroker(market()).account(t("12:00"))))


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


def test_each_asset_is_traded_as_the_environment_trades_one_and_shown_its_share_of_the_whole_worth(tmp_path):
    env = {"fees_bps": 0, "slippage_bps": 0, "cash": 1000, "horizon": "1h", "bars_shown": 2}
    config = loads(tmp_path, {"trader": trader(env=env)})
    rising = {"10:00": 100.0, "11:00": 110.0, "12:00": 121.0, "13:00": 133.1}
    sources = {"hand": Hand(bars("BTC", closes=rising) + bars("ETH", closes=rising))}
    journal = Journal()
    backtest(config, tmp_path, journal, t("11:00"), t("13:00"), sources=sources)
    fills = sorted(journal.outcomes(kind="fill"), key=lambda o: (o.at, o.value["quantity"]))
    # long in each at 11:00: the whole worth, sized at 110, filled at 121: the worth twice over
    assert [o.value["quantity"] for o in fills[:2]] == pytest.approx([1000 / 110, 1000 / 110])
    at_12 = [d for d in journal.decisions() if d.at == t("12:00")]
    worth = 1000 - 2 * (1000 / 110) * 121 + 2 * (1000 / 110) * 121  # bought at 121, valued at 121
    assert [d.position for d in at_12] == pytest.approx([(1000 / 110) * 121 / worth] * 2)  # 1.1 each
    # long again: back to the whole worth in each, a small sale, as the environment would make
    assert [o.value["quantity"] for o in fills[2:]] == pytest.approx([worth / 121 - 1000 / 110] * 2)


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
    rule, done, worth, shown = Rule("momentum"), False, None, []
    while not done:
        shown.append(observation["account"]["position"])
        asked = Ask("trader", observation["state"], tuple(LFS), {}, observation["account"]["position"])
        observation, _, terminated, truncated, info = replayed.step(meaning_of(rule.answer(asked), {}))
        done, worth = terminated or truncated, info["equity"]
    by_env = [(o.quantity, o.fill.price, o.fill.fee, o.fill.at) for o in replayed.broker.orders]
    filled = sorted(journal.outcomes(kind="fill"), key=lambda o: o.at)
    by_run = [(f.value["quantity"], f.value["price"], f.value["fee"], f.at) for f in filled]
    assert len(by_env) > 20
    assert by_run == by_env
    assert ran.worth == worth
    assert [d.position for d in journal.decisions()] == shown  # the position, as the environment shows it


def test_with_a_step_shorter_than_the_bar_the_journal_keeps_the_held_share_and_the_trader_is_shown_waiting_orders(
    tmp_path,
):
    env = {"fees_bps": 7, "slippage_bps": 3, "bars_shown": 6, "horizon": "4h", "step": "30m"}
    config = loads(tmp_path, {"trader": trader(env=env)})
    start, end = BEGINS + timedelta(hours=30), BEGINS + timedelta(hours=90)
    team, asked = Team(config, tmp_path), []
    rule = Rule("momentum")

    class Recorded:
        version = rule.version

        def answer(self, ask):
            asked.append(ask.position)
            return rule.answer(ask)

    team.members[0].model = Recorded()
    journal = Journal()
    ran = backtest(config, tmp_path, journal, start, end, team=team)
    from milli_agents.sources import open_sources

    replayed = ReplayEnv(
        Market.pull(open_sources(config, tmp_path)), "BTC-USD", start, end, config.agents["trader"].env
    )
    observation, _ = replayed.reset()
    done, worth, held, kept = False, None, [], []
    while not done:
        account, close = observation["account"], observation["state"]["bars"][-1]["close"]
        units = account["units"]
        for waiting in account["pending"]:
            units = units + waiting["quantity"]
        held.append(account["position"])
        kept.append(units * close / account["equity"])
        said = Ask("trader", observation["state"], tuple(LFS), {}, kept[-1])
        observation, _, terminated, truncated, info = replayed.step(meaning_of(rule.answer(said), {}))
        done, worth = terminated or truncated, info["equity"]
    decided = journal.decisions()
    assert sum(a != b for a, b in zip(held, kept, strict=True)) > 20  # orders were often still waiting
    assert [d.position for d in decided] == held
    assert asked == kept
    assert [d.seen.get("position", d.position) for d in decided] == kept
    assert ran.worth == worth
    by_env = [(o.quantity, o.fill.price, o.fill.fee, o.fill.at) for o in replayed.broker.orders]
    filled = sorted(journal.outcomes(kind="fill"), key=lambda o: o.at)
    assert [(f.value["quantity"], f.value["price"], f.value["fee"], f.at) for f in filled] == by_env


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
    with pytest.raises(MarketError, match="holds decisions already: a run starts a journal of its own"):
        paper(config, tmp_path, journal, t("10:00"), t("13:00"), clock=ReplayClock(t("10:00")), sources=hand())
    with pytest.raises(MarketError, match="holds decisions already: a run starts a journal of its own"):
        backtest(config, tmp_path, journal, t("10:00"), t("13:00"), sources=hand())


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
    """Remembers what it is asked, and answers as rule:momentum would, so the trader trades."""

    def __init__(self, seen):
        self.seen, self.version = seen, "recorder"

    def answer(self, ask):
        self.seen.append(ask)
        return Rule("momentum").answer(ask) if ask.answers == tuple(LFS) else ask.answers[0]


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
    assert {ask.position for ask in plain} != {0.0}  # it trades, so what it holds is shown too
    for one, other in zip(plain, later, strict=True):
        if one.state["at"] <= f"{turn:%Y-%m-%dT%H:%M:%SZ}":
            assert (one.state, one.position) == (other.state, other.position)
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


# ------------------------------------------------------------------ after the review


class Stretched(Hand):
    """A hand source that, as an API, is asked for a stretch with a start and an end."""

    at_hand = False

    def bars(self, start=None, end=None):
        from milli_agents.sources import DataError

        if start is None or end is None:
            raise DataError("hand", "needs a start and an end")
        return super().bars(start, end)


def test_an_asset_whose_data_starts_later_is_traded_the_same_on_paper_and_in_a_backtest(tmp_path):
    env = {"fees_bps": 0, "slippage_bps": 0, "cash": 1000, "horizon": "1h", "bars_shown": 2}
    config = loads(tmp_path, {"trader": trader(env=env)})
    late = {"13:00": 50.0, "14:00": 55.0}
    sources = {"hand": Stretched(bars("BTC") + bars("ETH", closes=late))}
    tested, papered = Journal(), Journal()
    by_test = backtest(config, tmp_path, tested, t("10:00"), t("14:00"), sources=sources)
    by_paper = paper(config, tmp_path, papered, t("10:00"), t("14:00"), clock=ReplayClock(t("10:00")), sources=sources)
    assert _decided(papered) == _decided(tested)
    fills = [(o.name, o.value) for o in papered.outcomes(kind="fill")]
    assert fills == [(o.name, o.value) for o in tested.outcomes(kind="fill")] and by_paper.worth == by_test.worth
    first = sorted(tested.outcomes(kind="fill"), key=lambda o: o.at)[0]
    assert first.value["quantity"] == pytest.approx(1000 / 110)  # ETH, known only later, takes nothing from BTC


def test_an_asset_whose_data_has_stopped_is_decided_on_at_its_last_price_as_in_the_environment(tmp_path):
    config = loads(tmp_path, {"trader": trader()})
    stops = {"10:00": 50.0, "11:00": 55.0}  # its last bar became known at 11:00
    journal = Journal()
    ran = backtest(
        config,
        tmp_path,
        journal,
        t("10:00"),
        t("14:00"),
        sources={"hand": Hand(bars("BTC") + bars("ETH", closes=stops))},
    )
    eth = [d.at for d in journal.decisions() if d.asset == "ETH"]
    assert eth == [t("10:00"), t("11:00"), t("12:00"), t("13:00")]  # a moment comes every step
    assert ran.orders > ran.filled  # what is ordered after its last bar never fills


def test_a_market_closed_at_night_is_decided_on_every_step_as_in_the_environment(tmp_path):
    from milli_agents.sources import Bar

    weekdays = [
        Bar("BTC", day + timedelta(hours=16), 100.0 + n, start=day + timedelta(hours=9))
        for n, day in enumerate(BEGINS + timedelta(days=d) for d in range(21))
        if day.weekday() < 5
    ]
    config = loads(tmp_path, {"trader": trader(env={"step": "1d", "horizon": "1d", "bars_shown": 3})})
    journal = Journal()
    start = BEGINS + timedelta(days=7)
    backtest(config, tmp_path, journal, start, start + timedelta(days=7), sources={"hand": Hand(weekdays)})
    assert len(journal.decisions()) == 7  # Saturday, Sunday and Monday too


def test_a_run_stops_once_the_account_is_worth_nothing(tmp_path):
    config = loads(tmp_path, {"trader": {**trader(), "model": "rule:flat"}})
    team = Team(config, tmp_path)
    team.members[0].model = type("Short", (), {"version": "t", "answer": lambda self, ask: "short"})()
    env = config.agents["trader"].env
    assert env is None  # the default costs and cash
    soars = {"10:00": 100.0, "11:00": 90.0, "12:00": 400.0, "13:00": 410.0, "14:00": 420.0}
    journal = Journal()
    ran = backtest(
        config, tmp_path, journal, t("10:00"), t("14:00"), team=team, sources={"hand": Hand(bars(closes=soars))}
    )
    assert ran.stopped.startswith("the account was worth -") and ran.stopped.endswith(
        "at 2026-03-02T12:00:00Z: nothing more is traded"
    )
    assert [d.at for d in journal.decisions()] == [t("10:00"), t("11:00")] and ran.moments == 2
    assert not ran.failed


def test_a_stopped_run_is_worth_what_it_was_worth_then_on_paper_and_in_a_backtest(tmp_path):
    env = {"fees_bps": 0, "slippage_bps": 0, "cash": 1000, "horizon": "1h"}
    config = loads(tmp_path, {"trader": {**trader(env=env), "model": "rule:flat"}})
    short = type("Short", (), {"version": "t", "answer": lambda self, ask: "short"})()
    closes = {"10:00": 100.0, "11:00": 90.0, "12:00": 400.0, "13:00": 300.0, "14:00": 200.0, "15:00": 200.0}
    sources = {"hand": Hand(bars(closes=closes))}
    worth = []
    for run in ("backtest", "paper"):
        team = Team(config, tmp_path)
        team.members[0].model = short
        if run == "backtest":
            ran = backtest(config, tmp_path, Journal(), t("10:00"), t("15:00"), team=team, sources=sources)
        else:
            ran = paper(
                config,
                tmp_path,
                Journal(),
                t("10:00"),
                t("15:00"),
                clock=ReplayClock(t("10:00")),
                team=team,
                sources=sources,
            )
        worth.append(ran.worth)
    # 10 short at 90, then 1.11 more at 400: 1000 + 900 + 444.44 - 11.11 * 400, as ReplayEnv makes it
    assert worth == [pytest.approx(-2100.0), pytest.approx(-2100.0)]


class _Fails:
    """Answers as rule:momentum would, and cannot answer from its `fails`-th ask on."""

    def __init__(self, fails):
        self.fails, self.asked, self.version = fails, 0, "fails"

    def answer(self, ask):
        self.asked += 1
        if self.asked >= self.fails:
            raise ModelError("anthropic did not answer trader: answered 529 Overloaded")
        return Rule("momentum").answer(ask)


def _late():
    """The hand-worked bars, each known five minutes after its close, as from a source with a delay."""
    from milli_agents.sources import Bar

    return [
        Bar("BTC", t(clock) + timedelta(minutes=5), close, start=t(clock) - timedelta(hours=1))
        for clock, close in {"10:00": 100.0, "11:00": 110.0, "12:00": 105.0, "13:00": 120.0, "14:00": 90.0}.items()
    ]


def test_a_model_that_cannot_answer_stops_the_run_with_what_it_did_until_then(tmp_path):
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})
    sources = {"hand": Hand(_late())}
    done = []
    for run in ("backtest", "paper"):
        team = Team(config, tmp_path, load=lambda *a, **k: _Fails(3))
        journal = Journal()
        if run == "backtest":
            ran = backtest(config, tmp_path, journal, t("10:00"), t("14:00"), team=team, sources=sources)
        else:
            clock = ReplayClock(t("10:00"))
            ran = paper(config, tmp_path, journal, t("10:00"), t("14:00"), clock=clock, team=team, sources=sources)
        assert ran.failed and ran.stopped == (
            "at 2026-03-02T13:00:00Z, anthropic did not answer trader: answered 529 Overloaded"
        )
        assert [d.at for d in journal.decisions()] == [t("11:00"), t("12:00")]
        assert ran.decisions == 2 and ran.moments == 4 and (ran.orders, ran.filled) == (1, 0)
        assert journal.outcomes(kind="fill") == []  # the order of 12:00 fills at 13:05, after it stopped
        done.append(ran.worth)
    assert done[0] == done[1]


def test_the_decisions_made_at_a_moment_before_a_model_fails_are_kept(tmp_path):
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})
    sources = {"hand": Hand(bars("BTC") + bars("ETH"))}
    kept = []
    for run in ("backtest", "paper"):
        team = Team(config, tmp_path, load=lambda *a, **k: _Fails(6))  # at 12:00, after BTC, about ETH
        journal = Journal()
        if run == "backtest":
            ran = backtest(config, tmp_path, journal, t("10:00"), t("14:00"), team=team, sources=sources)
        else:
            clock = ReplayClock(t("10:00"))
            ran = paper(config, tmp_path, journal, t("10:00"), t("14:00"), clock=clock, team=team, sources=sources)
        assert ran.failed and ran.decisions == 5
        assert [(d.at, d.asset) for d in journal.decisions()][-1] == (t("12:00"), "BTC")  # asked, so kept
        fills = sorted((o.name, o.at, o.value) for o in journal.outcomes(kind="fill"))
        kept.append((_decided(journal), fills, ran.worth, ran.filled))
    assert kept[0] == kept[1]  # the returns differ: a backtest knows those after it stopped


def test_paper_stops_once_an_outside_llm_has_been_asked_its_most_calls(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-0123456789abcdef")
    posted = []

    def post(url, headers, body):
        posted.append(body)
        return json.dumps({"content": [{"type": "text", "text": "quiet"}]}).encode()

    news = {"model": "anthropic:claude-haiku-5-5", "answers": ["quiet", "alert"], "most_calls": 4}
    config = loads(tmp_path, {"news": news, "trader": trader(env={"horizon": "1h"})})
    team = Team(config, tmp_path, post=post)
    sources = {"hand": Hand(bars("BTC") + bars("ETH", closes={"12:00": 50.0, "13:00": 55.0, "14:00": 60.0}))}
    ran = paper(
        config, tmp_path, Journal(), t("10:00"), t("14:00"), clock=ReplayClock(t("10:00")), team=team, sources=sources
    )  # four moments of BTC alone pass the check at the first; ETH comes at 12:00
    assert ran.failed and ran.stopped.endswith(
        "news has been asked 4 times, its most_calls: raise it to ask more in one run"
    )
    assert len(posted) == 4


def test_with_a_source_delay_a_backtest_keeps_only_the_fills_known_by_its_end_as_paper_does(tmp_path):
    from milli_agents.sources import Bar

    late = [
        Bar("BTC", at + timedelta(minutes=5), close, start=at - timedelta(hours=1))
        for at, close in (
            (t(c), x)
            for c, x in {"10:00": 100.0, "11:00": 110.0, "12:00": 105.0, "13:00": 120.0, "14:00": 90.0}.items()
        )
    ]
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})
    tested, papered = Journal(), Journal()
    sources = {"hand": Hand(late)}
    by_test = backtest(config, tmp_path, tested, t("11:00"), t("14:00"), sources=sources)
    by_paper = paper(config, tmp_path, papered, t("11:00"), t("14:00"), clock=ReplayClock(t("11:00")), sources=sources)
    assert _decided(papered) == _decided(tested)
    fills = [(o.name, o.at, o.value) for o in tested.outcomes(kind="fill")]
    assert fills == [(o.name, o.at, o.value) for o in papered.outcomes(kind="fill")]
    assert all(at <= t("14:00") for _, at, _ in fills) and by_test.orders > by_test.filled
    assert by_paper.worth == by_test.worth


def test_a_run_that_may_ask_an_outside_llm_past_its_most_calls_is_refused_before_any_call(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-0123456789abcdef")
    posted = []
    news = {"model": "anthropic:claude-haiku-5-5", "answers": ["quiet", "alert"], "most_calls": 3}
    config = loads(tmp_path, {"news": news, "trader": trader()})
    team = Team(config, tmp_path, post=lambda *a: posted.append(a))
    with pytest.raises(RunError) as caught:
        backtest(config, tmp_path, Journal(), t("10:00"), t("14:00"), team=team, sources=hand())
    assert caught.value.problems == [
        "agents.news.most_calls: news may be asked up to 4 times in this run, once a moment about each asset, "
        "more than its most_calls, 3: raise it, or run a shorter stretch"
    ]
    assert posted == []


def test_paper_skips_a_moment_its_clock_is_already_a_step_past(tmp_path):
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})

    class Slept(ReplayClock):
        def wait_until(self, moment):
            super().wait_until(moment + timedelta(hours=2) if moment == t("11:00") else moment)

    told: list[str] = []
    ran = paper(
        config, tmp_path, Journal(), t("10:00"), t("14:00"), clock=Slept(t("10:00")), sources=hand(), told=told.append
    )
    assert ran.skipped == 2 and ran.moments == 2  # 11:00, found at 13:00, and 12:00 then
    assert told[1] == "2026-03-02T11:00:00Z: skipped, as the clock was at 2026-03-02T13:00:00Z already"


def test_states_show_every_bar_the_agents_ask_for_whatever_the_bar(tmp_path):
    daily = {"adapter": "synthetic", "seed": 3, "bar": "1d", "bars": 60, "assets": {"BTC-USD": 95000.0}}
    config = loads(tmp_path, {"trader": trader(env={"step": "1d", "horizon": "2d"})}, data=daily)
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    backtest(config, tmp_path, Journal(), BEGINS + timedelta(days=30), BEGINS + timedelta(days=32), team=team)
    assert [len(ask.state["bars"]) for ask in asks] == [24, 24]


def test_a_share_of_another_kind_of_number_is_kept_as_a_plain_number(tmp_path):
    extras.need("run-onnx", "numpy")
    import numpy

    config = loads(tmp_path, {"trader": trader()})
    team = Team(config, tmp_path)
    team.members[0].answers = None
    team.members[0].model = type("Np", (), {"version": "t", "answer": lambda self, ask: numpy.float32(0.5)})()
    journal = Journal()
    backtest(config, tmp_path, journal, t("11:00"), t("13:00"), team=team, sources=hand())
    answers = [d.answer for d in journal.decisions()]
    assert answers == [0.5, 0.5] and all(type(a) is float for a in answers)


def test_a_team_with_no_trader_decides_at_its_first_agent_s_step(tmp_path):
    news = {"model": "rule:flat", "answers": ["quiet", "alert"], "env": {"step": "4h", "horizon": "4h"}}
    config = loads(tmp_path, {"news": news, "sentiment": {**SENTIMENT, "env": {"step": "4h", "horizon": "4h"}}})
    ran = backtest(config, tmp_path, Journal(), BEGINS + timedelta(hours=24), BEGINS + timedelta(hours=48))
    assert (ran.step, ran.moments, ran.decisions, ran.orders) == ("4h", 6, 12, 0)


# ------------------------------------------------------------------ how far back data is pulled


def _first_state(tmp_path, config, sources, start, end=None):
    """The state of the first ask, and the state the whole data shows then."""
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    backtest(config, tmp_path, Journal(), start, end or start + timedelta(days=1), team=team, sources=sources)
    env = team.members[0].env
    whole = Market.pull(sources).view(first_moment(start, env.step))
    return asks[0].state, whole.state(asks[0].state["asset"], bars=env.bars_shown, items=env.items_shown)


class Counted(Hand):
    """A hand source asked for a stretch, as an exchange is: it counts the stretches it is asked
    for, and refuses those that start before `earliest`."""

    at_hand = False

    def __init__(self, given_bars, given_items=(), earliest=None):
        super().__init__(given_bars, given_items)
        self.asked, self.earliest = [], earliest

    def bars(self, start=None, end=None):
        from milli_agents.sources import DataError

        self.asked.append(start)
        if self.earliest is not None and start is not None and start < self.earliest:
            raise DataError("hand", "gives no stretch so long")
        return super().bars(start, end)

    def items(self, start=None, end=None):
        return super().items(start, end)


def test_the_first_states_show_every_item_the_whole_data_shows_however_old(tmp_path):
    notes = {"every": "6h", "right": 0.7, "move_bps": 60, "lasts": "4h"}
    config = loads(tmp_path, {"sentiment": SENTIMENT, "trader": TRADER}, data={**MADE_UP, "notes": notes})
    from milli_agents.sources import open_sources

    sources = open_sources(config, tmp_path)
    shown, whole = _first_state(tmp_path, config, sources, BEGINS + timedelta(days=7))
    assert len(whole["items"]) == 10 and shown == whole


def test_the_first_states_show_every_bar_of_a_market_closed_at_weekends(tmp_path):
    from milli_agents.sources import Bar

    weekdays = [
        Bar("BTC", day + timedelta(hours=16), 100.0 + n, start=day + timedelta(hours=9))
        for n, day in enumerate(BEGINS + timedelta(days=d) for d in range(90))
        if day.weekday() < 5
    ]
    config = loads(tmp_path, {"trader": trader(env={"step": "1d", "horizon": "1d", "bars_shown": 24})})
    shown, whole = _first_state(tmp_path, config, {"hand": Hand(weekdays)}, BEGINS + timedelta(days=60))
    assert len(whole["bars"]) == 24 and shown == whole


def test_data_at_hand_is_pulled_whole_and_a_source_asked_for_a_stretch_once_from_its_estimate(tmp_path):
    from milli_agents.sources import Bar

    start = BEGINS + timedelta(days=40)
    daily = [Bar("ETH", BEGINS + timedelta(days=d), 50.0 + d, start=BEGINS + timedelta(days=d - 1)) for d in range(60)]
    minutes = [
        Bar("BTC", start - timedelta(minutes=m), 100.0, start=start - timedelta(minutes=m + 2))
        for m in range(-2000, 600, 2)  # every other minute: 26 minutes hold 14 of them
    ]
    kraken = Counted(minutes, earliest=start - timedelta(minutes=30))  # it gives the last half hour only
    kraken.settings = type("Settings", (), {"bar": "1m"})()
    config = loads(tmp_path, {"trader": trader(env={"step": "1d", "horizon": "1d", "bars_shown": 24})})
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    sources = {"daily": Hand(daily), "kraken": kraken}
    backtest(config, tmp_path, Journal(), start, start + timedelta(days=1), team=team, sources=sources)
    shown = {ask.state["asset"]: len(ask.state["bars"]) for ask in asks}
    assert shown == {"ETH": 24, "BTC": 14}  # (24 + 2) minutes of every other minute
    assert kraken.asked == [start - timedelta(minutes=26)]


def test_a_pair_with_little_history_is_asked_once_in_a_backtest_and_from_the_same_start_on_paper(tmp_path):
    from milli_agents.sources import Bar

    start = BEGINS + timedelta(days=40)
    listed = [
        Bar("BTC", start + timedelta(hours=h), 100.0 + h, start=start + timedelta(hours=h - 1)) for h in range(-4, 9)
    ]
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h"})})
    for run in ("backtest", "paper"):
        exchange = Counted(listed)
        exchange.settings = type("Settings", (), {"bar": "1h"})()
        if run == "backtest":
            backtest(config, tmp_path, Journal(), start, start + timedelta(hours=3), sources={"x": exchange})
            assert exchange.asked == [start - timedelta(hours=26)]
        else:
            clock = ReplayClock(start)
            paper(config, tmp_path, Journal(), start, start + timedelta(hours=3), clock=clock, sources={"x": exchange})
            assert exchange.asked == [start - timedelta(hours=26)] * 4  # each moment, and the end


def test_the_first_states_of_data_at_hand_show_what_the_whole_data_shows(tmp_path):
    from milli_agents.sources import Bar, NewsItem

    monday = BEGINS + timedelta(days=42)  # a Monday, 00:00
    hours = [monday - timedelta(hours=h) for h in range(1, 24 * 9)]
    btc = [Bar("BTC", at, 100.0, start=at - timedelta(hours=1)) for at in hours]
    spy = [
        Bar("SPY", at, 50.0, start=at - timedelta(hours=1)) for at in hours if at.weekday() < 5 and 14 <= at.hour <= 21
    ]
    old = [NewsItem(f"b{h}", monday - timedelta(hours=h), "wire", "BTC", title="up") for h in range(48, 72, 2)]
    new = [NewsItem(f"e{h}", monday - timedelta(minutes=20 * h), "wire", "ETH", title="up") for h in range(12)]
    config = loads(tmp_path, {"trader": trader(env={"items_shown": 10})})
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    sources = {"hand": Hand(btc + spy, old + new)}
    backtest(config, tmp_path, Journal(), monday, monday + timedelta(hours=1), team=team, sources=sources)
    whole = Market.pull(sources).view(monday)
    shown = {ask.state["asset"]: ask.state for ask in asks}
    assert shown == {asset: whole.state(asset, bars=24, items=10) for asset in ("BTC", "SPY")}
    assert len(shown["SPY"]["bars"]) == 24 and len(shown["BTC"]["items"]) == 10  # Friday's bars, items of days ago


def test_files_and_made_up_data_are_at_hand_and_apis_and_exchanges_are_asked_for_a_stretch():
    from milli_agents.sources import ADAPTERS

    assert sorted(name for name, source in ADAPTERS.items() if source.at_hand) == ["file", "synthetic"]
    assert {"api", "binance", "bybit", "coinbase", "kraken", "okx"} <= set(ADAPTERS)


def test_data_at_hand_is_pulled_whole_whatever_its_bar(tmp_path):
    from milli_agents.sources import Bar

    weekly = [
        Bar("BTC", BEGINS + timedelta(weeks=w), 100.0 + w, start=BEGINS + timedelta(weeks=w - 1)) for w in range(20)
    ]
    config = loads(tmp_path, {"trader": trader(env={"step": "7d", "horizon": "7d", "bars_shown": 3})})
    asks: list[Ask] = []
    team = Team(config, tmp_path, load=lambda *a, **k: _Recorder(asks))
    start = BEGINS + timedelta(weeks=10)
    backtest(config, tmp_path, Journal(), start, start + timedelta(weeks=1), team=team, sources={"h": Hand(weekly)})
    assert len(asks[0].state["bars"]) == 3


def test_history_pulls_every_source_from_that_long_before(tmp_path):
    from milli_agents.runtime.run import pulled_from

    team = Team(loads(tmp_path, {"trader": trader()}), tmp_path)
    froms = pulled_from({"a": Hand([]), "b": Hand([])}, team, t("10:00"), "2h")
    assert froms == {"a": t("08:00"), "b": t("08:00")}


def test_the_run_says_how_many_times_the_worth_the_trader_can_hold(tmp_path):
    config = loads(tmp_path, {"trader": trader()})
    ran = backtest(
        config, tmp_path, Journal(), t("10:00"), t("12:00"), sources={"hand": Hand(bars("BTC") + bars("ETH"))}
    )
    assert (ran.assets, ran.most_held) == (2, 1.0)
    late = {"hand": Hand(bars("BTC") + bars("ETH", closes={"13:00": 50.0, "14:00": 55.0}))}
    tested = backtest(config, tmp_path, Journal(), t("10:00"), t("12:00"), sources=late)
    papered = paper(config, tmp_path, Journal(), t("10:00"), t("12:00"), clock=ReplayClock(t("10:00")), sources=late)
    assert tested.assets == papered.assets == 1  # ETH, known only after the end, was never decided on
    both = {"hand": Hand(bars("BTC") + bars("ETH"))}
    one = loads(tmp_path, {"sentiment": SENTIMENT, "trader": {**TRADER, "assets": ["BTC"]}})
    ran = backtest(one, tmp_path, Journal(), t("10:00"), t("12:00"), sources=both)
    assert ran.assets == 1  # the sentiment agent decides on ETH too, but the trader does not
    halves = loads(tmp_path, {"trader": {**trader(), "model": "x", "means": {"long": 0.25, "short": -0.5}}})
    team = Team(halves, tmp_path, load=lambda *a, **k: Rule("flat"))
    assert team.most_held == 0.5
    team.members[0].answers = None  # a policy gives the share itself, up to all of the worth
    assert team._most_held() == 1.0


class _Starts(Hand):
    """A hand source that remembers where each pull started."""

    def __init__(self, given_bars, given_items=()):
        super().__init__(given_bars, given_items)
        self.starts = []

    def bars(self, start=None, end=None):
        self.starts.append(start)
        return super().bars(start, end)


def test_paper_pulls_data_at_hand_whole_once_then_from_what_a_state_can_still_show(tmp_path):
    from milli_agents.sources import NewsItem

    old = [NewsItem(f"e{n}", t("10:00") - timedelta(days=30 + n), "wire", "ETH", title="ETH up") for n in range(3)]
    quiet = [NewsItem(f"q{n}", t("10:00") - timedelta(days=60 + n), "wire", "", title="quiet") for n in range(3)]
    late = {"12:00": 50.0, "13:00": 55.0, "14:00": 60.0}  # ETH's first price comes at 12:00
    env = {"horizon": "1h", "bars_shown": 2, "items_shown": 4}
    config = loads(tmp_path, {"sentiment": {**SENTIMENT, "env": env}, "trader": {**TRADER, "env": env}})
    made = []
    for run in ("backtest", "paper"):
        source = _Starts(bars("BTC") + bars("ETH", closes=late), old + quiet + ITEMS)
        journal = Journal()
        if run == "backtest":
            backtest(config, tmp_path, journal, t("10:00"), t("14:00"), sources={"hand": source})
        else:
            clock = ReplayClock(t("10:00"))
            paper(config, tmp_path, journal, t("10:00"), t("14:00"), clock=clock, sources={"hand": source})
            assert source.starts[0] is None  # whole, once
            assert set(source.starts[1:]) == {t("10:00") - timedelta(days=62)}  # q2, of the items about no one
        made.append(_decided(journal))
    assert made[0] == made[1]
    eth = [d for d in journal.decisions() if d.asset == "ETH" and d.agent == "sentiment"][0]
    assert eth.seen["items"] == ["e1", "e0", "n2", "n3"]  # its news of a month before, as in a backtest


def test_paper_after_its_first_moment_keeps_every_bar_a_state_shows(tmp_path):
    hours = {"adapter": "synthetic", "seed": 3, "bars": 240, "assets": {"BTC-USD": 95000.0}}  # no notes
    config = loads(tmp_path, {"trader": trader(env={"horizon": "1h", "bars_shown": 24})}, data=hours)
    start = BEGINS + timedelta(days=4)
    papered, tested = Journal(), Journal()
    paper(config, tmp_path, papered, start, start + timedelta(hours=6), clock=ReplayClock(start))
    backtest(config, tmp_path, tested, start, start + timedelta(hours=6))
    assert [d.seen["bars"] for d in papered.decisions()] == [24] * 6
    assert _decided(papered) == _decided(tested)


def test_paper_pulls_each_source_at_hand_from_the_oldest_record_of_it_a_state_can_still_show(tmp_path):
    from milli_agents.sources import Bar, NewsItem

    start = BEGINS + timedelta(days=30)
    minutes = [
        Bar("BTC", start - timedelta(minutes=m), 100.0, start=start - timedelta(minutes=m + 1))
        for m in range(-60, 20000)
    ]
    prices, news = (
        _Starts(minutes),
        _Starts([], [NewsItem("x", start - timedelta(days=13), "wire", "XRP", title="XRP")]),
    )
    later = _Starts([], [NewsItem("y", start + timedelta(minutes=2), "wire", "BTC", title="BTC")])
    config = loads(tmp_path, {"trader": trader(env={"step": "1m", "horizon": "1m", "bars_shown": 24})})
    paper(
        config,
        tmp_path,
        Journal(),
        start,
        start + timedelta(minutes=5),
        clock=ReplayClock(start),
        sources={"prices": prices, "news": news, "later": later},
    )
    assert prices.starts[0] is None and set(prices.starts[1:]) == {start - timedelta(minutes=23)}  # its own 24 bars
    assert set(news.starts[1:]) == {start - timedelta(days=13)}  # the item, about an asset not priced yet
    assert set(later.starts[1:]) == {start}  # nothing of it is known at the first moment


def test_paper_counts_new_data_by_the_bars_a_run_has_seen_though_its_agents_are_shown_one(tmp_path):
    # Bars every 6 hours, a step of 3: each moment between two bars still has new data, though
    # what is kept of the source after the first moment is the one bar the agent is shown.
    class Flat:
        version = "flat"

        def answer(self, ask):
            return "flat"

    data = {"adapter": "synthetic", "seed": 3, "bar": "6h", "bars": 40, "assets": {"BTC-USD": 95000.0}}
    env = {"step": "3h", "horizon": "3h", "bars_shown": 1, "items_shown": 0}
    config = loads(tmp_path, {"trader": trader(env=env)}, data)
    team = Team(config, tmp_path, load=lambda *a, **k: Flat())
    start, end = BEGINS + timedelta(hours=48), BEGINS + timedelta(hours=96)
    ran = paper(config, tmp_path, Journal(), start, end, clock=ReplayClock(start), team=team)
    assert ran.fresh["BTC-USD"] == tuple(moments(start, end, "3h"))
    # Past the data's end (40 bars of 6 hours: 240 hours) nothing is new.
    late = BEGINS + timedelta(hours=250)
    ran = paper(config, tmp_path, Journal(), late, late + timedelta(hours=12), clock=ReplayClock(late), team=team)
    assert ran.fresh == {}
