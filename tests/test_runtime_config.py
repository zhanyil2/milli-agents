"""The settings of an agent at run time: its role, what it answers, whom it listens to, its model."""

from __future__ import annotations

import pytest
import yaml

from milli_agents.config import ConfigError, Env, deciding_order, load_config, model_kind, team_answers

pytestmark = pytest.mark.portability

SYNTHETIC = {"market": {"adapter": "synthetic"}}


def team(**agents) -> dict:
    return {"purpose": "Testing a team of agents", "agents": agents, "data": SYNTHETIC}


def loads(tmp_path, data):
    file = tmp_path / "c.yaml"
    file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config(file)


def refused(tmp_path, data) -> dict[str, str]:
    with pytest.raises(ConfigError) as caught:
        loads(tmp_path, data)
    return {p.field: p.message for p in caught.value.problems}


LONG_FLAT_SHORT = ["long", "flat", "short"]
SENTIMENT = {"model": "rule:headline", "answers": ["negative", "neutral", "positive"]}
TRADER = {"model": "rule:follow", "role": "trader", "answers": LONG_FLAT_SHORT, "listens_to": ["sentiment"]}


def test_an_agent_s_run_settings_and_their_defaults(tmp_path):
    config = loads(tmp_path, team(sentiment=SENTIMENT, trader=TRADER))
    sentiment, trader = config.agents["sentiment"], config.agents["trader"]
    assert (sentiment.role, sentiment.listens_to, sentiment.assets, sentiment.env, sentiment.most_calls) == (
        "analyst",
        [],
        None,
        None,
        500,
    )
    assert (trader.role, trader.listens_to) == ("trader", ["sentiment"])
    assert deciding_order(config) == ["sentiment", "trader"]


def test_the_agents_decide_in_the_order_they_listen_in_and_otherwise_as_written(tmp_path):
    config = loads(
        tmp_path,
        team(
            trader=TRADER,
            news={"model": "rule:flat", "answers": ["quiet", "alert"]},
            sentiment={**SENTIMENT, "listens_to": ["news"]},
        ),
    )
    assert deciding_order(config) == ["news", "sentiment", "trader"]


def test_answers_come_from_the_slot_that_trains_the_agent_or_from_the_agent(tmp_path):
    data = team(sentiment=SENTIMENT, trader={**TRADER, "model": "milli/mdl_trader", "answers": None})
    del data["agents"]["trader"]["answers"]
    data["optimize"] = {
        "target": "local",
        "slots": {"trader": {"answers": ["Long", "Flat", "Short"], "reward": [{"fn": "pnl_net"}]}},
    }
    config = loads(tmp_path, data)
    assert team_answers(config, "trader") == (["Long", "Flat", "Short"], {})
    assert team_answers(config, "sentiment") == (["negative", "neutral", "positive"], {})


@pytest.mark.parametrize(
    ("model", "kind"),
    [
        ("rule:flat", ("rule", "flat")),
        ("anthropic:claude-haiku-5-5", ("anthropic", "claude-haiku-5-5")),
        ("milli/mdl_trader", ("milli", "mdl_trader")),
        ("models/trader.onnx", ("onnx", "models/trader.onnx")),
        ("models/trader.ONNX", ("onnx", "models/trader.ONNX")),
        ("models/sentiment", ("weights", "models/sentiment")),
        ("C:/models/sentiment", ("weights", "C:/models/sentiment")),
    ],
)
def test_the_kinds_of_model(model, kind):
    assert model_kind(model) == kind


def test_the_env_of_an_agent_that_no_slot_trains(tmp_path):
    config = loads(tmp_path, team(sentiment=SENTIMENT, trader={**TRADER, "env": {"step": "4h", "fees_bps": 10}}))
    assert config.agents["trader"].env == Env(step="4h", fees_bps=10)


@pytest.mark.parametrize(
    ("change", "field", "says"),
    [
        ({"trader": {**TRADER, "listens_to": ["nobody"]}}, "agents.trader.listens_to", "no agent named 'nobody'"),
        ({"trader": {**TRADER, "listens_to": ["trader"]}}, "agents.trader.listens_to", "listens to itself"),
        ({"trader": {**TRADER, "role": "boss"}}, "agents.trader.role", "'analyst' or 'trader'"),
        ({"trader": {**TRADER, "answers": ["buy", "sell"]}}, "agents.trader.means", "says nothing of 'buy', 'sell'"),
        ({"trader": {**TRADER, "model": "rule:nope"}}, "agents.trader.model", "no rule named 'nope'"),
        ({"trader": {**TRADER, "model": "openai:gpt-9"}}, "agents.trader.model", "'openai' is not a kind of model"),
        ({"trader": {**TRADER, "model": "anthropic:"}}, "agents.trader.model", "names no model after anthropic:"),
        ({"trader": {**TRADER, "model": "rule:"}}, "agents.trader.model", "no rule named ''"),
        ({"trader": {**TRADER, "listens_to": []}}, "agents.trader.model", "rule:follow follows the first agent"),
        (
            {"trader": {**TRADER, "model": "rule:momentum", "answers": ["long", "short"]}},
            "agents.trader.model",
            "none means 0",
        ),
        ({"trader": {**TRADER, "most_calls": 0}}, "agents.trader.most_calls", "greater than or equal to 1"),
        ({"trader": {**TRADER, "assets": []}}, "agents.trader.assets", "needs at least 1"),
        (
            {"trader": {**TRADER, "means": {"hold": "keep"}}},
            "agents.trader.means.hold",
            "is not one of the agent's answers",
        ),
    ],
)
def test_a_wrong_run_setting_is_refused_with_the_field_named(tmp_path, change, field, says):
    agents = {"sentiment": SENTIMENT, "trader": TRADER, **change}
    agents = {name: {k: v for k, v in agent.items() if v is not None} for name, agent in agents.items()}
    problems = refused(tmp_path, team(**agents))
    assert field in problems, problems
    assert says in problems[field]


def test_agents_that_listen_to_each_other_in_a_circle_are_refused(tmp_path):
    problems = refused(
        tmp_path,
        team(sentiment={**SENTIMENT, "listens_to": ["trader"]}, trader=TRADER),
    )
    assert problems["agents.sentiment.listens_to"] == (
        "sentiment, trader listen to each other in a circle: one of them must decide first"
    )


def test_only_one_agent_places_orders(tmp_path):
    problems = refused(
        tmp_path, team(sentiment={**SENTIMENT, "role": "trader", "answers": LONG_FLAT_SHORT}, trader=TRADER)
    )
    assert problems["agents.trader.role"] == "only one agent places orders: sentiment is the trader already"


def test_the_team_decides_at_the_trader_s_step(tmp_path):
    problems = refused(
        tmp_path, team(sentiment={**SENTIMENT, "env": {"step": "30m"}}, trader={**TRADER, "env": {"step": "1h"}})
    )
    assert problems["agents.sentiment.env.step"] == "the team decides together, every 1h (the trader's step): not 30m"


def _with_slot(agent: dict, slot: dict, name: str = "trader") -> dict:
    data = team(sentiment=SENTIMENT, **{name: agent})
    data["optimize"] = {"target": "local", "slots": {name: slot}}
    return data


SLOT = {"answers": LONG_FLAT_SHORT, "reward": [{"fn": "pnl_net"}]}


def test_what_a_slot_gives_is_not_given_again_on_the_agent(tmp_path):
    agent = {"model": "milli/mdl_trader", "role": "trader", "answers": LONG_FLAT_SHORT, "env": {"step": "1h"}}
    problems = refused(tmp_path, _with_slot(agent, SLOT))
    assert problems["agents.trader.answers"] == "are the slot's: optimize.slots.trader lists them"
    assert problems["agents.trader.env"] == "is the slot's: optimize.slots.trader gives it"


def test_an_outside_llm_does_not_learn(tmp_path):
    agent = {"model": "anthropic:claude-haiku-5-5", "role": "trader"}
    problems = refused(tmp_path, _with_slot(agent, SLOT))
    assert problems["agents.trader.model"] == "an outside LLM does not learn: no slot can train it"


@pytest.mark.parametrize("model", ["rule:momentum", "models/trader.onnx"])
def test_a_slot_trained_on_a_language_model_needs_one(tmp_path, model):
    problems = refused(tmp_path, _with_slot({"model": model, "role": "trader"}, SLOT))
    assert problems["agents.trader.model"].startswith(
        "a slot trained by all_answers starts from a language model: a folder of weights or milli/<name>"
    )


def test_a_policy_slot_needs_no_answers_and_its_agent_may_run_an_onnx_file(tmp_path):
    config = loads(
        tmp_path,
        _with_slot({"model": "models/sizing.onnx", "role": "trader"}, {"algo": "ppo", "reward": [{"fn": "pnl_net"}]}),
    )
    assert team_answers(config, "trader") == (None, {})


def test_every_problem_of_the_agents_is_reported_together(tmp_path):
    problems = refused(
        tmp_path,
        team(
            sentiment={**SENTIMENT, "listens_to": ["ghost"]},
            trader={**TRADER, "answers": ["buy", "sell"]},
            news={"model": "rule:momentum", "answers": ["quiet", "alert"]},
        ),
    )
    assert {"agents.sentiment.listens_to", "agents.trader.means", "agents.news.model"} <= set(problems)


def test_one_horizon_is_written_one_way_across_the_team(tmp_path):
    problems = refused(
        tmp_path, team(sentiment={**SENTIMENT, "env": {"horizon": "4h"}}, trader={**TRADER, "env": {"horizon": "240m"}})
    )
    assert problems == {
        "agents.trader.env.horizon": "240m is the horizon of sentiment, 4h, written another way: write it 4h, "
        "the name their returns are kept under"
    }


def test_a_team_with_no_trader_decides_at_its_first_agent_s_step(tmp_path):
    problems = refused(
        tmp_path,
        team(sentiment=SENTIMENT, news={"model": "rule:flat", "answers": ["quiet", "alert"], "env": {"step": "4h"}}),
    )
    assert problems == {
        "agents.news.env.step": "the team decides together, every 1h (the step of sentiment, the first agent): not 4h"
    }
