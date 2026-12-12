"""The configuration: what loads, what each default is, and what is refused with its field named."""

from __future__ import annotations

import codecs
import copy
import random

import pytest
import yaml

from milli_agents.cli import write_sample
from milli_agents.config import ConfigError, dump_yaml, load_config, parse_config, seconds

pytestmark = pytest.mark.portability

DROP = object()


def base() -> dict:
    """A small valid configuration that every wrong case changes in one place."""
    return {
        "purpose": "Swing trading of BTC on my own account",
        "agents": {"trader": {"model": "milli/mdl_trader"}},
        "optimize": {
            "budget": {"per_round_usd": 15, "total_usd": 120},
            "slots": {"trader": {"answers": ["long", "flat", "short"], "reward": [{"fn": "pnl_net"}]}},
        },
    }


def put(data: dict, path: str, value) -> dict:
    data = copy.deepcopy(data)
    node = data
    *parents, last = path.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    if value is DROP:
        del node[last]
    else:
        node[last] = value
    return data


def save(tmp_path, data, name: str = "c.yaml"):
    file = tmp_path / name
    file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return file


def refused(tmp_path, data) -> dict[str, str]:
    with pytest.raises(ConfigError) as caught:
        load_config(save(tmp_path, data))
    return {p.field: p.message for p in caught.value.problems}


# ---------------------------------------------------------------- what loads


def test_the_smallest_configuration_loads_with_defaults(tmp_path):
    cfg = load_config(save(tmp_path, {"purpose": "Research", "agents": {"news": {"model": "milli/mdl_news"}}}))
    assert cfg.mode == "backtest"
    assert cfg.agents["news"].run == "local"
    assert cfg.optimize is None


def test_every_default_of_the_learning_part(tmp_path):
    cfg = load_config(save(tmp_path, base()))
    opt = cfg.optimize
    assert opt.target == "milli"
    assert (opt.rounds.max, opt.rounds.history, opt.rounds.then_every, opt.rounds.stop_after_no_gain) == (
        12,
        "walk_forward",
        "7d",
        2,
    )
    assert opt.one_slot_per_round is True
    assert opt.agent_weights == "bandit"
    assert (opt.release.paper_days, opt.release.by) == (14, "owner")
    slot = opt.slots["trader"]
    assert slot.algo == "all_answers"  # a slot that lists answers needs no algo
    assert slot.params.model_dump() == {
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
        "steps": 200,
        "states_per_step": 64,
        "update": "advantage",
    }
    assert slot.env.model_dump() == {
        "fees_bps": 5.0,
        "slippage_bps": 2.0,
        "horizon": "24h",
        "step": "1h",
        "cash": 10_000.0,
        "bars_shown": 24,
        "items_shown": 10,
    }
    assert (slot.warm_start, slot.replay_share, slot.target) == ("best_so_far", 0.3, None)
    assert slot.reward[0].weight == 1.0


def test_grpo_and_policy_slots_have_their_own_parameters(tmp_path):
    data = base()
    data["agents"]["analyst"] = {"model": "milli/mdl_analyst"}
    data["agents"]["sizing"] = {}  # no model yet: its first round creates one
    data["optimize"]["slots"]["analyst"] = {
        "algo": "grpo",
        "reward": [{"fn": "outcome_match", "horizon": "4h"}],
        "params": {"num_generations": 4},
    }
    data["optimize"]["slots"]["sizing"] = {"algo": "ppo", "reward": [{"fn": "pnl_net"}, {"fn": "turnover_penalty"}]}
    cfg = load_config(save(tmp_path, data))
    grpo, ppo = cfg.optimize.slots["analyst"], cfg.optimize.slots["sizing"]
    assert (grpo.params.num_generations, grpo.params.prompts_per_step, grpo.params.max_completion_length) == (4, 8, 64)
    assert (ppo.params.learning_rate, ppo.params.total_timesteps, ppo.params.net_arch) == (3e-4, 100_000, [64, 64])


def test_a_policy_slot_is_rewarded_only_by_what_can_be_given_step_by_step(tmp_path):
    data = base()
    data["agents"]["sizing"] = {}
    data["optimize"]["slots"]["sizing"] = {"algo": "sac", "reward": [{"fn": "pnl_net"}, {"fn": "risk_adjusted"}]}
    problems = refused(tmp_path, data)
    assert "a policy slot is rewarded step by step" in problems["optimize.slots.sizing.reward.1.fn"], problems


def test_every_wrong_setting_of_a_reward_is_reported_together(tmp_path):
    data = put(base(), "optimize.slots.trader.reward", [{"fn": "pnl_net", "horizon": "4h", "band_bps": 5, "move": 0.1}])
    problems = refused(tmp_path, data)
    assert {f"optimize.slots.trader.reward.0.{name}" for name in ("horizon", "band_bps", "move")} <= set(problems)


def test_a_news_reward_s_missing_sources_are_reported_beside_its_other_problems(tmp_path):
    data = put(base(), "optimize.slots.trader.reward", [{"fn": "event_recall", "weight": 0}])
    problems = refused(tmp_path, data)
    assert {"optimize.slots.trader.reward.0.weight", "optimize.slots.trader.reward.0.move"} <= set(problems)
    wrong = put(base(), "optimize.slots.trader.reward", [{"fn": "event_recall", "sources": []}])
    assert "optimize.slots.trader.reward.0.move" not in refused(tmp_path, wrong)  # the sources were given


def test_a_slot_naming_no_agent_still_has_its_rewards_checked(tmp_path):
    data = base()
    data["optimize"]["slots"] = {
        "tradr": {"answers": ["moon", "dust"], "reward": [{"fn": "outcome_match", "horizon": "2d"}]}
    }
    problems = refused(tmp_path, data)
    assert {"optimize.slots.tradr", "optimize.slots.tradr.reward.0.horizon", "optimize.slots.tradr.means"} <= set(
        problems
    )


def test_buy_hold_sell_with_hold_as_keep(tmp_path):
    data = put(base(), "optimize.slots.trader.answers", ["BUY", "HOLD", "SELL", "trim"])
    data = put(data, "optimize.slots.trader.means", {"buy": 1, "sell": 0, "trim": "keep"})
    assert load_config(save(tmp_path, data)).optimize.slots["trader"].means == {"buy": 1.0, "sell": 0.0, "trim": "keep"}


def test_a_reward_may_look_as_far_ahead_as_its_slot(tmp_path):
    data = put(base(), "optimize.slots.trader.reward", [{"fn": "outcome_match", "horizon": "1d"}])
    assert load_config(save(tmp_path, data)).optimize.slots["trader"].reward[0].horizon == "1d"


def test_an_answer_with_its_own_meaning_is_taken(tmp_path):
    data = put(base(), "optimize.slots.trader.answers", ["Buy_more", "hold", "trim"])
    data = put(data, "optimize.slots.trader.means", {"buy_more": 1, "trim": -0.5})
    assert load_config(save(tmp_path, data)).optimize.slots["trader"].means == {"buy_more": 1.0, "trim": -0.5}
    # An answer with no meaning is fine when only invalid answers are rewarded.
    data = put(base(), "optimize.slots.trader.answers", ["moon", "dust"])
    data = put(data, "optimize.slots.trader.reward", [{"fn": "invalid_answer"}])
    assert load_config(save(tmp_path, data)).optimize.slots["trader"].answers == ["moon", "dust"]


def test_a_free_target_needs_no_budget(tmp_path):
    data = put(put(base(), "optimize.budget", DROP), "optimize.target", "local")
    assert load_config(save(tmp_path, data)).optimize.budget is None


def test_own_code_is_found_beside_the_configuration_not_in_the_working_folder(tmp_path, monkeypatch):
    home = tmp_path / "system"
    (home / "my_rl").mkdir(parents=True)
    (home / "my_rl" / "policy.py").write_text("def train(context): ...\n", encoding="utf-8")
    data = base()
    data["agents"]["sizing"] = {}
    data["optimize"]["slots"]["sizing"] = {"algo": "custom", "code": "./my_rl/policy.py", "target": "local"}
    file = save(home, data)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    slot = load_config(file).optimize.slots["sizing"]
    assert (slot.algo, slot.target, slot.params) == ("custom", "local", {})


def test_the_sample_loads(tmp_path):
    written = write_sample(tmp_path)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in written) == ["milli-agents.yaml", "my_rl/policy.py"]
    cfg = load_config(tmp_path / "milli-agents.yaml")
    assert sorted(cfg.agents) == ["sentiment", "sizing", "trader"]
    assert {name: slot.algo for name, slot in cfg.optimize.slots.items()} == {
        "sentiment": "all_answers",
        "trader": "all_answers",
        "sizing": "custom",
    }


def test_durations():
    assert [seconds(d) for d in ("30m", "4h", "7d", "2w")] == [1800, 14400, 604800, 1209600]


# ------------------------------------------------- what is refused, and where

WRONG = [
    ("mood", "bullish", "mood", "unknown setting"),
    ("purpose", DROP, "purpose", "required"),
    ("purpose", "   ", "purpose", ""),
    ("mode", "papr", "mode", "paper"),
    ("mode", "live", "mode", "not built"),
    ("agents", {}, "agents", ""),
    ("agents.trader.run", "milli", "agents.trader.run", "local"),
    ("agents.trader.modle", "x", "agents.trader.modle", "did you mean 'model'"),
    ("agents.trader.model", DROP, "agents.trader.model", "starts from a model"),
    ("agents.news", {}, "agents.news.model", "needs a model"),
    ("optimize.target", "moon", "optimize.target", "milli"),
    ("optimize.rounds.max", 0, "optimize.rounds.max", ""),
    ("optimize.rounds.max", True, "optimize.rounds.max", "not true or false"),
    ("optimize.rounds.max", 1.5, "optimize.rounds.max", "whole number"),
    ("optimize.rounds.then_every", "weekly", "optimize.rounds.then_every", "7d"),
    ("optimize.rounds.then_every", "0d", "optimize.rounds.then_every", "7d"),
    ("optimize.one_slot_per_round", "maybe", "optimize.one_slot_per_round", ""),
    ("optimize.agent_weights", "voting", "optimize.agent_weights", "bandit"),
    ("optimize.budget", DROP, "optimize.budget", "costs money"),
    ("optimize.budget.total_usd", 10, "optimize.budget", "more than total_usd"),
    ("optimize.budget.total_usd", float("inf"), "optimize.budget.total_usd", ""),
    ("optimize.budget.per_round_usd", 0, "optimize.budget.per_round_usd", ""),
    ("optimize.budget.per_round_usd", True, "optimize.budget.per_round_usd", ""),
    ("optimize.slots.trader.algo", "grop", "optimize.slots.trader.algo", "all_answers"),
    ("optimize.slots.trader.answers", DROP, "optimize.slots.trader.algo", "required"),
    ("optimize.slots.trader.answers", ["long"], "optimize.slots.trader.answers", ""),
    ("optimize.slots.trader.answers", ["long", "Long "], "optimize.slots.trader.answers", "twice"),
    ("optimize.slots.trader.answers", ["long", ""], "optimize.slots.trader.answers", "empty"),
    ("optimize.slots.trader.reward", DROP, "optimize.slots.trader.reward", "required"),
    ("optimize.slots.trader.reward", [], "optimize.slots.trader.reward", ""),
    ("optimize.slots.trader.reward", [{"fn": "front_run"}], "optimize.slots.trader.reward.0.fn", "pnl_net"),
    ("optimize.slots.trader.reward", [{"fn": "pnl_net", "weight": 0}], "optimize.slots.trader.reward.0.weight", ""),
    (
        "optimize.slots.trader.reward",
        [{"fn": "pnl_net", "horizon": "soon"}],
        "optimize.slots.trader.reward.0.horizon",
        "",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "pnl_net", "horizon": "4h"}],
        "optimize.slots.trader.reward.0.horizon",
        "is for outcome_match and the news rewards",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "pnl_net", "band_bps": 5}],
        "optimize.slots.trader.reward.0.band_bps",
        "only",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "outcome_match", "band_bps": -1}],
        "optimize.slots.trader.reward.0.band_bps",
        "",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "outcome_match", "sources": ["wire"]}],
        "optimize.slots.trader.reward.0.sources",
        "is for event_recall, false_alarm and lateness only",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "turnover_penalty", "move": 0.1}],
        "optimize.slots.trader.reward.0.move",
        "is for event_recall",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "event_recall"}],
        "optimize.slots.trader.reward.0.move",
        "or sources: say what confirms an event, sources, a move, or both",
    ),
    ("optimize.slots.trader.reward", [{"fn": "lateness", "move": 0}], "optimize.slots.trader.reward.0.move", ""),
    (
        "optimize.slots.trader.reward",
        [{"fn": "false_alarm", "sources": []}],
        "optimize.slots.trader.reward.0.sources",
        "",
    ),
    (
        "optimize.slots.trader.reward",
        [{"fn": "outcome_match", "horizon": "48h"}],
        "optimize.slots.trader.reward.0.horizon",
        "longer than the slot's env horizon, 24h",
    ),
    (
        "optimize.slots.trader.answers",
        ["long", "flat", "moon"],
        "optimize.slots.trader.means",
        "says nothing of 'moon'",
    ),
    ("optimize.slots.trader.means", {"long": 2}, "optimize.slots.trader.means.long", "from -1 to 1, or keep: not a"),
    ("optimize.slots.trader.means", {"long": True}, "optimize.slots.trader.means.long", "not true or false"),
    ("optimize.slots.trader.means", {"long": 10**400}, "optimize.slots.trader.means.long", "or keep"),
    ("optimize.slots.trader.means", {"long": float("nan")}, "optimize.slots.trader.means.long", "or keep"),
    ("optimize.slots.trader.means", {"moon": 1}, "optimize.slots.trader.means.moon", "not one of the slot's answers"),
    ("optimize.slots.trader.means", {"long": 1, "LONG ": 0.5}, "optimize.slots.trader.means.LONG ", "given twice"),
    ("optimize.slots.trader.means", {"long": "maybe"}, "optimize.slots.trader.means.long", "not the text 'maybe'"),
    ("optimize.slots.trader.answers", ["moon", "dust", "long"], "optimize.slots.trader.means", "'moon', 'dust':"),
    ("optimize.slots.trader.answers", ["buy", "sell"], "optimize.slots.trader.means", "nothing of 'buy', 'sell'"),
    (
        "optimize.slots.trader.params",
        {"lora_rank": 8},
        "optimize.slots.trader.params.lora_rank",
        "did you mean 'lora_r'",
    ),
    ("optimize.slots.trader.params", {"learning_rate": "fast"}, "optimize.slots.trader.params.learning_rate", ""),
    ("optimize.slots.trader.params", {"num_generations": 8}, "optimize.slots.trader.params.num_generations", "unknown"),
    ("optimize.slots.trader.env.fees_bps", -1, "optimize.slots.trader.env.fees_bps", ""),
    ("optimize.slots.trader.env.slippage_bps", 10_000, "optimize.slots.trader.env.slippage_bps", "less than 10000"),
    ("optimize.slots.trader.env.step", "0h", "optimize.slots.trader.env.step", ""),
    ("optimize.slots.trader.env.cash", 0, "optimize.slots.trader.env.cash", "greater than 0"),
    ("optimize.slots.trader.env.cash", 1e16, "optimize.slots.trader.env.cash", ""),
    ("optimize.slots.trader.env.bars_shown", 0, "optimize.slots.trader.env.bars_shown", "greater than or equal to 1"),
    ("optimize.slots.trader.env.items_shown", -1, "optimize.slots.trader.env.items_shown", ""),
    ("optimize.slots.trader.env.items_shown", 2.5, "optimize.slots.trader.env.items_shown", ""),
    ("optimize.slots.trader.replay_share", 1, "optimize.slots.trader.replay_share", ""),
    ("optimize.slots.trader.warm_start", "scratch", "optimize.slots.trader.warm_start", "best_so_far"),
    ("optimize.slots.trader.code", "./x.py", "optimize.slots.trader.code", "unknown setting"),
    (
        "optimize.slots.tradr",
        {"answers": ["a", "b"], "reward": [{"fn": "pnl_net"}]},
        "optimize.slots.tradr",
        "no agent",
    ),
    ("optimize.release.by", "key", "optimize.release.by", "owner"),
    ("optimize.release.paper_days", 0, "optimize.release.paper_days", ""),
]


@pytest.mark.parametrize(("path", "value", "field", "says"), WRONG, ids=[f"{w[0]}={w[1]!r}"[:60] for w in WRONG])
def test_a_wrong_configuration_is_refused_with_the_field_named(tmp_path, path, value, field, says):
    problems = refused(tmp_path, put(base(), path, value))
    assert field in problems, problems
    assert says in problems[field], problems[field]


@pytest.mark.parametrize("name", ["Trader One", "1st", "x" * 33, "tr\u00e4der", "a/b"])
def test_an_agent_name_must_be_safe_as_part_of_a_file_name(tmp_path, name):
    data = base()
    data["agents"][name] = {"model": "m"}
    assert "lower-case" in refused(tmp_path, data)[f"agents.{name}"]


@pytest.mark.parametrize("name", ["con", "nul", "com1", "lpt9"])
def test_an_agent_cannot_have_the_name_of_a_windows_device(tmp_path, name):
    data = base()
    data["agents"][name] = {"model": "m"}
    assert "Windows" in refused(tmp_path, data)[f"agents.{name}"]


@pytest.mark.parametrize("target", ["milli", "aws", "azure", "gcp"])
def test_every_target_that_costs_money_needs_a_budget(tmp_path, target):
    data = put(put(base(), "optimize.budget", DROP), "optimize.target", target)
    assert target in refused(tmp_path, data)["optimize.budget"]


@pytest.mark.parametrize("target", ["local", "docker"])
def test_a_target_on_the_users_own_machine_needs_none(tmp_path, target):
    data = put(put(base(), "optimize.budget", DROP), "optimize.target", target)
    assert load_config(save(tmp_path, data)).optimize.budget is None


def test_one_slot_sent_to_a_paid_target_is_enough_to_need_a_budget(tmp_path):
    data = put(put(base(), "optimize.budget", DROP), "optimize.target", "local")
    data = put(data, "optimize.slots.trader.target", "aws")
    assert "'aws'" in refused(tmp_path, data)["optimize.budget"]


def test_grpo_needs_at_least_two_answers_per_state_to_compare(tmp_path):
    data = put(put(base(), "optimize.slots.trader.answers", DROP), "optimize.slots.trader.algo", "grpo")
    data = put(data, "optimize.slots.trader.params", {"num_generations": 1})
    assert "optimize.slots.trader.params.num_generations" in refused(tmp_path, data)


def test_a_policy_slot_takes_no_answers(tmp_path):
    data = put(base(), "optimize.slots.trader.algo", "ppo")
    assert "unknown setting" in refused(tmp_path, data)["optimize.slots.trader.answers"]


def custom(code="./my_rl/policy.py", **slot) -> dict:
    data = base()
    data["agents"]["sizing"] = {}
    data["optimize"]["slots"]["sizing"] = {"algo": "custom", "target": "local", **slot}
    if code is not None:
        data["optimize"]["slots"]["sizing"]["code"] = code
    return data


def test_own_code_must_exist(tmp_path):
    problems = refused(tmp_path, custom())
    assert "not found" in problems["optimize.slots.sizing.code"]


def test_own_code_must_be_named(tmp_path):
    assert "required" in refused(tmp_path, custom(code=None))["optimize.slots.sizing.code"]


def test_own_code_does_not_run_on_milli(tmp_path):
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("", encoding="utf-8")
    data = custom()
    del data["optimize"]["slots"]["sizing"]["target"]  # so it takes the default target, milli
    assert "not on milli" in refused(tmp_path, data)["optimize.slots.sizing.target"]


def test_every_wrong_setting_is_reported_not_only_the_first(tmp_path):
    data = put(put(put(base(), "mode", "papr"), "optimize.rounds.max", 0), "optimize.slots.trader.env.fees_bps", -1)
    assert {"mode", "optimize.rounds.max", "optimize.slots.trader.env.fees_bps"} <= set(refused(tmp_path, data))


# ------------------------------------------------------------- the file itself


def text_refused(tmp_path, text: str | bytes) -> str:
    file = tmp_path / "c.yaml"
    file.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    with pytest.raises(ConfigError) as caught:
        load_config(file)
    return str(caught.value)


def test_an_empty_file_is_refused(tmp_path):
    assert "empty" in text_refused(tmp_path, "# nothing yet\n")


def test_a_file_that_is_not_settings_is_refused(tmp_path):
    assert "settings" in text_refused(tmp_path, "- one\n- two\n")


def test_broken_yaml_names_the_line(tmp_path):
    assert "line 2" in text_refused(tmp_path, "purpose: x\nagents: }\nmode: paper\n")


def test_a_setting_given_twice_is_refused(tmp_path):
    said = text_refused(tmp_path, "purpose: a\nagents:\n  trader: {model: m}\n  trader: {model: n}\n")
    assert "trader" in said and "twice" in said and "line 4" in said


def test_a_file_that_is_not_utf8_is_refused(tmp_path):
    assert "UTF-8" in text_refused(tmp_path, "purpose: caf\xe9\n".encode("latin-1"))


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nowhere.yaml")


def test_a_file_from_a_windows_editor_loads(tmp_path):
    text = yaml.safe_dump(base(), sort_keys=False).replace("\n", "\r\n")
    file = tmp_path / "c.yaml"
    file.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))  # a byte-order mark, as Notepad writes it
    assert load_config(file).agents["trader"].model == "milli/mdl_trader"


def test_a_number_written_without_a_dot_is_read_as_a_number(tmp_path):
    # YAML 1.1 reads `1e-4` as text; a learning rate is commonly written that way.
    text = yaml.safe_dump(base(), sort_keys=False).replace("reward:", "params: {learning_rate: 1e-4}\n      reward:")
    file = tmp_path / "c.yaml"
    file.write_text(text, encoding="utf-8")
    assert load_config(file).optimize.slots["trader"].params.learning_rate == 1e-4


# ------------------------------------------- what the independent review found

START = "purpose: research\nagents:\n  trader: {model: m}\n"
LEARNS = START + "optimize:\n  budget: {per_round_usd: 15, total_usd: 120}\n  slots:\n    trader:\n"


def text_problems(tmp_path, text: str | bytes) -> dict[str, str]:
    file = tmp_path / "c.yaml"
    file.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    with pytest.raises(ConfigError) as caught:
        load_config(file)
    return {p.field: p.message for p in caught.value.problems}


def text_loads(tmp_path, text: str | bytes):
    file = tmp_path / "c.yaml"
    file.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return load_config(file)


@pytest.mark.parametrize(
    ("code", "says"),
    [
        ("/root/policy.py", "root of a disk"),
        ("C:/Users/me/policy.py", "root of a disk"),
        ("C:policy.py", "root of a disk"),
        (".\\my_rl\\policy.py", "between folders"),
        ("../policy.py", "inside"),
        ("my_rl/../../policy.py", "inside"),
    ],
)
def test_own_code_is_named_by_a_path_that_means_the_same_on_every_system(tmp_path, code, says):
    assert says in refused(tmp_path, custom(code=code))["optimize.slots.sizing.code"]


def test_own_code_with_a_name_no_system_can_look_up_is_refused_not_a_crash(tmp_path):
    assert "optimize.slots.sizing.code" in refused(tmp_path, custom(code="./" + "x" * 300 + ".py"))


def test_own_code_under_something_that_is_not_a_folder_is_refused_not_a_crash(tmp_path):
    (tmp_path / "my_rl").write_text("a file, not a folder", encoding="utf-8")
    assert "cannot be looked up" in refused(tmp_path, custom())["optimize.slots.sizing.code"]


def test_own_code_that_is_a_folder_is_refused(tmp_path):
    (tmp_path / "my_rl" / "policy.py").mkdir(parents=True)
    assert "not a file" in refused(tmp_path, custom())["optimize.slots.sizing.code"]


def test_own_code_must_be_named_with_its_exact_capitals(tmp_path):
    # macOS and Windows would find it under either spelling; a Linux job would not.
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("", encoding="utf-8")
    assert "capitals" in refused(tmp_path, custom(code="./My_RL/Policy.py"))["optimize.slots.sizing.code"]


@pytest.mark.parametrize(
    "text",
    [
        "purpose: !!int abc\n",
        'purpose: !!int ""\n',
        'purpose: !!int "-"\n',
        'purpose: !!float ""\n',
        "purpose: !!bool maybe\n",
        "purpose: !!timestamp abc\n",
        "purpose: x\nbig: " + "9" * 5000 + "\n",
        "purpose: " + "[" * 3000 + "\n",
        "purpose: a\n---\npurpose: b\n",
    ],
    ids=[
        "int",
        "int-empty",
        "int-sign",
        "float-empty",
        "bool",
        "timestamp",
        "5000-digits",
        "3000-brackets",
        "two-documents",
    ],
)
def test_text_the_yaml_reader_cannot_build_is_refused_not_a_crash(tmp_path, text):
    assert "not valid YAML" in text_refused(tmp_path, text)


def test_a_setting_that_contains_itself_is_refused(tmp_path):
    assert "itself" in text_problems(tmp_path, "purpose: x\nagents: &a {t: *a}\n")["agents.t"]


def test_words_that_yaml_once_read_as_true_and_false_are_text(tmp_path):
    cfg = text_loads(
        tmp_path,
        "purpose: 2026-02-30\nagents:\n  on: {model: m}\n  no: {model: m}\noptimize:\n  target: local\n"
        "  slots:\n    on: {answers: [yes, no, off], means: {off: 0}, reward: [{fn: pnl_net}]}\n",
    )
    assert cfg.purpose == "2026-02-30"  # and what looks like a date is text
    assert sorted(cfg.agents) == ["no", "on"]
    assert cfg.optimize.slots["on"].answers == ["yes", "no", "off"] and cfg.optimize.slots["on"].means == {"off": 0}


def test_a_leading_zero_is_not_octal(tmp_path):
    cfg = text_loads(
        tmp_path,
        LEARNS.replace("15", "08").replace("120", "0120")
        + "      answers: [long, short]\n      reward: [{fn: pnl_net}]\n",
    )
    assert (cfg.optimize.budget.per_round_usd, cfg.optimize.budget.total_usd) == (8.0, 120.0)


def test_a_colon_does_not_make_a_number(tmp_path):
    text = (
        LEARNS.replace("per_round_usd: 15", "per_round_usd: 1:00")
        + "      answers: [a, b]\n      reward: [{fn: pnl_net}]\n"
    )
    assert text_problems(tmp_path, text)["optimize.budget.per_round_usd"] == "must be a number, not the text '1:00'"


@pytest.mark.parametrize(
    ("written", "value"),
    [("1e6", 1_000_000), ("1E6", 1_000_000), ("2e+2", 200), ("1_000_000", 1_000_000), ("2.5e2", 250)],
)
def test_a_whole_number_may_be_written_with_an_exponent_or_underscores(tmp_path, written, value):
    text = LEARNS + f"      algo: ppo\n      reward: [{{fn: pnl_net}}]\n      params: {{total_timesteps: {written}}}\n"
    assert text_loads(tmp_path, text).optimize.slots["trader"].params.total_timesteps == value


def test_answers_that_are_numbers_must_be_quoted(tmp_path):
    text = LEARNS + "      answers: [-1, 0, 1]\n      reward: [{fn: pnl_net}]\n"
    assert "quotes" in text_problems(tmp_path, text)["optimize.slots.trader.answers.0"]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (START + "1: x\n", "1"),
        ("purpose: x\nagents:\n  true: {model: m}\n", "agents.true"),
        ("purpose: x\nagents:\n  ~: {model: m}\n", "agents.~"),
    ],
)
def test_a_name_that_is_not_text_is_refused_as_it_was_written(tmp_path, text, field):
    assert "quotes" in text_problems(tmp_path, text)[field]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("purpose: x\nagents:\n  sizing:\n", "agents.sizing"),
        ("purpose: x\nagents:\n  trader: milli/mdl_trader\n", "agents.trader"),
        (START + "optimize:\n  budget: 120\n", "optimize.budget"),
        (LEARNS + "      answers: [a, b]\n      reward: [pnl_net]\n", "optimize.slots.trader.reward.0"),
        (START + "optimize:\n  target: local\n  slots:\n    trader:\n", "optimize.slots.trader"),
    ],
    ids=["agent-empty", "agent-text", "budget-number", "reward-name", "slot-empty"],
)
def test_a_value_where_settings_belong_says_so(tmp_path, text, field):
    assert "name: value" in text_problems(tmp_path, text)[field]


def test_no_agents_says_one_is_needed(tmp_path):
    assert text_problems(tmp_path, "purpose: x\nagents: {}\n")["agents"] == "needs at least 1 of them, and has 0"


def test_a_list_used_as_a_name_is_refused(tmp_path):
    assert "name must be text" in text_problems(tmp_path, "purpose: x\nagents:\n  [a, b]: {model: m}\n")["agents"]


def test_a_merge_supplies_what_is_not_set_and_what_is_set_again_wins(tmp_path):
    text = "purpose: x\nagents:\n  trader: &t {model: m}\n  news: {<<: *t}\n  desk: {<<: *t, model: n}\n"
    agents = text_loads(tmp_path, text).agents
    assert (agents["news"].model, agents["desk"].model) == ("m", "n")


def test_what_is_merged_in_is_looked_over_too(tmp_path):
    said = text_problems(tmp_path, "purpose: x\nagents:\n  news:\n    <<: {model: a, model: b}\n")
    assert "twice" in said["agents.news.model"]


def test_a_setting_given_twice_is_named_with_its_whole_path(tmp_path):
    said = text_problems(tmp_path, "purpose: a\nagents:\n  a:\n    model: m\n    model: n\n")
    assert "line 5" in said["agents.a.model"]


@pytest.mark.parametrize(
    "raw",
    [
        START.encode("utf-16"),
        codecs.BOM_UTF16_LE + START.encode("utf-16-le"),
        codecs.BOM_UTF16_BE + START.encode("utf-16-be"),
    ],
    ids=["as-this-machine-writes-it", "little-endian", "big-endian"],
)
def test_a_file_saved_as_utf16_loads(tmp_path, raw):
    # What Windows PowerShell writes with `>`, and Notepad as "Unicode".
    assert text_loads(tmp_path, raw).agents["trader"].model == "m"


def test_a_character_text_cannot_hold_is_refused_with_its_position(tmp_path):
    assert "position 10" in text_refused(tmp_path, "purpose: a\x00b\nagents: {t: {model: m}}\n")


def test_a_folder_given_as_the_file_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="cannot be read"):
        load_config(tmp_path)


def test_a_slot_that_writes_text_starts_from_a_model_too(tmp_path):
    data = base()
    data["agents"]["analyst"] = {}
    data["optimize"]["slots"]["analyst"] = {"algo": "grpo", "reward": [{"fn": "outcome_match"}]}
    assert "starts from a model" in refused(tmp_path, data)["agents.analyst.model"]


def test_own_code_may_name_rewards_and_they_are_checked(tmp_path):
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("", encoding="utf-8")
    cfg = load_config(save(tmp_path, custom(reward=[{"fn": "pnl_net", "weight": 2}])))
    assert cfg.optimize.slots["sizing"].reward[0].weight == 2.0
    assert "optimize.slots.sizing.reward.0.fn" in refused(tmp_path, custom(reward=[{"fn": "front_run"}]))


def test_a_slot_naming_no_agent_does_not_hide_the_missing_budget(tmp_path):
    data = put(base(), "optimize.budget", DROP)
    data["optimize"]["slots"] = {"tradr": {"answers": ["a", "b"], "reward": [{"fn": "pnl_net"}]}}
    assert {"optimize.slots.tradr", "optimize.budget"} <= set(refused(tmp_path, data))


def test_text_that_looks_like_something_else_survives_being_written_out(tmp_path):
    answers = ["yes", "no", "1e6", "0120", "true", "null", "~", "1:00", "2026-02-30", "", " x", "long"]
    answers.remove("")  # an empty answer is refused; the rest are legal and awkward
    data = put(put(base(), "optimize.slots.trader.answers", answers), "purpose", "007")
    data = put(data, "optimize.slots.trader.means", {a.strip(): 0.5 for a in answers if a not in ("yes", "no", "long")})
    file = tmp_path / "c.yaml"
    file.write_text(dump_yaml(data, ascii_only=False), encoding="utf-8")
    first = load_config(file)
    assert first.purpose == "007"
    assert first.optimize.slots["trader"].answers == [a.strip() for a in answers]
    assert sorted(first.optimize.slots["trader"].means) == sorted(a.strip() for a in answers[2:-1])
    file.write_text(dump_yaml(first.to_dict(), ascii_only=True), encoding="utf-8")
    assert load_config(file) == first


def test_a_name_with_nothing_after_it_holds_nothing(tmp_path):
    assert text_loads(tmp_path, START + "optimize:\n").optimize is None


PIECES = [
    *"0179eExob_.-+: ~#'\"\\\n\t&*!%@`[]{},|>?=a",
    *("yes", "no", "on", "off", "true", "False", "null", "inf", "nan", "<<", "---"),
    *("\u00e9", "\u4ea4", "\U0001f600", "\u2028", "\ufeff", "\x85"),
]


LINE_MARKS = ("\x85", "\u2028")  # PyYAML writes these as they are and reads them back as something else


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize("line_marks", [True, False])
def test_any_text_survives_being_written_out_and_read_back(tmp_path, ascii_only, line_marks):
    """Own code's parameters are passed on as they are, so they carry any text there is."""
    rng = random.Random(20261210)
    pieces = [piece for piece in PIECES if line_marks or piece not in LINE_MARKS]
    texts = sorted({"".join(rng.choice(pieces) for _ in range(rng.randint(1, 6))) for _ in range(3000)})
    params = {"values": texts, "names": {text: index for index, text in enumerate(texts)}}
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text("", encoding="utf-8")
    written = dump_yaml(custom(params=params), ascii_only=ascii_only)
    # As they are only where that is safe: with a line mark in the text it falls back to escapes.
    assert written.isascii() == (ascii_only or line_marks)
    file = tmp_path / "c.yaml"
    file.write_bytes(written.encode("utf-8"))
    assert load_config(file).optimize.slots["sizing"].params == params


# ------------------------------------------------ what the second review found

OWN = (
    "purpose: research\nagents:\n  sizing: {}\noptimize:\n  target: local\n  slots:\n    sizing:\n"
    "      algo: custom\n      code: ./my_rl/policy.py\n"
)


def own_params(tmp_path, params: str) -> str:
    """A configuration whose own code is there, with these parameters."""
    (tmp_path / "my_rl").mkdir(exist_ok=True)
    (tmp_path / "my_rl" / "policy.py").write_text("", encoding="utf-8")
    return OWN + f"      params: {params}\n"


def test_a_whole_number_stays_whole_and_exact_whatever_its_zeros(tmp_path):
    text = own_params(tmp_path, "{seed: 0123, big: 09007199254740993, minus: -007, eight: 08}")
    params = text_loads(tmp_path, text).optimize.slots["sizing"].params
    assert params == {"seed": 123, "big": 9007199254740993, "minus": -7, "eight": 8}
    assert all(type(value) is int for value in params.values())


@pytest.mark.parametrize(
    ("params", "field", "says"),
    [
        ("{blob: !!binary /w==}", "optimize.slots.sizing.params.blob", "not bytes"),
        ("{when: !!timestamp 2026-01-01}", "optimize.slots.sizing.params.when", "not date"),
        ("{max_grad_norm: .inf}", "optimize.slots.sizing.params.max_grad_norm", "finite"),
        ("{layers: [64, {dropout: .nan}]}", "optimize.slots.sizing.params.layers.1.dropout", "finite"),
        ("{class_weight: {0: 1.0, 1: 5.0}}", "optimize.slots.sizing.params.class_weight.0", "quotes"),
    ],
    ids=["bytes", "date", "infinity", "not-a-number", "number-as-name"],
)
def test_own_code_parameters_are_plain_data_so_that_show_can_print_them(tmp_path, params, field, says):
    assert says in text_problems(tmp_path, own_params(tmp_path, params))[field]


def test_own_code_parameters_nested_very_deep_are_refused(tmp_path):
    said = text_problems(tmp_path, own_params(tmp_path, "{a: " * 40 + "1" + "}" * 40))
    ((field, message),) = said.items()
    assert field.startswith("optimize.slots.sizing.params.a.a.a") and "deep" in message


def test_own_code_parameters_with_number_names_in_quotes_load(tmp_path):
    text = own_params(tmp_path, '{class_weight: {"0": 1.0, "1": 5.0}}')
    assert text_loads(tmp_path, text).optimize.slots["sizing"].params == {"class_weight": {"0": 1.0, "1": 5.0}}


def test_settings_given_in_code_follow_the_same_rule_for_names():
    with pytest.raises(ConfigError) as caught:
        parse_config(custom(params={"class_weight": {0: 1.0}}))
    said = {p.field: p.message for p in caught.value.problems}
    assert "must be text" in said["optimize.slots.sizing.params.class_weight"]


def test_own_code_named_with_other_code_points_for_the_same_letters_is_refused(tmp_path):
    # macOS opens a file under either form of an accented letter. Linux and Windows do not.
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "poli\u0301cy.py").write_text("", encoding="utf-8")  # i, then a combining accent
    said = refused(tmp_path, custom(code="./my_rl/pol\u00edcy.py"))  # the one accented letter
    assert "code points" in said["optimize.slots.sizing.code"]


def test_a_number_too_large_to_hold_says_so(tmp_path):
    slot = "      answers: [a, b]\n      reward: [{fn: pnl_net}]\n"
    text = LEARNS.replace("total_usd: 120", "total_usd: " + "9" * 400) + slot
    assert "too large" in text_problems(tmp_path, text)["optimize.budget.total_usd"]
    text = LEARNS.replace("optimize:\n", "optimize:\n  rounds: {max: 1e30}\n") + slot
    assert "too large" in text_problems(tmp_path, text)["optimize.rounds.max"]
