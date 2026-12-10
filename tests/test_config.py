"""The configuration: what loads, what each default is, and what is refused with its field named."""

from __future__ import annotations

import copy

import pytest
import yaml

from milli_agents.cli import write_sample
from milli_agents.config import ConfigError, load_config, seconds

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
    }
    assert (slot.env.fees_bps, slot.env.slippage_bps, slot.env.horizon) == (5.0, 2.0, "24h")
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
    data["optimize"]["slots"]["sizing"] = {"algo": "ppo", "reward": [{"fn": "risk_adjusted"}]}
    cfg = load_config(save(tmp_path, data))
    grpo, ppo = cfg.optimize.slots["analyst"], cfg.optimize.slots["sizing"]
    assert (grpo.params.num_generations, grpo.params.prompts_per_step, grpo.params.max_completion_length) == (4, 8, 64)
    assert (ppo.params.learning_rate, ppo.params.total_timesteps, ppo.params.net_arch) == (3e-4, 100_000, [64, 64])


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
        "optimize.slots.trader.params",
        {"lora_rank": 8},
        "optimize.slots.trader.params.lora_rank",
        "did you mean 'lora_r'",
    ),
    ("optimize.slots.trader.params", {"learning_rate": "fast"}, "optimize.slots.trader.params.learning_rate", ""),
    ("optimize.slots.trader.params", {"num_generations": 8}, "optimize.slots.trader.params.num_generations", "unknown"),
    ("optimize.slots.trader.env.fees_bps", -1, "optimize.slots.trader.env.fees_bps", ""),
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


def test_every_problem_is_reported_not_only_the_first(tmp_path):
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
