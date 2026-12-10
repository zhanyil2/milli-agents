"""The configuration of a milli-agents system: its schema, its defaults and its loader.

`load_config(path)` is the way in. It reads one YAML file and returns a `Config`,
or raises `ConfigError`, which lists every problem with the setting it is about.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

Target = Literal["milli", "local", "docker", "aws", "azure", "gcp"]
PAID_TARGETS = frozenset({"milli", "aws", "azure", "gcp"})  # a job there costs money
ALGOS = ("all_answers", "grpo", "ppo", "sac", "custom")
STARTS_FROM_A_MODEL = frozenset({"all_answers", "grpo"})  # they train an adapter on a language model
RewardName = Literal[
    "pnl_net",
    "drawdown_penalty",
    "turnover_penalty",
    "risk_adjusted",
    "outcome_match",
    "event_recall",
    "false_alarm",
    "lateness",
    "invalid_answer",
]

# An agent's name becomes part of file names later, so it must be one on every system.
_WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
_UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
_DURATION = re.compile(r"([1-9][0-9]*)([mhdw])")


def seconds(duration: str) -> int:
    """`30m`, `4h`, `7d` or `2w` as seconds."""
    match = _DURATION.fullmatch(duration)
    if not match:
        raise ValueError("must be a whole number and a unit, like 30m, 4h, 7d or 2w")
    return int(match[1]) * _UNIT_SECONDS[match[2]]


def _duration(value: str) -> str:
    seconds(value)
    return value


def _not_bool(value):
    # YAML reads yes, no, on and off as true and false; none of them is a number.
    if isinstance(value, bool):
        raise ValueError("must be a number, not true or false")
    return value


def _agent_name(value: str) -> str:
    if value in _WINDOWS_DEVICES:
        raise ValueError("is a device name on Windows: choose another name")
    return value


Duration = Annotated[str, AfterValidator(_duration)]
Number = Annotated[float, BeforeValidator(_not_bool)]
Whole = Annotated[int, BeforeValidator(_not_bool)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AgentName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$"), AfterValidator(_agent_name)]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Agent(_Settings):
    model: Text | None = None  # where its weights come from; none: its first round creates them
    run: Literal["local"] = "local"  # a Milli endpoint is not an option yet


class Reward(_Settings):
    fn: RewardName
    weight: Number = Field(1.0, gt=0)
    horizon: Duration | None = None


class Env(_Settings):
    fees_bps: Number = Field(5.0, ge=0)
    slippage_bps: Number = Field(2.0, ge=0)
    horizon: Duration = "24h"


class _LlmParams(_Settings):
    lora_r: Whole = Field(16, ge=1)
    lora_alpha: Whole = Field(32, ge=1)
    learning_rate: Number = Field(1e-4, gt=0)
    steps: Whole = Field(200, ge=1)


class AllAnswersParams(_LlmParams):
    states_per_step: Whole = Field(64, ge=1)


class GrpoParams(_LlmParams):
    prompts_per_step: Whole = Field(8, ge=1)
    num_generations: Whole = Field(8, ge=2)
    max_completion_length: Whole = Field(64, ge=1)


class PolicyParams(_Settings):
    learning_rate: Number = Field(3e-4, gt=0)
    total_timesteps: Whole = Field(100_000, ge=1)
    net_arch: list[Annotated[Whole, Field(ge=1)]] = Field(default_factory=lambda: [64, 64], min_length=1)


class _Slot(_Settings):
    target: Target | None = None  # none: the target of `optimize`
    env: Env = Field(default_factory=Env)
    warm_start: Literal["best_so_far"] = "best_so_far"
    replay_share: Number = Field(0.3, ge=0, lt=1)


class _BuiltIn(_Slot):
    reward: list[Reward] = Field(min_length=1)


class AllAnswers(_BuiltIn):
    """A language model whose answer is one of a few fixed choices."""

    algo: Literal["all_answers"]
    answers: list[str] = Field(min_length=2)
    params: AllAnswersParams = Field(default_factory=AllAnswersParams)

    @field_validator("answers")
    @classmethod
    def _distinct(cls, answers: list[str]) -> list[str]:
        answers = [a.strip() for a in answers]
        if not all(answers):
            raise ValueError("an answer is empty")
        seen: set[str] = set()
        for answer in answers:
            if answer.lower() in seen:
                raise ValueError(f"{answer!r} is listed twice (answers are compared without case)")
            seen.add(answer.lower())
        return answers


class Grpo(_BuiltIn):
    """A language model that writes text."""

    algo: Literal["grpo"]
    params: GrpoParams = Field(default_factory=GrpoParams)


class Ppo(_BuiltIn):
    algo: Literal["ppo"]
    params: PolicyParams = Field(default_factory=PolicyParams)


class Sac(_BuiltIn):
    algo: Literal["sac"]
    params: PolicyParams = Field(default_factory=PolicyParams)


class Custom(_Slot):
    """The user's own RL code. Its parameters are passed on as they are."""

    algo: Literal["custom"]
    code: Text
    reward: list[Reward] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


Slot = Annotated[AllAnswers | Grpo | Ppo | Sac | Custom, Field(discriminator="algo")]


class Rounds(_Settings):
    max: Whole = Field(12, ge=1)
    history: Literal["walk_forward"] = "walk_forward"
    then_every: Duration = "7d"
    stop_after_no_gain: Whole = Field(2, ge=1)


class Budget(_Settings):
    per_round_usd: Number = Field(gt=0)
    total_usd: Number = Field(gt=0)

    @model_validator(mode="after")
    def _fits(self) -> Budget:
        if self.per_round_usd > self.total_usd:
            raise ValueError("per_round_usd is more than total_usd")
        return self


class Release(_Settings):
    paper_days: Whole = Field(14, ge=1)
    by: Literal["owner"] = "owner"


class Optimize(_Settings):
    target: Target = "milli"
    rounds: Rounds = Field(default_factory=Rounds)
    budget: Budget | None = None
    one_slot_per_round: bool = True
    agent_weights: Literal["bandit", "off"] = "bandit"
    slots: dict[str, Slot] = Field(default_factory=dict)
    release: Release = Field(default_factory=Release)

    @model_validator(mode="before")
    @classmethod
    def _answers_mean_all_answers(cls, data):
        """A slot that lists its answers and names no algorithm gets the default for such a slot."""
        if isinstance(data, dict) and isinstance(data.get("slots"), dict):
            slots = {
                name: {"algo": "all_answers", **slot}
                if isinstance(slot, dict) and "answers" in slot and "algo" not in slot
                else slot
                for name, slot in data["slots"].items()
            }
            data = {**data, "slots": slots}
        return data


class Config(_Settings):
    purpose: Text  # read against Milli's use limits when a round is sent there
    mode: Literal["backtest", "paper"] = "backtest"
    agents: dict[AgentName, Agent] = Field(min_length=1)
    optimize: Optimize | None = None

    def target_of(self, slot_name: str) -> str:
        """Where one slot is trained."""
        assert self.optimize is not None
        return self.optimize.slots[slot_name].target or self.optimize.target

    def to_dict(self) -> dict:
        """Every setting with its default filled in, in the form a file is written in."""
        data = self.model_dump(mode="json", exclude_none=True)
        first = ("algo", "answers", "code", "target", "reward")
        for name, slot in (data.get("optimize") or {}).get("slots", {}).items():
            ordered = {k: slot[k] for k in first if k in slot}
            data["optimize"]["slots"][name] = {**ordered, **{k: v for k, v in slot.items() if k not in ordered}}
        return data


@dataclass(frozen=True)
class Problem:
    field: str  # dotted, as in the file; "" for a problem with the file as a whole
    message: str


class ConfigError(Exception):
    """A configuration that is refused. `problems` has every reason, not only the first."""

    def __init__(self, source: Path | None, problems: list[Problem]):
        self.source = source
        self.problems = problems
        name = str(source) if source is not None else "The configuration"
        count = f"{len(problems)} problem{'' if len(problems) == 1 else 's'}"
        lines = [f"{p.field}: {p.message}" if p.field else p.message for p in problems]
        super().__init__("\n".join([f"{name} is not valid ({count}):", *(f"  {line}" for line in lines)]))


# ------------------------------------------------------------------ the loader


class _SetTwice(Exception):
    def __init__(self, key: str, line: int):
        self.key, self.line = key, line


class _Loader(yaml.SafeLoader):
    """Safe loading, and a name given twice in one place is an error (YAML would keep the last)."""


def _mapping(loader: _Loader, node: yaml.MappingNode, deep: bool = False):
    seen: set[str] = set()
    for key, _ in node.value:
        if isinstance(key, yaml.ScalarNode) and key.tag != "tag:yaml.org,2002:merge":
            if key.value in seen:
                raise _SetTwice(key.value, key.start_mark.line + 1)
            seen.add(key.value)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_config(path: str | Path) -> Config:
    """Read and check one configuration file."""
    path = Path(path)

    def refuse(message: str, field: str = "") -> ConfigError:
        return ConfigError(path, [Problem(field, message)])

    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise refuse("the file was not found") from None
    except OSError as error:
        raise refuse(f"the file cannot be read ({error.strerror or type(error).__name__})") from None
    try:
        text = raw.decode("utf-8")  # a byte-order mark, which Windows editors write, is skipped by the YAML reader
    except UnicodeDecodeError:
        raise refuse("the file is not UTF-8 text: save it as UTF-8") from None
    try:
        data = yaml.load(text, Loader=_Loader)  # noqa: S506 - _Loader is a SafeLoader
    except _SetTwice as twice:
        raise refuse(f"is set twice (the second time on line {twice.line})", twice.key) from None
    except yaml.YAMLError as error:
        raise refuse(_yaml_message(error)) from None
    if data is None:
        raise refuse("the file is empty")
    if not isinstance(data, dict):
        raise refuse(f"the file must hold settings (name: value), not a {type(data).__name__}")
    return parse_config(data, folder=path.parent, source=path)


def _yaml_message(error: yaml.YAMLError) -> str:
    mark, context = getattr(error, "problem_mark", None), getattr(error, "context_mark", None)
    said = getattr(error, "problem", None) or "it cannot be read"
    where = f"line {mark.line + 1}: " if mark is not None else ""
    began = f" (in what starts on line {context.line + 1})" if context is not None and context is not mark else ""
    return f"the file is not valid YAML: {where}{said}{began}"


def parse_config(data: dict, folder: Path | None = None, source: Path | None = None) -> Config:
    """Check settings already read. `folder` is what relative paths in them start from;
    without it, files they name are not looked for."""
    try:
        config = Config.model_validate(data)
    except ValidationError as error:
        raise ConfigError(source, [_problem(e) for e in error.errors()]) from None
    problems = _across_settings(config, folder)
    if problems:
        raise ConfigError(source, problems)
    return config


def _across_settings(config: Config, folder: Path | None) -> list[Problem]:
    """What only shows when two settings are read together."""
    problems: list[Problem] = []
    optimize = config.optimize
    slots = optimize.slots if optimize else {}
    for name, slot in slots.items():
        where = f"optimize.slots.{name}"
        if name not in config.agents:
            problems.append(Problem(where, f"no agent of this name (agents: {', '.join(config.agents)})"))
            continue
        if slot.algo in STARTS_FROM_A_MODEL and config.agents[name].model is None:
            problems.append(
                Problem(f"agents.{name}.model", f"is required: a slot trained by {slot.algo} starts from a model")
            )
        if slot.algo == "custom":
            if config.target_of(name) == "milli":
                problems.append(
                    Problem(f"{where}.target", "own code runs on local, docker, aws, azure or gcp, not on milli")
                )
            if folder is not None and not (folder / slot.code).is_file():
                problems.append(Problem(f"{where}.code", f"file not found: {folder / slot.code}"))
    for name, agent in config.agents.items():
        if agent.model is None and name not in slots:
            problems.append(
                Problem(f"agents.{name}.model", "is required: nothing trains this agent, so it needs a model to run")
            )
    paid = sorted({config.target_of(name) for name in slots if name in config.agents} & PAID_TARGETS)
    if paid and optimize.budget is None:
        problems.append(
            Problem(
                "optimize.budget", f"is required: target {paid[0]!r} costs money, so set per_round_usd and total_usd"
            )
        )
    return problems


# ------------------------------------------------- wording of a refused setting

_SLOT_MODELS = {"all_answers": AllAnswers, "grpo": Grpo, "ppo": Ppo, "sac": Sac, "custom": Custom}
_PARAM_MODELS = {"all_answers": AllAnswersParams, "grpo": GrpoParams, "ppo": PolicyParams, "sac": PolicyParams}
_SECTIONS = {
    (): Config,
    ("optimize",): Optimize,
    ("optimize", "rounds"): Rounds,
    ("optimize", "budget"): Budget,
    ("optimize", "release"): Release,
}


def _settings_at(parent: tuple) -> list[str]:
    """The settings that exist where an unknown one was written, for a suggestion."""
    model = _SECTIONS.get(parent)
    if model is None and len(parent) == 2 and parent[0] == "agents":
        model = Agent
    if model is None and len(parent) >= 4 and parent[:2] == ("optimize", "slots"):
        algo, rest = parent[3], parent[4:]
        if rest == ():
            model = _SLOT_MODELS.get(algo)
        elif rest == ("params",):
            model = _PARAM_MODELS.get(algo)
        elif rest == ("env",):
            model = Env
        elif len(rest) == 2 and rest[0] == "reward":
            model = Reward
    return list(model.model_fields) if model else []


def _problem(error: dict) -> Problem:
    loc = tuple(part for part in error["loc"] if part != "[key]")
    kind, ctx, given = error["type"], error.get("ctx") or {}, error.get("input")
    # Inside a slot the location carries the slot's algorithm after its name; a file has no such level.
    in_slot = len(loc) > 3 and loc[:2] == ("optimize", "slots") and loc[3] in ALGOS
    parts = [str(part) for part in (loc[:3] + loc[4:] if in_slot else loc)]

    if kind == "union_tag_not_found":
        parts.append("algo")
        message = "is required: all_answers (or list the answers), grpo, ppo, sac or custom"
    elif kind == "union_tag_invalid":
        parts.append("algo")
        message = f"must be one of {', '.join(ALGOS)}, not {ctx.get('tag')!r}"
    elif kind == "missing":
        message = "is required"
    elif kind == "extra_forbidden":
        close = difflib.get_close_matches(str(loc[-1]), _settings_at(loc[:-1]), n=1)
        message = "unknown setting" + (f": did you mean {close[0]!r}?" if close else "")
    elif kind == "literal_error" and loc == ("mode",) and given == "live":
        message = "live trading is not built yet: use backtest or paper"
    elif kind == "literal_error":
        message = f"must be {ctx.get('expected')}, not {given!r}"
    elif kind == "string_pattern_mismatch" and loc[:1] == ("agents",):
        message = "an agent's name is lower-case letters, digits and _, starts with a letter, at most 32 long"
    else:
        message = error["msg"].removeprefix("Value error, ").replace("Input should be", "must be")
        message = message[:1].lower() + message[1:]
    return Problem(".".join(parts), message)
