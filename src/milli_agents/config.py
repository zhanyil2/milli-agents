"""The configuration of a milli-agents system: its schema, its defaults and its loader.

`load_config(path)` is the way in. It reads one YAML file and returns a `Config`,
or raises `ConfigError`, which names the setting each problem is about. It works in
three steps and reports everything a step finds: how the file is written, then each
setting on its own, then the rules that hold across settings.
"""

from __future__ import annotations

import codecs
import difflib
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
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
AGENT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
AGENT_NAME_RULE = "an agent's name is lower-case letters, digits and _, starts with a letter, at most 32 long"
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


class _At(ValueError):
    """A problem with something inside a setting. `path` leads to it from that setting."""

    def __init__(self, path: tuple[str, ...], message: str):
        super().__init__(message)
        self.path, self.message = path, message


_DEEPEST = 32  # levels of lists and settings inside own code's parameters


def _plain(value: Any, path: tuple[str, ...] = ()) -> None:
    """Raise unless `value` is data that a file, JSON and `show` all carry unchanged."""
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _At(path, "must be a finite number")
        return
    if len(path) >= _DEEPEST:
        raise _At(path, f"is nested more than {_DEEPEST} deep")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _plain(item, (*path, str(index)))
    elif isinstance(value, dict):
        for name, item in value.items():
            if not isinstance(name, str):
                raise _At(path, f"the name {name!r} in it must be text")
            _plain(item, (*path, name))
    else:
        raise _At(path, f"must be text, a number, true or false, a list or settings, not {type(value).__name__}")


Duration = Annotated[str, AfterValidator(_duration)]
Number = Annotated[float, BeforeValidator(_not_bool)]
Whole = Annotated[int, BeforeValidator(_not_bool)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AgentName = Annotated[str, StringConstraints(pattern=f"^{AGENT_NAME.pattern}$"), AfterValidator(_agent_name)]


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
    """The user's own RL code. Its parameters are passed on as they are: plain data, with text for names."""

    algo: Literal["custom"]
    code: Text
    reward: list[Reward] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("code")
    @classmethod
    def _one_spelling_for_every_system(cls, code: str) -> str:
        """The code travels with the configuration to wherever a round runs, so it is named
        from the configuration's folder, in a form that is the same file on all three systems."""
        if "\\" in code:
            raise ValueError("write / between folders, not \\: that is the same path on every system")
        if PurePosixPath(code).is_absolute() or PureWindowsPath(code).is_absolute() or PureWindowsPath(code).drive:
            raise ValueError("must be a path from the configuration's folder, not from the root of a disk")
        if ".." in PurePosixPath(code).parts:
            raise ValueError("must stay inside the configuration's folder: no ..")
        return code

    @field_validator("params")
    @classmethod
    def _plain_data(cls, params: dict[str, Any]) -> dict[str, Any]:
        _plain(params)
        return params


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
    """A configuration that is refused. `problems` has everything the step that refused it found."""

    def __init__(self, source: Path | None, problems: list[Problem]):
        self.source = source
        self.problems = problems
        name = str(source) if source is not None else "The configuration"
        count = f"{len(problems)} problem{'' if len(problems) == 1 else 's'}"
        lines = [f"{p.field}: {p.message}" if p.field else p.message for p in problems]
        super().__init__("\n".join([f"{name} is not valid ({count}):", *(f"  {line}" for line in lines)]))


# ------------------------------------------------------------------ the loader
#
# The YAML this reader takes differs from PyYAML's default in three ways. Each default
# turned a line a user might well write into another value, without a word:
#   - only true and false are true and false: yes, no, on and off are text
#   - a number is decimal: 0120 is 120 and not octal 80, and 1:00 is text and not 60
#   - nothing is read as a date

_STR, _MERGE = "tag:yaml.org,2002:str", "tag:yaml.org,2002:merge"
_STARTS_A_NUMBER = list("-+0123456789.")
_NUMBERS = (
    ("tag:yaml.org,2002:int", re.compile(r"^[-+]?[0-9][0-9_]*$")),
    (
        "tag:yaml.org,2002:float",
        re.compile(
            r"^(?:[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)?"
            r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
        ),
    ),
)


class _Loader(yaml.SafeLoader):
    yaml_implicit_resolvers = {}  # none of SafeLoader's: only the ones added below


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_Loader.add_implicit_resolver("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|Null|NULL|)$"), ["~", "n", "N", ""])
_Loader.add_implicit_resolver(_MERGE, re.compile(r"^<<$"), ["<"])
for _tag, _form in _NUMBERS:
    _Loader.add_implicit_resolver(_tag, _form, _STARTS_A_NUMBER)


def _whole(loader: _Loader, node: yaml.ScalarNode) -> int:
    """Decimal whatever its zeros. PyYAML's own reads a leading 0 as octal."""
    return int(loader.construct_scalar(node).replace("_", ""))


_Loader.add_constructor("tag:yaml.org,2002:int", _whole)


class _Dumper(yaml.SafeDumper):
    """Puts quotes round text that this reader, or a standard one, would take for something else."""


for _tag, _form in _NUMBERS:
    _Dumper.add_implicit_resolver(_tag, _form, _STARTS_A_NUMBER)


def dump_yaml(data: dict, ascii_only: bool = True) -> str:
    """Settings as YAML that `load_config` reads back to the same thing. With `ascii_only`
    every other character is written as an escape, which any console encoding carries.
    Without it, characters are written as they are whenever that reads back the same."""

    def written(as_they_are: bool) -> str:
        return yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=as_they_are)

    if not ascii_only:
        text = written(as_they_are=True)
        # PyYAML writes U+0085, U+2028 and U+2029 as they are and reads them back as a space
        # or a line feed, so what it wrote is read once here before it is trusted.
        try:
            if _read(text) == (data, []):
                return text
        except yaml.YAMLError:
            pass
    return written(as_they_are=False)


def _look_over(node: yaml.Node, path: tuple, above: set[int], done: set[int], problems: list[Problem]) -> None:
    """What is wrong with how the file is written, found before anything is built from it:
    a name given twice (YAML would keep the last), a name that is not text, and a setting
    that contains itself."""
    children: list[tuple[tuple, yaml.Node]] = []
    if isinstance(node, yaml.MappingNode):
        names: set[str] = set()
        for key, value in node.value:
            line = key.start_mark.line + 1
            if not isinstance(key, yaml.ScalarNode):
                problems.append(
                    Problem(".".join(path), f"a name on line {line} is a list or settings: a name must be text")
                )
            elif key.tag == _MERGE:
                children.append((path, value))  # what is merged in sits at this same place
            else:
                here = (*path, key.value)
                if key.tag != _STR:
                    problems.append(
                        Problem(
                            ".".join(here),
                            "a name must be text, and this reads as a number, true, false or nothing: put it in quotes",
                        )
                    )
                if key.value in names:
                    problems.append(Problem(".".join(here), f"is set twice (the second time on line {line})"))
                names.add(key.value)
                children.append((here, value))
    elif isinstance(node, yaml.SequenceNode):
        children = [((*path, str(index)), item) for index, item in enumerate(node.value)]
    for here, child in children:
        if id(child) in above:
            problems.append(
                Problem(".".join(here), "contains itself: an alias (*) here points at a setting it is inside")
            )
        elif id(child) not in done:
            done.add(id(child))
            _look_over(child, here, above | {id(child)}, done, problems)


def _read(text: str) -> tuple[Any, list[Problem]]:
    """The settings in `text`, or what is wrong with how they are written."""
    loader = _Loader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return None, []
        problems: list[Problem] = []
        _look_over(node, (), {id(node)}, {id(node)}, problems)
        return (None, problems) if problems else (loader.construct_document(node), [])
    finally:
        loader.dispose()


def file_text(path: Path) -> str:
    """The text of a file that a person or another program wrote, or a `ConfigError` that
    says why it cannot be had."""

    def refuse(message: str) -> ConfigError:
        return ConfigError(path, [Problem("", message)])

    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise refuse("the file was not found") from None
    except OSError as error:
        raise refuse(f"the file cannot be read ({error.strerror or type(error).__name__})") from None
    try:
        # Windows PowerShell's `>` writes UTF-16 with a byte-order mark, and Windows editors
        # and spreadsheets put a mark on a UTF-8 file. Neither mark is part of the text.
        return raw.decode("utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        raise refuse("the file is not UTF-8 text: save it as UTF-8") from None


def load_config(path: str | Path) -> Config:
    """Read and check one configuration file."""
    path = Path(path)
    return parse_config(read_settings(path), folder=path.parent, source=path)


def read_settings(path: Path) -> dict:
    """The settings in one YAML file, read by this module's rules and not yet checked.
    Raises `ConfigError` for a file that cannot be read or is not written as settings."""

    def refuse(message: str) -> ConfigError:
        return ConfigError(path, [Problem("", message)])

    text = file_text(path)
    try:
        data, problems = _read(text)
    except yaml.YAMLError as error:
        raise refuse(_yaml_message(error, text)) from None
    except RecursionError:
        raise refuse("the file is not valid YAML: it is nested too deeply") from None
    except (ValueError, TypeError, AttributeError, LookupError, ArithmeticError):
        # What PyYAML lets out for a tag on text it does not fit (`!!int abc`, `!!bool maybe`)
        # and for a whole number thousands of digits long.
        raise refuse(
            "the file is not valid YAML: a value is not what its tag says it is, or a number is too long to read"
        ) from None
    if problems:
        raise ConfigError(path, problems)
    if data is None:
        raise refuse("the file is empty")
    if not isinstance(data, dict):
        raise refuse(f"the file must hold settings (name: value), not {_written(data)}")
    return data


def _yaml_message(error: yaml.YAMLError, text: str) -> str:
    if isinstance(error, yaml.reader.ReaderError):
        line = text.count("\n", 0, error.position) + 1
        what = f"U+{error.character:04X}" if isinstance(error.character, int) else "not text"
        hint = ": a file saved as UTF-16 looks like this, so save it as UTF-8" if error.character == 0 else ""
        return (
            f"the file is not valid YAML: line {line} has a character that text cannot hold "
            f"({what}, at position {error.position} of the file){hint}"
        )
    mark, context = getattr(error, "problem_mark", None), getattr(error, "context_mark", None)
    said = getattr(error, "problem", None) or "it cannot be read"
    where = f"line {mark.line + 1}: " if mark is not None else ""
    began = f" (in what starts on line {context.line + 1})" if context is not None and context is not mark else ""
    return f"the file is not valid YAML: {where}{said}{began}"


def parse_config(data: dict, folder: Path | None = None, source: Path | None = None) -> Config:
    """Check settings already read. `folder` is what relative paths in them start from;
    without it, files they name are not looked for.

    Every wrong setting is reported together. The rules that hold across settings are
    checked after that, once each setting is right on its own."""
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
            wrong = _own_code(folder, slot.code) if folder is not None else None
            if wrong:
                problems.append(Problem(f"{where}.code", wrong))
    for name, agent in config.agents.items():
        if agent.model is None and name not in slots:
            problems.append(
                Problem(f"agents.{name}.model", "is required: nothing trains this agent, so it needs a model to run")
            )
    paid = sorted({config.target_of(name) for name in slots} & PAID_TARGETS)
    if paid and optimize.budget is None:
        problems.append(
            Problem(
                "optimize.budget", f"is required: target {paid[0]!r} costs money, so set per_round_usd and total_usd"
            )
        )
    return problems


def _own_code(folder: Path, code: str) -> str | None:
    """Why the file that `code` names cannot be used, or None. Each part of the name must be
    the one on disk, capital for capital and code point for code point: macOS and Windows
    find a file under other spellings too, and a job on Linux does not."""
    parts = PurePosixPath(code).parts
    here = folder
    try:
        for part in parts:
            on_disk = [entry.name for entry in here.iterdir()]
            if part not in on_disk:
                composed = unicodedata.normalize("NFC", part)
                if any(unicodedata.normalize("NFC", name) == composed for name in on_disk):
                    return (
                        f"{part!r} is spelt on disk with other code points for the same letters: "
                        "copy the name from the file, or use plain letters"
                    )
                spelt = sorted(name for name in on_disk if name.casefold() == part.casefold())
                if spelt:
                    return f"is named {spelt[0]!r} on disk: write it with the same capitals"
                return f"file not found: {folder.joinpath(*parts)}"
            here = here / part
        if not here.is_file():
            return f"is not a file: {here}"
    except OSError as error:
        return f"cannot be looked up ({error.strerror or type(error).__name__}): {here}"
    return None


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
_WANTS_SETTINGS = frozenset({"model_type", "dict_type", "model_attributes_type"})
_WANTS_A_NUMBER = frozenset({"int_parsing", "int_type", "float_parsing", "float_type"})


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


def _written(value: Any) -> str:
    """What a value of the wrong kind is, in the words of someone reading the file."""
    if value is None:
        return "nothing"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, int | float):
        return "a number"
    if isinstance(value, str):
        return f"the text {value!r}"
    if isinstance(value, list | tuple):
        return "a list"
    if isinstance(value, dict):
        return "settings (name: value)"
    return f"a {type(value).__name__}"


def _problem(error: dict) -> Problem:
    loc = tuple(part for part in error["loc"] if part != "[key]")
    kind, ctx, given = error["type"], error.get("ctx") or {}, error.get("input")
    # Inside a slot the location carries the slot's algorithm after its name; a file has no such level.
    in_slot = len(loc) > 3 and loc[:2] == ("optimize", "slots") and loc[3] in ALGOS
    parts = [str(part) for part in (loc[:3] + loc[4:] if in_slot else loc)]

    if kind == "value_error" and isinstance(ctx.get("error"), _At):
        parts.extend(ctx["error"].path)
        message = ctx["error"].message
    elif kind == "union_tag_not_found":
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
        message = AGENT_NAME_RULE
    elif kind in _WANTS_SETTINGS:
        message = "must hold settings (name: value), "
        message += "and nothing is written under it" if given is None else f"not {_written(given)}"
        if isinstance(given, str) and len(loc) > 1 and loc[-2] == "reward":
            message += f": write {{fn: {given}}}"
    elif kind == "string_type" and given is None:
        message = "must be text, and nothing is written"
    elif kind == "string_type" and isinstance(given, bool | int | float):
        message = f"must be text, and this reads as {_written(given)}: put it in quotes"
    elif kind == "string_type":
        message = f"must be text, not {_written(given)}"
    elif kind == "string_too_short":
        message = "is empty"
    elif kind == "int_from_float":
        message = "must be a whole number"
    elif kind == "int_parsing_size" or (kind in _WANTS_A_NUMBER and isinstance(given, int | float)):
        message = "is too large a number"  # the only way a number is not taken as one
    elif kind in _WANTS_A_NUMBER:
        message = f"must be a {'whole ' if kind.startswith('int') else ''}number, not {_written(given)}"
    elif kind in ("bool_parsing", "bool_type"):
        message = f"must be true or false, not {_written(given)}"
    elif kind == "list_type":
        message = f"must be a list, not {_written(given)}"
    elif kind == "too_short":
        message = f"needs at least {ctx.get('min_length')} of them, and has {ctx.get('actual_length')}"
    else:
        message = error["msg"].removeprefix("Value error, ").replace("Input should be", "must be")
        message = message[:1].lower() + message[1:]
    return Problem(".".join(parts), message)
