"""The configuration of a milli-agents system: its schema, its defaults and its loader.

`load_config(path)` is the way in. It reads one YAML file and returns a `Config`,
or raises `ConfigError`, which names the setting each problem is about. It works in
three steps and reports everything a step finds: how the file is written, then each
setting on its own, then the rules that hold across settings.
"""

from __future__ import annotations

import codecs
import difflib
import ipaddress
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainValidator,
    StringConstraints,
    ValidationError,
    ValidationInfo,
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
NEWS_REWARDS = ("event_recall", "false_alarm", "lateness")
STEP_REWARDS = ("pnl_net", "drawdown_penalty", "turnover_penalty")  # what a policy slot is rewarded by, step by step
# The rewards that value the position a decision takes: they need a price known after its fill.
HOLDING_REWARDS = ("pnl_net", "drawdown_penalty", "risk_adjusted")
# What common answers mean: for trading, the share of the worth to hold (KEEP: what was held
# before); for sentiment, the sign is the direction; for news tracking, anything but 0 is an
# alert. A slot's `means` adds others. "buy" and "sell" say nothing of how much, so a slot that
# answers them says what they mean.
KEEP = "keep"
ANSWER_WORDS: dict[str, float | str] = {
    "long": 1.0, "up": 1.0, "bullish": 1.0, "positive": 1.0, "yes": 1.0, "alert": 1.0, "event": 1.0,
    "flat": 0.0, "neutral": 0.0, "none": 0.0, "no": 0.0, "quiet": 0.0,
    "short": -1.0, "down": -1.0, "bearish": -1.0, "negative": -1.0,
    "hold": KEEP, "keep": KEEP,
}  # fmt: skip

# An agent's name becomes part of file names later, so it must be one on every system.
AGENT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
AGENT_NAME_RULE = "an agent's name is lower-case letters, digits and _, starts with a letter, at most 32 long"
_WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
SOURCE_NAME_RULE = "a source's name is lower-case letters, digits and _, starts with a letter, at most 32 long"
# The bars each exchange has: their length in seconds, and the exchange's word for it.
EXCHANGE_BARS: dict[str, dict[int, Any]] = {
    "binance": {60: "1m", 180: "3m", 300: "5m", 900: "15m", 1800: "30m", 3600: "1h", 7200: "2h", 14400: "4h"}
    | {21600: "6h", 28800: "8h", 43200: "12h", 86400: "1d", 259200: "3d", 604800: "1w"},
    "bybit": {60: "1", 180: "3", 300: "5", 900: "15", 1800: "30", 3600: "60", 7200: "120", 14400: "240"}
    | {21600: "360", 43200: "720", 86400: "D", 604800: "W"},
    "coinbase": {60: 60, 300: 300, 900: 900, 3600: 3600, 21600: 21600, 86400: 86400},
    "kraken": {60: 1, 300: 5, 900: 15, 1800: 30, 3600: 60, 14400: 240, 86400: 1440, 604800: 10080, 1296000: 21600},
    # OKX opens its bars of six hours and more by the clock of UTC+8, or of UTC where the word ends in utc.
    "okx": {60: "1m", 180: "3m", 300: "5m", 900: "15m", 1800: "30m", 3600: "1H", 7200: "2H", 14400: "4H"}
    | {21600: "6Hutc", 43200: "12Hutc", 86400: "1Dutc", 172800: "2Dutc", 259200: "3Dutc", 604800: "1Wutc"},
}
EXCHANGE_NAMES = {"binance": "Binance", "bybit": "Bybit", "coinbase": "Coinbase", "kraken": "Kraken", "okx": "OKX"}
# Where data comes from: `milli_agents.sources` has one adapter for each.
ADAPTER_NAMES = ("synthetic", "file", "api", *EXCHANGE_BARS)
# A market as an exchange writes it, in the letters and digits a request carries as they are.
SYMBOL = re.compile(r"(?=.{1,40}$)[A-Za-z0-9]+(?:[-_.:/][A-Za-z0-9]+)*")
OKX_SPOT = re.compile(r"[A-Za-z0-9]+-[A-Za-z0-9]+")  # at OKX a longer name is a swap, a future or an option
BAR_COLUMNS = ("asset", "time", "open", "high", "low", "close", "volume")
ITEM_COLUMNS = ("id", "time", "source", "asset", "title", "text")
_UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
_DURATION = re.compile(r"([1-9][0-9]*)([mhdw])")


def seconds(duration: str) -> int:
    """`30m`, `4h`, `7d` or `2w` as seconds."""
    match = _DURATION.fullmatch(duration)
    if not match:
        raise ValueError("must be a whole number and a unit, like 30m, 4h, 7d or 2w")
    return int(match[1]) * _UNIT_SECONDS[match[2]]


LONGEST = "5200w"  # a bar, a delay, a step or a horizon: a hundred years


def _duration(value: str) -> str:
    if not _DURATION.fullmatch(value):
        seconds(value)  # which says how a duration is written
    if len(value) > 12 or seconds(value) > seconds(LONGEST):
        raise ValueError(f"is longer than {LONGEST}, which is a hundred years")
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


def _meaning(value: Any) -> float | str:
    """What an answer means: a number from -1 to 1, or keep."""
    if value == KEEP:
        return KEEP
    if isinstance(value, int) and not isinstance(value, bool) and -1 <= value <= 1:  # an int as an int: 10**400
        return float(value)
    if isinstance(value, float) and -1 <= value <= 1:  # nan is not
        return value
    raise ValueError(f"must be a number from -1 to 1, or keep: not {_written(value)}")


Meaning = Annotated[float | str, PlainValidator(_meaning)]
Whole = Annotated[int, BeforeValidator(_not_bool)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AgentName = Annotated[str, StringConstraints(pattern=f"^{AGENT_NAME.pattern}$"), AfterValidator(_agent_name)]


def _asset(value: str) -> str:
    from .journal import Refused, line  # here, not above: the journal's module reads this one first

    try:
        return line(value, "", 64)
    except Refused as refused:
        raise ValueError(refused.message) from None


def _moment(value: str) -> str:
    """A moment, kept as it is written one way: `2026-01-05T04:00:00Z`."""
    from .journal import stamp, utc

    return stamp(utc(value))


def _zone(value: str) -> str:
    from .journal import utc

    try:
        if not re.fullmatch(r"Z|[+-][0-9]{2}(?::?[0-9]{2})?", value):
            raise ValueError
        utc(f"2000-01-01T00:00:00{value}")
    except ValueError:
        raise ValueError("must be Z, or hours and minutes from UTC such as +00:00 or -05:00") from None
    return value


def _param(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise ValueError("must be text or a number")
    return value


def _first_price(value: float) -> float:
    if value < 0.01:
        raise ValueError("must be at least 0.01")
    if value > 1e12:
        raise ValueError("must be at most 1e12")
    return value


Asset = Annotated[str, AfterValidator(_asset)]
Moment = Annotated[str, AfterValidator(_moment)]
Zone = Annotated[str, AfterValidator(_zone)]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


RULES = ("flat", "momentum", "headline", "follow")  # models that are a fixed rule: no weights, nothing learns
OUTSIDE_LLMS = ("anthropic",)  # a language model asked over the provider's API: it does not learn
_KIND = re.compile(r"([A-Za-z][A-Za-z0-9_-]+):(.*)", re.DOTALL)  # two letters at least: C:/ is a disk


def model_kind(model: str) -> tuple[str, str]:
    """What kind of model `model` names, and the rest of its name: `rule`, an outside LLM's
    provider (`anthropic`), `milli` (a version on Milli), `onnx` (a file) or `weights` (a folder)."""
    if model.startswith("milli/"):
        return "milli", model[len("milli/") :]
    named = _KIND.fullmatch(model)
    if named:
        return named[1], named[2]
    return ("onnx" if model.lower().endswith(".onnx") else "weights"), model


def _model(model: str | None) -> str | None:
    if model is None:
        return None
    kind, rest = model_kind(model)
    if kind == "rule" and rest not in RULES:
        raise ValueError(f"no rule named {rest!r} (rules: {', '.join(RULES)})")
    if kind in OUTSIDE_LLMS and not rest.strip():
        raise ValueError(f"names no model after {kind}:, such as {kind}:claude-haiku-5-5")
    if kind not in ("rule", "milli", "onnx", "weights", *OUTSIDE_LLMS):
        raise ValueError(
            f"{kind!r} is not a kind of model: write rule:<name>, {', '.join(f'{k}:<model>' for k in OUTSIDE_LLMS)}, "
            "milli/<name>, an .onnx file or a folder of weights"
        )
    if kind in ("onnx", "weights") and "\\" in model:
        raise ValueError("write / between folders, not \\: that is the same path on every system")
    return model


class Agent(_Settings):
    model: Annotated[Text, AfterValidator(_model)] | None = (
        None  # where its weights come from; none: its first round creates them
    )
    run: Literal["local"] = "local"  # a Milli endpoint is not an option yet
    role: Literal["analyst", "trader"] = "analyst"  # a trader's answers set the account's position
    answers: list[Text] | None = Field(None, min_length=1)  # what it may answer, when no slot of optimize says
    means: dict[str, Meaning] = Field(default_factory=dict)  # those answers' meanings: a share from -1 to 1, or keep
    listens_to: list[AgentName] = Field(default_factory=list)  # whose answers at the same moment it is shown
    assets: list[Asset] | None = Field(None, min_length=1)  # what it decides about; none: every asset of the data
    env: Env | None = None  # when no slot gives one: its costs, how far apart decisions are, and what it is shown
    most_calls: Whole = Field(500, ge=1)  # an outside LLM: the most it is asked in one run

    @field_validator("answers")
    @classmethod
    def _distinct(cls, answers: list[str] | None) -> list[str] | None:
        return answers if answers is None else AllAnswers._distinct(answers)


class Reward(_Settings):
    fn: RewardName
    weight: Number = Field(1.0, gt=0)
    horizon: Duration | None = (
        None  # outcome_match and the news rewards: how far ahead; the slot's horizon unless given
    )
    band_bps: Number | None = Field(None, ge=0, le=10_000)  # outcome_match: a move this small is none; 10 unless given
    sources: list[Text] | None = Field(None, min_length=1)  # news rewards: an item from one of these confirms an event
    move: Number | None = Field(
        None, gt=0, le=100, validate_default=True
    )  # news rewards: or a move of this share from the price (0.03 is 3%)

    @field_validator("horizon", "band_bps", "sources", "move")
    @classmethod
    def _a_setting_of_this_reward(cls, value: Any, info: ValidationInfo) -> Any:
        fn = info.data.get("fn")  # each setting is checked on its own, so all are reported together
        # sources is absent from the data when it was wrong: that is reported already
        if info.field_name == "move" and fn in NEWS_REWARDS and value is None and info.data.get("sources", 0) is None:
            raise ValueError("or sources: say what confirms an event, sources, a move, or both")
        if value is None or fn is None:
            return value
        if info.field_name == "horizon" and fn != "outcome_match" and fn not in NEWS_REWARDS:
            raise ValueError("is for outcome_match and the news rewards; the others look over the slot's horizon")
        if info.field_name == "band_bps" and fn != "outcome_match":
            raise ValueError("is for outcome_match only")
        if info.field_name in ("sources", "move") and fn not in NEWS_REWARDS:
            raise ValueError("is for event_recall, false_alarm and lateness only")
        return value


class Env(_Settings):
    """The replayed market a slot learns on: its costs, and how decisions are spaced and shown."""

    fees_bps: Number = Field(5.0, ge=0)  # of what is traded
    slippage_bps: Number = Field(2.0, ge=0, lt=10_000)  # how far the price moves against an order
    horizon: Duration = "24h"  # how long a one-decision episode's outcome runs
    step: Duration = "1h"  # how far apart two decisions are
    cash: Number = Field(10_000.0, gt=0, le=1e15)  # what the account begins with
    bars_shown: Whole = Field(24, ge=1, le=10_000)  # the latest bars an observation shows
    items_shown: Whole = Field(10, ge=0, le=10_000)  # and the latest news items


Agent.model_rebuild()  # its env is defined above it now


class _LlmParams(_Settings):
    lora_r: Whole = Field(16, ge=1)
    lora_alpha: Whole = Field(32, ge=1)
    learning_rate: Number = Field(1e-4, gt=0)
    steps: Whole = Field(200, ge=1)


class AllAnswersParams(_LlmParams):
    states_per_step: Whole = Field(64, ge=1)
    # advantage: each answer's log-probability moves by its advantage; expected: the expected
    # reward over the answers rises (spike RL-S1's form). See milli_rl.trainers.all_answers.
    update: Literal["advantage", "expected"] = "advantage"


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
    # The least gain a block the gate calls better, in the units of the slot's score: none, 0.001
    # (a tenth of a percent of the cash) for a slot that trades and 0.02 a decision for one that does not.
    smallest_gain: Number | None = Field(None, gt=0)


class _BuiltIn(_Slot):
    reward: list[Reward] = Field(min_length=1)


class AllAnswers(_BuiltIn):
    """A language model whose answer is one of a few fixed choices."""

    algo: Literal["all_answers"]
    answers: list[str] = Field(min_length=2)
    means: dict[str, Meaning] = Field(default_factory=dict)  # answers' meanings: a share from -1 to 1, or keep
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
    first: Duration = "14d"  # on history: the time the first round trains on, before the first scoring window
    window: Duration = "7d"  # on history: each round's scoring window, one after another
    validation: Number = Field(0.2, gt=0, lt=1)  # the share of a round's new time that chooses the checkpoint
    then_every: Duration = "7d"
    stop_after_no_gain: Whole = Field(2, ge=1)


class Gate(_Settings):
    """How a round's candidate is compared with its parent (milli_agents.gate)."""

    looks: Whole = Field(10, ge=1, le=1000)  # comparisons a scoring window allows; each is at 0.05 / looks
    resamples: Whole = Field(10_000, ge=100, le=1_000_000)  # of the paired bootstrap
    disagreement: Number = Field(0.08, gt=0, le=1)  # what a window can prove is said for versions this far apart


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
    gate: Gate = Field(default_factory=Gate)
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


# ------------------------------------------------------------------- the data
#
# Where the system's data comes from. Each source names its adapter; the adapters themselves
# are in `milli_agents.sources`, and each states the terms it relies on.


class Notes(_Settings):
    """Made-up notes that come before a move: something for an agent to learn from."""

    every: Duration = "6h"  # one note an asset
    right: Number = Field(0.7, ge=0, le=1)  # the share of notes that the price is then pushed to follow
    move_bps: Number = Field(60, gt=0, le=1000)  # the size of that push, over `lasts`
    lasts: Duration = "4h"


MOST_MADE_UP = 1_000_000  # bars of all assets together that one made-up source makes
_MOST_WANDER = 75 * 10**8  # where three typical wanders of a made-up price are a factor of e^15, up or down


class SyntheticData(_Settings):
    """Made-up bars, and notes if asked for. The same seed gives the same data on every system."""

    adapter: Literal["synthetic"]
    seed: Whole = Field(0, ge=0)
    start: Moment = "2026-01-05T00:00:00Z"
    bar: Duration = "1h"
    bars: Whole = Field(720, ge=1, le=1_000_000)  # of each asset
    assets: dict[Asset, Annotated[Number, AfterValidator(_first_price)]] = Field(
        default_factory=lambda: {"BTC-USD": 95000.0, "ETH-USD": 3200.0}, min_length=1
    )  # each with its first price
    swing_bps: Number = Field(40, ge=0, le=1000)  # the most a bar moves by chance, either way
    notes: Notes | None = None

    @model_validator(mode="after")
    def _fits_together(self) -> SyntheticData:
        from .journal import utc

        bar = seconds(self.bar)
        try:
            utc(self.start) + timedelta(seconds=bar * self.bars)
        except OverflowError:
            raise _At(("bars",), "ends after the year 9999: start earlier, or make fewer or shorter bars") from None
        if self.bars * len(self.assets) > MOST_MADE_UP:
            raise _At(
                ("bars",),
                f"makes {self.bars * len(self.assets)} bars for {len(self.assets)} assets: "
                f"at most {MOST_MADE_UP} are made up in all",
            )
        if self.notes is not None:
            for name in ("every", "lasts"):
                if seconds(getattr(self.notes, name)) % bar:
                    raise _At(("notes", name), f"must be a whole number of bars (bar: {self.bar})")
            if seconds(self.notes.lasts) > seconds(self.notes.every):
                raise _At(
                    ("notes", "lasts"), f"is longer than every ({self.notes.every}): one push would run into the next"
                )
            # The push is spread over the bars it lasts, in hundredths of a basis point: less than one a bar is none.
            if Fraction(repr(self.notes.move_bps)) * 100 < seconds(self.notes.lasts) // bar:
                raise _At(
                    ("notes", "move_bps"),
                    f"is too small to move a price over {seconds(self.notes.lasts) // bar} bars: "
                    "a push is at least a hundredth of a basis point a bar",
                )
        if self._wander(self.bars) > _MOST_WANDER:
            fewest, most = 0, self.bars  # the most bars that stay within it lie between these
            while most - fewest > 1:
                middle = (fewest + most) // 2
                fewest, most = (middle, most) if self._wander(middle) <= _MOST_WANDER else (fewest, middle)
            moved = f"a swing of {self.swing_bps:g} basis points a bar"
            if self.notes is not None:
                moved += f" and a push of {self.notes.move_bps:g} every {self.notes.every}"
            raise _At(
                ("bars",),
                f"is too many for {moved}: the price would wander too far to stay a price. "
                f"Make at most {fewest} bars, or a smaller swing{'' if self.notes is None else ' or push'}",
            )
        return self

    def _wander(self, bars: int) -> Fraction:
        """How far a made-up price wanders in so many bars: three times the square of what
        is typical, in basis points. Each bar adds its chance move, and each note its push
        one way or the other."""
        wander = bars * Fraction(repr(self.swing_bps)) ** 2
        if self.notes is not None:
            notes = bars // (seconds(self.notes.every) // seconds(self.bar)) + 1
            wander += 3 * notes * Fraction(repr(self.notes.move_bps)) ** 2
        return wander


class _Table(_Settings):
    """How rows of names and values, from a file or an API, are read as bars or as items."""

    holds: Literal["bars", "items"] = "bars"
    asset: Asset | None = None  # what every row is about, where the rows do not say
    columns: dict[str, Text] = Field(default_factory=dict)  # the source's name for each of ours, where they differ
    time_is: Literal["open", "close"] | None = None  # bars: what the time of a bar is
    bar: Duration | None = None  # bars: how long a bar is
    times: Literal["iso", "seconds", "milliseconds", "microseconds"] = "iso"  # how a time is written
    zone: Zone | None = None  # for times written without one
    delay: Duration | None = None  # how long after that it was known to you
    feed: Text | None = None  # items: the source every row is from, where the rows do not say

    @model_validator(mode="after")
    def _reads_as_one_kind(self) -> _Table:
        ours = BAR_COLUMNS if self.holds == "bars" else ITEM_COLUMNS
        for name in self.columns:
            if name not in ours:
                raise _At(("columns", name), f"unknown: the columns of {self.holds} are {', '.join(ours)}")
        if self.holds == "bars":
            if self.feed is not None:
                raise _At(("feed",), "is for items, and this source holds bars")
            if self.time_is is None:
                raise _At(
                    ("time_is",),
                    "is required: say whether the time of a bar is its open or its close. "
                    "A bar is known only at its close",
                )
            if self.time_is == "open" and self.bar is None:
                raise _At(("bar",), "is required with time_is: open: a bar's length says when it closed")
        else:
            for name in ("time_is", "bar"):
                if getattr(self, name) is not None:
                    raise _At((name,), "is for bars, and this source holds items")
            if self.feed is not None and "source" in self.columns:
                raise _At(("columns", "source"), "is given, and so is feed: one or the other")
        if self.asset is not None and "asset" in self.columns:
            raise _At(("columns", "asset"), "is given, and so is asset: one or the other")
        if self.zone is not None and self.times != "iso":
            raise _At(("zone",), f"is for times written as iso: {self.times} are counted from 1970 in UTC")
        return self


class FileData(_Table):
    """Your own file: a CSV with a line of column names, or one JSON record a line."""

    adapter: Literal["file"]
    path: Text  # from the configuration's folder, or a whole path
    separator: str = ","  # CSV: what stands between two values
    header: list[Text] | None = Field(None, min_length=1)  # CSV: the columns' names, for a file without that line

    @field_validator("path")
    @classmethod
    def _one_spelling(cls, path: str) -> str:
        whole = PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()
        if not whole and "\\" in path:
            raise ValueError("write / between folders, not \\: that is the same path on every system")
        if not path.lower().endswith((".csv", ".jsonl")):
            raise ValueError(
                "must end in .csv or .jsonl: a CSV file with a line of column names, or one JSON record a line"
            )
        return path

    @field_validator("separator")
    @classmethod
    def _one_character(cls, separator: str) -> str:
        if len(separator) != 1 or separator in '"\r\n':
            raise ValueError("must be one character, such as , or ; or a tab")
        return separator

    @field_validator("header")
    @classmethod
    def _each_once(cls, header: list[str] | None) -> list[str] | None:
        if header is not None and len(set(header)) < len(header):
            twice = next(name for name in header if header.count(name) > 1)
            raise ValueError(f"names {twice!r} twice")
        return header

    @model_validator(mode="after")
    def _csv_settings_are_for_csv(self) -> FileData:
        if self.path.lower().endswith(".jsonl"):
            for name in ("header", "separator"):
                if name in self.model_fields_set and getattr(self, name) is not None:
                    raise _At((name,), "is for a CSV file: a line of JSON names its own values")
        return self


class Window(_Settings):
    """How an API is asked for a stretch of time."""

    start: Text | None = None  # the name of the parameter that carries the start
    end: Text | None = None
    written: Literal["iso", "seconds", "milliseconds"] = "iso"
    most: Whole | None = Field(None, ge=1, le=100_000)  # bars the API gives at once: a longer stretch is asked in parts
    pause: Number | None = Field(None, ge=0, le=60)  # seconds between two of those requests: 0.25 unless given


# Headers that say how a request travels. A key sent under one of them would go astray, or not go at all.
_OWN_HEADERS = frozenset(
    "accept accept-encoding connection content-length content-type expect host keep-alive proxy-authorization "
    "proxy-connection te trailer transfer-encoding upgrade user-agent via".split()
)


def _this_machine(host: str) -> bool:
    """Whether `host` names this machine: localhost, or an address that never leaves it."""
    host = host.removesuffix(".").lower()
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # An IPv4 address written as an IPv6 one is judged as the IPv4 address it is: by every
    # version of Python alike, which they do not do by themselves.
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


class ApiData(_Table):
    """Your own API: one GET that answers with JSON records."""

    adapter: Literal["api"]
    url: Text
    params: dict[str, Annotated[Any, AfterValidator(_param)]] = Field(default_factory=dict)  # sent as written
    window: Window = Field(default_factory=Window)
    key_env: Text | None = None  # the name of the environment variable that holds the key: never the key
    auth: Literal["bearer", "header", "query"] = "bearer"  # how the key is sent
    key_name: Text | None = None  # the header's or the parameter's name
    records: Text | None = None  # where the records are in the answer, such as data.rows
    fields: list[Text] | None = Field(None, min_length=1)  # the names of a record's values, when it is a list

    @field_validator("fields")
    @classmethod
    def _each_field_once(cls, fields: list[str] | None) -> list[str] | None:
        if fields is not None and len(set(fields)) < len(fields):
            twice = next(name for name in fields if fields.count(name) > 1)
            raise ValueError(f"names {twice!r} twice")
        return fields

    @field_validator("records")
    @classmethod
    def _names_and_dots(cls, records: str | None) -> str | None:
        if records is not None and not all(records.split(".")):
            raise ValueError("must be names separated by single dots, such as data.rows")
        return records

    @field_validator("url")
    @classmethod
    def _an_address(cls, url: str) -> str:
        if not url.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in url):
            raise ValueError(
                "holds a space or a character that an address cannot carry: write it as the API's "
                "documentation does, with %20 for a space"
            )
        try:
            parts = urlsplit(url)
            host, _ = parts.hostname, parts.port
        except ValueError:
            raise ValueError("is not an address: write it like https://data.example.com/v1/bars") from None
        if parts.scheme not in ("http", "https") or not host:
            raise ValueError("is not an address: write it like https://data.example.com/v1/bars")
        if parts.username is not None or parts.password is not None:
            raise ValueError("must not hold a name or a password: put the key in an environment variable (key_env)")
        if parts.query or parts.fragment or "?" in url or "#" in url:
            raise ValueError("must end before any ? or #: write what follows a ? under params")
        if parts.scheme == "http" and not _this_machine(host):
            raise ValueError("must start with https://: only an API on this machine may be read without it")
        return url

    @field_validator("key_env")
    @classmethod
    def _a_variable(cls, name: str | None) -> str | None:
        if name is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(
                "must be the name of an environment variable, such as MY_DATA_KEY: "
                "the key itself is never written in this file"
            )
        return name

    @model_validator(mode="after")
    def _key_is_sent_one_way(self) -> ApiData:
        # `auth: bearer` is what a file written out with every default says, so it alone names no key.
        if self.key_env is None and (self.key_name is not None or self.auth != "bearer"):
            raise _At(("key_env",), "is required: auth and key_name say how a key is sent, and no key is named")
        if self.key_env is not None and self.auth != "bearer" and self.key_name is None:
            raise _At(("key_name",), f"is required with auth: {self.auth}: the name the key is sent under")
        if self.auth == "bearer" and self.key_name is not None:
            raise _At(("key_name",), "is for auth: header or query; a bearer key is sent as Authorization: Bearer")
        if self.key_name is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", self.key_name):
            raise _At(("key_name",), "must be letters, digits, - and _ only")
        if self.auth == "header" and self.key_name is not None and self.key_name.lower() in _OWN_HEADERS:
            raise _At(
                ("key_name",),
                "is a header that every request carries for something else: "
                "name the header your API reads its key from",
            )
        window = {"start": self.window.start, "end": self.window.end}
        if window["end"] is not None and window["end"] == window["start"]:
            raise _At(("window", "end"), "is the same parameter as start")
        for name, parameter in window.items():
            if parameter is not None and parameter in self.params:
                raise _At(("window", name), "is also under params: the stretch of time needs parameters of its own")
        if self.window.most is not None and self.holds != "bars":
            raise _At(("window", "most"), "is for bars: a source of items is asked for its stretch in one request")
        if self.window.most is not None and (self.bar is None or self.window.start is None or self.window.end is None):
            raise _At(
                ("window", "most"),
                "needs window.start, window.end and bar: a long stretch of bars is asked in parts of that many",
            )
        if self.window.pause is not None and self.window.most is None:
            raise _At(("window", "pause"), "is the wait between the parts of a long stretch: it needs window.most")
        if self.auth == "query" and self.key_name is not None:
            if self.key_name in self.params:
                raise _At(("key_name",), "is also under params: the key needs a parameter of its own")
            if self.key_name in window.values():
                raise _At(("key_name",), "is also a parameter of window: the key needs a parameter of its own")
        return self


def _as_written(length: int) -> str:
    """A bar's length in seconds as a duration: 3600 is 1h."""
    for unit, size in (("w", 604800), ("d", 86400), ("h", 3600)):
        if length % size == 0:
            return f"{length // size}{unit}"
    return f"{length // 60}m"


class ExchangeData(_Settings):
    """One market's candles from a named exchange's public API. No key is sent."""

    adapter: Literal["binance", "bybit", "coinbase", "kraken", "okx"]
    symbol: Text  # the market as the exchange writes it: BTCUSDT, BTC-USD, XBTUSD
    bar: Duration  # how long a candle is: one of those the exchange has
    asset: Asset | None = None  # what the system calls it; left out, the symbol
    delay: Duration | None = None  # how long after a candle's close it was known to you

    @field_validator("symbol")
    @classmethod
    def _as_an_exchange_writes_it(cls, symbol: str) -> str:
        if not SYMBOL.fullmatch(symbol):
            raise ValueError(
                "must be the market as the exchange writes it, such as BTCUSDT or BTC-USD: letters and "
                "digits, with a single . _ - / or : between them, at most 40 characters"
            )
        return symbol

    @model_validator(mode="after")
    def _a_bar_the_exchange_has(self) -> ExchangeData:
        has = EXCHANGE_BARS[self.adapter]
        if seconds(self.bar) not in has:
            lengths = ", ".join(_as_written(length) for length in has)
            raise _At(("bar",), f"{EXCHANGE_NAMES[self.adapter]} has no bars of {self.bar}: it has {lengths}")
        if self.adapter == "okx" and not OKX_SPOT.fullmatch(self.symbol):
            raise _At(
                ("symbol",), "must be a spot market as OKX writes it, such as BTC-USDT: two names and a - between"
            )
        return self


DataSource = Annotated[SyntheticData | FileData | ApiData | ExchangeData, Field(discriminator="adapter")]


class Config(_Settings):
    purpose: Text  # read against Milli's use limits when a round is sent there
    mode: Literal["backtest", "paper"] = "backtest"
    agents: dict[AgentName, Agent] = Field(min_length=1)
    data: dict[AgentName, DataSource] = Field(default_factory=dict)  # where its data comes from, source by source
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
        text = raw.decode("utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        raise refuse("the file is not UTF-8 text: save it as UTF-8") from None
    if text[:4096].count("\x00") * 8 > len(text[:4096]):  # UTF-16 without its mark, read as UTF-8
        raise refuse("the file is not UTF-8 text (every other byte is empty, as in UTF-16): save it as UTF-8")
    return text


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


def _rewards_of(where: str, slot: AllAnswers | Grpo | Ppo | Sac) -> list[Problem]:
    """What a built-in slot's rewards must fit: its env's horizon, its kind, and its answers."""
    problems = []
    for n, reward in enumerate(slot.reward):
        if reward.horizon is not None and seconds(reward.horizon) > seconds(slot.env.horizon):
            problems.append(
                Problem(
                    f"{where}.reward.{n}.horizon",
                    f"is longer than the slot's env horizon, {slot.env.horizon}: nothing later is kept",
                )
            )
        if slot.algo in ("ppo", "sac") and reward.fn not in STEP_REWARDS:
            problems.append(
                Problem(
                    f"{where}.reward.{n}.fn",
                    f"a policy slot is rewarded step by step, by {', '.join(STEP_REWARDS)}: not {reward.fn}",
                )
            )
    if slot.algo != "all_answers":
        return problems
    listed = {answer.lower() for answer in slot.answers}
    own: dict[str, str] = {}
    for name in slot.means:
        said = name.strip().lower()
        if said not in listed:
            problems.append(Problem(f"{where}.means.{name}", "is not one of the slot's answers"))
        elif said in own:
            problems.append(Problem(f"{where}.means.{name}", f"is given twice: {own[said]!r} is the same answer"))
        own.setdefault(said, name)
    if any(reward.fn != "invalid_answer" for reward in slot.reward):
        missing = [
            answer for answer in slot.answers if answer.lower() not in own and answer.lower() not in ANSWER_WORDS
        ]
        if missing:
            names = ", ".join(repr(answer) for answer in missing)
            problems.append(
                Problem(
                    f"{where}.means",
                    f"says nothing of {names}: give each a meaning from -1 to 1 or keep, such as "
                    f"{{{missing[0]}: 1}} (for trading, the share of the worth to hold, or keep what is held; "
                    "for sentiment, the direction; for news, anything but 0 is an alert)",
                )
            )
    return problems


def _across_settings(config: Config, folder: Path | None) -> list[Problem]:
    """What only shows when two settings are read together."""
    problems: list[Problem] = []
    optimize = config.optimize
    slots = optimize.slots if optimize else {}
    for name, slot in slots.items():
        where = f"optimize.slots.{name}"
        if slot.algo != "custom":
            problems += _rewards_of(where, slot)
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
    for name, source in config.data.items():
        if source.adapter == "file" and folder is not None:
            wrong = _data_file(folder, source.path)
            if wrong:
                problems.append(Problem(f"data.{name}.path", wrong))
    problems += _team(config)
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


def team_answers(config: Config, name: str) -> tuple[list[str] | None, dict[str, Any]]:
    """What agent `name` may answer and what its answers mean: from the slot that trains it, or
    from the agent. None for a slot that writes text (grpo) or gives a share (ppo, sac)."""
    agent = config.agents[name]
    slot = config.optimize.slots.get(name) if config.optimize else None
    if slot is None or slot.algo == "custom":
        return agent.answers, agent.means
    if slot.algo == "all_answers":
        return slot.answers, slot.means
    return None, {}


def env_of(config: Config, name: str) -> Env:
    """The env of agent `name`: its slot's, its own, or the defaults."""
    slot = config.optimize.slots.get(name) if config.optimize else None
    if slot is not None:
        return slot.env
    return config.agents[name].env or Env()


def deciding_order(config: Config) -> list[str]:
    """The agents in the order they decide at a moment: each after the agents it listens to,
    and otherwise in the order they are written. Agents that listen in a circle are left out;
    a name that is no other agent is not waited for (the check reports it)."""
    order: list[str] = []
    waiting = list(config.agents)

    def heard_all(name: str) -> bool:
        heard = [h for h in config.agents[name].listens_to if h in config.agents and h != name]
        return all(h in order for h in heard)

    while waiting:
        ready = next((name for name in waiting if heard_all(name)), None)
        if ready is None:
            break
        order.append(ready)
        waiting.remove(ready)
    return order


def _meaning_of(answer: str, means: dict[str, Any]) -> Any:
    own = {name.strip().lower(): value for name, value in means.items()}
    said = answer.strip().lower()
    return own[said] if said in own else ANSWER_WORDS.get(said)


def _team(config: Config) -> list[Problem]:
    """What the agents must fit together as a team that runs."""
    problems: list[Problem] = []
    slots = config.optimize.slots if config.optimize else {}
    traders: list[str] = []
    for name, agent in config.agents.items():
        where = f"agents.{name}"
        slot = slots.get(name)
        for heard in agent.listens_to:
            if heard == name:
                problems.append(
                    Problem(f"{where}.listens_to", f"{name} listens to itself: an agent is not shown its own answer")
                )
            elif heard not in config.agents:
                problems.append(
                    Problem(f"{where}.listens_to", f"no agent named {heard!r} (agents: {', '.join(config.agents)})")
                )
        if agent.role == "trader":
            if traders:
                problems.append(
                    Problem(f"{where}.role", f"only one agent places orders: {traders[0]} is the trader already")
                )
            traders.append(name)
        if slot is not None and slot.algo == "all_answers" and agent.answers is not None:
            problems.append(Problem(f"{where}.answers", f"are the slot's: optimize.slots.{name} lists them"))
        if slot is not None and agent.env is not None:
            problems.append(Problem(f"{where}.env", f"is the slot's: optimize.slots.{name} gives it"))
        kind = model_kind(agent.model)[0] if agent.model is not None else None
        if slot is not None and kind in OUTSIDE_LLMS:
            problems.append(Problem(f"{where}.model", "an outside LLM does not learn: no slot can train it"))
        elif slot is not None and slot.algo in STARTS_FROM_A_MODEL and kind in ("rule", "onnx"):
            what = "a rule" if kind == "rule" else "an ONNX file"
            problems.append(
                Problem(
                    f"{where}.model",
                    f"a slot trained by {slot.algo} starts from a language model: a folder of weights or "
                    f"milli/<name>, not {what}",
                )
            )
        elif slot is not None and kind == "rule":
            problems.append(Problem(f"{where}.model", "a rule does not learn: no slot can train it"))
        answers, means = team_answers(config, name)
        if slot is None or slot.algo == "custom":
            listed = {answer.lower() for answer in agent.answers or ()}
            for said in agent.means:
                if said.strip().lower() not in listed:
                    problems.append(Problem(f"{where}.means.{said}", "is not one of the agent's answers"))
            if agent.role == "trader" and agent.answers is not None:
                missing = [answer for answer in agent.answers if _meaning_of(answer, agent.means) is None]
                if missing:
                    names = ", ".join(repr(answer) for answer in missing)
                    problems.append(
                        Problem(
                            f"{where}.means",
                            f"says nothing of {names}: give each a meaning from -1 to 1 or keep, such as "
                            f"{{{missing[0]}: 1}} (the share of the worth to hold, or keep what is held)",
                        )
                    )
        if kind == "rule":
            rule = model_kind(agent.model)[1]
            if rule == "follow" and not agent.listens_to:
                problems.append(
                    Problem(f"{where}.model", "rule:follow follows the first agent it listens to: listens_to is empty")
                )
            elif answers is not None:
                meant = {_meaning_of(answer, means) for answer in answers}
                wanted = (0.0,) if rule == "flat" else (1.0, 0.0, -1.0)
                lacking = [f"{value:g}" for value in wanted if value not in meant]
                if lacking:
                    which = "the answer that means 0" if rule == "flat" else "the answers that mean 1, 0 and -1"
                    problems.append(
                        Problem(
                            f"{where}.model", f"rule:{rule} answers with {which}: none means {' or '.join(lacking)}"
                        )
                    )
    circle = [name for name in config.agents if name not in deciding_order(config)]
    if circle:
        problems.append(
            Problem(
                f"agents.{circle[0]}.listens_to",
                f"{', '.join(circle)} listen to each other in a circle: one of them must decide first",
            )
        )
    if config.agents:
        first = traders[0] if traders else next(iter(config.agents))
        step = env_of(config, first).step
        whose = "the trader's step" if traders else f"the step of {first}, the first agent"
        for name, agent in config.agents.items():
            slot = slots.get(name)
            if name == first or (agent.env is None and slot is None):
                continue  # an agent that says no step decides at the team's
            own = env_of(config, name).step
            if seconds(own) != seconds(step):
                where = f"agents.{name}.env.step" if slot is None else f"optimize.slots.{name}.env.step"
                problems.append(Problem(where, f"the team decides together, every {step} ({whose}): not {own}"))
    horizons: dict[int, tuple[str, str]] = {}  # a journal keeps returns by the horizon's name
    for name in config.agents:
        horizon = env_of(config, name).horizon
        before, written = horizons.setdefault(seconds(horizon), (name, horizon))
        if written != horizon:
            where = f"agents.{name}.env.horizon" if name not in slots else f"optimize.slots.{name}.env.horizon"
            problems.append(
                Problem(
                    where,
                    f"{horizon} is the horizon of {before}, {written}, written another way: write it {written}, "
                    "the name their returns are kept under",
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


def data_path(folder: Path, path: str) -> Path:
    """Where a data file is: `path` as written if it is a whole path, else from `folder`."""
    if PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute():
        return Path(path)
    return folder.joinpath(*PurePosixPath(path).parts)


def _data_file(folder: Path, path: str) -> str | None:
    """Why the file that `path` names cannot be used, or None."""
    if PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute():
        whole = Path(path)
        try:
            return None if whole.is_file() else f"file not found: {whole}"
        except OSError as error:
            return f"cannot be looked up ({error.strerror or type(error).__name__}): {whole}"
    parts = PurePosixPath(path).parts
    up = 0
    while up < len(parts) and parts[up] == "..":
        up += 1
    if ".." in parts[up:]:  # where a folder is a link, down and up again is not where it began
        return "goes down into a folder and up again (..): write the path without that step"
    return _own_code(folder.joinpath(*parts[:up]), "/".join(parts[up:]))


# ------------------------------------------------- wording of a refused setting

_SLOT_MODELS = {"all_answers": AllAnswers, "grpo": Grpo, "ppo": Ppo, "sac": Sac, "custom": Custom}
_PARAM_MODELS = {"all_answers": AllAnswersParams, "grpo": GrpoParams, "ppo": PolicyParams, "sac": PolicyParams}
_DATA_MODELS = {
    "synthetic": SyntheticData,
    "file": FileData,
    "api": ApiData,
    **dict.fromkeys(EXCHANGE_BARS, ExchangeData),
}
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
    if model is None and len(parent) == 3 and parent[0] == "agents" and parent[2] == "env":
        model = Env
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
    if model is None and len(parent) >= 3 and parent[0] == "data":
        inside = {(): _DATA_MODELS.get(parent[2]), ("notes",): Notes, ("window",): Window}
        model = inside.get(parent[3:])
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
    # The same for a source of data and its adapter.
    in_source = len(loc) > 2 and loc[0] == "data" and loc[2] in ADAPTER_NAMES
    parts = [str(part) for part in (loc[:3] + loc[4:] if in_slot else loc[:2] + loc[3:] if in_source else loc)]

    if kind == "value_error" and isinstance(ctx.get("error"), _At):
        parts.extend(ctx["error"].path)
        message = ctx["error"].message
    elif kind == "union_tag_not_found" and loc[:1] == ("data",):
        parts.append("adapter")
        message = f"is required: {', '.join(ADAPTER_NAMES[:-1])} or {ADAPTER_NAMES[-1]}"
    elif kind == "union_tag_invalid" and loc[:1] == ("data",):
        parts.append("adapter")
        message = f"must be one of {', '.join(ADAPTER_NAMES)}, not {ctx.get('tag')!r}"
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
    elif kind == "string_pattern_mismatch" and loc[:1] == ("data",):
        message = SOURCE_NAME_RULE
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
