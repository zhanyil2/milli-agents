"""The trainers of the RL core, and one round: train a candidate from a parent and score both.

| `algo` | What it trains | Module | Extra |
|---|---|---|---|
| `all_answers` | A LoRA adapter on a language model whose answer is one of a few choices | `all_answers` | `rl-llm` |
| `grpo` | A LoRA adapter on a language model that writes text (an option, not a default) | `grpo` | `rl-llm` |
| `ppo`, `sac` | A policy over numbers on the replayed market, step by step | `policy` | `rl-policy` |

Each trainer starts from a parent (the base model, or an earlier round's candidate), mixes in
a share of earlier rounds' episodes or stretches (`replay_share`), lets a validation slice
choose the checkpoint (the parent itself included, so a round never returns weights that do
worse there than its parent), and writes the candidate as safetensors with no pickle (a
policy also as ONNX, which the agent runtime runs). A
language-model slot also samples the episodes a pattern report marks as losing more often
(`weights`). Each records the turnover and the spread of its answers on the validation slice,
and the all-answers update and GRPO the share of their steps that had no gradient (None for
PPO and SAC, whose every step has one).

`run_round` does one round as the plan's job does: it scores the parent, trains, writes the
candidate, loads it back from what was written and scores it on the same window, in single
states and in a sequential replay (`milli_rl.scoring`), and writes `round.json`.

With `MILLI_PROGRESS=1` the all-answers update and GRPO print a `milli-progress` line of JSON every
step or so (`progress`), which a job's client reads to follow the reward curve while a round trains.

The heavy libraries are extras, imported only when a trainer runs: `python -m pip install
'milli-agents[rl-llm]'` or `'milli-agents[rl-policy]'`. Without them, the rest of the package
works and a trainer says which extra it needs.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from milli_agents.config import seconds
from milli_agents.journal import stamp
from milli_agents.market import MarketError

from ..episodes import Episode
from ..scoring import Scores, Stretch, paired, sequential, single, trades

ROUND_FORMAT = "milli-agents round, version 1"
LLM_ALGOS = ("all_answers", "grpo")
POLICY_ALGOS = ("ppo", "sac")
ROLES = ("analyst", "trader")  # an agent's role in the agent runtime: the trader places the orders
EXTRAS = {
    "rl-llm": ("torch", "transformers", "peft", "safetensors", "accelerate", "datasets", "trl"),
    "rl-policy": ("torch", "stable_baselines3", "gymnasium", "safetensors", "onnx", "onnxscript", "onnxruntime"),
}
LIBRARIES = (  # as their packages are named: what a round's record lists the versions of
    "accelerate",
    "datasets",
    "gymnasium",
    "numpy",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "peft",
    "safetensors",
    "stable-baselines3",
    "tokenizers",
    "torch",
    "transformers",
    "trl",
)


PROGRESS_ENV = "MILLI_PROGRESS"  # "1": the language-model trainers print a progress line a step or so
PROGRESS_MARK = "milli-progress "
PROGRESS_POINTS = 100  # reward lines a round prints at most, besides those of its looks at the validation slice


def progress(trainer: str, step: int, steps: int, **values: Any) -> None:
    """Print `milli-progress` and a line of JSON when `MILLI_PROGRESS` is 1, so that a job's client can
    follow a round's reward curve while it trains: the trainer, the step, the round's steps and
    `values` (the batch's reward, a validation score), each a number or null where it is none or
    not a finite number. Without the variable nothing is printed. `round.json` keeps the same curve."""
    if os.environ.get(PROGRESS_ENV) != "1":
        return
    if not isinstance(step, int) or not isinstance(steps, int):
        raise TypeError("a progress line's step and steps are whole numbers")
    said: dict[str, Any] = {"trainer": trainer, "step": step, "steps": steps}
    for name, value in values.items():
        try:
            number = None if value is None else float(value)
        except OverflowError:  # an int past any float
            number = None
        said[name] = number if number is not None and math.isfinite(number) else None
    print(PROGRESS_MARK + json.dumps(said, sort_keys=True, allow_nan=False), flush=True)


def shown_every(steps: int) -> int:
    """Every how many steps a round prints its batch's reward: at most `PROGRESS_POINTS` lines."""
    return max(1, math.ceil(steps / PROGRESS_POINTS))


class TrainingError(MarketError):
    """What a trainer cannot do, said in words."""


def need(extra: str, *modules: str, what: str = "this trainer") -> list[Any]:
    """The modules, imported; or a TrainingError naming the extra that brings them."""
    found = []
    for name in modules:
        try:
            found.append(importlib.import_module(name))
        except ImportError as error:
            raise TrainingError(
                f"{what} needs the {extra} extra ({error.name or name} is not installed): "
                f"python -m pip install 'milli-agents[{extra}]'"
            ) from None
    return found


def pick_device(torch: Any, wanted: str | None = None) -> str:
    """`wanted`, or the first of cuda, mps and cpu that this machine has."""
    if wanted:
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def versions(*packages: str) -> dict[str, str]:
    """The installed version of each package that is installed, read from its metadata: nothing
    is imported, so a library that fails to import cannot stop a round from writing its record."""
    found = {}
    for name in packages:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def digest_of_folder(folder: Path) -> str:
    """`sha256:` and the hash of every file's name and bytes in `folder`, in order of name.
    Hidden files and folders (.DS_Store, .cache) are left out, as the agent runtime leaves them
    out of a model's version: a look in Finder does not change what was judged."""
    hashed = hashlib.sha256()
    found = (p for p in Path(folder).rglob("*") if p.is_file())
    for path in sorted(p for p in found if not any(part.startswith(".") for part in p.relative_to(folder).parts)):
        hashed.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        hashed.update(path.read_bytes())
    return f"sha256:{hashed.hexdigest()}"


def digest_of_path(path: Path) -> str:
    """`digest_of_folder` for a folder; for a file (an own-code artifact may be one), the hash of
    its name and bytes, as a folder holding only it would hash."""
    path = Path(path)
    if path.is_dir():
        return digest_of_folder(path)
    hashed = hashlib.sha256()
    hashed.update(path.name.encode("utf-8") + b"\0")
    hashed.update(path.read_bytes())
    return f"sha256:{hashed.hexdigest()}"


@dataclass(frozen=True)
class Round:
    """What `run_round` did: its record, as written to `round.json`, and the parent's and the
    candidate's scores, each by kind (`single`, and `sequential` for a slot that trades)."""

    record: dict[str, Any]
    parent: dict[str, Scores]
    candidate: dict[str, Scores]


def _parent_of(parent: Path | None) -> dict[str, Any] | str:
    return "base" if parent is None else {"path": str(parent), "digest": digest_of_folder(Path(parent))}


def _times(parts: Any) -> list[Any]:
    """The moments a part of a round covers: each episode's, or a stretch's start and end."""
    if isinstance(parts, Stretch):
        return [parts.start, parts.end]
    found = []
    for part in parts:
        found += [part.start, part.end] if isinstance(part, Stretch) else [part.at]
    return found


def check_order(slot: Any, train: Any, validation: Any, scoring_rows: Any, scoring: Any, earlier: Any = ()) -> None:
    """A TrainingError unless the round's parts follow one another in time: validation after
    training (and after earlier rounds' replayed parts) and scoring after validation, each by a
    horizon for episodes, whose rewards read the prices of a horizon after them. Otherwise the
    checkpoint is chosen, or the candidate scored, on prices it trained on. `slices` cuts a
    stretch of time so."""
    horizon = timedelta(seconds=seconds(slot.env.horizon))

    def last(parts: Any) -> Any:
        if isinstance(parts, Stretch) or (parts and all(isinstance(p, Stretch) for p in parts)):
            return max(_times(parts))  # a stretch's rewards stop at its end
        return max(_times(parts)) + horizon

    checks = [("the training part", train, "the validation part", validation)]
    if earlier:
        checks.append(("earlier rounds' replayed part", earlier, "the validation part", validation))
    for later, name in (
        (scoring_rows, "the scoring episodes"),
        ([scoring] if scoring is not None else [], "the scoring stretch"),
    ):
        if later:
            checks.append(("the validation part", validation, name, later))
    for before_name, before, after_name, after in checks:
        if not _times(before) or not _times(after):
            continue
        reach, start = last(before), min(_times(after))
        if reach > start:
            raise TrainingError(
                f"{before_name} reads prices up to {stamp(reach)}, after {after_name} starts at {stamp(start)}: the "
                "parts of a round must follow one another in time, a horizon apart (milli_rl.scoring.slices cuts them)"
            )


def run_round(
    slot: Any,
    out: Path,
    *,
    train: Sequence[Any],
    validation: Any,
    scoring_rows: Sequence[Episode],
    scoring: Stretch | None = None,
    base: Any = None,
    parent: Path | None = None,
    earlier: Sequence[Any] = (),
    weights: Sequence[float] | None = None,
    seed: int = 0,
    accounts: int = 20,
    agent: str = "trader",
    role: str = "trader",
    prompt_of: Any = None,
    device: str | None = None,
) -> Round:
    """One round of `slot`: the parent is scored, a candidate is trained from it and written
    to `out/candidate`, loaded back from there and scored on the same window, and everything is
    written to `out/round.json`.

    For a language-model slot, `base` is the base model's folder (or hub name), `parent` an
    earlier round's candidate folder or None for the base itself, and `train`, `validation`
    and `earlier` are episodes. For a policy slot, `parent` is an earlier candidate folder or
    None for a new policy, and `train` and `earlier` are stretches and `validation` a stretch.
    Both are scored on `scoring_rows` (single states) and, for a slot that trades, by a
    sequential replay of `scoring` cut into `accounts` paper accounts. A language-model slot is
    asked as the agent runtime asks the slot of `agent`, whose role is `role` (`llm.asking`):
    only a trader is shown the account's position. `prompt_of` asks otherwise. A round refuses
    a role the runtime would not run the slot in: a policy gives the trader's share, and a slot
    trained by grpo writes text, which only an analyst does."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise TrainingError(f"{out} is not empty: a round writes into a folder of its own")
    if role not in ROLES:
        raise TrainingError(f"role {role!r}: an agent's role is analyst or trader")
    if slot.algo in POLICY_ALGOS and role != "trader":
        raise TrainingError(
            f"a slot trained by {slot.algo} gives a share of the worth to hold: its agent is the trader"
        )
    if slot.algo == "grpo" and role == "trader":
        raise TrainingError(
            "a slot trained by grpo writes text, and a trader answers with a position: its agent is an analyst"
        )
    if weights is not None and slot.algo in POLICY_ALGOS:
        raise TrainingError(
            "weights choose the episodes a language-model slot trains on: a policy slot trains on stretches"
        )
    check_order(slot, train, validation, scoring_rows, scoring, earlier)
    started = time.monotonic()
    parent = None if parent is None else Path(parent)
    if slot.algo in LLM_ALGOS:
        from . import llm

        prompt_of = prompt_of or llm.asking(agent, role)
        model = llm.load(base, parent, slot.params, device=device, seed=seed)
        decide = llm.decider(model, slot, prompt_of)
        trainer = importlib.import_module(f".{slot.algo}", __name__)
        record_args = {"earlier": earlier, "weights": weights, "seed": seed, "prompt_of": prompt_of}
    elif slot.algo in POLICY_ALGOS:
        from . import policy

        # policy.onnx is written after training: a missing exporter is said before, not after.
        need("rl-policy", "onnx", "onnxscript", "onnxruntime", what="a policy slot")
        model = policy.load(slot, parent, device=device, seed=seed)
        decide = policy.decider(model)
        trainer = policy
        record_args = {"earlier": earlier, "seed": seed}
    else:
        raise TrainingError(f"a slot trained by {slot.algo} is trained by its own code, not here")
    before = _scores(decide, slot, scoring_rows, scoring, accounts)
    trained = trainer.train(model, slot, train, validation, **record_args)
    candidate = out / "candidate"
    trained.save(candidate)
    del model, decide
    if slot.algo in LLM_ALGOS:
        again = llm.load(base, candidate, slot.params, device=device, seed=seed)
        decide = llm.decider(again, slot, prompt_of)
    else:
        again = policy.load(slot, candidate, device=device, seed=seed)
        decide = policy.decider(again)
    after = _scores(decide, slot, scoring_rows, scoring, accounts)
    record = {
        "format": ROUND_FORMAT,
        "algo": slot.algo,
        "slot": json.loads(slot.model_dump_json()),
        "base": None if base is None or not isinstance(base, (str, Path)) else str(base),
        "parent": _parent_of(parent),
        "candidate": {"path": "candidate", "digest": digest_of_folder(candidate)},
        "seed": seed,
        "agent": agent,
        "role": role,
        "prompt": None if prompt_of is None else getattr(prompt_of, "__qualname__", repr(prompt_of)),
        "training": trained.record,
        "scores": {"parent": _as_data(before), "candidate": _as_data(after)},
        "differences": {
            kind: paired(before[kind].units, after[kind].units, seed=seed).as_data() for kind in before if kind in after
        },
        "seconds": round(time.monotonic() - started, 3),
        "libraries": versions(*LIBRARIES),
    }
    (out / "round.json").write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", "utf-8")
    return Round(record, before, after)


def _scores(decide, slot, rows, stretch, accounts) -> dict[str, Any]:
    scores = {"single": single(decide, rows, slot)}
    if stretch is not None and trades(slot):
        scores["sequential"] = sequential(decide, stretch, slot, accounts)
    return scores


def _as_data(scores: dict[str, Any]) -> dict[str, Any]:
    return {kind: s.as_data() for kind, s in scores.items()}
