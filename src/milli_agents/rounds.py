"""Rounds on history (RL-7): a slot learns in rounds that walk forward through its data, and each
round's candidate passes the gate (`milli_agents.gate`) before it becomes the best so far.

**Walk forward.** The first round trains on `rounds.first` of the data; each round is then
scored on the next `rounds.window`, the windows end to end. Round *k* trains on the time since
round *k* − 1's window began (the first round on `first`), and replays the older time as
`replay_share` of what it practises. The last `rounds.validation` of a round's new time chooses
the checkpoint. There is a gap of one horizon (rounded up to whole steps) before the validation
part and before the window, so that no reward a part learns from reads the prices of a later
part.

**Each round** starts from the best so far: the base, until a round's candidate is `better`
than its parent on the round's window. Before it trains, the round checks what its window can
prove (`gate.provable`), and that the window has a look left (`gate.Looks`). Its job runs on the
slot's compute target (`milli_agents.targets`), which hands back the parent's and the
candidate's score in each block of the window. A failed job stops the series and says why.

**The series stops** at `rounds.max` rounds; after `stop_after_no_gain` rounds in a row without
`better`; when the data ends before the next window (and the horizon after it); or when a
window cannot prove the slot's `smallest_gain`: collect more data first.

**The series folder** keeps everything: `series.json` (what is trained, from which base, on
which asset), `lineage.json` (every round: its times, its data's digest, parent, candidate and
verdict, the best so far, why the series stopped, and failed rounds), and each round's job
folder under `rounds/`. Running the series again continues it after its last round, and runs a
failed round again; a series continued on other times or other data is refused. The looks are
the configuration's (`series/looks.json` beside it), for every series of it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .config import Config, Rounds, model_kind, seconds, team_answers
from .gate import Looks, answers_spread, compare, provable, trading_spread
from .journal import stamp, utc
from .market import Market, MarketError
from .targets import TargetError, target

SERIES_FORMAT = "milli-agents series, version 1"
LINEAGE_FORMAT = "milli-agents lineage, version 1"
LLM_ALGOS = ("all_answers", "grpo")
POLICY_ALGOS = ("ppo", "sac")
GAIN = {True: 0.001, False: 0.02}  # smallest_gain when the slot gives none: trading, not trading
WAIT_SECONDS = 24 * 3600  # the longest a round's job is waited for
POLL_SECONDS = 5  # how often a target that cannot wait is asked about its job


class RoundsError(MarketError):
    """Why rounds cannot run, said in words."""


Span = tuple[datetime, datetime]


@dataclass(frozen=True)
class Times:
    """The parts of time of one round."""

    round: int
    train: Span
    validation: Span
    earlier: Span | None  # replayed
    window: Span  # scored on

    def as_data(self) -> dict[str, Any]:
        def two(span: Span | None):
            return None if span is None else [stamp(span[0]), stamp(span[1])]

        return {
            "train": two(self.train),
            "validation": two(self.validation),
            "earlier": two(self.earlier),
            "window": two(self.window),
        }


def first_moment(at: datetime, step: str) -> datetime:
    """The first whole step since 1970 (UTC) at or after `at`, as the runtime's moments."""
    from .runtime.run import first_moment as runtime_first

    return runtime_first(at, step)


def walk_forward(start: Any, step: str, horizon: str, rounds: Rounds, count: int) -> list[Times]:
    """The parts of time of the first `count` rounds from `start`, by `rounds`' settings."""
    from milli_rl.scoring import block_steps

    one = timedelta(seconds=seconds(step))
    gap = block_steps(step, horizon) * one
    first_steps = seconds(rounds.first) // seconds(step)
    window_steps = seconds(rounds.window) // seconds(step)
    if window_steps < 1:
        raise RoundsError(f"rounds.window, {rounds.window}, is shorter than one step of {step}")
    s = first_moment(utc(start), step)
    windows = [s + (first_steps + n * window_steps) * one for n in range(count + 1)]
    made = []
    for k in range(1, count + 1):
        a = s if k == 1 else windows[k - 2]
        b = windows[k - 1]
        steps = (b - a - 2 * gap) // one
        checking = max(1, int(steps * rounds.validation))
        training = steps - checking
        if training < 1:
            what = "rounds.first" if k == 1 else "rounds.window"
            raise RoundsError(
                f"round {k} has {max(steps, 0)} steps of {step} to learn from after two gaps of a horizon "
                f"({horizon}): too few for a step of training and one of validation. Make {what} longer"
            )
        train_end = a + training * one
        made.append(
            Times(
                round=k,
                train=(a, train_end),
                validation=(train_end + gap, train_end + gap + checking * one),
                earlier=None if k == 1 else (s, a),
                window=(b, b + window_steps * one),
            )
        )
    return made


def positions_of(role: str) -> tuple[float, ...]:
    """The positions the episodes of a slot are drawn from: a trader learns from holding a full
    short, nothing and a full long; an analyst is not shown a position."""
    return (-1.0, 0.0, 1.0) if role == "trader" else (0.0,)


def smallest_gain(slot: Any) -> float:
    from milli_rl.scoring import trades

    return slot.smallest_gain if slot.smallest_gain is not None else GAIN[trades(slot)]


def can_prove(market: Market, asset: str, slot: Any, window: Span, gate: Any, role: str) -> tuple[float, int]:
    """The smallest gain a block that `window` can show, and its number of blocks. It reads the
    market only: for a slot that trades, how a full long would score block by block; for one
    that does not, how far apart its best and worst answers' rewards are in each episode."""
    from milli_rl.episodes import build
    from milli_rl.scoring import Stretch, block_scores, blocks_of, sequential, trades

    blocks = blocks_of(window[0], window[1], slot.env.step, slot.env.horizon)
    if trades(slot):
        long = sequential(lambda cases: [1.0] * len(cases), Stretch(market, asset, *window), slot, 1)
        spread = trading_spread(block_scores([long], blocks), gate.disagreement)
    else:
        from milli_rl.rewards import every_answer

        answers = getattr(slot, "answers", None)
        if not answers:
            raise RoundsError(
                f"a slot trained by {slot.algo} that does not trade has no fixed answers to judge a window by: "
                "give it a reward that trades (pnl_net)"
            )
        rows = build(market, asset, window[0], window[1], slot.env, positions_of(role), 0, slot.reward).rows
        ranges: list[list[float]] = [[] for _ in blocks]
        starts = [a for a, _ in blocks]
        for row in rows:
            n = max(i for i, a in enumerate(starts) if a <= row.at)
            if row.at < blocks[n][1]:
                known = every_answer(row.as_data(), answers, slot.reward, slot.env, slot.means)
                ranges[n].append(max(known.values()) - min(known.values()))
        spread = answers_spread(ranges, gate.disagreement)
    return provable(spread, len(blocks), looks=gate.looks), len(blocks)


# ----------------------------------------------------------------------------- the series


def _read(path: Path, form: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != form:
        raise RoundsError(f"{path} is not a file of this version ({form})")
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass
class Series:
    """What a run of the series did: its folder, its rounds, the best so far and why it stopped."""

    folder: Path
    rounds: list[dict[str, Any]]
    best: dict[str, Any] | None
    stopped: str

    @property
    def failed(self) -> bool:
        """Whether the series stopped at a round that failed."""
        return bool(self.rounds) and self.rounds[-1]["status"] != "done"


def _what_learns(config: Config, folder: Path, slot_name: str) -> dict[str, Any]:
    """What the series trains, from the configuration: the slot, its agent, the base and the asset."""
    optimize = config.optimize
    if optimize is None or slot_name not in optimize.slots:
        slots = ", ".join(optimize.slots) if optimize and optimize.slots else "none"
        raise RoundsError(f"the configuration has no slot named {slot_name!r} under optimize.slots (slots: {slots})")
    slot = optimize.slots[slot_name]
    agent = config.agents[slot_name]
    if slot.algo == "custom":
        if not slot.reward:
            raise RoundsError(
                f"optimize.slots.{slot_name}.reward is empty: a round of own code is scored by the slot's "
                "rewards, such as [{fn: pnl_net}]"
            )
        if not (folder / slot.code).is_file():
            raise RoundsError(f"optimize.slots.{slot_name}.code: no file {slot.code} beside the configuration")
    if slot.algo in POLICY_ALGOS and agent.role != "trader":
        raise RoundsError(
            f"agents.{slot_name} is an {agent.role}, and a slot trained by {slot.algo} gives a share of the worth "
            "to hold: its agent is the trader (role: trader)"
        )
    if slot.algo == "grpo" and agent.role == "trader":
        raise RoundsError(
            f"agents.{slot_name} is the trader, and a slot trained by grpo writes text: its agent is an analyst"
        )
    if agent.listens_to:
        raise RoundsError(
            f"agents.{slot_name} listens to {', '.join(agent.listens_to)}: a slot that learns cannot listen to "
            "another agent yet (rounds over several agents are step RL-16). Let it read the data itself"
        )
    base = None
    first_parent = None
    if agent.model is not None:
        kind, rest = model_kind(agent.model)
        if slot.algo == "custom" and kind == "onnx":  # own code's artifact may be any file
            kind = "weights"
        if kind != "weights":
            raise RoundsError(
                f"agents.{slot_name}.model is {agent.model!r}: rounds start from a folder of weights (or, for a "
                "language model, a name on the hub), not from a model of kind " + kind
            )
        where = Path(rest) if Path(rest).is_absolute() else folder / rest
        if slot.algo == "custom":
            if not where.exists():
                raise RoundsError(f"agents.{slot_name}.model, {rest}, is not there: the artifact own code starts from")
            first_parent = str(where.resolve())
        elif slot.algo in LLM_ALGOS:
            if (where / "adapter_config.json").is_file():
                raise RoundsError(
                    f"agents.{slot_name}.model, {rest}, is an adapter: rounds start from its base model's folder "
                    "(the series keeps its own candidates)"
                )
            base = str(where.resolve()) if where.exists() else rest  # a folder, or a name on the hub
        else:
            if not where.is_dir():
                raise RoundsError(f"agents.{slot_name}.model, {rest}, is not a folder of a policy's weights")
            first_parent = str(where.resolve())
    elif slot.algo in LLM_ALGOS:
        raise RoundsError(f"agents.{slot_name}.model is required: a language-model slot starts from a base model")
    answers, means = team_answers(config, slot_name)
    judged = slot
    if slot.algo == "custom":  # judged by the agent's answers and what they mean
        judged = SimpleNamespace(algo="custom", env=slot.env, reward=slot.reward, answers=answers, means=means)
        from milli_rl.scoring import trades

        if first_parent is None and not trades(judged):
            raise RoundsError(
                f"agents.{slot_name}.model is required: own code that does not trade has no first parent to be "
                "compared with (a trading slot's is holding nothing). Name the artifact its first round starts from"
            )
    return {
        "name": slot_name,
        "slot": slot,
        "agent": agent,
        "base": base,
        "first_parent": first_parent,
        "answers": answers,
        "means": means,
        "judged": judged,
    }


def _base_key(base: str | None, first_parent: str | None) -> str:
    """The lineage's root, as the looks count it: the base's digest, or a new policy."""
    from milli_rl.trainers import digest_of_path

    for root in (base, first_parent):
        if root is not None:
            return digest_of_path(Path(root)) if Path(root).exists() else f"hub:{root}"
    return "new"


def run(
    config: Config,
    folder: Path,
    series: Path,
    slot_name: str,
    *,
    sources: Mapping[str, Any] | None = None,
    compute: Any = None,
    told: Callable[[str], None] = lambda line: None,
    start: Any = None,
    end: Any = None,
    device: str | None = None,
) -> Series:
    """Run the rounds of `slot_name` on history into the series folder `series`, or continue
    them after its last round. `folder` is the configuration's own; `compute` replaces the
    slot's compute target (for tests); `told` hears a line as each round starts and ends."""
    from .sources import open_sources

    # Absolute, as a job runs in its own folder and reads its parent's path from job.json.
    folder, series = Path(folder).resolve(), Path(series).resolve()
    learns = _what_learns(config, folder, slot_name)
    slot, agent = learns["slot"], learns["agent"]
    optimize = config.optimize
    try:
        compute = compute or target(config.target_of(slot_name))
    except TargetError as error:
        raise RoundsError(str(error)) from None
    market = Market.pull(sources if sources is not None else open_sources(config, folder), start, end)
    assets = agent.assets or list(market.assets)
    if len(assets) != 1:
        raise RoundsError(
            f"agents.{slot_name} decides about {len(assets)} assets ({', '.join(assets)}): rounds train one asset a "
            "slot for now. Name one under agents." + slot_name + ".assets"
        )
    asset = assets[0]
    base_key = _base_key(learns["base"], learns["first_parent"])
    what = {
        "format": SERIES_FORMAT,
        "slot": slot_name,
        "algo": slot.algo,
        "role": agent.role,
        "asset": asset,
        "base": learns["base"],
        "first_parent": learns["first_parent"],
        "lineage_root": base_key,
        "code": slot.code if slot.algo == "custom" else None,
    }
    if (series / "releases.json").exists() and not (series / "lineage.json").exists():
        raise RoundsError(
            f"{series} holds releases but no lineage: rounds would write over the candidates released. Put the "
            "lineage back, or start a series in another folder (--series)"
        )
    known = _read(series / "series.json", SERIES_FORMAT)
    if known is None:
        if series.exists() and any(series.iterdir()):
            raise RoundsError(
                f"{series} is not empty and holds no series: a series is written into a folder of its own"
            )
        _write(series / "series.json", what)
    elif {k: known.get(k) for k in what} != what:
        differ = sorted(k for k in what if known.get(k) != what[k])
        raise RoundsError(f"{series} holds another series: its {', '.join(differ)} differ from this configuration's")
    lineage = _read(series / "lineage.json", LINEAGE_FORMAT) or {
        "format": LINEAGE_FORMAT,
        "rounds": [],
        "best": None,
        "stopped": None,
    }
    # Shared by every series of the configuration: a new series on the same windows does not
    # start the count again.
    looks = Looks(folder / "series" / "looks.json", optimize.gate.looks)
    rounds_settings: Rounds = optimize.rounds
    gain = smallest_gain(slot)
    last_known = market.last(asset)
    gap = timedelta(seconds=seconds(slot.env.horizon))
    if lineage["rounds"] and lineage["rounds"][-1]["status"] != "done":  # begun again, and kept on record
        lineage.setdefault("failed", []).append(_set_aside(lineage["rounds"].pop(), series))
        _write(series / "lineage.json", lineage)  # the folder set aside and its record change together
    done = list(lineage["rounds"])
    _same_rounds(done, market, asset, slot, rounds_settings)
    first = market.first(asset)
    no_gain = 0
    for r in reversed(done):
        if r["verdict"]["verdict"] == "better":
            break
        no_gain += 1
    stopped = None
    while stopped is None:
        k = len(lineage["rounds"]) + 1
        if k > rounds_settings.max:
            stopped = f"rounds.max: {rounds_settings.max} rounds have run"
            break
        if done and no_gain >= rounds_settings.stop_after_no_gain:
            stopped = f"stop_after_no_gain: {no_gain} rounds in a row were not better than their parent"
            break
        ahead = k if k > 1 or rounds_settings.max == 1 else 2  # a window too short is said before round 1 trains
        times = walk_forward(first, slot.env.step, slot.env.horizon, rounds_settings, ahead)[k - 1]
        if times.window[1] + gap > last_known:
            stopped = (
                f"the data ends at {stamp(last_known)}, before round {k}'s window and a horizon after it "
                f"({stamp(times.window[0])} to {stamp(times.window[1] + gap)})"
            )
            break
        could, blocks = can_prove(market, asset, learns["judged"], times.window, optimize.gate, agent.role)
        if could > gain:
            stopped = (
                f"collect more data first: round {k}'s window of {blocks} blocks can prove a gain of {could:.6g} a "
                f"block at the least, and smallest_gain is {gain:g}"
            )
            break
        window_key = (slot_name, base_key, stamp(times.window[0]), stamp(times.window[1]))
        if looks.used(*window_key) >= looks.looks:
            stopped = f"round {k}'s window has used its {looks.looks} looks"
            break
        best = lineage["best"]
        parent = (None if best is None else str(series / best["path"])) or learns["first_parent"]
        if best is not None:
            from milli_rl.trainers import digest_of_path

            if digest_of_path(Path(parent)) != best["digest"]:
                raise RoundsError(
                    f"the best so far, round {best['round']}'s candidate in {parent}, has changed since the gate "
                    "judged it: its digest differs. Put it back, or start a new series"
                )
        told(
            f"round {k}: trains to {stamp(times.validation[1])}, scored {stamp(times.window[0])} to "
            f"{stamp(times.window[1])}, from {'round ' + str(best['round']) if best else 'the base'}"
        )
        record = _one_round(
            k, series, market, asset, slot, agent, learns, times, parent, compute, device, gain, optimize, folder
        )
        if record["status"] == "done":
            look = looks.take(*window_key)
            blocks_said = record.pop("_blocks")
            verdict = compare(
                blocks_said["parent"],
                blocks_said["candidate"],
                gain,
                look=look,
                looks=optimize.gate.looks,
                resamples=optimize.gate.resamples,
                seed=k,
            )
            record["verdict"] = verdict.as_data()
            record["provable"] = could
            done.append(record)
            if verdict.verdict == "better":
                no_gain = 0
                lineage["best"] = {"round": k, "path": record["candidate"], "digest": record["candidate_digest"]}
            else:
                no_gain += 1
            told(f"round {k}: {verdict.verdict}: {verdict.why}")
        lineage["rounds"].append(record)
        if record["status"] != "done":
            stopped = f"round {k} failed: {record['error']}"
        lineage["stopped"] = stopped
        _write(series / "lineage.json", lineage)
    lineage["stopped"] = stopped
    _write(series / "lineage.json", lineage)
    told(f"stopped: {stopped}")
    return Series(series, lineage["rounds"], lineage["best"], stopped)


def _set_aside(failed: dict[str, Any], series: Path) -> dict[str, Any]:
    """A failed round about to run again: its job folder is kept beside it as `failed-N`, and
    its record says so."""
    job = series / "rounds" / f"{failed['round']:03d}" / "job"
    if job.exists():
        n = 1
        while (kept := job.with_name(f"failed-{n}")).exists():
            n += 1
        job.rename(kept)
        failed["kept"] = kept.relative_to(series).as_posix()
        failed["error"] = failed["error"].replace(str(job), str(kept))
    return failed


def _same_rounds(done: list[dict[str, Any]], market: Market, asset: str, slot: Any, rounds: Rounds) -> None:
    """A series continued on other data, or cut into other times, is refused: each round already
    run must have the same times by the configuration, and its data the same digest."""
    if not done:
        return
    cut = walk_forward(market.first(asset), slot.env.step, slot.env.horizon, rounds, len(done))
    horizon = timedelta(seconds=seconds(slot.env.horizon))
    for record, times in zip(done, cut, strict=True):
        if record["times"] != times.as_data():
            raise RoundsError(
                f"round {record['round']} of the series ran on other times than the configuration cuts now (its "
                f"window was {' to '.join(record['times']['window'])}): rounds.first, rounds.window, "
                "rounds.validation, the slot's step or horizon, or where the data starts has changed. Start a new "
                "series"
            )
        if record.get("market_digest") != market.until(times.window[1] + horizon).digest():
            raise RoundsError(
                f"the data round {record['round']} of the series ran on has changed (its digest differs): "
                "start a new series"
            )


def _one_round(k, series, market, asset, slot, agent, learns, times, parent, compute, device, gain, optimize, folder):
    """Write round `k`'s job, run it on `compute`, and read its blocks back."""
    from milli_rl.job import FORMAT
    from milli_rl.scoring import blocks_of
    from milli_rl.trainers import digest_of_path

    job = series / "rounds" / f"{k:03d}" / "job"
    if job.exists():  # a round that did not finish: begun again
        import shutil

        shutil.rmtree(job)
    job.mkdir(parents=True)
    horizon = timedelta(seconds=seconds(slot.env.horizon))
    seen = market.until(times.window[1] + horizon)  # nothing later than the round's rewards read
    digest = seen.write(job / "market.jsonl")
    blocks = blocks_of(times.window[0], times.window[1], slot.env.step, slot.env.horizon)
    spec = {
        "format": FORMAT,
        "slot": json.loads(slot.model_dump_json()),
        "agent": learns["name"],
        "role": agent.role,
        "asset": asset,
        "market": "market.jsonl",
        "market_digest": digest,
        "base": learns["base"],
        "parent": parent,
        "parent_digest": None if parent is None else digest_of_path(Path(parent)),
        "parts": {
            "train": [stamp(times.train[0]), stamp(times.train[1])],
            "validation": [stamp(times.validation[0]), stamp(times.validation[1])],
            "scoring": [stamp(times.window[0]), stamp(times.window[1])],
            "earlier": None if times.earlier is None else [stamp(times.earlier[0]), stamp(times.earlier[1])],
        },
        "blocks": [[stamp(a), stamp(b)] for a, b in blocks],
        "positions": list(positions_of(agent.role)),
        "seed": k,
        "device": device,
    }
    if slot.algo == "custom":  # the code travels in the job, with what its answers mean
        import shutil

        code = job / "code" / Path(slot.code).name
        code.parent.mkdir()
        shutil.copy2(folder / slot.code, code)
        spec.update(
            code=code.relative_to(job).as_posix(),
            code_digest=digest_of_path(code),
            answers=learns["answers"],
            means=learns["means"],
            budget_usd=None if optimize.budget is None else optimize.budget.per_round_usd,
        )
    _write(job / "job.json", spec)
    started = time.monotonic()
    running = compute.submit(job)
    try:
        status = _wait(compute, running, WAIT_SECONDS)
    except BaseException:  # stopped (Ctrl+C): the job is stopped with it, not left running
        compute.stop(running)
        raise
    if status == "running":
        compute.stop(running)
        status = f"still running after {WAIT_SECONDS // 3600} hours, and was stopped"
    record: dict[str, Any] = {
        "round": k,
        "status": "done" if status == "done" else "failed",
        "times": times.as_data(),
        "parent": "base" if parent is None else _relative(parent, series),
        "parent_digest": spec["parent_digest"],
        "market_digest": digest,
        **({"code_digest": spec["code_digest"]} if "code_digest" in spec else {}),  # what own code was judged by
        "smallest_gain": gain,
        "seconds": round(time.monotonic() - started, 3),
    }
    if status != "done":
        failed = job / "out" / "failed.json"
        said = json.loads(failed.read_text(encoding="utf-8"))["error"] if failed.exists() else None
        why = {"failed": "the job failed without saying why", "stopped": "the job was stopped"}.get(status, status)
        record["error"] = said or f"{why}; its log is {job / 'job.log'}"
        return record
    out = compute.fetch(running)
    blocks_said = json.loads((out / "blocks.json").read_text(encoding="utf-8"))
    candidate = out / "candidate"
    record["candidate"] = _relative(str(candidate), series)
    record["candidate_digest"] = digest_of_path(candidate)
    record["kind"] = blocks_said["kind"]
    record["_blocks"] = blocks_said
    return record


def _wait(compute: Any, job: Any, timeout: float) -> str:
    """How the job ended, or `running` after `timeout` seconds. A target that can wait for its
    job (`local`) is let wait; the others are asked every few seconds."""
    if hasattr(compute, "wait"):
        return compute.wait(job, timeout)
    ends = time.monotonic() + timeout
    while (status := compute.status(job)) == "running" and time.monotonic() < ends:
        time.sleep(POLL_SECONDS)
    return status


def _relative(path: str, series: Path) -> str:
    try:
        return Path(path).resolve().relative_to(series.resolve()).as_posix()
    except ValueError:
        return str(path)


def describe(series: Path, as_json: bool = False) -> str:
    """What each round of the series in `series` did, the best so far and why it stopped."""
    lineage = _read(Path(series) / "lineage.json", LINEAGE_FORMAT)
    if lineage is None:
        raise RoundsError(f"{series} holds no series (no lineage.json)")
    if as_json:
        return json.dumps(lineage, indent=2) + "\n"
    out = []
    for r in lineage["rounds"]:
        window = r["times"]["window"]
        head = f"round {r['round']}: scored {window[0]} to {window[1]}, from {r['parent']}"
        if r["status"] != "done":
            out += [head, f"  failed: {r['error']}"]
            continue
        v = r["verdict"]
        out.append(head)
        out.append(f"  {v['verdict']}: {v['why']}")
        out.append(
            f"  {v['blocks']} blocks, look {v['look']}; smallest gain {r['smallest_gain']:g}, the window could prove "
            f"{r['provable']:.6g}"
        )
    for f in lineage.get("failed", []):
        kept = f" (its job is in {f['kept']})" if f.get("kept") else ""
        out.append(f"round {f['round']} failed once and was run again: {f['error']}{kept}")
    best = lineage["best"]
    out.append(f"best so far: round {best['round']}, {best['path']}" if best else "best so far: the base")
    out.append(f"stopped: {lineage['stopped']}" if lineage["stopped"] else "stopped: not yet")
    return "\n".join(out) + "\n"
