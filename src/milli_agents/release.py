"""The paper period, release and roll back (RL-7b).

A round's candidate that the gate called `better` becomes the parent of the next round at once,
but the agents go on running what they ran. They run it only when its owner releases it, after
a paper period:

- **Paper period.** `milli-agents paper <config> --candidate N` runs the team with the slot's
  agent on round N's candidate, trading a paper account of its own, into a journal kept in the
  series folder (`paper/`). Each paper run is recorded in `paper.json`: its journal and the
  journal's digest, its first and last moment, how its clock ran (as time passed, or replayed as
  of a moment), and the version the candidate's decisions carry. A run replayed as of a moment
  must start after the candidate's scoring window and the horizon after it: the paper period
  is time the candidate has not been judged on.
- **Release.** `milli-agents release <config> --round N` makes round N's candidate the version
  the agents run, once the gate called it `better` and its paper runs together cover
  `release.paper_days` days. A paper run counts when it ran to its end without skipping a moment,
  while its journal is unchanged (the same digest), and when every decision of the slot's agent
  in it carries the candidate's version (one version for all its runs). It counts only the
  moments (a step each) at which every asset the agent decided on had new market data: past the
  data's end, or in a hole in it, a run decides on the last price known, which is no time on
  paper. Runs that overlap count their time once.
- **Roll back.** `milli-agents rollback <config>` returns to what the agents ran before the
  current release: the release before it, or the configuration's own model.

A candidate whose files changed since the gate judged it (its digest differs) is not released,
and a release whose files changed is not run. Own code's candidate runs by the copy of the code
the gate judged it with (in its round's job), not by the code beside the configuration now.

`releases.json` in the series folder keeps every release and roll back, and which release is
current. `backtest` and `paper` run the current release of each slot whose series is in the
default folder (`series/<slot>` beside the configuration).
"""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import Config, seconds
from .journal import Journal, stamp, utc
from .market import MarketError

PAPER_FORMAT = "milli-agents paper, version 1"
RELEASES_FORMAT = "milli-agents releases, version 1"
POLICY_ALGOS = ("ppo", "sac")


class ReleaseError(MarketError):
    """Why a candidate cannot be put on paper, released or rolled back, said in words."""


def _ill_formed(function):
    """A file of the series that reads as JSON of the right format but lacks what it should
    hold (edited by hand) is said in words, not as a traceback. A bug of the code would end the
    same way, so the words say both (the error stays chained to its cause)."""

    @functools.wraps(function)
    def said(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (KeyError, IndexError, TypeError) as error:
            raise ReleaseError(
                f"stopped on {type(error).__name__}: {error}. If a file of the series was edited by hand, put it "
                "back as it was written; if none was, this is a bug in milli-agents"
            ) from error

    return said


def _read(path: Path, form: str, empty: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReleaseError(f"{path} cannot be read: {error}") from None
    if not isinstance(data, dict) or data.get("format") != form:
        raise ReleaseError(f"{path} is not a file of this version ({form})")
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def series_of(config: Config, folder: Path, slot: str | None, series: Path | None) -> tuple[str, Path]:
    """The slot named (or the only one) and its series folder (or `series/<slot>` beside the configuration)."""
    slots = list(config.optimize.slots) if config.optimize else []
    name = slot or (slots[0] if len(slots) == 1 else None)
    if name is None or name not in slots:
        listed = ", ".join(slots) if slots else "the configuration has none under optimize.slots"
        raise ReleaseError(f"name the slot with --slot ({listed})")
    found = Path(series) if series is not None else Path(folder) / "series" / name
    said = found / "series.json"
    if said.exists():
        try:
            held = json.loads(said.read_text(encoding="utf-8")).get("slot")
        except (OSError, ValueError, AttributeError) as error:
            raise ReleaseError(f"{said} cannot be read: {error}") from None
        if held != name:
            raise ReleaseError(f"{found} is the series of the slot {held}, not of {name}")
    return name, found


@_ill_formed
def candidate(series: Path, round_number: int) -> dict[str, Any]:
    """Round `round_number`'s record from the series' lineage: a round that finished."""
    path = Path(series) / "lineage.json"
    if not path.exists():
        raise ReleaseError(f"{series} holds no series (no lineage.json)")
    try:
        rounds = {r["round"]: r for r in json.loads(path.read_text(encoding="utf-8"))["rounds"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ReleaseError(f"{path} cannot be read: {type(error).__name__}: {error}") from None
    if round_number not in rounds:
        raise ReleaseError(f"{series} has no round {round_number} (rounds: {', '.join(map(str, rounds)) or 'none'})")
    record = rounds[round_number]
    if record["status"] != "done":
        raise ReleaseError(f"round {round_number} failed: it has no candidate")
    return record


@_ill_formed
def model_of(series: Path, record: dict[str, Any], algo: str) -> Path | tuple[Path, Path]:
    """What the agent runtime runs for a round's candidate: the folder of an adapter, a policy's
    `policy.onnx`, or for own code its artifact and the copy of the code the gate judged it with
    (the runtime's `models`). A candidate whose files changed since the gate judged it is refused."""
    from milli_rl.trainers import digest_of_path

    path = (Path(series) / record["candidate"]).resolve()
    if not path.exists() or digest_of_path(path) != record["candidate_digest"]:
        raise ReleaseError(
            f"round {record['round']}'s candidate in {path} is not the one the gate judged: its files are missing "
            "or changed (its digest differs)"
        )
    if algo == "custom":
        job = Path(series) / "rounds" / f"{record['round']:03d}" / "job"
        try:
            code = job / json.loads((job / "job.json").read_text(encoding="utf-8"))["code"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ReleaseError(f"round {record['round']}'s job, {job}, cannot be read: {error}") from None
        if not code.is_file() or digest_of_path(code) != record.get("code_digest"):
            raise ReleaseError(
                f"the own code round {record['round']}'s candidate was judged with, {code}, is missing or changed "
                "(its digest differs)"
            )
        return path, code.resolve()
    return path / "policy.onnx" if algo in POLICY_ALGOS else path


@_ill_formed
def released_models(config: Config, folder: Path, but: str | None = None) -> dict[str, tuple[Any, int]]:
    """For each slot (but `but`) whose series in the default folder has a current release: what
    its agent runs, and the round it came from."""
    found: dict[str, tuple[Any, int]] = {}
    for name, slot in (config.optimize.slots if config.optimize else {}).items():
        if name == but:
            continue
        series = Path(folder) / "series" / name
        releases = _read(series / "releases.json", RELEASES_FORMAT, {})
        current = releases.get("current")
        if current is None:
            continue
        try:
            chosen = releases["releases"][current]
            record = candidate(series, chosen["round"])
            same = chosen["candidate_digest"] == record["candidate_digest"] and chosen.get("code_digest") == record.get(
                "code_digest"
            )
        except (KeyError, IndexError, TypeError) as error:
            raise ReleaseError(f"{series / 'releases.json'} cannot be read: {type(error).__name__}: {error}") from None
        if not same:
            raise ReleaseError(
                f"the release of {name}, round {chosen['round']}, is not the candidate its lineage names now (their "
                "digests differ): roll it back, or put the series back"
            )
        found[name] = (model_of(series, record, slot.algo), chosen["round"])
    return found


@_ill_formed
def check_paper_start(config: Config, slot: str, record: dict[str, Any], start: datetime) -> None:
    """A paper run replayed as of `start` must begin after the candidate's window and a horizon."""
    horizon = timedelta(seconds=seconds(config.optimize.slots[slot].env.horizon))
    judged_until = utc(record["times"]["window"][1]) + horizon
    if start < judged_until:
        raise ReleaseError(
            f"round {record['round']}'s candidate was judged on its window up to {stamp(judged_until)} "
            f"(with the horizon after it): a paper period replayed as of {stamp(start)} would run on that time "
            "again. Start it later, or as time passes"
        )


@_ill_formed
def record_paper(
    series: Path, record: dict[str, Any], journal: Path, ran: Any, version: str, clock: str, agent: str
) -> dict[str, Any]:
    """Add a paper run of a candidate to the series' `paper.json`, and say what was added."""
    path = Path(series) / "paper.json"
    data = _read(path, PAPER_FORMAT, {"format": PAPER_FORMAT, "runs": []})
    with Journal(journal, create=False) as kept:
        digest = kept.digest()
        made = kept.decisions(agent)
    decisions = len(made)
    assets = {d.asset for d in made}
    moments = sorted(set.intersection(*(set(ran.fresh.get(a, ())) for a in assets))) if assets else []
    step = timedelta(seconds=seconds(ran.step))
    fresh: list[list[datetime]] = []
    for at in moments:  # a step each, joined where they meet
        if fresh and fresh[-1][1] == at:
            fresh[-1][1] = at + step
        else:
            fresh.append([at, at + step])
    run = {
        "round": record["round"],
        "candidate_digest": record["candidate_digest"],
        "version": version,
        "agent": agent,
        "journal": _relative(journal, series),
        "journal_digest": digest,
        "start": stamp(ran.start),
        "end": stamp(ran.end),
        "clock": clock,
        "decisions": decisions,
        "moments": ran.moments,
        "skipped": ran.skipped,
        "failed": bool(ran.failed),
        "stopped": ran.stopped or None,
        "fresh": [[stamp(a), stamp(min(b, ran.end))] for a, b in fresh],  # when its assets had new data
    }
    data["runs"].append(run)
    _write(path, data)
    return run


@_ill_formed
def paper_days(series: Path, record: dict[str, Any], slot: str) -> tuple[float, list[dict[str, Any]], list[str]]:
    """How many days the paper runs of round `record`'s candidate cover together, the time new
    market data reached only and overlaps once; the runs that count; and why each of the others
    does not count (or counts less than it ran)."""
    data = _read(Path(series) / "paper.json", PAPER_FORMAT, {"runs": []})
    counted, why = [], []
    try:
        runs = [run for run in data["runs"] if run["round"] == record["round"]]
        for run in runs:
            name = run["journal"]
            if run["agent"] != slot:
                why.append(f"{name}: ran {run['agent']}, not {slot}")
                continue
            if run["candidate_digest"] != record["candidate_digest"]:
                why.append(f"{name}: ran another candidate of round {run['round']}")
                continue
            if run["failed"] or run["stopped"]:
                why.append(f"{name}: stopped ({run['stopped'] or 'failed'})")
                continue
            if run["skipped"]:
                why.append(
                    f"{name}: skipped {run['skipped']} moments the clock was already past (a machine that slept)"
                )
                continue
            if not run["decisions"]:
                why.append(f"{name}: {run['agent']} made no decision")
                continue
            if run.get("fresh") is None:
                why.append(f"{name}: written by an earlier version, which did not record when new data came")
                continue
            fresh = [(utc(a), utc(b)) for a, b in run["fresh"]]
            if not fresh:
                why.append(f"{name}: no new market data came while it ran (the data ends before {run['start']})")
                continue
            journal = (Path(series) / name) if not Path(name).is_absolute() else Path(name)
            if not journal.exists():
                why.append(f"{name}: the journal is not there")
                continue
            with Journal(journal, create=False) as kept:
                if kept.digest() != run["journal_digest"]:
                    why.append(f"{name}: the journal has changed since the run")
                    continue
                versions = {d.version for d in kept.decisions(run["agent"])}
            if versions != {run["version"]}:
                why.append(f"{name}: not every decision of {run['agent']} was the candidate's")
                continue
            had = sum((b - a for a, b in fresh), timedelta(0))
            if had < utc(run["end"]) - utc(run["start"]):
                ran_for = (utc(run["end"]) - utc(run["start"])) / timedelta(days=1)
                why.append(
                    f"{name}: counts {had / timedelta(days=1):.2f} of its {ran_for:.2f} days, when new market data came"
                )
            counted.append({**run, "_fresh": fresh})
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseError(f"{Path(series) / 'paper.json'} cannot be read: {type(error).__name__}: {error}") from None
    if len({run["version"] for run in counted}) > 1:  # one candidate, one version: the latest run's
        latest = counted[-1]["version"]
        why += [
            f"{run['journal']}: ran version {run['version']}, not {latest}"
            for run in counted
            if run["version"] != latest
        ]
        counted = [run for run in counted if run["version"] == latest]
    spans = sorted(span for r in counted for span in r.pop("_fresh"))
    covered, reach = timedelta(0), None
    for a, b in spans:
        if reach is None or a > reach:
            covered, reach = covered + (b - a), b
        elif b > reach:
            covered, reach = covered + (b - reach), b
    return covered / timedelta(days=1), counted, why


@_ill_formed
def release(config: Config, slot: str, series: Path, round_number: int, now: datetime) -> dict[str, Any]:
    """Release round `round_number`'s candidate: the agents run it from now on."""
    record = candidate(series, round_number)
    model_of(series, record, config.optimize.slots[slot].algo)  # its files are those judged
    path = Path(series) / "releases.json"
    data = _read(path, RELEASES_FORMAT, {"format": RELEASES_FORMAT, "releases": [], "history": [], "current": None})
    if _round(data, data["current"]) == round_number:
        raise ReleaseError(f"round {round_number}'s candidate is the release the agents run already")
    if record["verdict"]["verdict"] != "better":
        raise ReleaseError(
            f"round {round_number}'s candidate is {record['verdict']['verdict']}, not better than its parent: "
            "only a candidate the gate called better is released"
        )
    needed = config.optimize.release.paper_days
    days, counted, why = paper_days(series, record, slot)
    if days < needed:
        said = f"; not counted: {'; '.join(why)}" if why else ""
        raise ReleaseError(
            f"round {round_number}'s candidate has {days:.2f} of the {needed} days on paper it needs before release "
            f"(milli-agents paper <config> --candidate {round_number}){said}"
        )
    data["releases"].append(
        {
            "round": round_number,
            "candidate": record["candidate"],
            "candidate_digest": record["candidate_digest"],
            "code_digest": record.get("code_digest"),  # own code: the code it was judged with
            "at": stamp(now),
            "paper_days": round(days, 4),
            "paper": [r["journal"] for r in counted],
            "before": data["current"],  # what ran before it, which a roll back returns to
        }
    )
    before = data["current"]
    data["current"] = len(data["releases"]) - 1
    data["history"].append({"at": stamp(now), "did": "release", "round": round_number, "before": _round(data, before)})
    _write(path, data)
    return data["releases"][-1]


@_ill_formed
def rollback(series: Path, now: datetime) -> int | None:
    """Return to what ran before the current release, and say its round; None when that is the
    configuration's own model."""
    path = Path(series) / "releases.json"
    data = _read(path, RELEASES_FORMAT, {})
    if data.get("current") is None:
        raise ReleaseError(f"{series} has no release to roll back: the agents run the configuration's own model")
    was = data["current"]
    data["current"] = data["releases"][was]["before"]
    data["history"].append(
        {"at": stamp(now), "did": "rollback", "round": _round(data, data["current"]), "before": _round(data, was)}
    )
    _write(path, data)
    return _round(data, data["current"])


def _round(data: Mapping[str, Any], index: int | None) -> int | None:
    return None if index is None else data["releases"][index]["round"]


def _relative(path: Path, series: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(series).resolve()).as_posix()
    except ValueError:  # outside the series: kept whole, so that it is found from anywhere
        return str(Path(path).resolve())
