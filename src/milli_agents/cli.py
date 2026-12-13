"""The command line: `milli-agents check | show | init | data | replay | journal | backtest | paper | rounds |
series`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, dump_yaml, load_config, seconds
from .journal import KINDS, Journal, JournalError, digest_of, stamp, utc
from .market import MarketError
from .replay import load_day, replay, sample_day
from .runtime.models import ModelError
from .runtime.team import RunError
from .sources import DataError, open_sources, written

SAMPLE = ("milli-agents.yaml", "my_rl/policy.py")
# Each sample: the files it writes, as the template's path and the path written.
SAMPLES = {
    "default": tuple((name, name) for name in SAMPLE),
    "two-agents": (("two_agents/milli-agents.yaml", "milli-agents.yaml"),),
    "learning": (("learning/milli-agents.yaml", "milli-agents.yaml"),),
}
TINY_BASE = "tiny-base"  # the learning sample's model, made by init beside its configuration


class SampleNotWritten(Exception):
    """Why `write_sample` wrote nothing."""


def write_sample(folder: Path, sample: str = "default") -> list[Path]:
    """Write a sample's files into `folder`: the default sample is a configuration and its
    own-code file. All of them, or none. Raises `SampleNotWritten` when one of them is
    already there or cannot be written."""
    files = SAMPLES[sample]
    targets = [folder.joinpath(*written_as.split("/")) for _, written_as in files]
    made: list[Path] = []  # the files and folders this call created, in that order
    try:
        # A link counts even when it leads nowhere: writing would go through it to somewhere else.
        present = [str(target) for target in targets if target.exists() or target.is_symlink()]
        if present:
            raise SampleNotWritten(f"already exists: {', '.join(present)}. Nothing was written.")
        for (name, _), target in zip(files, targets, strict=True):
            source = resources.files("milli_agents") / "templates"
            for part in name.split("/"):
                source = source / part
            for missing in _missing_folders(target.parent):
                missing.mkdir()
                made.append(missing)
            made.append(target)
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    except OSError as error:
        left = _take_back(made)
        why = f"cannot write {error.filename or folder}: {error.strerror or type(error).__name__}"
        after = f"Left behind: {', '.join(left)}." if left else "Nothing was written."
        raise SampleNotWritten(f"{why}. {after}") from None
    return targets


def _missing_folders(folder: Path) -> list[Path]:
    """The folders on the way to `folder` that are not there yet, outermost first."""
    missing: list[Path] = []
    while not folder.exists() and folder != folder.parent:
        missing.append(folder)
        folder = folder.parent
    return missing[::-1]


def _take_back(made: list[Path]) -> list[str]:
    """Remove what a failed `write_sample` created. Returns what could not be removed."""
    left: list[str] = []
    for path in reversed(made):
        try:
            if path.is_dir():
                path.rmdir()
            elif path.is_file():
                path.unlink()
        except OSError:
            left.append(str(path))
    return left


def _check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"{args.config} is valid.")
    print(f"  mode: {config.mode}")
    print(f"  agents: {', '.join(config.agents)}")
    optimize = config.optimize
    if optimize is None or not optimize.slots:
        print("  learning: none")
        return 0
    learning = [f"{name} ({slot.algo} on {config.target_of(name)})" for name, slot in optimize.slots.items()]
    print(f"  learning: {', '.join(learning)}")
    print(f"  rounds: at most {optimize.rounds.max}, then one every {optimize.rounds.then_every}")
    if optimize.budget is not None:
        print(f"  budget: ${optimize.budget.per_round_usd:g} a round, ${optimize.budget.total_usd:g} in total")
    return 0


def _show(args: argparse.Namespace) -> int:
    data = load_config(args.config).to_dict()

    def text(ascii_only: bool) -> str:
        if args.json:
            return json.dumps(data, indent=2, ensure_ascii=ascii_only) + "\n"
        return dump_yaml(data, ascii_only=ascii_only)

    # Sent to a file or a pipe, the output is ASCII, with every other character as an escape.
    # What a redirected console does to other characters differs by system and by shell
    # (Windows PowerShell re-encodes them), and ASCII is the same configuration through all
    # of them. A screen that can show the characters gets them as they were written.
    as_written = text(ascii_only=False)
    sys.stdout.write(as_written if sys.stdout.isatty() and _can_show(sys.stdout, as_written) else text(ascii_only=True))
    return 0


def _can_show(stream, text: str) -> bool:
    try:
        text.encode(stream.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _init(args: argparse.Namespace) -> int:
    if args.sample == "learning":
        return _init_learning(args)
    try:
        written = write_sample(args.folder, args.sample)
    except SampleNotWritten as why:
        print(why, file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    then = "backtest" if args.sample == "two-agents" else "check"
    print(f"next: milli-agents {then} {written[0]}")
    return 0


def _init_learning(args: argparse.Namespace) -> int:
    """The learning sample: its configuration, and the tiny model its trader starts from, made
    from the sample's own prompts. Both, or neither."""
    from milli_rl.tiny import base, prompts_of
    from milli_rl.trainers import TrainingError, need

    try:
        need("rl-llm", "torch", "transformers", "tokenizers", what="the learning sample's tiny model")
    except TrainingError as why:
        print(f"{why}. Nothing was written.", file=sys.stderr)
        return 2
    model = args.folder / TINY_BASE
    if model.exists() or model.is_symlink():
        print(f"already exists: {model}. Nothing was written.", file=sys.stderr)
        return 2
    try:
        written = write_sample(args.folder, "learning")
    except SampleNotWritten as why:
        print(why, file=sys.stderr)
        return 2
    try:
        config = load_config(written[0])
        base(model, prompts_of(config, args.folder, "trader"), seed=0)
    except BaseException:
        import shutil

        shutil.rmtree(model, ignore_errors=True)
        _take_back(written)
        raise
    print(f"wrote {written[0]}")
    print(f"made {model}, a tiny model for the trader to start from")
    print(f"next: milli-agents rounds {written[0]}")
    return 0


def _data(args: argparse.Namespace) -> int:
    """What each source of a configuration gives: how much, known from when to when, under
    which terms, and the digest of it, which is the same on every machine for the same data."""
    if args.config is not None:
        config, folder, named = load_config(args.config), args.config.parent, str(args.config)
    else:
        sample = resources.files("milli_agents") / "templates" / SAMPLE[0]
        config, folder, named = load_config(sample), None, "the sample configuration"
    if args.start is not None and args.end is not None and args.end < args.start:
        print(f"milli-agents data: --end, {stamp(args.end)}, is before --start, {stamp(args.start)}", file=sys.stderr)
        return 2
    sources = open_sources(config, folder)
    if not sources:
        print(f"{named} names no data: it has no data section.")
        return 0
    print(f"Data of {named}.")
    for name, source in sources.items():
        bars, items = source.bars(args.start, args.end), source.items(args.start, args.end)
        print(f"  {name} ({source.adapter})")
        print(f"    terms: {source.terms.line()}")
        print(f"    bars: {_stretch(bars)}")
        print(f"    items: {_stretch(items)}")
        print(f"    digest: {digest_of(written(bars, items))}")
    return 0


def _stretch(records: list) -> str:
    if not records:
        return "0"
    return f"{len(records)}, known from {stamp(records[0].at)} to {stamp(records[-1].at)}"


def _moment(text: str):
    try:
        return utc(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} {error}") from None


def _counts(counts: dict[str, int]) -> None:
    by_kind = ", ".join(f"{kind}s {counts[kind]}" for kind in KINDS)
    print(f"  decisions: {counts['decisions']}")
    print(f"  outcomes: {sum(counts[kind] for kind in KINDS)} ({by_kind})")


def _replay(args: argparse.Namespace) -> int:
    recorded = load_day(args.folder) if args.folder is not None else sample_day()
    with Journal(args.journal) as journal:
        done = replay(recorded, journal)
        with journal.reading():
            counts, digest = journal.counts(), journal.digest()
    print(f"Replayed {recorded.name}, {stamp(recorded.day.start)} to {stamp(recorded.day.end)}.")
    _counts(counts)
    print(f"  new this time: {done.decisions} decisions, {done.outcomes} outcomes")
    print(f"  waiting for later data: {done.waiting}")
    lists = (
        ("could not be joined", done.without),
        ("not what the journal recorded, which was kept as recorded", done.differs),
    )
    for title, lines in lists:
        if lines:
            print(f"  {title}: {len(lines)}")
            for line in lines[:10]:
                print(f"    {line}")
            if len(lines) > 10:
                print(f"    and {len(lines) - 10} more")
    print(f"  digest: {digest}")
    return 1 if done.differs else 0


def _journal(args: argparse.Namespace) -> int:
    # Read as one state, so that the digest printed is the hash of the lines written even
    # while another program is adding to the journal.
    with Journal(args.file, create=False) as journal, journal.reading():
        counts, lines = journal.counts(), journal.export()
    digest = digest_of(lines)
    if args.export is not None:
        # Written here, not printed for the shell to redirect: Windows would turn each line
        # end into two characters, and the file's hash would no longer be the digest.
        try:
            with args.export.open("xb") as export:
                export.write(lines.encode("ascii"))
        except FileExistsError:
            print(f"already exists: {args.export}. Nothing was written.", file=sys.stderr)
            return 2
        except OSError as error:
            print(f"cannot write {args.export}: {error.strerror or type(error).__name__}", file=sys.stderr)
            return 2
        print(f"wrote {args.export}")
    print(f"{args.file}")
    _counts(counts)
    print(f"  digest: {digest}")
    return 0


HISTORY = (
    "how much data before the start is pulled from every source; left out: data at hand (a file, made-up "
    "data) whole, and a source asked for a stretch from as far back as the agents' bars_shown take"
)


def _duration(text: str) -> str:
    try:
        seconds(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r}: {error}") from None
    return text


def _ran(args: argparse.Namespace, ran, how: str) -> None:
    print(f"{how} {stamp(ran.start)} to {stamp(ran.end)}, every {ran.step}.")
    print(f"  moments: {ran.moments}")
    print(f"  decisions: {ran.decisions}")
    print(f"  orders: {ran.orders}, filled {ran.filled}")
    print(f"  worth: {ran.worth:,.2f} from {ran.cash:,.2f} ({ran.worth / ran.cash - 1:+.2%})")
    print(f"  outcomes: {ran.outcomes}, waiting for later data {ran.waiting}")
    if ran.skipped:
        print(f"  skipped: {ran.skipped} moments the clock was already past")
    if ran.stopped:
        print(f"  stopped: {ran.stopped}")
    if ran.most_held * ran.assets > 1:
        print(
            f"  leverage: the trader can hold up to {ran.most_held * ran.assets:g} times the worth, "
            f"{ran.most_held:g} of it in each of {ran.assets} assets"
        )
    print(f"  journal: {args.journal if args.journal is not None else 'none kept (--journal FILE keeps one)'}")
    print(f"  digest: {ran.digest}")


def _released(config, folder: Path, but: str | None = None) -> dict[str, Any]:
    """What each slot's agent runs (but `but`'s): its current release, said in a line."""
    from .release import released_models

    found = {name: chosen for name, chosen in released_models(config, folder).items() if name != but}
    for name, (_, number) in found.items():
        print(f"{name} runs the candidate of round {number}, released (series/{name})")
    return {name: model for name, (model, _) in found.items()}


def _backtest(args: argparse.Namespace) -> int:
    from .runtime.run import backtest
    from .runtime.team import Team

    config, folder = load_config(args.config), args.config.parent
    team = Team(config, folder, models=_released(config, folder))
    start, end = args.start, args.end
    if start is None or end is None:  # the whole stretch of the data, less the returns' horizons
        known = [bar.at for source in open_sources(config, folder).values() for bar in source.bars()]
        if not known:
            print(f"milli-agents backtest: {args.config} gives no bars", file=sys.stderr)
            return 2
        longest = max(seconds(member.env.horizon) for member in team.members)
        start = start if start is not None else min(known)
        end = end if end is not None else max(known) - timedelta(seconds=longest)
    with Journal(args.journal) as journal:
        ran = backtest(config, folder, journal, start, end, team=team, history=args.history)
    _ran(args, ran, "Backtest from")
    return 1 if ran.failed else 0


def _paper(args: argparse.Namespace) -> int:
    from .runtime.run import ReplayClock, WallClock, first_moment, paper
    from .runtime.team import Team

    config, folder = load_config(args.config), args.config.parent
    on_paper = None
    if args.candidate is not None:  # a candidate's paper period, on its own paper account
        from .release import candidate, model_of, series_of

        slot, series = series_of(config, folder, args.slot, args.series)
        record = candidate(series, args.candidate)
        # The rest of the team as it runs after the release: their own releases, if any.
        models = {
            **_released(config, folder, but=slot),
            slot: model_of(series, record, config.optimize.slots[slot].algo),
        }
        on_paper = (slot, series, record)
    elif args.slot is not None or args.series is not None:
        raise MarketError("--slot and --series name a candidate's slot and series: give --candidate with them")
    else:
        models = _released(config, folder)
    team = Team(config, folder, models=models)
    clock = ReplayClock(args.as_of) if args.as_of is not None else WallClock()
    start = first_moment(clock.now(), team.env.step)
    if on_paper is not None:
        from .release import check_paper_start

        if args.as_of is not None:
            check_paper_start(config, on_paper[0], on_paper[2], start)
        if args.journal is None:
            args.journal = _next_journal(on_paper[1], on_paper[2]["round"])
    for_ = args.for_ or (f"{config.optimize.release.paper_days}d" if on_paper is not None else "1d")
    end = start + timedelta(seconds=seconds(for_))
    how = f"Paper as of {stamp(args.as_of)}, from" if args.as_of is not None else "Paper from"
    if args.as_of is None:
        print(f"On paper from {stamp(start)} to {stamp(end)}: stop it with Ctrl+C.", flush=True)
    told = None if args.as_of is not None else (lambda line: print(f"  {line}", flush=True))
    with Journal(args.journal) as journal:
        try:
            ran = paper(config, folder, journal, start, end, clock=clock, team=team, told=told, history=args.history)
        except KeyboardInterrupt:
            print(f"Stopped. {journal.counts()['decisions']} decisions are in the journal.", file=sys.stderr)
            return 130
    _ran(args, ran, how)
    if on_paper is not None:
        from .release import paper_days, record_paper

        slot, series, record = on_paper
        version = next(member.model.version for member in team.members if member.name == slot)
        clock_said = f"replayed as of {stamp(args.as_of)}" if args.as_of is not None else "as time passed"
        record_paper(series, record, args.journal, ran, version, clock_said, slot)
        days, _, why = paper_days(series, record, slot)
        needed = config.optimize.release.paper_days
        print(f"  paper period of round {record['round']}: {days:.2f} of the {needed} days it needs before release")
        for reason in why:
            print(f"    not counted: {reason}")
    return 1 if ran.failed else 0


def _next_journal(series: Path, number: int) -> Path:
    """A new journal for a paper run of round `number`'s candidate, in the series' `paper` folder."""
    folder = series / "paper"
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"round-{number:03d}-{n}.sqlite").exists():
        n += 1
    return folder / f"round-{number:03d}-{n}.sqlite"


def _release(args: argparse.Namespace) -> int:
    from .release import release, series_of

    config = load_config(args.config)
    slot, series = series_of(config, args.config.parent, args.slot, args.series)
    done = release(config, slot, series, args.round, utc(_now()))
    print(
        f"released round {done['round']} of {slot}: {done['candidate']}, after {done['paper_days']:.2f} days on paper"
    )
    default = (args.config.parent / "series" / slot).resolve()
    print(
        f"backtest and paper now run it for {slot}"
        if Path(series).resolve() == default
        else f"backtest and paper run the releases of series/{slot} beside the configuration, not of {series}"
    )
    return 0


def _rollback(args: argparse.Namespace) -> int:
    from .release import rollback, series_of

    config = load_config(args.config)
    slot, series = series_of(config, args.config.parent, args.slot, args.series)
    back_to = rollback(series, utc(_now()))
    print(
        f"{slot} runs the candidate of round {back_to} again"
        if back_to is not None
        else f"{slot} runs the configuration's own model again"
    )
    return 0


def _now():
    from datetime import datetime

    return datetime.now(UTC)


def _rounds(args: argparse.Namespace) -> int:
    from .rounds import run

    config, folder = load_config(args.config), args.config.parent
    slots = list(config.optimize.slots) if config.optimize else []
    name = args.slot or (slots[0] if len(slots) == 1 else None)
    if name is None:
        listed = ", ".join(slots) if slots else "the configuration has none under optimize.slots"
        print(f"milli-agents rounds: name the slot to train with --slot ({listed})", file=sys.stderr)
        return 2
    series = args.series if args.series is not None else folder / "series" / name
    done = run(config, folder, series, name, told=lambda line: print(line, flush=True), device=args.device)
    print(f"series: {series}")
    print(f"best so far: round {done.best['round']}, {done.best['path']}" if done.best else "best so far: the base")
    return 1 if done.failed else 0


def _series(args: argparse.Namespace) -> int:
    from .rounds import describe

    sys.stdout.write(describe(args.folder, as_json=args.json))
    return 0


def main(argv: list[str] | None = None) -> int:
    # A path, or a value quoted in a refusal, can hold a character that a console with a
    # narrow encoding cannot show. It then shows an escape and the program goes on.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    parser = argparse.ArgumentParser(
        prog="milli-agents",
        description="Multi-agent trading systems whose models learn by reinforcement learning in rounds.",
    )
    parser.add_argument("--version", action="version", version=f"milli-agents {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check a configuration file")
    check.add_argument("config", type=Path)
    check.set_defaults(run=_check)
    show = commands.add_parser("show", help="print a configuration with every default filled in")
    show.add_argument("config", type=Path)
    show.add_argument("--json", action="store_true", help="as JSON instead of YAML")
    show.set_defaults(run=_show)
    init = commands.add_parser("init", help="write a sample configuration into a folder")
    init.add_argument("folder", type=Path, nargs="?", default=Path("."))
    init.add_argument(
        "--sample",
        choices=sorted(SAMPLES),
        default="default",
        help="two-agents: a team of two that runs at once on made-up data, with nothing to download; "
        "learning: a team whose trader learns in rounds, from a tiny model made here (needs the rl-llm extra)",
    )
    init.set_defaults(run=_init)
    data = commands.add_parser("data", help="say what the data sources of a configuration give, and under which terms")
    data.add_argument("config", type=Path, nargs="?", help="a configuration; left out: the sample configuration")
    data.add_argument("--start", type=_moment, metavar="TIME", help="only what became known from this time on")
    data.add_argument("--end", type=_moment, metavar="TIME", help="only what became known up to this time")
    data.set_defaults(run=_data)
    replayed = commands.add_parser("replay", help="replay a recorded day into a journal and print its digest")
    replayed.add_argument("folder", type=Path, nargs="?", help="a recorded day; left out: the sample day")
    replayed.add_argument("--journal", type=Path, help="the journal file to write; left out: none is kept")
    replayed.set_defaults(run=_replay)
    journal = commands.add_parser("journal", help="say what a journal file holds, and its digest")
    journal.add_argument("file", type=Path)
    journal.add_argument("--export", type=Path, metavar="FILE", help="also write the journal as lines of JSON")
    journal.set_defaults(run=_journal)
    tested = commands.add_parser("backtest", help="run a configuration's agents over its data, a step at a time")
    tested.add_argument("config", type=Path)
    tested.add_argument("--start", type=_moment, metavar="TIME", help="left out: where the data starts")
    tested.add_argument("--end", type=_moment, metavar="TIME", help="left out: where the data ends, less the horizon")
    tested.add_argument("--journal", type=Path, metavar="FILE", help="a new journal to write; left out: none is kept")
    tested.add_argument("--history", type=_duration, metavar="TIME", help=HISTORY)
    tested.set_defaults(run=_backtest)
    papered = commands.add_parser("paper", help="run a configuration's agents on paper as time passes")
    papered.add_argument("config", type=Path)
    papered.add_argument(
        "--as-of",
        type=_moment,
        metavar="TIME",
        help="as if it were this time, on data that exists: a paper day at once",
    )
    papered.add_argument(
        "--for",
        dest="for_",
        type=_duration,
        metavar="TIME",
        help="how long; left out: 1d, or for a candidate the paper_days of release",
    )
    papered.add_argument(
        "--candidate", type=int, metavar="ROUND", help="run a round's candidate for its slot: its paper period"
    )
    papered.add_argument("--slot", help="with --candidate: the slot; left out: the only one")
    papered.add_argument(
        "--series", type=Path, metavar="FOLDER", help="with --candidate: the series; left out: series/<slot>"
    )
    papered.add_argument("--journal", type=Path, metavar="FILE", help="a new journal to write; left out: none is kept")
    papered.add_argument("--history", type=_duration, metavar="TIME", help=HISTORY)
    papered.set_defaults(run=_paper)
    rounds = commands.add_parser("rounds", help="train a slot in rounds on history, each candidate past the gate")
    rounds.add_argument("config", type=Path)
    rounds.add_argument("--slot", help="the slot to train; left out: the only one")
    rounds.add_argument(
        "--series", type=Path, metavar="FOLDER", help="where the series is kept; left out: series/<slot> beside it"
    )
    rounds.add_argument("--device", help="cpu, cuda or mps; left out: the best there is")
    rounds.set_defaults(run=_rounds)
    released = commands.add_parser("release", help="release a round's candidate after its paper period")
    released.add_argument("config", type=Path)
    released.add_argument("--round", type=int, required=True, metavar="ROUND")
    released.add_argument("--slot", help="left out: the only one")
    released.add_argument("--series", type=Path, metavar="FOLDER", help="left out: series/<slot> beside it")
    released.set_defaults(run=_release)
    rolled = commands.add_parser("rollback", help="return to what the agents ran before the current release")
    rolled.add_argument("config", type=Path)
    rolled.add_argument("--slot", help="left out: the only one")
    rolled.add_argument("--series", type=Path, metavar="FOLDER", help="left out: series/<slot> beside it")
    rolled.set_defaults(run=_rollback)
    series = commands.add_parser("series", help="say what each round of a series did, and the best so far")
    series.add_argument("folder", type=Path)
    series.add_argument("--json", action="store_true", help="the lineage as JSON")
    series.set_defaults(run=_series)

    args = parser.parse_args(argv)
    try:
        done = args.run(args)
        sys.stdout.flush()  # here, where a full disk or a closed pipe can still be said in words
        return done
    except (ConfigError, JournalError, DataError, MarketError) as refused:
        print(refused, file=sys.stderr)
        return 2
    except (ModelError, RunError) as refused:
        print(refused, file=sys.stderr)
        return 2
    except OSError as error:
        if error.filename is not None:  # a file, not the output: nothing this command expects
            raise
        # The output could not be written: a full disk, or a pipe whose reader has gone. What
        # is still waiting to be written goes nowhere, so that leaving says nothing more.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (AttributeError, OSError, ValueError):
            pass
        if not isinstance(error, BrokenPipeError):
            said = error.strerror or type(error).__name__
            print(f"milli-agents: its output could not be written ({said})", file=sys.stderr)
        return 1
