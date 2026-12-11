"""The command line: `milli-agents check | show | init | data | replay | journal`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import resources
from pathlib import Path

from . import __version__
from .config import ConfigError, dump_yaml, load_config
from .journal import KINDS, Journal, JournalError, digest_of, stamp, utc
from .replay import load_day, replay, sample_day
from .sources import DataError, open_sources, written

SAMPLE = ("milli-agents.yaml", "my_rl/policy.py")


class SampleNotWritten(Exception):
    """Why `write_sample` wrote nothing."""


def write_sample(folder: Path) -> list[Path]:
    """Write the sample configuration and its own-code file into `folder`: both, or neither.
    Raises `SampleNotWritten` when one of them is already there or cannot be written."""
    targets = [folder.joinpath(*name.split("/")) for name in SAMPLE]
    made: list[Path] = []  # the files and folders this call created, in that order
    try:
        # A link counts even when it leads nowhere: writing would go through it to somewhere else.
        present = [str(target) for target in targets if target.exists() or target.is_symlink()]
        if present:
            raise SampleNotWritten(f"already exists: {', '.join(present)}. Nothing was written.")
        for name, target in zip(SAMPLE, targets, strict=True):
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
    try:
        written = write_sample(args.folder)
    except SampleNotWritten as why:
        print(why, file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    print(f"next: milli-agents check {written[0]}")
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

    args = parser.parse_args(argv)
    try:
        done = args.run(args)
        sys.stdout.flush()  # here, where a full disk or a closed pipe can still be said in words
        return done
    except (ConfigError, JournalError, DataError) as refused:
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
