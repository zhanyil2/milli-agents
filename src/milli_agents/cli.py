"""The command line: `milli-agents check | show | init`."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

import yaml

from . import __version__
from .config import ConfigError, load_config

SAMPLE = ("milli-agents.yaml", "my_rl/policy.py")


def write_sample(folder: Path) -> list[Path]:
    """Write the sample configuration and its own-code file into `folder`.
    Writes nothing when one of them is already there."""
    targets = [folder.joinpath(*name.split("/")) for name in SAMPLE]
    present = [str(t) for t in targets if t.exists()]
    if present:
        raise FileExistsError(", ".join(present))
    for name, target in zip(SAMPLE, targets, strict=True):
        source = resources.files("milli_agents") / "templates"
        for part in name.split("/"):
            source = source / part
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return targets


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
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), end="")
    return 0


def _init(args: argparse.Namespace) -> int:
    try:
        written = write_sample(args.folder)
    except FileExistsError as present:
        print(f"already exists: {present}. Nothing was written.", file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    print(f"next: milli-agents check {written[0]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # A console with a narrow encoding (a redirected Windows console, for one) cannot show
    # every character of a purpose text. It then shows an escape and the program goes on.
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

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except ConfigError as refused:
        print(refused, file=sys.stderr)
        return 2
