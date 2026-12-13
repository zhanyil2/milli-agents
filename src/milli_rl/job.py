"""One round as a job: the contract every compute target runs (`python -m milli_rl.job <folder>`).

The client writes a folder and reads its `out` back:

- `job.json`: what to train and on which parts of time (`FORMAT`), the slot's settings as the
  configuration gives them, the base model and the parent's weights (by path and digest), the
  seed, and the gate's blocks of the scoring window;
- `market.jsonl`: the market as `Market.write` writes it, checked against the digest in
  `job.json`.

The job builds the round's episodes (a language-model slot) or stretches (a policy slot) from
the market, as `milli_rl.episodes` and the trainers build them anywhere, runs `run_round`
(`milli_rl.trainers`), and writes to `out/`: `round.json` and the candidate (as `run_round`
writes them), `blocks.json` (the parent's and the candidate's score in each of the gate's
blocks), and, for a language-model slot, `patterns.json`: the pattern report of the parent on
the training episodes, whose losing slices the round sampled more often. A job that fails
writes `out/failed.json` with what went wrong, and exits with 1.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from milli_agents.config import Slot, seconds
from milli_agents.journal import stamp, utc
from milli_agents.market import Market, MarketError

from .episodes import build
from .scoring import Stretch, block_scores, trades

FORMAT = "milli-agents job, version 1"
BLOCKS_FORMAT = "milli-agents blocks, version 1"
LLM_ALGOS = ("all_answers", "grpo")


class JobError(MarketError):
    """What a job cannot do, said in words."""


def _slot(data: Any):
    from pydantic import TypeAdapter

    return TypeAdapter(Slot).validate_python(data)


def _span(value: Any, what: str) -> tuple[Any, Any] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise JobError(f"job.json: {what} must be a start and an end")
    return utc(value[0]), utc(value[1])


def read(folder: Path) -> dict[str, Any]:
    """The job in `folder`, checked: its format, and its market against the digest it gives."""
    folder = Path(folder)
    spec = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    if spec.get("format") != FORMAT:
        raise JobError(f"job.json is not a job of this version ({FORMAT})")
    market = Market.read(folder / spec["market"])
    if market.digest() != spec["market_digest"]:
        raise JobError("market.jsonl is not the market job.json names: its digest differs")
    spec["_market"] = market
    return spec


def run(folder: Path) -> dict[str, Any]:
    """Run the job in `folder` and write its `out`. Returns what `blocks.json` holds."""
    from .trainers import digest_of_folder, run_round

    folder = Path(folder)
    spec = read(folder)
    market: Market = spec["_market"]
    slot = _slot(spec["slot"])
    asset = spec["asset"]
    parent = None if spec.get("parent") is None else Path(spec["parent"])
    if parent is not None and digest_of_folder(parent) != spec.get("parent_digest"):
        raise JobError(f"the parent's weights in {parent} are not those job.json names: their digest differs")
    parts = {
        name: _span(spec["parts"].get(name), f"parts.{name}") for name in ("train", "validation", "scoring", "earlier")
    }
    blocks = [(utc(a), utc(b)) for a, b in spec["blocks"]]
    positions = tuple(float(p) for p in spec.get("positions", [0.0]))
    seed = int(spec.get("seed", 0))
    out = folder / "out"
    weights, patterns = None, None
    scoring_rows = _rows(market, asset, parts["scoring"], slot, positions, seed)
    scoring = Stretch(market, asset, *parts["scoring"]) if trades(slot) else None
    if slot.algo in LLM_ALGOS:
        train = _rows(market, asset, parts["train"], slot, positions, seed)
        validation = _rows(market, asset, parts["validation"], slot, positions, seed)
        earlier = _rows(market, asset, parts["earlier"], slot, positions, seed) if parts["earlier"] else []
        if spec.get("patterns", True) and train:
            patterns = _patterns(spec, market, slot, train)
            weights = patterns.weights()
    else:
        train = [Stretch(market, asset, *parts["train"])]
        validation = Stretch(market, asset, *parts["validation"])
        earlier = [Stretch(market, asset, *parts["earlier"])] if parts["earlier"] else []
    done = run_round(
        slot,
        out,
        train=train,
        validation=validation,
        scoring_rows=scoring_rows,
        scoring=scoring,
        base=spec.get("base"),
        parent=parent,
        earlier=earlier,
        weights=weights,
        seed=seed,
        accounts=1,  # one paper account through the window: its own sequence of trades, cut into blocks
        agent=spec.get("agent", "trader"),
        role=spec.get("role", "trader"),
        device=spec.get("device"),
    )
    kind = "sequential" if scoring is not None else "single"
    said = {
        "format": BLOCKS_FORMAT,
        "kind": kind,
        "blocks": [[stamp(a), stamp(b)] for a, b in blocks],
        "parent": block_scores([done.parent[kind]], blocks),
        "candidate": block_scores([done.candidate[kind]], blocks),
    }
    (out / "blocks.json").write_text(json.dumps(said, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if patterns is not None:  # after the round, which writes into an empty folder
        (out / "patterns.json").write_text(patterns.lines(), encoding="utf-8")
    return said


def _rows(market: Market, asset: str, span, slot, positions, seed) -> list:
    if span is None:
        return []
    return list(build(market, asset, span[0], span[1], slot.env, positions, seed, slot.reward).rows)


def _patterns(spec: dict[str, Any], market: Market, slot, train: list):
    """The parent's pattern report on the training episodes: its losing slices are sampled
    more often (`Report.weights`, in the order of `train`)."""
    from .patterns import Row, report
    from .scoring import single
    from .trainers import llm

    agent, role = spec.get("agent", "trader"), spec.get("role", "trader")
    parent = None if spec.get("parent") is None else Path(spec["parent"])
    model = llm.load(spec.get("base"), parent, slot.params, device=spec.get("device"), seed=int(spec.get("seed", 0)))
    scored = single(llm.decider(model, slot, llm.asking(agent, role)), train, slot)
    rows = [Row(d.at, spec["asset"], agent, d.reward) for d in scored.decisions]
    overlap = max(1.0, seconds(slot.env.horizon) / seconds(slot.env.step))
    del model
    return report(rows, market, overlap=overlap)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m milli_rl.job <job folder>", file=sys.stderr)
        return 2
    folder = Path(args[0])
    try:
        run(folder)
    except Exception as error:  # every failure is said in out/failed.json, for the client to read
        (folder / "out").mkdir(parents=True, exist_ok=True)
        said = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        (folder / "out" / "failed.json").write_text(json.dumps(said, indent=2) + "\n", encoding="utf-8")
        print(said["error"], file=sys.stderr)
        return 1
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
