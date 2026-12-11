"""A recorded day, replayed: the same journal and outcomes on every system.

`golden/sample_day.jsonl` is what replaying the bundled sample day gives. It is compared
byte for byte on Linux, macOS and Windows, which is what step RL-2 has to show.
"""

from __future__ import annotations

import codecs
import csv
import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
from datetime import timedelta
from fractions import Fraction
from importlib import resources
from pathlib import Path

import pytest
import sample_day_maker

from milli_agents.cli import main
from milli_agents.config import ConfigError
from milli_agents.journal import Journal, JournalError, decision_id, utc
from milli_agents.replay import load_day, replay, sample_day

pytestmark = pytest.mark.portability

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden" / "sample_day.jsonl"
DIGEST = "sha256:a7e01f7a4ca93520a2b934a5f90d80ba560b23e9d63f34040b794ea2aae1e7d5"
FILLS = 7
COUNTS = {"decisions": 48, "return": 40, "fill": FILLS, "label": 13, "event": 24}


@pytest.fixture
def day(tmp_path) -> Path:
    """The sample day as a folder of files that a test may change."""
    folder = tmp_path / "day"
    folder.mkdir()
    for name, text in sample_day_maker.files().items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


def golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_bytes().decode("ascii").splitlines()]


def change(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def refused(folder: Path) -> ConfigError:
    with pytest.raises(ConfigError) as error:
        load_day(folder)
    return error.value


# ----------------------------------------------------------- the sample day


def test_the_bundled_sample_day_is_what_its_maker_makes():
    folder = resources.files("milli_agents") / "templates" / "sample_day"
    made = sample_day_maker.files()
    assert sorted(entry.name for entry in folder.iterdir()) == sorted(made)
    for name, text in made.items():
        assert (folder / name).read_bytes() == text.encode("utf-8"), name


def test_replaying_the_sample_day_gives_the_golden_journal():
    with Journal() as journal:
        done = replay(sample_day(), journal)
        assert journal.export().encode("ascii") == GOLDEN.read_bytes()
        assert journal.digest() == DIGEST == "sha256:" + hashlib.sha256(GOLDEN.read_bytes()).hexdigest()
        assert journal.counts() == COUNTS
        outcomes = sum(COUNTS.values()) - COUNTS["decisions"]
        assert (done.decisions, done.outcomes, done.waiting, done.without, done.differs) == (48, outcomes, 8, (), ())


def test_the_journal_is_the_same_however_often_the_clock_is_looked_at():
    recorded = sample_day()
    exports = set()
    for step in ("1h", "7m", "5h", "2d"):
        with Journal() as journal:
            replay(dataclasses.replace(recorded, day=recorded.day.model_copy(update={"step": step})), journal)
            exports.add(journal.export())
    with Journal() as journal:
        replay(recorded, journal, at_once=True)
        exports.add(journal.export())
    assert len(exports) == 1 and exports.pop().encode("ascii") == GOLDEN.read_bytes()


def test_the_records_of_a_day_may_be_listed_in_any_order(day):
    for name in ("decisions.jsonl", "items.jsonl", "fills.jsonl", "labels.jsonl", "prices.csv"):
        lines = (day / name).read_text(encoding="utf-8").splitlines()
        head, body = (lines[:1], lines[1:]) if name == "prices.csv" else ([], lines)
        (day / name).write_text("\n".join([*head, *reversed(body)]) + "\n", encoding="utf-8", newline="\n")
    with Journal() as journal:
        replay(load_day(day), journal)
        assert journal.digest() == DIGEST
    with Journal() as journal:
        replay(load_day(day), journal, at_once=True)
        assert journal.digest() == DIGEST


def test_nothing_from_after_the_day_s_end_is_used(day):
    first = load_day(day).decisions[0]
    late = "2026-01-06T06:00:01Z"
    with (day / "fills.jsonl").open("a", encoding="utf-8", newline="\n") as fills:
        fills.write(json.dumps({"id": "f-late", "decision": first.id, "at": late, "quantity": 1, "price": 9.5}) + "\n")
    with (day / "labels.jsonl").open("a", encoding="utf-8", newline="\n") as labels:
        labels.write(json.dumps({"name": "audit", "value": "passed", "at": late, "decision": first.id}) + "\n")
    with (day / "items.jsonl").open("a", encoding="utf-8", newline="\n") as items:
        items.write(json.dumps({"id": "n-late", "at": late, "source": "exchange_notice", "asset": "BTC-USD"}) + "\n")
    with (day / "prices.csv").open("a", encoding="utf-8", newline="\n") as prices:
        prices.write(f"BTC-USD,{late},1.00\nETH-USD,2026-01-07T00:00:00Z,1.00\n")
    for at_once in (False, True):
        with Journal() as journal:
            done = replay(load_day(day), journal, at_once=at_once)
            assert journal.digest() == DIGEST
            assert (done.waiting, done.without, done.differs) == (8, (), ())


def test_at_each_look_the_journal_holds_what_was_known_by_then_and_no_more(day):
    # The replay is stopped part-way by a decision that the journal holds differently. What
    # it had written by then is the golden journal up to the look before, and nothing later.
    # The file lists the decisions latest first, which must not matter.
    lines = (day / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    (day / "decisions.jsonl").write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8", newline="\n")
    recorded = load_day(day)
    stop = recorded.decisions[30]
    look_before = stop.at - timedelta(hours=1)
    assert stop.at == utc("2026-01-05T14:00:00Z") and recorded.day.step == "1h"
    with Journal() as journal:
        journal.record(dataclasses.replace(stop, answer="another answer"))
        with pytest.raises(JournalError, match="never rewritten"):
            replay(recorded, journal)
        known = [
            (line["id"], outcome["kind"], outcome["name"])
            for line in golden()
            for outcome in line["outcomes"]
            if utc(outcome["at"]) <= look_before
        ]
        assert len(known) > 20
        assert sorted((o.decision, o.kind, o.name) for o in journal.outcomes()) == sorted(known)
        assert all(decision.at <= stop.at for decision in journal.decisions())
        assert {decision.id for decision in journal.decisions() if decision.at < stop.at} == {
            line["id"] for line in golden() if utc(line["at"]) < stop.at
        }


def test_replaying_again_adds_nothing(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        replay(sample_day(), journal)
    with Journal(path) as journal:
        again = replay(sample_day(), journal)
        assert (again.decisions, again.outcomes, again.waiting, again.without, again.differs) == (0, 0, 8, (), ())
        assert journal.digest() == DIGEST


def test_a_return_in_the_golden_journal_worked_by_hand():
    prices = {
        (row["asset"], row["at"]): row["price"]
        for row in csv.DictReader(io.StringIO(sample_day_maker.files()["prices.csv"]))
    }
    for asset, decided, horizon_end in (
        ("BTC-USD", "2026-01-05T08:00:00Z", "2026-01-05T12:00:00Z"),
        ("ETH-USD", "2026-01-05T20:00:00Z", "2026-01-06T00:00:00Z"),
    ):
        [line] = [x for x in golden() if (x["agent"], x["asset"], x["at"]) == ("sentiment", asset, decided)]
        [joined] = [o for o in line["outcomes"] if o["kind"] == "return"]
        entry, leave = prices[(asset, decided)], prices[(asset, horizon_end)]
        assert (joined["name"], joined["at"]) == ("4h", horizon_end)
        assert joined["value"]["entry"] == float(entry) and joined["value"]["exit"] == float(leave)
        assert joined["value"]["entry_at"] == decided and joined["value"]["exit_at"] == horizon_end
        exact = Fraction(leave) / Fraction(entry) - 1
        assert abs(Fraction(joined["value"]["return"]) - exact) < Fraction(1, 10**12)


def test_the_planted_events_are_found():
    news = {(x["asset"], x["at"][11:16]): x for x in golden() if x["agent"] == "news"}
    assert len(news) == 24

    def event(asset: str, hour: str) -> tuple[bool, dict]:
        [outcome] = [o for o in news[(asset, hour)]["outcomes"] if o["kind"] == "event"]
        return news[(asset, hour)]["answer"]["event"], outcome["value"]

    assert event("BTC-USD", "08:00") == (True, {"confirmed": True, "by": "item", "item": "n-002"})  # said, and so
    assert event("BTC-USD", "06:00") == (False, {"confirmed": True, "by": "item", "item": "n-002"})  # missed
    assert event("BTC-USD", "18:00") == (True, {"confirmed": False})  # a false alarm
    said, by_move = event("ETH-USD", "12:00")
    assert said is True and by_move["by"] == "move" and by_move["move"] >= 0.03
    confirmed = sorted(key for key in news if event(*key)[1]["confirmed"])
    assert confirmed == [
        ("BTC-USD", "06:00"),
        ("BTC-USD", "08:00"),
        ("ETH-USD", "10:00"),
        ("ETH-USD", "12:00"),
        ("ETH-USD", "18:00"),
        ("ETH-USD", "20:00"),
    ]


def test_what_waits_at_the_end_of_the_sample_day_is_the_trader_s_day_long_return():
    traders = [x for x in golden() if x["agent"] == "trader"]
    with_return = [x["at"] for x in traders if any(o["kind"] == "return" for o in x["outcomes"])]
    assert sorted(set(with_return)) == ["2026-01-05T00:00:00Z", "2026-01-05T04:00:00Z"] and len(with_return) == 4
    assert len(traders) == 12  # so eight wait for prices that the day does not have yet
    fills = [o for x in traders for o in x["outcomes"] if o["kind"] == "fill"]
    assert len(fills) == FILLS > 0 and len({o["name"] for o in fills}) == FILLS
    [reviewed] = [x for x in golden() if any(o["name"] == "review" for o in x["outcomes"])]
    assert reviewed["id"] == decision_id("trader", "BTC-USD", "2026-01-05T00:00:00Z")


# ------------------------------------------------------------ a day's files


def test_a_day_in_a_folder_is_read_like_the_bundled_one(day):
    recorded = load_day(day)
    assert recorded.name == "day" and len(recorded.decisions) == 48
    with Journal() as journal:
        replay(recorded, journal)
        assert journal.digest() == DIGEST


def test_only_the_decisions_and_the_day_itself_are_needed(day):
    for name in ("prices.csv", "items.jsonl", "fills.jsonl", "labels.jsonl"):
        (day / name).unlink()
    with Journal() as journal:
        done = replay(load_day(day), journal)
        assert journal.counts() == {"decisions": 48, "return": 0, "fill": 0, "label": 0, "event": 0}
        # Nothing can be measured without a price, and the event rule has a move test. The eight
        # day-long returns whose horizon lies past the day's end wait, as they do with prices.
        assert done.waiting == 8 and len(done.without) == 36 + 4 + 24
        assert all("no price newer than" in line for line in done.without)
    for name in ("decisions.jsonl", "day.yaml"):
        (day / name).unlink()
        problem = refused(day)
        assert problem.source.name == name and "not found" in str(problem)


def test_files_as_other_programs_save_them_read_the_same(day):
    # A spreadsheet saves CSV with a byte-order mark, CRLF and quotes; Windows PowerShell's
    # `>` writes UTF-16; an editor leaves blank lines and spaces at the ends.
    rows = (day / "prices.csv").read_text(encoding="utf-8").splitlines()
    quoted = "\r\n".join(",".join(f'"{cell}"' for cell in row.split(",")) for row in rows) + "\r\n\r\n"
    (day / "prices.csv").write_bytes(codecs.BOM_UTF8 + quoted.encode("utf-8"))
    items = (day / "items.jsonl").read_text(encoding="utf-8")
    (day / "items.jsonl").write_bytes(codecs.BOM_UTF16_LE + items.replace("\n", "\r\n").encode("utf-16-le"))
    fills = (day / "fills.jsonl").read_text(encoding="utf-8")
    (day / "fills.jsonl").write_bytes(codecs.BOM_UTF8 + ("\n" + fills.replace("\n", "  \r\n\r\n")).encode("utf-8"))
    yaml = (day / "day.yaml").read_text(encoding="utf-8")
    (day / "day.yaml").write_bytes(codecs.BOM_UTF8 + yaml.replace("\n", "\r\n").encode("utf-8"))
    with Journal() as journal:
        replay(load_day(day), journal)
        assert journal.digest() == DIGEST


def test_the_columns_of_the_prices_may_come_in_any_order(day):
    rows = list(csv.reader(io.StringIO((day / "prices.csv").read_text(encoding="utf-8"))))
    turned = "".join(f"{price} , {asset},{at}\n" for asset, at, price in rows)
    (day / "prices.csv").write_text(turned, encoding="utf-8", newline="\n")
    with Journal() as journal:
        replay(load_day(day), journal)
        assert journal.digest() == DIGEST


@pytest.mark.parametrize(
    "name, old, new, field, why",
    [
        ("decisions.jsonl", '"agent": "news"', '"agent": "News"', "line 1: agent", "lower-case"),
        (
            "decisions.jsonl",
            '"at": "2026-01-05T00:00:00Z"',
            '"at": "2026-01-05T00:00:00"',
            "line 1: at",
            "no time zone",
        ),
        (
            "decisions.jsonl",
            '"at": "2026-01-05T00:00:00Z"',
            '"at": "2026-01-04T23:59:59Z"',
            "line 1: at",
            "before the day",
        ),
        (
            "decisions.jsonl",
            '"at": "2026-01-05T00:00:00Z"',
            '"at": "2026-01-06T06:00:01Z"',
            "line 1: at",
            "after the day",
        ),
        ("decisions.jsonl", '"answer": {"event": false}, ', "", "line 1: answer", "is required"),
        ("decisions.jsonl", '"answer": {"event": false}', '"answer": {"event": NaN}', "line 1: answer.event", "finite"),
        ("decisions.jsonl", '"agent": "news"', '"agent": "news", "account": "U123"', "line 1: account", "unknown"),
        ("decisions.jsonl", '"agent": "news"', '"agent": "news", "agent": "trader"', "line 1: agent", "twice"),
        ("decisions.jsonl", '{"agent"', '["agent"', "line 1", "not valid JSON"),
        ("decisions.jsonl", '{"agent": "news"', '[{"agent": "news"', "line 1", "not valid JSON"),
        ("decisions.jsonl", '{"agent"', '7\n{"agent"', "line 1", "one {...}"),
        ("items.jsonl", '"source": "blog"', '"source": ""', "line 1: source", "empty"),
        ("items.jsonl", '"id": "n-002"', '"id": "n-001"', "line 2: id", "second item"),
        ("fills.jsonl", '"quantity": ', '"account": "U123", "quantity": ', "line 1: account", "unknown"),
        ("fills.jsonl", '"id": "f-002"', '"id": "f-001"', "line 2: id", "second fill"),
        ("labels.jsonl", '"start": ', '"begin": ', "line 1: begin", "unknown"),
        ("prices.csv", "asset,at,price", "asset,time,price", "line 1", "asset, at and price"),
        ("prices.csv", "asset,at,price", "asset,at,price,volume", "line 1", "asset, at and price"),
        ("prices.csv", "95000.00", "abc", "line 2: price", "must be a number"),
        ("prices.csv", "95000.00", "1_000", "line 2: price", "must be a number"),
        ("prices.csv", "95000.00", "nan", "line 2: price", "must be a number"),
        ("prices.csv", "95000.00", "0", "line 2: price", "above 0"),
        ("prices.csv", "95000.00", "95000.00,1", "line 2", "3"),
        ("prices.csv", ",95000.00", "", "line 2", "3"),
        ("prices.csv", "2026-01-05T00:00:00Z,95000.00", "2026-01-05 00:00,95000.00", "line 2: at", "no time zone"),
        ("day.yaml", 'end: "2026-01-06T06:00:00Z"', 'end: "2026-01-05T00:00:00Z"', "end", "after start"),
        ("day.yaml", 'start: "2026-01-05T00:00:00Z"', "start: 2026-01-05", "start", "no time zone"),
        ("day.yaml", 'start: "2026-01-05T00:00:00Z"', "start: 20260105", "start", "written as text"),
        ("day.yaml", "step: 1h", "step: 0h", "step", "30m, 4h, 7d"),
        ("day.yaml", "step: 1h", "stpe: 1h", "stpe", "unknown setting"),
        ("day.yaml", "    move: 0.03", "    move: 0", "events.0.move", "greater than 0"),
        ("day.yaml", "    sources: [exchange_notice]", "    sources: []", "events.0", "sources or a move"),
        (
            "day.yaml",
            "horizon: 24h, agents: [trader]",
            "horizon: 24h, agents: [Trader]",
            "returns.1.agents.0",
            "lower-case",
        ),
        (
            "day.yaml",
            "    agents: [news]\n",
            "    agents: [news]\n  - {name: confirmed, horizon: 1h, move: 0.5}\n",
            "events",
            "twice",
        ),
    ],
)
def test_a_wrong_line_is_named(day, name, old, new, field, why):
    if "sources: []" in new:
        change(day / name, "    move: 0.03", "")  # a rule with no source and no move either
    change(day / name, old, new)
    problem = refused(day)
    assert problem.source.name == name
    assert [(p.field, why in p.message) for p in problem.problems] == [(field, True)], str(problem)


def test_what_is_not_a_number_is_refused_where_a_number_belongs(day):
    def rewrite(name: str, alter) -> None:
        records = [json.loads(line) for line in (day / name).read_text(encoding="utf-8").splitlines()]
        alter(records)
        text = "".join(
            json.dumps(record) + "\n" for record in records
        )  # writes NaN and Infinity as json.loads reads them
        (day / name).write_text(text, encoding="utf-8", newline="\n")

    def bad_fills(fills: list[dict]) -> None:
        fills[0]["fee"], fills[1]["quantity"], fills[2]["price"] = float("inf"), float("nan"), "100"

    rewrite("fills.jsonl", bad_fills)
    assert [p.field for p in refused(day).problems] == ["line 1: fee", "line 2: quantity", "line 3: price"]
    rewrite("fills.jsonl", lambda fills: [fill.update(fee=0.0, quantity=1, price=100) for fill in fills[:3]])
    rewrite("labels.jsonl", lambda labels: labels[0].update(value=None))
    [problem] = refused(day).problems
    assert (problem.field, problem.message) == ("line 1: value", "is required")
    rewrite("labels.jsonl", lambda labels: labels[0].update(value=float("-inf")))
    assert [p.field for p in refused(day).problems] == ["line 1: value"]


def test_every_wrong_line_of_a_file_is_listed_and_a_long_list_is_cut(day):
    lines = (day / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    lines[2] = lines[2].replace('"agent": "', '"agent": "X')
    lines[4] = "{broken"
    (day / "decisions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    assert [p.field for p in refused(day).problems] == ["line 3: agent", "line 5"]
    wrong = "\n".join(line.replace('"agent": "', '"agent": "X') for line in lines[:30]) + "\n"
    (day / "decisions.jsonl").write_text(wrong, encoding="utf-8", newline="\n")
    problems = refused(day).problems
    assert len(problems) == 21 and problems[19].field == "line 20: agent"
    assert problems[20].message == "and 10 more"


def test_a_line_nested_too_deeply_is_refused_by_its_number(day):
    with (day / "items.jsonl").open("a", encoding="utf-8", newline="\n") as items:
        items.write("[" * 100_000 + "]" * 100_000 + "\n")
    problem = refused(day)
    assert problem.source.name == "items.jsonl"
    assert [(p.field, "nested too deeply" in p.message) for p in problem.problems] == [("line 4", True)]


def test_a_second_decision_by_the_same_agent_at_the_same_time_is_refused(day):
    lines = (day / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    (day / "decisions.jsonl").write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8", newline="\n")
    [problem] = refused(day).problems
    assert problem.field == "line 49" and "second decision" in problem.message and "line 1" in problem.message


def test_two_prices_for_one_moment_are_refused_when_the_day_is_read(day):
    with (day / "prices.csv").open("a", encoding="utf-8", newline="\n") as prices:
        prices.write("BTC-USD,2026-01-05T00:00:00Z,95000.01\n")
    [problem] = refused(day).problems
    assert problem.field == "line 64" and "second price" in problem.message


def test_a_folder_that_is_not_a_day(tmp_path):
    problem = refused(tmp_path / "nowhere")
    assert problem.source.name == "day.yaml" and "not found" in str(problem)
    (tmp_path / "day.yaml").write_text("- a list\n", encoding="utf-8")
    assert "must hold settings" in str(refused(tmp_path))
    (tmp_path / "day.yaml").write_text("", encoding="utf-8")
    assert "is empty" in str(refused(tmp_path))
    (tmp_path / "day.yaml").write_bytes(b"\xff\xff\xff")
    assert "UTF-8" in str(refused(tmp_path))


# --------------------------------------------------------- the command line


def test_replay_prints_what_it_found(capsys):
    assert main(["replay"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "the sample day" in captured.out and "2026-01-05T00:00:00Z to 2026-01-06T06:00:00Z" in captured.out
    assert "decisions: 48" in captured.out
    assert f"(returns 40, fills {FILLS}, labels 13, events 24)" in captured.out
    assert "waiting for later data: 8" in captured.out
    assert f"digest: {DIGEST}" in captured.out
    assert "could not be joined" not in captured.out


def test_replay_lists_ten_of_what_could_not_be_joined_and_counts_the_rest(day, capsys):
    (day / "prices.csv").unlink()
    assert main(["replay", str(day)]) == 0
    out = capsys.readouterr().out
    assert "could not be joined: 64" in out and "and 54 more" in out
    assert out.count("no price newer than") == 10


def test_replay_into_a_file_then_read_and_export_it(day, tmp_path, capsys):
    journal, export = tmp_path / "my journal.sqlite", tmp_path / "export.jsonl"
    assert main(["replay", str(day), "--journal", str(journal)]) == 0
    assert "new this time: 48 decisions" in capsys.readouterr().out
    assert main(["replay", str(day), "--journal", str(journal)]) == 0
    assert "new this time: 0 decisions, 0 outcomes" in capsys.readouterr().out
    assert main(["journal", str(journal)]) == 0
    shown = capsys.readouterr().out
    assert "decisions: 48" in shown and f"digest: {DIGEST}" in shown
    assert main(["journal", str(journal), "--export", str(export)]) == 0
    assert export.read_bytes() == GOLDEN.read_bytes()
    capsys.readouterr()
    assert main(["journal", str(journal), "--export", str(export)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["journal", str(journal), "--export", str(journal)]) == 2
    with Journal(journal, create=False) as kept:
        assert kept.digest() == DIGEST


def test_journal_of_a_file_that_is_not_there_or_not_one(tmp_path, capsys):
    assert main(["journal", str(tmp_path / "none.sqlite")]) == 2
    assert "not found" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "notes.txt").write_text("notes\n" * 200, encoding="utf-8")
    assert main(["journal", str(tmp_path / "notes.txt")]) == 2
    captured = capsys.readouterr()
    assert "not a milli-agents journal" in captured.err and "Traceback" not in captured.err and captured.out == ""


def test_replay_of_a_folder_that_is_not_a_day(tmp_path, capsys):
    assert main(["replay", str(tmp_path), "--journal", str(tmp_path / "j.sqlite")]) == 2
    captured = capsys.readouterr()
    assert "day.yaml" in captured.err and "not found" in captured.err and captured.out == ""
    assert list(tmp_path.iterdir()) == []  # no journal was made for a day that could not be read


def test_replay_says_when_the_journal_holds_other_outcomes(day, tmp_path, capsys):
    journal = tmp_path / "j.sqlite"
    assert main(["replay", str(day), "--journal", str(journal)]) == 0
    capsys.readouterr()
    last = (day / "prices.csv").read_text(encoding="utf-8").splitlines()[9]  # a BTC price at 04:00
    asset, at, price = last.split(",")
    assert (asset, at) == ("BTC-USD", "2026-01-05T04:00:00Z")
    change(day / "prices.csv", last, f"{asset},{at},{float(price) * 2}")
    assert main(["replay", str(day), "--journal", str(journal)]) == 1
    captured = capsys.readouterr()
    assert "kept as recorded" in captured.out and "return 4h" in captured.out
    assert f"digest: {DIGEST}" in captured.out


def test_replay_refuses_a_day_whose_decisions_are_not_the_journal_s(day, tmp_path, capsys):
    journal = tmp_path / "j.sqlite"
    assert main(["replay", str(day), "--journal", str(journal)]) == 0
    change(day / "decisions.jsonl", '"answer": {"event": false}', '"answer": {"event": true}')
    capsys.readouterr()
    assert main(["replay", str(day), "--journal", str(journal)]) == 2
    captured = capsys.readouterr()
    assert "never rewritten" in captured.err and "Traceback" not in captured.err
    with Journal(journal, create=False) as kept:
        assert kept.digest() == DIGEST


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "utf-8"])
def test_the_commands_run_as_a_program_whatever_the_console(tmp_path, encoding):
    env = {**os.environ, "PYTHONIOENCODING": encoding}
    journal = tmp_path / "ж journal.sqlite"
    done = subprocess.run(
        [sys.executable, "-m", "milli_agents", "replay", "--journal", str(journal)], capture_output=True, env=env
    )
    assert done.returncode == 0 and done.stderr == b"", done.stderr
    assert f"digest: {DIGEST}".encode() in done.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "milli_agents", "journal", str(tmp_path / "ж none.sqlite")], capture_output=True, env=env
    )
    assert missing.returncode == 2 and b"not found" in missing.stderr and b"Traceback" not in missing.stderr


def test_the_readme_states_the_digest_of_the_sample_day():
    assert DIGEST in (HERE.parent / "README.md").read_text(encoding="utf-8")
