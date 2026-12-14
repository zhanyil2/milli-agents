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
import time
from datetime import timedelta
from fractions import Fraction
from importlib import resources
from pathlib import Path

import pytest
import sample_day_maker

import milli_agents.replay as replay_module
from milli_agents.cli import main
from milli_agents.config import ConfigError
from milli_agents.journal import Journal, JournalError, canon, decision_id, stamp, utc
from milli_agents.replay import load_day, replay, sample_day

pytestmark = pytest.mark.portability

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden" / "sample_day.jsonl"
DIGEST = "sha256:f8832c85710861db8e876f58876f1e09a49b9a5868be3f13e5242c6a2630da49"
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


def test_replaying_again_adds_nothing(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        replay(sample_day(), journal)
    with Journal(path) as journal:
        again = replay(sample_day(), journal)
        assert (again.decisions, again.outcomes, again.waiting, again.without, again.differs) == (0, 0, 8, (), ())
        assert journal.digest() == DIGEST


def test_every_return_in_the_golden_journal_worked_from_the_prices():
    prices = {
        (row["asset"], row["at"]): row["price"]
        for row in csv.DictReader(io.StringIO(sample_day_maker.files()["prices.csv"]))
    }
    worked = 0
    for line in golden():
        for joined in (outcome for outcome in line["outcomes"] if outcome["kind"] == "return"):
            horizon_end = stamp(utc(line["at"]) + timedelta(hours={"4h": 4, "24h": 24}[joined["name"]]))
            entry, leave = prices[(line["asset"], line["at"])], prices[(line["asset"], horizon_end)]
            assert joined["at"] == horizon_end
            assert joined["value"]["entry"] == float(entry) and joined["value"]["exit"] == float(leave)
            assert (joined["value"]["entry_at"], joined["value"]["exit_at"]) == (line["at"], horizon_end)
            exact = Fraction(leave) / Fraction(entry) - 1
            assert abs(Fraction(joined["value"]["return"]) - exact) < Fraction(1, 10**12)
            worked += 1
    assert worked == 40


def test_every_event_in_the_golden_journal_worked_from_the_files():
    # By the day's rule, written out again here: within four hours after the decision, an
    # exchange notice about the asset, or a price 3% or more away from the price at the decision.
    made = sample_day_maker.files()
    rows = csv.DictReader(io.StringIO(made["prices.csv"]))
    prices = [(row["asset"], utc(row["at"]), Fraction(row["price"])) for row in rows]
    items = [json.loads(line) for line in made["items.jsonl"].splitlines()]
    worked = 0
    for line in golden():
        for joined in (outcome for outcome in line["outcomes"] if outcome["kind"] == "event"):
            start, end = utc(line["at"]), utc(line["at"]) + timedelta(hours=4)
            [entry] = [price for asset, at, price in prices if (asset, at) == (line["asset"], start)]
            found = [
                (utc(item["at"]), 0, item["id"])
                for item in items
                if (item["asset"], item["source"]) == (line["asset"], "exchange_notice")
                and start < utc(item["at"]) <= end
            ]
            found += [
                (at, 1, None)
                for asset, at, price in prices
                if asset == line["asset"] and start < at <= end and abs(price - entry) * 100 >= 3 * entry
            ]
            if found:
                at, by, item = min(found, key=lambda one: one[:2])
                assert (joined["at"], joined["value"]["confirmed"]) == (stamp(at), True)
                assert (joined["value"]["by"], joined["value"].get("item")) == (("item", "move")[by], item)
            else:
                assert (joined["at"], joined["value"]) == (stamp(end), {"confirmed": False})
            worked += 1
    assert worked == 24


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


def test_the_journal_page_states_the_digest_of_the_sample_day():
    assert DIGEST in (HERE.parent / "docs" / "journal.md").read_text(encoding="utf-8")


# --------------------------------------------- what the independent review found


def test_a_line_ends_at_a_line_feed_and_nowhere_else(day):
    # JSON takes these three characters inside text as they are, and Python's splitlines()
    # ends a line at each of them.
    odd = "halts all withdrawals\u0085"
    lines = (day / "decisions.jsonl").read_text(encoding="utf-8").split("\n")
    lines[2] = lines[2].replace('"seen": {', '"seen": {"headline": "' + odd + '", ', 1)
    assert odd in lines[2]
    (day / "decisions.jsonl").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    recorded = load_day(day)
    assert len(recorded.decisions) == 48
    assert [d.seen["headline"] for d in recorded.decisions if "headline" in d.seen] == [odd]
    lines[4] = "{broken"
    (day / "decisions.jsonl").write_text("\r\n".join(lines), encoding="utf-8", newline="\n")
    assert [p.field for p in refused(day).problems] == ["line 5"]


@pytest.mark.parametrize(
    "name, old, new, field, why",
    [
        ("day.yaml", "  - name: confirmed", '  - name: "con\\tfirmed"', "events.0", "one line"),
        ("day.yaml", "  - name: confirmed", f"  - name: {'n' * 201}", "events.0", "at most 200"),
        ("day.yaml", "sources: [exchange_notice]", 'sources: ["exchange\\u0007notice"]', "events.0", "one line"),
        ("day.yaml", "step: 1h ", "step: 100000000000000w ", "step", "5200w"),
        ("day.yaml", "horizon: 24h,", "horizon: 100000000000000w,", "returns.1.horizon", "5200w"),
        ("day.yaml", "    horizon: 4h", "    horizon: 5201w", "events.0.horizon", "5200w"),
        ("day.yaml", 'start: "2026-01-05T00:00:00Z"', 'start: "0001-01-01T00:00:00Z"', "step", "looks"),
        ("day.yaml", "step: 1h ", "", "step", "looks"),  # a hundred years, at the step used when none is given
        ("day.yaml", "agents: [sentiment, news]", "agents: []", "returns.0.agents", "at least 1"),
        ("day.yaml", "    agents: [news]", "    agents: []", "events.0.agents", "at least 1"),
        ("decisions.jsonl", '"position": 0', '"position": ' + "9" * 400, "line 5: position", "exactly"),
        ("decisions.jsonl", '"agent": "news"', '"agent": "nul"', "line 1: agent", "device name"),
        ("fills.jsonl", '"quantity": -0.01', '"quantity": -' + "9" * 400, "line 1: quantity", "exactly"),
        ("fills.jsonl", '"fee": 0.476083', '"fee": 9007199254740993', "line 1: fee", "exactly"),
        ("fills.jsonl", '"at": "2026-01-05T04:00:01Z"', '"at": "2026-01-05T04:00:01.0000001Z"', "line 1: at", "micro"),
    ],
)
def test_what_ended_in_a_traceback_is_named(day, name, old, new, field, why):
    if "looks" in why and not new:
        change(day / name, 'start: "2026-01-05T00:00:00Z"', 'start: "1926-01-05T00:00:00Z"')
    change(day / name, old, new)
    problem = refused(day)
    assert problem.source.name == name
    assert [(p.field, why in p.message) for p in problem.problems] == [(field, True)], str(problem)


def test_a_cell_too_long_or_a_quote_left_open_is_named_where_it_starts(day):
    rows = (day / "prices.csv").read_text(encoding="utf-8").splitlines()
    too_long = [*rows[:5], f"BTC-USD,2026-01-07T00:00:00Z,{'9' * 200_000}", *rows[5:]]
    (day / "prices.csv").write_text("\n".join(too_long) + "\n", encoding="utf-8", newline="\n")
    [problem] = refused(day).problems
    assert problem.field == "line 6" and "not valid CSV" in problem.message
    left_open = [rows[0], '"' + rows[1], *rows[2:]]
    (day / "prices.csv").write_text("\n".join(left_open) + "\n", encoding="utf-8", newline="\n")
    [problem] = refused(day).problems
    assert problem.field == "line 2"


@pytest.mark.parametrize(
    "old, new, line",
    [
        ("BTC-USD,2026-01-05T00:00:00Z", '"BTC-USD" ,2026-01-05T00:00:00Z', 2),  # a space after the closing quote
        ("BTC-USD,2026-01-05T00:00:00Z", '"BTC"-USD,2026-01-05T00:00:00Z', 2),  # text after the closing quote
        ("asset,at,price", '"asset" ,at,price', 1),  # the same in the line of names
        ("ETH-USD,2026-01-06T06:00:00Z,3370.33", 'ETH-USD,2026-01-06T06:00:00Z,"3370.33', 63),  # never closed
    ],
)
def test_a_quote_that_does_not_close_its_value_is_refused_and_not_read_by_a_guess(day, old, new, line):
    # A reader that forgives these reads all 62 prices, by taking the stray quote as part of
    # a value or by ending a value where the file ends. What the file meant is not known.
    change(day / "prices.csv", old, new)
    [problem] = refused(day).problems
    assert problem.field == f"line {line}" and problem.message.startswith("is not valid CSV (")
    change(day / "prices.csv", new, '"' + old.replace(",", '","') + '"')  # every value quoted, and well
    assert len(load_day(day).prices) == 62


def test_a_day_that_is_not_the_journal_s_is_refused_before_anything_is_written(day):
    recorded = load_day(day)
    theirs = dataclasses.replace(recorded.decisions[30], answer="another answer")
    with Journal() as journal:
        journal.record(theirs)
        before = journal.export()
        with pytest.raises(JournalError, match="never rewritten"):
            replay(recorded, journal)
        assert journal.export() == before and journal.counts()["decisions"] == 1


@pytest.mark.parametrize("step", ["1h", "7m"])
@pytest.mark.parametrize(
    "moment",
    [
        "2026-01-05T00:00:00Z",
        "2026-01-05T09:30:00Z",
        "2026-01-05T13:59:59.999999Z",
        "2026-01-05T14:00:00Z",
        "2026-01-05T16:00:01Z",
        "2026-01-06T00:00:00Z",
    ],
)
def test_stopped_at_any_moment_the_journal_holds_what_was_known_by_then_and_no_more(day, moment, step):
    # The file lists the decisions latest first, which must not matter.
    lines = (day / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    (day / "decisions.jsonl").write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8", newline="\n")
    recorded = load_day(day)
    stopped = dataclasses.replace(recorded, day=recorded.day.model_copy(update={"end": utc(moment), "step": step}))
    with Journal() as journal:
        replay(stopped, journal)
        assert [d.id for d in journal.decisions()] == [x["id"] for x in golden() if utc(x["at"]) <= utc(moment)]
        known = [
            (line["id"], outcome["kind"], outcome["name"], outcome["at"], canon(outcome["value"]))
            for line in golden()
            for outcome in line["outcomes"]
            if utc(outcome["at"]) <= utc(moment)
        ]
        held = [(o.decision, o.kind, o.name, stamp(o.at), canon(o.value)) for o in journal.outcomes()]
        assert sorted(held) == sorted(known)
        replay(recorded, journal)  # and going on from there gives the whole day
        assert journal.digest() == DIGEST


def test_a_decision_at_the_very_end_of_the_day_is_recorded(day):
    last = {"at": "2026-01-06T06:00:00Z", "agent": "news", "asset": "BTC-USD", "answer": {"event": False}}
    with (day / "decisions.jsonl").open("a", encoding="utf-8", newline="\n") as decisions:
        decisions.write(json.dumps(last) + "\n")
    with Journal() as journal:
        done = replay(load_day(day), journal)
        assert (journal.counts()["decisions"], done.decisions) == (49, 49)
        assert done.waiting == 8 + 2  # its return and its event


@pytest.mark.parametrize(
    "name, wrong",
    [
        ("prices.csv", "Prices.csv"),
        ("fills.jsonl", "fill.jsonl"),
        ("labels.jsonl", "labels.json"),
        ("day.yaml", "day.yml"),
        ("items.jsonl", "ITEMS.JSONL"),
        ("decisions.jsonl", "decisions (1).jsonl"),
        ("day.yaml", "day (1).yaml"),  # as a browser names a file that it saves a second time
        ("prices.csv", "prices copy.csv"),  # and as Finder names a copy
        ("items.jsonl", "items-2.jsonl"),
    ],
)
def test_a_file_whose_name_is_nearly_right_is_refused_and_not_left_out(day, name, wrong):
    # A disk that takes Prices.csv for prices.csv (macOS, Windows) would read it, and Linux would not.
    (day / name).rename(day / wrong)
    problem = refused(day)
    assert problem.source.name == wrong and f"did you mean {name}?" in str(problem)


def test_other_files_in_the_folder_are_left_alone(day):
    for name in ("README.md", "notes.txt", ".DS_Store", "prices.csv.bak", "Thumbs.db"):
        (day / name).write_text("not part of the day\n", encoding="utf-8")
    (day / "older").mkdir()
    with Journal() as journal:
        replay(load_day(day), journal)
        assert journal.digest() == DIGEST
    (day / "export.csv").write_text("a,b\n", encoding="utf-8")
    problem = refused(day)
    assert problem.source.name == "export.csv" and "not a file of a recorded day" in str(problem)
    assert "did you mean" not in str(problem)


def test_the_replay_looks_at_the_clock_every_step_and_holds_nothing_from_after_it(day, monkeypatch):
    recorded = load_day(day)
    seen = []
    real = replay_module.join_returns

    def looking(journal, prices, horizon, *, until, **more):
        seen.append((until, journal.counts()["decisions"], max((price.at for price in prices), default=until)))
        return real(journal, prices, horizon, until=until, **more)

    monkeypatch.setattr(replay_module, "join_returns", looking)
    with Journal() as journal:
        replay(recorded, journal)
    assert sorted({until for until, _, _ in seen}) == [recorded.day.start + timedelta(hours=n) for n in range(31)]
    for until, held, newest in seen:
        assert held == sum(decision.at <= until for decision in recorded.decisions)
        assert newest <= until


def test_what_systems_and_editors_leave_beside_a_file_is_left_alone(day):
    # macOS tar and Finder add ._name for each file; editors and office programs leave lock files.
    for name in ("._day.yaml", "._prices.csv", "._decisions.jsonl", ".#prices.csv", "~$prices.csv", ".hidden.json"):
        (day / name).write_bytes(b"\x00\x05\x16\x07 not text")
    for name in ("raw.csv", "backup.json", ".cache"):
        (day / name).mkdir()
    (day / "raw.csv" / "prices.csv").write_text("a,b\n", encoding="utf-8")
    with Journal() as journal:
        replay(load_day(day), journal)
        assert journal.digest() == DIGEST


def test_a_journal_s_export_left_in_the_folder_is_not_taken_for_a_misspelt_file(day):
    (day / "lines.jsonl").write_text("{}\n", encoding="utf-8")
    problem = refused(day)
    assert problem.source.name == "lines.jsonl"
    assert "did you mean" not in str(problem) and "move it out of the folder" in str(problem)


def test_a_folder_that_is_not_a_recorded_day_is_said_to_have_no_day_yaml(tmp_path):
    for name in (".pre-commit-config.yaml", "settings.yaml", "data.csv", "package.json"):
        (tmp_path / name).write_text("a: 1\n", encoding="utf-8")
    problem = refused(tmp_path)
    assert problem.source == tmp_path / "day.yaml" and "was not found" in str(problem)


@pytest.mark.parametrize("name", ["items.jsonl", "prices.csv", "fills.jsonl", "labels.jsonl", "decisions.jsonl"])
def test_one_of_the_day_s_files_that_is_not_a_file_is_refused_and_not_left_out(day, tmp_path, name):
    # Left out, the day would be replayed without it, and what it writes then is kept for good.
    (day / name).unlink()
    (day / name).mkdir()
    problem = refused(day)
    assert problem.source == day / name and "is a folder, not a file" in str(problem)
    (day / name).rmdir()
    try:
        (day / name).symlink_to(tmp_path / "not-fetched-yet")
    except OSError:
        pytest.skip("this system does not let a test make a link")
    problem = refused(day)
    assert problem.source == day / name and "is a link to a file that is not there" in str(problem)


def test_one_horizon_written_two_ways_is_refused_when_the_day_is_read(day):
    change(day / "day.yaml", "  - {horizon: 24h, agents: [trader]}", "  - {horizon: 240m, agents: [trader]}")
    problems = {p.field: p.message for p in refused(day).problems}
    assert problems == {"returns.1.horizon": "is the same stretch of time as 4h, in returns.0: write it the same way"}


def test_a_day_that_names_a_horizon_otherwise_than_the_journal_is_refused_before_anything_is_written(
    day, tmp_path, capsys
):
    journal = tmp_path / "j.sqlite"
    morning = part(day, tmp_path / "morning", "2026-01-05T00:00:00Z", "2026-01-05T12:00:00Z")
    assert main(["replay", str(morning), "--journal", str(journal)]) == 0
    with Journal(journal, create=False) as held:
        before = held.export()
    # The afternoon starts with two decisions that the journal does not hold: without the
    # refusal they would be written at the first look, before the returns are joined.
    later = part(day, tmp_path / "later", "2026-01-05T14:00:00Z", "2026-01-06T06:00:00Z")
    change(
        later / "day.yaml",
        "  - {horizon: 4h, agents: [sentiment, news]}",
        "  - {horizon: 240m, agents: [sentiment, news]}",
    )
    capsys.readouterr()
    assert main(["replay", str(later), "--journal", str(journal)]) == 2
    said = capsys.readouterr().err
    assert str(journal) in said and "under the name '4h'" in said
    with Journal(journal, create=False) as held:
        assert held.export() == before
    change(later / "day.yaml", "horizon: 240m", "horizon: 4h")
    assert main(["replay", str(later), "--journal", str(journal)]) == 0
    assert "new this time: 18 decisions" in capsys.readouterr().out


def test_a_price_too_long_to_keep_is_refused(day):
    change(
        day / "prices.csv",
        "BTC-USD,2026-01-05T01:00:00Z,",
        "BTC-USD,2026-01-05T01:00:00Z,9007199254740993\nBTC-USD,2026-01-05T01:00:01Z,",
    )
    problems = {p.field: p.message for p in refused(day).problems}
    assert list(problems) == ["line 4: price"] and "exactly" in problems["line 4: price"]


def test_a_name_given_twice_at_the_end_of_a_long_line_is_found_at_once(day):
    names = ", ".join(f'"k{n}": {n}' for n in range(60_000))
    (day / "fills.jsonl").write_text("{" + names + ', "k59999": 0}\n', encoding="utf-8")
    began = time.monotonic()
    problems = [(p.field, p.message) for p in refused(day).problems]
    assert problems == [("line 1: k59999", "is given twice")]
    assert time.monotonic() - began < 10  # it took half a minute when each name was counted


def test_lines_that_end_as_an_old_mac_ended_them_are_read(day):
    lines = (day / "decisions.jsonl").read_bytes().decode("utf-8").splitlines()
    (day / "decisions.jsonl").write_bytes("\r".join(lines).encode("utf-8") + b"\r")
    assert len(load_day(day).decisions) == 48
    lines[4] = lines[4][:-1]
    (day / "decisions.jsonl").write_bytes("\r".join(lines).encode("utf-8"))
    assert [p.field for p in refused(day).problems] == ["line 5"]


@pytest.mark.parametrize("command", ["replay", "journal"])
def test_a_command_reads_the_counts_and_the_digest_as_one_state(day, tmp_path, capsys, monkeypatch, command):
    path = tmp_path / "j.sqlite"
    assert main(["replay", str(day), "--journal", str(path)]) == 0
    inside = []
    for name in ("counts", "export"):
        real = getattr(Journal, name)

        def looking(self, *args, _real=real, _name=name, **kwargs):
            inside.append((_name, self._db.in_transaction))
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(Journal, name, looking)
    arguments = ["replay", str(day), "--journal", str(path)] if command == "replay" else ["journal", str(path)]
    assert main(arguments) == 0
    assert ("counts", True) in inside and ("export", True) in inside
    assert all(within for _, within in inside[-2:])


def part(day: Path, folder: Path, start: str, end: str) -> Path:
    """A folder with the part of the sample day from `start` to `end`, and no record from outside it."""
    folder.mkdir()
    text = (day / "day.yaml").read_text(encoding="utf-8")
    for old, new in (
        ('start: "2026-01-05T00:00:00Z"', f'start: "{start}"'),
        ('end: "2026-01-06T06:00:00Z"', f'end: "{end}"'),
    ):
        assert old in text
        text = text.replace(old, new)
    (folder / "day.yaml").write_text(text, encoding="utf-8", newline="\n")
    for name in ("decisions.jsonl", "items.jsonl", "fills.jsonl", "labels.jsonl"):
        lines = (day / name).read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if utc(start) <= utc(json.loads(line)["at"]) <= utc(end)]
        (folder / name).write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n")
    head, *rows = (day / "prices.csv").read_text(encoding="utf-8").splitlines()
    kept = [row for row in rows if utc(start) <= utc(row.split(",")[1]) <= utc(end)]
    (folder / "prices.csv").write_text("".join(f"{row}\n" for row in [head, *kept]), encoding="utf-8", newline="\n")
    return folder


@pytest.mark.parametrize("morning_first", [True, False])
def test_one_journal_takes_one_part_of_a_day_after_another(day, tmp_path, morning_first):
    noon = "2026-01-05T12:00:00Z"
    morning = part(day, tmp_path / "morning", "2026-01-05T00:00:00Z", noon)
    rest = part(day, tmp_path / "rest", noon, "2026-01-06T06:00:00Z")
    with Journal() as journal:
        for folder in (morning, rest) if morning_first else (rest, morning):
            done = replay(load_day(folder), journal)
            assert done.differs == ()
            if morning_first:
                assert done.without == ()  # each part judges its own decisions, and no other's
        # Everything is there but what neither part can know: an outcome of a morning decision
        # that is measured after noon. The morning's prices and items end at noon, and the
        # rest of the day's begin there.
        want = [
            (line["id"], outcome["kind"], outcome["name"], outcome["at"], canon(outcome["value"]))
            for line in golden()
            for outcome in line["outcomes"]
            if not (
                outcome["kind"] in ("return", "event")
                and utc(line["at"]) < utc(noon)
                and utc(outcome["at"]) > utc(noon)
            )
            and (morning_first or outcome["name"] != "review")  # known in the evening, about a morning decision
        ]
        held = [(o.decision, o.kind, o.name, stamp(o.at), canon(o.value)) for o in journal.outcomes()]
        assert sorted(held) == sorted(want) and 40 < len(want) < 84
        assert [d.id for d in journal.decisions()] == [line["id"] for line in golden()]
        # A folder that covers both parts fills in the rest.
        whole = replay(load_day(day), journal)
        assert (whole.decisions, whole.outcomes, whole.differs) == (0, 84 - len(want), ())
        assert journal.digest() == DIGEST


def small_day(folder: Path, start: str, end: str, decided_at: str, items: str = "") -> Path:
    folder.mkdir()
    rule = "events: [{name: confirmed, horizon: 4h, sources: [exchange_notice]}]"
    (folder / "day.yaml").write_text(f'start: "{start}"\nend: "{end}"\n{rule}\n', encoding="utf-8")
    decision = {"at": decided_at, "agent": "news", "asset": "BTC-USD", "answer": {"event": True}}
    (folder / "decisions.jsonl").write_text(json.dumps(decision) + "\n", encoding="utf-8")
    (folder / "items.jsonl").write_text(items, encoding="utf-8")
    return folder


def test_the_next_day_does_not_contradict_the_day_before(tmp_path, capsys):
    notice = {"id": "n-1", "at": "2026-01-05T09:30:00Z", "source": "exchange_notice", "asset": "BTC-USD"}
    monday = small_day(tmp_path / "mon", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", "2026-01-05T08:00:00Z")
    (monday / "items.jsonl").write_text(json.dumps(notice) + "\n", encoding="utf-8")
    tuesday = small_day(tmp_path / "tue", "2026-01-06T00:00:00Z", "2026-01-07T00:00:00Z", "2026-01-06T08:00:00Z")
    late = small_day(tmp_path / "late", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", "2026-01-05T22:00:00Z")
    journal = tmp_path / "week.sqlite"
    digests = []
    for order in ((monday, late, tuesday), (tuesday, late, monday)):
        journal.unlink(missing_ok=True)
        for folder in order:
            assert main(["replay", str(folder), "--journal", str(journal)]) == 0
            assert "kept as recorded" not in capsys.readouterr().out
        with Journal(journal, create=False) as held:
            confirmed = {stamp(d.at): o.value["confirmed"] for d in held.decisions() for o in held.outcomes(d.id)}
            # Monday's notice confirmed Monday's call; Tuesday's had none. The call at 22:00 is
            # judged by no folder: its four hours run past the end of the one that holds it.
            assert confirmed == {"2026-01-05T08:00:00Z": True, "2026-01-06T08:00:00Z": False}
            digests.append(held.digest())
    assert digests[0] == digests[1]


def test_journal_does_not_write_into_a_file_it_was_asked_to_read(tmp_path, capsys):
    empty = tmp_path / "notes.txt"
    empty.touch()
    assert main(["journal", str(empty)]) == 2
    assert "not a milli-agents journal" in capsys.readouterr().err
    assert empty.read_bytes() == b""


def test_the_digest_printed_is_the_hash_of_the_file_exported(day, tmp_path, capsys):
    journal, lines = tmp_path / "j.sqlite", tmp_path / "lines.jsonl"
    assert main(["replay", str(day), "--journal", str(journal)]) == 0
    capsys.readouterr()
    assert main(["journal", str(journal), "--export", str(lines)]) == 0
    assert "digest: sha256:" + hashlib.sha256(lines.read_bytes()).hexdigest() in capsys.readouterr().out
