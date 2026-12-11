"""The decision journal: what it takes, what it refuses, and that it reads back the same."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from milli_agents.journal import Decision, Journal, JournalError, Outcome, Refused, decision_id, stamp, utc

pytestmark = pytest.mark.portability

T0 = datetime(2026, 1, 5, 4, tzinfo=UTC)
TOKYO = timezone(timedelta(hours=9))


def decided(**changes) -> Decision:
    return Decision(**{"at": T0, "agent": "trader", "asset": "BTC-USD", "answer": "long", **changes})


def an_outcome(decision: Decision, /, **changes) -> Outcome:
    values = {"decision": decision.id, "kind": "return", "name": "4h", "at": decision.at + timedelta(hours=4)}
    return Outcome(**{**values, "value": {"return": 0.25}, **changes})


# ---------------------------------------------------------------- decisions


def test_a_decision_reads_back_as_it_was_recorded(tmp_path):
    first = decided(version="v3", position=-1, seen={"last": "95000.00", "items": ["n-1"]})
    with Journal(tmp_path / "j.sqlite") as journal:
        assert journal.record(first) is True
        assert journal.decisions() == [first]
        assert journal.get(first.id) == first
        assert journal.get("no-such-id") is None
    with Journal(tmp_path / "j.sqlite") as again:
        [back] = again.decisions()
        assert back == first
        assert back.position == -1.0 and isinstance(back.position, float)
        assert back.at.tzinfo is UTC


def test_the_least_a_decision_needs():
    with Journal() as journal:
        least = Decision(at=T0, agent="news", answer={"event": False})
        journal.record(least)
        [back] = journal.decisions()
        assert (back.asset, back.version, back.position, back.seen) == ("", "", None, None)
        assert str(back) == "news at 2026-01-05T04:00:00Z"
        assert str(decided()) == "trader on BTC-USD at 2026-01-05T04:00:00Z"


def test_the_id_comes_from_who_what_and_when_and_never_changes():
    # A broker carries this id out with an order and back with its fills, so the formula
    # is fixed for good: sha256 of agent, asset and microseconds since 1970, 24 hex digits.
    key = "trader\x1fBTC-USD\x1f1767585600000000"
    assert decision_id("trader", "BTC-USD", T0) == hashlib.sha256(key.encode()).hexdigest()[:24]
    assert decision_id("trader", "BTC-USD", T0) == "a3c174eeda1e2470d068a841"
    assert decided().id == decision_id("trader", "BTC-USD", "2026-01-05T04:00:00Z")
    assert decided(answer="short", version="other", position=1).id == decided().id
    others = (decided(agent="sizing"), decided(asset="ETH-USD"), decided(at=T0 + timedelta(microseconds=1)))
    assert len({decided().id, *(other.id for other in others)}) == 4


def test_a_time_is_utc_whatever_zone_it_was_written_in():
    assert decided(at=datetime(2026, 1, 5, 13, tzinfo=TOKYO)).at == T0
    assert decided(at=datetime(2026, 1, 5, 13, tzinfo=TOKYO)).id == decided().id
    assert decided(at="2026-01-05T13:00:00+09:00") == decided()
    assert utc("2026-01-05T04:00:00Z") == T0 and utc("2026-01-05T04:00:00Z").tzinfo is UTC


@pytest.mark.parametrize(
    "moment, text",
    [
        (T0, "2026-01-05T04:00:00Z"),
        (T0 + timedelta(microseconds=5), "2026-01-05T04:00:00.000005Z"),
        (datetime(2026, 1, 5, 13, tzinfo=TOKYO), "2026-01-05T04:00:00Z"),
        (datetime(999, 3, 1, tzinfo=UTC), "0999-03-01T00:00:00Z"),  # strftime drops these zeros on Linux
        (datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC), "1969-12-31T23:59:59.999999Z"),
    ],
)
def test_a_time_is_written_one_way(moment, text):
    assert stamp(moment) == text
    assert utc(text) == moment


def test_times_far_from_now_are_kept(tmp_path):
    # Before 1970 the clock calls of Windows refuse a time, so none is used.
    old = [
        decided(at=datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        decided(at=datetime(999, 3, 1, tzinfo=UTC)),
    ]
    far = decided(at=datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC))
    with Journal(tmp_path / "j.sqlite") as journal:
        for one in (*old, far):
            journal.record(one)
    with Journal(tmp_path / "j.sqlite") as journal:
        assert journal.decisions() == [old[1], old[0], far]


@pytest.mark.parametrize(
    "at, why",
    [
        (datetime(2026, 1, 5, 4), "no time zone"),
        ("2026-01-05T04:00:00", "no time zone"),
        ("2026-01-05", "no time zone"),
        ("yesterday", "not a time"),
        ("", "not a time"),
        ("2026-01-05T04:00:60Z", "not a time"),
        ("0001-01-01T00:00:00+09:00", "not a time"),  # in UTC it falls before the first year there is
        (1767585600, "not a time"),
        (date(2026, 1, 5), "not a time"),
        (None, "not a time"),
        (True, "not a time"),
    ],
)
def test_a_time_must_say_its_zone(at, why):
    with pytest.raises(Refused) as refused:
        decided(at=at)
    assert refused.value.field == "at" and why in refused.value.message
    assert str(refused.value).startswith("at: ")


@pytest.mark.parametrize(
    "changes, field, why",
    [
        ({"agent": "Trader"}, "agent", "lower-case"),
        ({"agent": ""}, "agent", "lower-case"),
        ({"agent": "a" * 33}, "agent", "lower-case"),
        ({"agent": "trader\n"}, "agent", "lower-case"),
        ({"agent": 5}, "agent", "lower-case"),
        ({"agent": "nul"}, "agent", "device name"),
        ({"agent": "com1"}, "agent", "device name"),
        ({"asset": "BTC\x7fUSD"}, "asset", "one line"),
        ({"asset": 5}, "asset", "must be text"),
        ({"asset": None}, "asset", "must be text"),
        ({"asset": "BTC\nUSD"}, "asset", "one line"),
        ({"asset": "BTC\x1fUSD"}, "asset", "one line"),
        ({"asset": " BTC-USD"}, "asset", "space"),
        ({"asset": "x" * 65}, "asset", "at most 64"),
        ({"asset": "\ud800"}, "asset", "UTF-8"),
        ({"version": None}, "version", "must be text"),
        ({"version": "v" * 201}, "version", "at most 200"),
        ({"answer": None}, "answer", "is required"),
        ({"answer": float("nan")}, "answer", "finite"),
        ({"answer": b"long"}, "answer", "bytes"),
        ({"answer": {"size": [1, float("inf")]}}, "answer.size.1", "finite"),
        ({"answer": {"a": {1: 2}}}, "answer.a", "must be text"),
        ({"answer": {"when": T0}}, "answer.when", "datetime"),
        ({"answer": {"n": 10**5000}}, "answer", "too long"),
        ({"seen": [10**5000]}, "seen", "too long"),
        ({"position": True}, "position", "number"),
        ({"position": "1"}, "position", "number"),
        ({"position": float("inf")}, "position", "finite"),
        ({"position": float("nan")}, "position", "finite"),
        ({"seen": {"k": object()}}, "seen.k", "object"),
        ({"seen": float("nan")}, "seen", "finite"),
    ],
)
def test_what_a_decision_must_be(changes, field, why):
    with pytest.raises(Refused) as refused:
        decided(**changes)
    assert refused.value.field == field and why in refused.value.message


def test_the_same_decision_again_changes_nothing_and_another_one_is_refused(tmp_path):
    with Journal(tmp_path / "j.sqlite") as journal:
        assert journal.record(decided(position=1, seen={"a": 1})) is True
        assert journal.record(decided(position=1.0, seen={"a": 1})) is False
        before = journal.export()
        others = (
            decided(answer="short", position=1, seen={"a": 1}),
            decided(position=0, seen={"a": 1}),
            decided(position=1, seen={"a": 1}, version="v2"),
            decided(position=1, seen={"a": 2}),
            decided(position=1),
            decided(seen={"a": 1}),
        )
        for other in others:
            with pytest.raises(JournalError, match="never rewritten") as refused:
                journal.record(other)
            assert "trader on BTC-USD at 2026-01-05T04:00:00Z" in str(refused.value)
        assert journal.export() == before and journal.counts()["decisions"] == 1


def test_an_answer_of_1_is_not_an_answer_of_1_point_0():
    with Journal() as journal:
        journal.record(decided(answer={"size": 1}))
        with pytest.raises(JournalError, match="never rewritten"):
            journal.record(decided(answer={"size": 1.0}))
        assert journal.decisions()[0].answer == {"size": 1} and type(journal.decisions()[0].answer["size"]) is int


def test_decisions_come_back_in_order_of_time_then_agent_then_asset():
    assets = ["z", "a", "", "Z", "é", "日本", "a b"]
    with Journal() as journal:
        for hour in (2, 0, 1):
            for agent in ("trader", "news"):
                for asset in assets:
                    journal.record(decided(at=T0 + timedelta(hours=hour), agent=agent, asset=asset))
        got = [(d.at, d.agent, d.asset) for d in journal.decisions()]
        assert got == sorted(got) and len(got) == 42
        assert [d.asset for d in journal.decisions(agent="news")][:7] == sorted(assets)
        assert {d.agent for d in journal.decisions(agent="news")} == {"news"}


# -------------------------------------------------------------------- files


def test_a_file_that_is_not_a_journal_is_refused_and_left_alone(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("some notes, and not a database at all\n" * 40, encoding="utf-8")
    short = tmp_path / "short.sqlite"
    short.write_bytes(b"hello")
    theirs = tmp_path / "theirs.sqlite"
    db = sqlite3.connect(theirs)
    db.execute("CREATE TABLE theirs (x)")
    db.execute("INSERT INTO theirs VALUES (1)")
    db.commit()
    db.close()
    for path in (notes, short, theirs):
        before = path.read_bytes()
        with pytest.raises(JournalError, match="not a milli-agents journal") as refused:
            Journal(path)
        assert str(path) in str(refused.value)
        assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "short.sqlite", "theirs.sqlite"]


def test_another_program_s_database_is_not_a_journal_whatever_it_holds(tmp_path):
    named_alike = tmp_path / "named-alike.sqlite"  # tables with the journal's names, and not its mark
    db = sqlite3.connect(named_alike)
    db.execute("CREATE TABLE decisions (id)")
    db.execute("CREATE TABLE outcomes (id)")
    db.commit()
    db.close()
    marked_alike = tmp_path / "marked-alike.sqlite"  # the journal's mark, and none of its tables
    db = sqlite3.connect(marked_alike)
    db.execute(f"PRAGMA application_id = {0x4D4C4A31}")
    db.execute("CREATE TABLE other (x)")
    db.commit()
    db.close()
    for path in (named_alike, marked_alike):
        before = path.read_bytes()
        with pytest.raises(JournalError, match="not a milli-agents journal"):
            Journal(path)
        assert path.read_bytes() == before


def test_a_journal_from_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided())
    db = sqlite3.connect(path)
    db.execute("PRAGMA user_version = 99")
    db.commit()
    db.close()
    with pytest.raises(JournalError, match="newer"):
        Journal(path)


def test_a_journal_is_not_made_where_one_was_only_to_be_read(tmp_path):
    with pytest.raises(JournalError, match="not found"):
        Journal(tmp_path / "none.sqlite", create=False)
    with pytest.raises(JournalError, match="cannot be opened"):
        Journal(tmp_path / "no-such-folder" / "j.sqlite")
    with pytest.raises(JournalError, match="cannot be opened|not a milli-agents journal"):
        Journal(tmp_path)  # a folder
    assert list(tmp_path.iterdir()) == []


def test_an_empty_file_becomes_a_journal(tmp_path):
    path = tmp_path / "j.sqlite"
    path.touch()
    with Journal(path) as journal:
        journal.record(decided())
    with Journal(path, create=False) as journal:
        assert journal.counts()["decisions"] == 1


def test_a_closed_journal_lets_go_of_its_file(tmp_path):
    path = tmp_path / "журнал ö.sqlite"
    with Journal(path) as journal:
        journal.record(decided())
        journal.add([an_outcome(decided())])
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # nothing left beside it
    path.unlink()  # Windows refuses this while the file is open
    assert not path.exists()


def test_a_journal_that_could_not_be_opened_holds_no_file(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a database\n" * 100, encoding="utf-8")
    with pytest.raises(JournalError):
        Journal(notes)
    notes.unlink()
    assert not notes.exists()


@pytest.fixture
def opened(monkeypatch) -> list:
    """Every connection made from here on, so that a test can ask whether each was closed.
    Linux and macOS let an open file be deleted, so deleting it shows this on Windows only."""
    made, connect = [], sqlite3.connect

    def remembering(*args, **kwargs):
        made.append(connect(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(sqlite3, "connect", remembering)
    return made


def closed(connection) -> bool:
    try:
        connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def test_closing_a_journal_closes_its_file(tmp_path, opened):
    with Journal(tmp_path / "j.sqlite") as journal:
        journal.record(decided())
        assert [closed(connection) for connection in opened] == [False]
    assert [closed(connection) for connection in opened] == [True]
    journal = Journal()
    journal.close()
    assert closed(opened[-1])


def test_a_file_that_was_refused_is_closed(tmp_path, opened):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a database\n" * 100, encoding="utf-8")
    theirs = tmp_path / "theirs.sqlite"
    db = sqlite3.connect(theirs)
    db.execute("CREATE TABLE theirs (x)")
    db.commit()
    db.close()
    newer = tmp_path / "newer.sqlite"
    Journal(newer).close()
    db = sqlite3.connect(newer)
    db.execute("PRAGMA user_version = 99")
    db.commit()
    db.close()
    for path in (notes, theirs, newer):
        opened.clear()
        with pytest.raises(JournalError):
            Journal(path)
        assert [closed(connection) for connection in opened] == [True], path.name


def test_a_file_that_may_not_be_written_is_refused_and_closed(tmp_path, opened):
    path = tmp_path / "read-only.sqlite"
    path.touch()
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("this user may write any file")
        with pytest.raises(JournalError, match="cannot be written") as refused:
            Journal(path)
        assert str(path) in str(refused.value)
        assert [closed(connection) for connection in opened] == [True]
        assert path.read_bytes() == b""
    finally:
        path.chmod(0o644)


# ----------------------------------------------------------------- outcomes


def test_outcomes_are_added_once_and_never_rewritten():
    with Journal() as journal:
        d = decided()
        journal.record(d)
        assert journal.add([an_outcome(d), an_outcome(d, kind="label", name="review", value="kept")]) == 2
        assert journal.add([an_outcome(d)]) == 0
        assert [(o.kind, o.name) for o in journal.outcomes()] == [("label", "review"), ("return", "4h")]
        assert journal.outcomes(kind="return") == [an_outcome(d)]
        assert journal.outcomes(d.id, kind="label", name="review")[0].value == "kept"
        assert journal.outcomes("no-such-id") == [] and journal.outcomes(name="24h") == []
        before = journal.export()
        with pytest.raises(JournalError, match="never rewritten") as refused:
            journal.add([an_outcome(d, name="24h", at=T0 + timedelta(hours=24)), an_outcome(d, value={"return": 0.5})])
        assert "return 4h" in str(refused.value) and "trader on BTC-USD" in str(refused.value)
        assert journal.export() == before  # the first of the two was not kept either
        with pytest.raises(JournalError, match="never rewritten"):
            journal.add([an_outcome(d, at=T0 + timedelta(hours=5))])
        with pytest.raises(JournalError, match="never rewritten"):
            journal.add([an_outcome(d, value={"return": 0.25, "note": 1})])
        assert journal.export() == before
        assert journal.counts() == {"decisions": 1, "return": 1, "fill": 0, "label": 1, "event": 0}


def test_an_outcome_belongs_to_a_decision_and_comes_after_it():
    with Journal() as journal:
        d, other = decided(), decided(asset="ETH-USD")
        journal.record(d)
        with pytest.raises(JournalError, match="no decision"):
            journal.add([an_outcome(other)])
        with pytest.raises(JournalError, match="before its decision"):
            journal.add([an_outcome(d, at=T0 - timedelta(microseconds=1))])
        assert journal.outcomes() == []
        assert journal.add([an_outcome(d, at=T0)]) == 1  # known at that very moment


def test_a_fill_belongs_to_one_decision():
    with Journal() as journal:
        d, other = decided(), decided(asset="ETH-USD")
        journal.record(d)
        journal.record(other)
        journal.add([an_outcome(d, kind="fill", name="f-1")])
        with pytest.raises(JournalError, match="fill f-1"):
            journal.add([an_outcome(other, kind="fill", name="f-1")])
        assert journal.add([an_outcome(other, kind="label", name="f-1")]) == 1  # a label may share a name


@pytest.mark.parametrize(
    "changes, field, why",
    [
        ({"kind": "profit"}, "kind", "return, fill, label or event"),
        ({"name": ""}, "name", "empty"),
        ({"name": "a\nb"}, "name", "one line"),
        ({"name": 4}, "name", "must be text"),
        ({"decision": ""}, "decision", "empty"),
        ({"value": None}, "value", "is required"),
        ({"value": float("nan")}, "value", "finite"),
        ({"value": {"a": [object()]}}, "value.a.0", "object"),
        ({"at": "2026-01-05T08:00:00"}, "at", "no time zone"),
    ],
)
def test_what_an_outcome_must_be(changes, field, why):
    with pytest.raises(Refused) as refused:
        an_outcome(decided(), **changes)
    assert refused.value.field == field and why in refused.value.message


# ------------------------------------------------------------------- export


def test_the_export_is_one_fixed_line_for_each_decision():
    with Journal() as journal:
        d = decided(version="v3", position=1, seen={"b": 1, "a": "é"})
        journal.record(d)
        journal.record(Decision(at=T0, agent="news", answer={"event": True}))
        journal.add([an_outcome(d), an_outcome(d, kind="label", name="review", value="kept", at=T0)])
        seen = hashlib.sha256(b'{"a":"\\u00e9","b":1}').hexdigest()
        news = decision_id("news", "", T0)
        assert journal.export() == (
            '{"agent":"news","answer":{"event":true},"asset":"","at":"2026-01-05T04:00:00Z","id":"' + news + '",'
            '"outcomes":[],"position":null,"seen_sha256":null,"version":""}\n'
            '{"agent":"trader","answer":"long","asset":"BTC-USD","at":"2026-01-05T04:00:00Z","id":"' + d.id + '",'
            '"outcomes":[{"at":"2026-01-05T04:00:00Z","kind":"label","name":"review","value":"kept"},'
            '{"at":"2026-01-05T08:00:00Z","kind":"return","name":"4h","value":{"return":0.25}}],'
            '"position":1.0,"seen_sha256":"' + seen + '","version":"v3"}\n'
        )
        assert journal.digest() == "sha256:" + hashlib.sha256(journal.export().encode("ascii")).hexdigest()
    with Journal() as empty:
        assert empty.export() == ""
        assert empty.digest() == "sha256:" + hashlib.sha256(b"").hexdigest()


def test_the_export_does_not_depend_on_the_order_things_were_written():
    many = [
        decided(agent=agent, asset=asset, at=T0 + timedelta(hours=hour), answer={"n": hour})
        for hour in (0, 1, 2)
        for agent in ("trader", "news")
        for asset in ("ETH-USD", "BTC-USD", "")
    ]
    exports = set()
    for order in (many, many[::-1], sorted(many, key=lambda d: d.id)):
        with Journal() as journal:
            for d in order:
                journal.record(d)
            for d in order:
                if d.asset == "BTC-USD":
                    journal.add([an_outcome(d, name=name) for name in ("4h", "1h")])
            exports.add(journal.export())
            lines = [json.loads(line) for line in journal.export().splitlines()]
            assert [(line["at"], line["agent"], line["asset"]) for line in lines] == sorted(
                (stamp(d.at), d.agent, d.asset) for d in many
            )
            assert [o["name"] for o in lines[1]["outcomes"]] == ["1h", "4h"]
    assert len(exports) == 1


def test_what_an_agent_was_shown_is_in_the_digest():
    digests = set()
    for seen in (None, {}, {"a": 1}, {"a": 2}, [1], "1", 1):
        with Journal() as journal:
            journal.record(decided(seen=seen))
            digests.add(journal.digest())
    assert len(digests) == 7


@pytest.mark.parametrize(
    "number",
    [0.1 + 0.2, 1e-320, 5e-324, 1.7976931348623157e308, -0.0, 123456789.12345679, 2**70, -(2**63) - 1, 0, 1.0],
)
def test_numbers_come_back_exactly(tmp_path, number):
    d = decided(answer={"size": number}, position=float(number) if isinstance(number, float) else None)
    with Journal(tmp_path / "j.sqlite") as journal:
        journal.record(d)
        journal.add([an_outcome(d, value=number)])
    with Journal(tmp_path / "j.sqlite") as journal:
        [back], [outcome] = journal.decisions(), journal.outcomes()
        got = [back.answer["size"], outcome.value, *([back.position] if isinstance(number, float) else [])]
        for one in got:
            assert type(one) is type(number) and repr(one) == repr(number)  # repr tells -0.0 from 0.0
        assert json.loads(journal.export())["answer"]["size"] == number


@pytest.mark.parametrize(
    "text", ["é", "日本語", "🙂", 'say "hi" \\ there', "line\nbreak\ttab", " \u0085\x00", "\ud83d", " padded ", ""]
)
def test_text_comes_back_exactly(tmp_path, text):
    d = decided(answer=text, seen={text: [text]})
    with Journal(tmp_path / "j.sqlite") as journal:
        journal.record(d)
        journal.add([an_outcome(d, kind="label", name="note", value={text: text})])
    with Journal(tmp_path / "j.sqlite") as journal:
        [back], [outcome] = journal.decisions(), journal.outcomes()
        assert back.answer == text and back.seen == {text: [text]} and outcome.value == {text: text}
        assert journal.export().isascii() and journal.export().count("\n") == 1
        assert json.loads(journal.export())["answer"] == text


def test_an_asset_may_be_written_in_any_script(tmp_path):
    with Journal(tmp_path / "j.sqlite") as journal:
        journal.record(decided(asset="BTC-€ 日本"))
    with Journal(tmp_path / "j.sqlite") as journal:
        assert journal.decisions()[0].asset == "BTC-€ 日本"
        assert journal.export().isascii()


# --------------------------------------------- what the independent review found


@pytest.mark.parametrize(
    "text, moment",
    [
        ("2026-01-05T04:00Z", T0),
        ("2026-01-05 04:00:00Z", T0),
        ("2026-01-05T04:00:00.5Z", T0 + timedelta(milliseconds=500)),
        ("2026-01-05T04:00:00.123456+00:00", T0 + timedelta(microseconds=123456)),
        ("2026-01-04T22:30:00-05:30", T0),
        ("2026-01-05T04:00:00-00:00", T0),
        ("2026-01-05T04:00:00+0000", T0),  # as `date +%FT%T%z` and strftime's %z write it
        ("2026-01-05T13:00:00+0900", T0),
        ("2026-01-05 04:00:00+00", T0),  # as PostgreSQL writes it
        ("2026-01-04T23:00:00-05", T0),
        ("2026-01-05T04:00:00.000000000Z", T0),  # nanoseconds, none of them lost
        ("2026-01-05T04:00:00.123456000+00:00", T0 + timedelta(microseconds=123456)),
    ],
)
def test_the_ways_a_time_may_be_written(text, moment):
    assert utc(text) == moment


@pytest.mark.parametrize(
    "text, why",
    [
        ("2026-01-05T04:30:15+00:00:00.5", "not a time"),  # Python 3.13 reads this half a second earlier than 3.12
        ("2026-01-05T04:30:15.Z", "not a time"),  # Python 3.12 takes this and 3.13 does not
        ("2026-01-05T02.5Z", "not a time"),  # half past two in ISO 8601, and two o'clock to Python
        ("2026-01-05T04Z", "not a time"),
        ("20260105T040000Z", "not a time"),
        ("2026-W02-1T04:00:00Z", "not a time"),
        ("2026-01-05t04:00:00z", "not a time"),
        ("2026-01-05T04:00:00\x00Z", "not a time"),
        ("2026-01-05T04:00:00Z\n", "not a time"),
        (" 2026-01-05T04:00:00Z", "not a time"),
        ("２０２６-01-05T04:00:00Z", "not a time"),  # digits, though not the ASCII ones
        ("2026-01-05T24:00:00Z", "not a time"),
        ("2026-02-30T04:00:00Z", "not a time"),
        ("2026-01-05T04:00:00+24:00", "not a time"),
        ("2026-01-05T04:00:00+090", "not a time"),
        ("2026-01-05T04:00:00+09000", "not a time"),
        ("2026-01-05T04:00:00+2400", "not a time"),
        ("2026-01-05T04:00:00+24", "not a time"),
        ("2026-01-05T04:00:00+09:0", "not a time"),
        ("2026-01-05Z", "not a time"),
        ("2026-01-05T04:00:00.1234567Z", "microsecond"),  # cut short, two moments would become one
        ("2026-01-05T04:00:00.123456789+00:00", "microsecond"),
    ],
)
def test_a_time_is_read_one_way_by_every_python(text, why):
    with pytest.raises(ValueError, match=why):
        utc(text)


@pytest.mark.parametrize("position", [10**400, -(10**400), 2**53 + 1, -(2**53) - 1])
def test_a_number_that_cannot_be_kept_exactly_is_refused(position):
    with pytest.raises(Refused) as refused:
        decided(position=position)
    assert refused.value.field == "position" and "exactly" in refused.value.message
    assert decided(position=2**53).position == float(2**53)


def test_whether_a_journal_holds_a_decision_can_be_asked_without_writing():
    with Journal() as journal:
        assert journal.holds(decided()) is False
        assert journal.counts()["decisions"] == 0
        journal.record(decided())
        assert journal.holds(decided()) is True
        with pytest.raises(JournalError, match="never rewritten"):
            journal.holds(decided(answer="short"))
        assert journal.counts()["decisions"] == 1


def test_an_empty_file_is_not_made_a_journal_when_one_was_only_to_be_read(tmp_path):
    path = tmp_path / "notes.txt"
    path.touch()
    with pytest.raises(JournalError, match="not a milli-agents journal"):
        Journal(path, create=False)
    assert path.read_bytes() == b""


def test_a_name_that_sqlite_takes_to_mean_no_file_is_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        with Journal(":memory:") as journal:
            journal.record(decided())
    except JournalError:
        return  # Windows has no file of that name, and says so
    with Journal(":memory:", create=False) as journal:
        assert journal.counts()["decisions"] == 1
    assert [entry.name for entry in tmp_path.iterdir()] == [":memory:"]


def test_a_name_too_long_for_a_file_is_refused(tmp_path):
    for create in (True, False):
        with pytest.raises(JournalError) as refused:
            Journal(tmp_path / ("j" * 5000), create=create)
        assert str(refused.value).count("j" * 5000) == 1


def test_a_journal_that_may_not_be_written_can_still_be_read(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided())
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("this user may write any file")
        with Journal(path, create=False) as journal:
            assert journal.counts()["decisions"] == 1
            assert journal.record(decided()) is False  # nothing to write
            with pytest.raises(JournalError, match="cannot be written") as refused:
                journal.record(decided(agent="news"))
            assert str(path) in str(refused.value)
            with pytest.raises(JournalError, match="cannot be written"):
                journal.add([an_outcome(decided())])
            assert journal.counts() == {"decisions": 1, "return": 0, "fill": 0, "label": 0, "event": 0}
    finally:
        path.chmod(0o644)


def test_a_journal_that_another_program_is_writing_says_so(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path, wait=0.05) as journal:
        journal.record(decided())
        other = sqlite3.connect(path, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")  # another program is in the middle of writing
            with pytest.raises(JournalError, match="cannot be written") as refused:
                journal.record(decided(agent="news"))
            assert str(path) in str(refused.value) and "locked" in str(refused.value)
            assert journal.counts()["decisions"] == 1  # reading goes on
            other.execute("ROLLBACK")
            assert journal.record(decided(agent="news")) is True
        finally:
            other.close()


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE decisions SET answer = 'not json'",
        "UPDATE decisions SET agent = 'NOT A NAME'",
        "UPDATE decisions SET at = 'noon'",
        "UPDATE decisions SET at = 9223372036854775807",
        "UPDATE decisions SET position = 'much'",
        "UPDATE outcomes SET value = '{'",
        "UPDATE outcomes SET kind = 'profit'",
        "UPDATE outcomes SET at = 'later'",
    ],
)
def test_a_journal_that_another_program_changed_is_refused_by_name(tmp_path, change):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided(position=1.0))
        journal.add([an_outcome(decided())])
    db = sqlite3.connect(path)
    db.execute(change)
    db.commit()
    db.close()
    with Journal(path) as journal:
        with pytest.raises(JournalError, match="cannot be read") as refused:
            journal.export()
        assert str(path) in str(refused.value)


def test_adding_to_a_journal_that_another_program_changed_is_refused_by_name(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided())
        journal.add([an_outcome(decided())])
    db = sqlite3.connect(path)
    db.execute("UPDATE outcomes SET at = 'later'")
    db.commit()
    db.close()
    with Journal(path) as journal:
        with pytest.raises(JournalError, match="cannot be read") as refused:
            journal.add([an_outcome(decided(), value={"return": 0.5})])
        assert str(path) in str(refused.value)


def test_a_journal_whose_file_is_damaged_is_refused_by_name(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        for hour in range(300):
            journal.record(decided(at=T0 + timedelta(hours=hour), seen={"text": "x" * 200}))
    whole = path.read_bytes()
    assert len(whole) > 40_000
    path.write_bytes(whole[:8192] + bytes(len(whole) - 8192))
    with pytest.raises(JournalError) as refused:
        with Journal(path, create=False) as journal:
            journal.export()
    assert str(path) in str(refused.value)


def test_two_programs_that_open_a_new_journal_at_once_both_get_it(tmp_path, monkeypatch):
    path = tmp_path / "j.sqlite"
    connect = sqlite3.connect
    another_made_it = []

    class Raced(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "BEGIN IMMEDIATE" and not another_made_it:
                # Between this program's look at the empty file and its first write,
                # another program makes the journal.
                another_made_it.append(True)
                Journal(path).close()
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **more: connect(*args, factory=Raced, **more))
    with Journal(path) as journal:
        assert journal.record(decided()) is True
    assert another_made_it


def test_what_is_read_together_is_one_state_of_the_journal(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal, Journal(path, wait=0.05) as another:
        journal.record(decided())
        with journal.reading():
            before = journal.export()
            with pytest.raises(JournalError, match="cannot be written"):
                another.record(decided(agent="news"))
            assert (journal.counts()["decisions"], journal.export()) == (1, before)
        assert another.record(decided(agent="news")) is True
        assert journal.counts()["decisions"] == 2


def test_two_programs_that_record_the_same_decision_at_once_both_keep_it(tmp_path, monkeypatch):
    path = tmp_path / "j.sqlite"
    Journal(path).close()
    connect = sqlite3.connect
    another_recorded_it = []

    class Raced(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "BEGIN IMMEDIATE" and not another_recorded_it:
                # Between this program's look for the decision and its write, another records it.
                another_recorded_it.append(True)
                with Journal(path) as another:
                    assert another.record(decided()) is True
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **more: connect(*args, factory=Raced, **more))
    with Journal(path) as journal:
        assert journal.record(decided()) is False
        assert journal.counts()["decisions"] == 1
    assert another_recorded_it


def test_recording_what_the_journal_holds_does_not_wait_for_another_program_that_is_writing(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path, wait=0.05) as journal:
        journal.record(decided())
        another = sqlite3.connect(path, isolation_level=None)
        another.execute("BEGIN IMMEDIATE")
        try:
            assert journal.record(decided()) is False
        finally:
            another.execute("ROLLBACK")
            another.close()


def test_a_journal_that_another_program_holds_locked_is_not_called_something_else(tmp_path):
    path = tmp_path / "j.sqlite"
    Journal(path).close()
    another = sqlite3.connect(path, isolation_level=None)
    another.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(JournalError, match="cannot be opened") as refused:
            Journal(path, wait=0.05)
        assert str(path) in str(refused.value) and "not a milli-agents journal" not in str(refused.value)
    finally:
        another.execute("ROLLBACK")
        another.close()


def test_a_refusal_to_rewrite_names_the_journal(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided())
        journal.add([an_outcome(decided())])
        with pytest.raises(JournalError, match="never rewritten") as refused:
            journal.record(decided(answer="other"))
        assert str(refused.value).startswith(f"{path}: ")
        with pytest.raises(JournalError, match="never rewritten") as refused:
            journal.add([an_outcome(decided(), value={"return": 0.5})])
        assert str(refused.value).startswith(f"{path}: ")
    with Journal() as journal:
        journal.record(decided())
        with pytest.raises(JournalError, match="never rewritten") as refused:
            journal.holds(decided(answer="other"))
        assert str(refused.value).startswith("The journal: ")
        assert journal.name == "The journal"


def test_a_journal_waits_for_another_program_only_as_long_as_it_was_told(tmp_path, monkeypatch):
    asked, connect = [], sqlite3.connect

    def remembering(*args, **kwargs):
        asked.append(kwargs)
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", remembering)
    Journal(tmp_path / "j.sqlite", wait=0.25).close()
    Journal(tmp_path / "k.sqlite").close()
    assert [kwargs["timeout"] for kwargs in asked] == [0.25, 5.0]
