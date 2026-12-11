"""The outcome joiners: returns at a horizon, fills, labels and confirmed events.

The numbers are chosen so that every expected value is exact in binary (100 to 125 is 0.25),
which lets a test state the value and not repeat the code's arithmetic.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from milli_agents.journal import Decision, Journal, JournalError, Outcome, Refused, stamp
from milli_agents.outcomes import (
    EventRule,
    Fill,
    Item,
    Joined,
    Label,
    Price,
    join_events,
    join_fills,
    join_labels,
    join_returns,
    one_name_for,
)

pytestmark = pytest.mark.portability

DAY = datetime(2026, 1, 5, tzinfo=UTC)


def at(hour: int, minute: int = 0, second: int = 0, micro: int = 0) -> datetime:
    return DAY + timedelta(hours=hour, minutes=minute, seconds=second, microseconds=micro)


def decided(hour: int = 0, agent: str = "trader", asset: str = "BTC-USD", answer="long", **more) -> Decision:
    return Decision(at=at(hour), agent=agent, asset=asset, answer=answer, **more)


def journal_with(*decisions: Decision) -> Journal:
    journal = Journal()
    for decision in decisions:
        journal.record(decision)
    return journal


def P(hour: int, price: float, asset: str = "BTC-USD", **more) -> Price:
    return Price(asset, at(hour, **more), price)


def an_item(name: str, hour: int, minute: int = 0, source="exchange_notice", asset="BTC-USD", **more) -> Item:
    return Item(name, at(hour, minute, **more), source, asset)


def F(name: str, decision: Decision, hour: int = 0, second: int = 1, quantity=0.01, price=100.0, fee=0.05) -> Fill:
    return Fill(name, decision.id, at(hour, second=second), quantity, price, fee)


# ------------------------------------------------------------------ returns


def test_a_return_is_the_move_from_the_decision_to_the_horizon():
    d = decided(0)
    data = [P(5, 500.0), P(2, 300.0), P(-1, 80.0), P(4, 125.0), P(0, 100.0)]  # in no order
    with journal_with(d) as journal:
        assert join_returns(journal, iter(data), "4h") == Joined(added=1)
        value = {
            "entry": 100.0,
            "entry_at": "2026-01-05T00:00:00Z",
            "exit": 125.0,
            "exit_at": "2026-01-05T04:00:00Z",
            "return": 0.25,
        }
        assert journal.outcomes() == [Outcome(d.id, "return", "4h", at(4), value)]


def test_only_what_was_known_by_then_is_used():
    # The look-ahead guard, at both ends: a price one microsecond late is not the price.
    d = decided(0)
    data = [P(-1, 100.0), P(0, 999.0, micro=1), P(3, 75.0), P(4, 999.0, micro=1), P(5, 999.0)]
    with journal_with(d) as journal:
        join_returns(journal, data, "4h")
        assert journal.outcomes()[0].value == {
            "entry": 100.0,
            "entry_at": "2026-01-04T23:00:00Z",
            "exit": 75.0,
            "exit_at": "2026-01-05T03:00:00Z",
            "return": -0.25,
        }


def test_a_return_waits_until_the_prices_reach_the_horizon():
    with journal_with(decided(0)) as journal:
        early = [P(0, 100.0), P(1, 110.0), P(3, 120.0)]
        assert join_returns(journal, early, "4h") == Joined(waiting=1)
        assert join_returns(journal, [*early, P(4, 125.0)], "4h", until=at(3, 59)) == Joined(waiting=1)
        assert join_returns(journal, [], "4h") == Joined(waiting=1)
        assert journal.outcomes() == []
        assert join_returns(journal, [*early, P(4, 125.0)], "4h") == Joined(added=1)
        assert journal.outcomes()[0].value["return"] == 0.25
        assert join_returns(journal, [*early, P(4, 125.0), P(9, 1.0)], "4h") == Joined(already=1)
        assert join_returns(journal, early, "4h") == Joined(already=1)  # it does not go back to waiting


def test_the_caller_can_say_how_far_the_prices_are_complete():
    with journal_with(decided(0)) as journal:
        sparse = [P(0, 100.0), P(3, 125.0)]  # nothing traded after 03:00
        assert join_returns(journal, sparse, "4h") == Joined(waiting=1)
        assert join_returns(journal, sparse, "4h", until=at(4)) == Joined(added=1)
        assert journal.outcomes()[0].value["exit_at"] == "2026-01-05T03:00:00Z"
        assert journal.outcomes()[0].at == at(4)
    with pytest.raises(ValueError, match="no time zone"):
        join_returns(Journal(), sparse, "4h", until=datetime(2026, 1, 5, 4))


def test_the_prices_of_one_asset_say_nothing_about_another():
    with journal_with(decided(0), decided(0, asset="ETH-USD")) as journal:
        data = [P(0, 100.0), P(4, 125.0), P(9, 1.0), P(0, 10.0, "ETH-USD"), P(3, 11.0, "ETH-USD")]
        assert join_returns(journal, data, "4h") == Joined(added=1, waiting=1)
        assert [o.decision for o in journal.outcomes()] == [decided(0).id]


def test_a_price_as_old_as_the_horizon_is_not_used():
    d = decided(4)
    with journal_with(d) as journal:  # the price at the decision is four hours old
        done = join_returns(journal, [P(0, 100.0), P(7, 110.0), P(8, 125.0)], "4h")
        assert (done.added, done.waiting, done.already) == (0, 0, 0)
        assert done.without == ("trader on BTC-USD at 2026-01-05T04:00:00Z: no price newer than 4h at the decision",)
        assert journal.outcomes() == []
    with journal_with(d) as journal:  # one microsecond newer, and it is used
        assert join_returns(journal, [P(0, 100.0, micro=1), P(7, 110.0), P(8, 125.0)], "4h") == Joined(added=1)
    with journal_with(d) as journal:  # nothing new by the horizon: the exit would be the 04:00 price again
        done = join_returns(journal, [P(4, 100.0), P(9, 125.0)], "4h")
        assert done.without == ("trader on BTC-USD at 2026-01-05T04:00:00Z: no price newer than 4h at the horizon",)
    with journal_with(d) as journal:  # no price at all before the decision
        done = join_returns(journal, [P(5, 100.0), P(9, 125.0)], "4h")
        assert done.without == ("trader on BTC-USD at 2026-01-05T04:00:00Z: no price newer than 4h at the decision",)


def test_how_old_a_price_may_be_can_be_set():
    with journal_with(decided(2)) as journal:
        data = [P(-2, 100.0), P(7, 125.0)]
        assert len(join_returns(journal, data, "4h").without) == 1
        assert join_returns(journal, data, "4h", fresh="12h") == Joined(added=1)
        value = journal.outcomes()[0].value
        assert (value["return"], value["entry_at"], value["exit_at"]) == (
            0.0,
            "2026-01-04T22:00:00Z",
            "2026-01-04T22:00:00Z",
        )
    with journal_with(decided(4)) as journal:
        strict = join_returns(journal, [P(3, 100.0), P(7, 110.0), P(8, 125.0)], "4h", fresh="1h")
        assert strict.without == ("trader on BTC-USD at 2026-01-05T04:00:00Z: no price newer than 1h at the decision",)


def test_who_gets_a_return():
    with journal_with(decided(0), decided(0, agent="news"), decided(0, agent="sentiment", asset="")) as journal:
        data = [P(0, 100.0), P(2, 150.0), P(4, 125.0)]
        assert join_returns(journal, data, "4h", agents=["news"]) == Joined(added=1)
        assert [o.decision for o in journal.outcomes()] == [decided(0, agent="news").id]
        assert join_returns(journal, data, "4h") == Joined(added=1, already=1)  # none for a decision about no asset
        assert join_returns(journal, data, "2h", agents=["trader"]) == Joined(added=1)
        mine = journal.outcomes(decided(0).id)
        assert [(o.name, o.at, o.value["return"]) for o in mine] == [("2h", at(2), 0.5), ("4h", at(4), 0.25)]


def test_one_agent_may_be_named_without_a_list():
    news = decided(0, agent="news")
    with journal_with(decided(0), news) as journal:
        assert join_returns(journal, [P(0, 100.0), P(4, 125.0)], "4h", agents="news") == Joined(added=1)
        assert join_events(journal, BY_ITEM, until=at(4), agents="news") == Joined(added=1)
        assert {outcome.decision for outcome in journal.outcomes()} == {news.id}


def test_a_recorded_return_is_kept_when_the_data_changes():
    with journal_with(decided(0)) as journal:
        join_returns(journal, [P(0, 100.0), P(4, 125.0)], "4h")
        before = journal.export()
        done = join_returns(journal, [P(0, 100.0), P(4, 150.0)], "4h")
        assert (done.added, done.already, done.waiting, done.without) == (0, 0, 0, ())
        [line] = done.differs
        assert "trader on BTC-USD at 2026-01-05T00:00:00Z" in line and "return 4h" in line
        assert "0.25" in line and "0.5" in line
        assert journal.export() == before


def test_two_prices_for_one_moment_must_agree():
    with journal_with(decided(0)) as journal:
        with pytest.raises(ValueError, match="two prices for BTC-USD at 2026-01-05T00:00:00Z"):
            join_returns(journal, [P(0, 100.0), P(0, 101.0), P(4, 125.0)], "4h")
        assert journal.outcomes() == []
        assert join_returns(journal, [P(0, 100.0), P(0, 100.0), P(4, 125.0)], "4h") == Joined(added=1)


@pytest.mark.parametrize("horizon", ["4 hours", "4", "0h", "", "h", "4H", 4])
def test_a_horizon_is_a_number_and_a_unit(horizon):
    with pytest.raises(ValueError, match="30m, 4h, 7d"):
        join_returns(Journal(), [], horizon)


@pytest.mark.parametrize(
    "make, field",
    [
        (lambda: Price("BTC-USD", at(0), 0.0), "price"),
        (lambda: Price("BTC-USD", at(0), -1.0), "price"),
        (lambda: Price("BTC-USD", at(0), float("nan")), "price"),
        (lambda: Price("BTC-USD", at(0), float("inf")), "price"),
        (lambda: Price("BTC-USD", at(0), "100"), "price"),
        (lambda: Price("BTC-USD", at(0), True), "price"),
        (lambda: Price("BTC-USD", at(0), 10**400), "price"),
        (lambda: Fill("f-1", "d", at(0), 2**53 + 1, 1.0), "quantity"),
        (lambda: Fill("f-1", "d", at(0), 1.0, 1.0, -(10**400)), "fee"),
        (lambda: Price("", at(0), 1.0), "asset"),
        (lambda: Price("BTC-USD", "2026-01-05T00:00:00", 1.0), "at"),
        (lambda: Item("", at(0), "blog"), "id"),
        (lambda: Item("n-1", at(0), ""), "source"),
        (lambda: Item("n-1", "noon", "blog"), "at"),
        (lambda: Fill("", "d", at(0), 1.0, 1.0), "id"),
        (lambda: Fill("f-1", "", at(0), 1.0, 1.0), "decision"),
        (lambda: Fill("f-1", "d", at(0), 0.0, 1.0), "quantity"),
        (lambda: Fill("f-1", "d", at(0), float("nan"), 1.0), "quantity"),
        (lambda: Fill("f-1", "d", at(0), True, 1.0), "quantity"),
        (lambda: Fill("f-1", "d", at(0), 1.0, 0.0), "price"),
        (lambda: Fill("f-1", "d", at(0), 1.0, 1.0, float("inf")), "fee"),
        (lambda: Label("", "x", at(0), decision="d"), "name"),
        (lambda: Label("review", None, at(0), decision="d"), "value"),
        (lambda: Label("review", float("nan"), at(0), decision="d"), "value"),
        (lambda: Label("review", "x", at(0)), "decision"),
        (lambda: Label("review", "x", at(0), decision="d", asset="BTC-USD", start=at(0), end=at(1)), "decision"),
        (lambda: Label("review", "x", at(0), asset="BTC-USD", start=at(0)), "end"),
        (lambda: Label("review", "x", at(0), asset="BTC-USD", end=at(1)), "start"),
        (lambda: Label("review", "x", at(0), asset="BTC-USD", start=at(1), end=at(1)), "end"),
        (lambda: Label("review", "x", at(0), decision="d", agent="news"), "agent"),
        (lambda: EventRule("", "4h", move=0.1), "name"),
        (lambda: EventRule("confirmed", "4 hours", move=0.1), "horizon"),
        (lambda: EventRule("confirmed", "4h"), "sources"),
        (lambda: EventRule("confirmed", "4h", sources=("",)), "sources"),
        (lambda: EventRule("confirmed", "4h", sources="exchange_notice"), "sources"),
        (lambda: EventRule("confirmed", "4h", move=0.0), "move"),
        (lambda: EventRule("confirmed", "4h", move=-0.1), "move"),
        (lambda: EventRule("confirmed", "4h", move=float("nan")), "move"),
        (lambda: EventRule("confirmed", "4h", move=True), "move"),
    ],
)
def test_what_is_given_to_a_joiner_must_be_what_it_says(make, field):
    with pytest.raises(Refused) as refused:
        make()
    assert refused.value.field == field


def test_whole_numbers_are_taken_as_numbers():
    assert Price("BTC-USD", at(0), 100).price == 100.0 and isinstance(Price("BTC-USD", at(0), 100).price, float)
    fill = Fill("f-1", "d", "2026-01-05T09:00:00+09:00", 1, 100, -1)  # a fee below zero is a rebate
    assert (fill.at, fill.quantity, fill.price, fill.fee) == (at(0), 1.0, 100.0, -1.0)
    assert all(isinstance(number, float) for number in (fill.quantity, fill.price, fill.fee))


# -------------------------------------------------------------------- fills


def test_fills_join_the_decision_that_caused_them():
    d, other = decided(0), decided(4)
    with journal_with(d, other) as journal:
        done = join_fills(journal, [F("f-2", d, second=3, quantity=-0.02), F("f-1", d), F("f-3", other, hour=4)])
        assert done == Joined(added=3)
        assert [(o.name, o.at, o.value) for o in journal.outcomes(d.id)] == [
            ("f-1", at(0, second=1), {"quantity": 0.01, "price": 100.0, "fee": 0.05}),
            ("f-2", at(0, second=3), {"quantity": -0.02, "price": 100.0, "fee": 0.05}),
        ]
        assert [o.name for o in journal.outcomes(other.id, kind="fill")] == ["f-3"]
        assert join_fills(journal, [F("f-1", d), F("f-1", d)]) == Joined(already=2)
        assert join_fills(journal, []) == Joined()


def test_a_fill_at_the_moment_of_its_decision_is_taken():
    d = decided(0)
    with journal_with(d) as journal:
        assert join_fills(journal, [F("f-1", d, second=0)]) == Joined(added=1)


def test_a_fill_that_cannot_be_joined_is_said_and_left_out():
    d, other = decided(4), decided(8)
    with journal_with(d, other) as journal:
        join_fills(journal, [F("f-1", d, hour=4)])
        before = journal.export()
        done = join_fills(
            journal,
            [
                Fill("f-2", "0" * 24, at(5), 0.01, 100.0),  # nobody decided this
                F("f-3", d, hour=3),  # an hour before its decision
                F("f-1", d, hour=4, price=101.0),  # f-1 again, at another price
                F("f-1", other, hour=9),  # f-1 again, for another decision
            ],
        )
        assert (done.added, done.already, done.waiting) == (0, 0, 0)
        assert len(done.without) == 2 and len(done.differs) == 2
        assert any("fill f-2" in line and "no decision" in line for line in done.without)
        assert any("fill f-3" in line and "before its decision" in line for line in done.without)
        assert all("fill f-1" in line for line in done.differs)
        assert any("another decision" in line for line in done.differs)
        assert journal.export() == before


def test_two_copies_of_a_fill_in_one_batch_must_agree():
    d = decided(0)
    with journal_with(d) as journal:
        done = join_fills(journal, [F("f-1", d), F("f-1", d, price=101.0)])
        assert (done.added, len(done.differs)) == (1, 1)
        assert journal.outcomes()[0].value["price"] in (100.0, 101.0) and len(journal.outcomes()) == 1


def test_the_fill_known_first_is_recorded_in_whatever_order_they_are_given():
    d = decided(0)
    first, later = F("f-1", d, second=1, price=100.0), F("f-1", d, second=2, price=101.0)
    at_the_same_moment = F("f-1", d, second=1, price=99.0)
    for fills in ([first, later, at_the_same_moment], [at_the_same_moment, later, first], [later, first]):
        with journal_with(d) as journal:
            done = join_fills(journal, fills)
            assert (done.added, len(done.differs)) == (1, len(fills) - 1)
            kept = 99.0 if at_the_same_moment in fills else 100.0
            assert [(o.at, o.value["price"]) for o in journal.outcomes()] == [(at(0, second=1), kept)]


def test_a_fill_names_no_account():
    # Journals are uploaded for training. What is not in a fill cannot be uploaded with it.
    assert [f.name for f in dataclasses.fields(Fill)] == ["id", "decision", "at", "quantity", "price", "fee"]


# ------------------------------------------------------------------- labels


def test_a_label_joins_by_decision_or_by_asset_and_time():
    s0, s4 = decided(0, agent="sentiment"), decided(4, agent="sentiment")
    t0, e0 = decided(0), decided(0, agent="sentiment", asset="ETH-USD")
    with journal_with(s0, s4, t0, e0) as journal:
        window = Label("sentiment", "positive", at(4), asset="BTC-USD", start=at(0), end=at(4), agent="sentiment")
        done = join_labels(journal, [window, Label("review", "kept", at(6), decision=t0.id)])
        assert done == Joined(added=2)
        assert [(o.decision, o.name, o.value, o.at) for o in journal.outcomes()] == [
            (s0.id, "sentiment", "positive", at(4)),
            (t0.id, "review", "kept", at(6)),
        ]  # the window ends before 04:00, so the 04:00 decision has none
        assert join_labels(journal, [window]) == Joined(already=1)
        everyone = Label("regime", {"calm": True}, at(5), asset="BTC-USD", start=at(0), end=at(4, micro=1))
        assert join_labels(journal, [everyone]) == Joined(added=3)  # with no agent named: all three on BTC
        assert journal.outcomes(s4.id)[0].value == {"calm": True}
        assert join_labels(journal, [Label("regime", "x", at(9), asset="SOL-USD", start=at(0), end=at(9))]) == Joined()


def test_a_label_known_before_the_decision_is_not_an_outcome():
    d = decided(4)
    with journal_with(d) as journal:
        early = Label("review", "kept", at(3), decision=d.id)
        nobody = Label("review", "kept", at(5), decision="f" * 24)
        done = join_labels(journal, [early, nobody])
        assert (done.added, done.already, done.waiting, done.differs) == (0, 0, 0, ())
        assert any("known before the decision" in line and "trader on BTC-USD" in line for line in done.without)
        assert any("no decision" in line for line in done.without) and len(done.without) == 2
        assert journal.outcomes() == []
        assert join_labels(journal, [Label("review", "kept", at(4), decision=d.id)]) == Joined(added=1)


def test_the_label_known_first_is_recorded_in_whatever_order_they_are_given():
    d = decided(0)
    first = Label("review", "kept", at(5), decision=d.id)
    later = Label("review", "dropped", at(6), decision=d.id)
    at_the_same_moment = Label("review", "dropped", at(5), decision=d.id)
    for labels in ([first, later, at_the_same_moment], [at_the_same_moment, later, first], [later, first]):
        with journal_with(d) as journal:
            done = join_labels(journal, labels)
            assert (done.added, len(done.differs)) == (1, len(labels) - 1)
            kept = "dropped" if at_the_same_moment in labels else "kept"
            assert [(o.at, o.value) for o in journal.outcomes()] == [(at(5), kept)]


def test_a_recorded_label_is_kept():
    d = decided(0)
    with journal_with(d) as journal:
        join_labels(journal, [Label("review", "kept", at(6), decision=d.id)])
        done = join_labels(journal, [Label("review", "dropped", at(6), decision=d.id)])
        assert done.added == 0 and len(done.differs) == 1 and "label review" in done.differs[0]
        later = join_labels(journal, [Label("review", "kept", at(7), decision=d.id)])
        assert len(later.differs) == 1  # the same words, known at another time
        assert journal.outcomes()[0].value == "kept" and journal.outcomes()[0].at == at(6)


# ------------------------------------------------------------------- events

BY_ITEM = EventRule("confirmed", "4h", sources=("exchange_notice",))
BY_MOVE = EventRule("moved", "4h", move=0.25)
BY_EITHER = EventRule("confirmed", "4h", sources=("exchange_notice", "regulator"), move=0.25)


def test_an_item_from_a_named_source_confirms():
    d = decided(0, agent="news", answer={"event": True})
    items = [
        an_item("n-2", 3),
        an_item("n-1", 2, 30),
        an_item("n-0", 1, source="blog"),  # not a source the rule names
        an_item("n-9", 1, asset="ETH-USD"),  # about something else
    ]
    with journal_with(d) as journal:
        assert join_events(journal, BY_ITEM, items=iter(items), until=at(3)) == Joined(added=1)
        value = {"confirmed": True, "by": "item", "item": "n-1"}
        assert journal.outcomes() == [Outcome(d.id, "event", "confirmed", at(2, 30), value)]


def test_the_window_opens_after_the_decision_and_closes_with_the_horizon():
    d = decided(0, agent="news")
    cases = [
        (an_item("a", 0), False),
        (an_item("a", 0, micro=1), True),
        (an_item("a", 4), True),
        (an_item("a", 4, micro=1), False),
    ]
    for item, confirmed in cases:
        with journal_with(d) as journal:
            join_events(journal, BY_ITEM, items=[item], until=at(5))
            assert journal.outcomes()[0].value["confirmed"] is confirmed


def test_no_event_is_said_only_when_the_window_is_over():
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        assert join_events(journal, BY_ITEM, until=at(3, 59, 59, 999999)) == Joined(waiting=1)
        assert journal.outcomes() == []
        assert join_events(journal, BY_ITEM, until=at(4)) == Joined(added=1)
        assert journal.outcomes() == [Outcome(d.id, "event", "confirmed", at(4), {"confirmed": False})]


def test_a_confirmation_seen_early_is_the_one_seen_late():
    d = decided(0, agent="news")
    items = [an_item("n-1", 1), an_item("n-2", 2)]
    with journal_with(d) as early, journal_with(d) as late:
        # At 01:00 three hours of the window are still to come, and the answer is already final.
        assert join_events(early, BY_ITEM, items=items, until=at(1)) == Joined(added=1)
        join_events(late, BY_ITEM, items=items, until=at(9))
        assert early.export() == late.export()
        assert join_events(early, BY_ITEM, items=items, until=at(9)) == Joined(already=1)
        assert join_events(early, BY_ITEM, items=items, until=at(0, 30)) == Joined(already=1)


def test_what_comes_after_until_is_not_looked_at():
    # The caller says the data is complete up to `until`. Past it, an earlier item may be missing.
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        assert join_events(journal, BY_ITEM, items=[an_item("n-1", 3)], until=at(2)) == Joined(waiting=1)
        data = [P(0, 100.0), P(3, 200.0)]
        assert join_events(journal, BY_MOVE, prices=data, until=at(2)) == Joined(waiting=1)
        assert journal.outcomes() == []


def test_a_price_move_confirms():
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        data = [P(0, 100.0), P(1, 110.0), P(2, 75.0), P(3, 200.0)]
        assert join_events(journal, BY_MOVE, prices=data, until=at(2)) == Joined(added=1)
        # Down counts as up does, and a move of exactly the threshold counts.
        value = {"confirmed": True, "by": "move", "move": -0.25}
        assert journal.outcomes() == [Outcome(d.id, "event", "moved", at(2), value)]
    with journal_with(d) as journal:
        quiet = [P(0, 100.0), P(1, 124.0), P(4, 76.0), P(4, 300.0, micro=1), P(5, 300.0)]
        join_events(journal, BY_MOVE, prices=quiet, until=at(6))
        assert journal.outcomes() == [Outcome(d.id, "event", "moved", at(4), {"confirmed": False})]
    with journal_with(d) as journal:  # measured from the last price known at the decision, not a later one
        join_events(journal, BY_MOVE, prices=[P(-1, 100.0), P(0, 80.0, micro=1), P(1, 100.0), P(2, 125.0)], until=at(4))
        assert journal.outcomes()[0].at == at(2) and journal.outcomes()[0].value["move"] == 0.25


def test_the_first_confirmation_counts_and_an_item_wins_a_tie():
    d = decided(0, agent="news")
    data = [P(0, 100.0), P(2, 125.0)]
    with journal_with(d) as journal:
        join_events(journal, BY_EITHER, items=[an_item("n-1", 3)], prices=data, until=at(4))
        assert journal.outcomes() == [
            Outcome(d.id, "event", "confirmed", at(2), {"confirmed": True, "by": "move", "move": 0.25})
        ]
    with journal_with(d) as journal:
        join_events(journal, BY_EITHER, items=[an_item("n-1", 1, source="regulator")], prices=data, until=at(4))
        assert journal.outcomes()[0].value == {"confirmed": True, "by": "item", "item": "n-1"}
    with journal_with(d) as journal:
        join_events(journal, BY_EITHER, items=[an_item("n-7", 2), an_item("n-3", 2)], prices=data, until=at(4))
        assert journal.outcomes()[0].value == {"confirmed": True, "by": "item", "item": "n-3"}


def test_a_move_rule_needs_a_price_at_the_decision():
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        done = join_events(
            journal, BY_EITHER, items=[an_item("n-1", 1)], prices=[P(1, 100.0), P(2, 300.0)], until=at(4)
        )
        assert (done.added, done.waiting) == (0, 0)
        why = "no price newer than 4h at the decision, so no move can be measured"
        assert done.without == (f"news on BTC-USD at 2026-01-05T00:00:00Z: {why}",)
        assert journal.outcomes() == []
        stale = [P(-4, 100.0), P(2, 300.0)]
        assert len(join_events(journal, BY_MOVE, prices=stale, until=at(4)).without) == 1
        assert join_events(journal, BY_ITEM, items=[an_item("n-1", 1)], until=at(4)) == Joined(
            added=1
        )  # no move, no price needed


def test_who_gets_an_event_outcome():
    news, trader, nothing = decided(0, agent="news"), decided(0), decided(0, agent="news", asset="")
    with journal_with(news, trader, nothing) as journal:
        assert join_events(journal, BY_ITEM, until=at(4), agents=("news",)) == Joined(added=1)
        assert [o.decision for o in journal.outcomes()] == [news.id]
        assert join_events(journal, BY_ITEM, until=at(4)) == Joined(added=1, already=1)
        other = EventRule("listing", "1h", sources=("exchange_notice",))
        assert join_events(journal, other, items=[an_item("n-1", 1)], until=at(1), agents=["news"]) == Joined(added=1)
        assert [(o.name, o.value["confirmed"]) for o in journal.outcomes(news.id)] == [
            ("confirmed", False),
            ("listing", True),
        ]


def test_a_recorded_event_is_kept_when_the_data_changes():
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        join_events(journal, BY_ITEM, items=[an_item("n-1", 1)], until=at(4))
        before = journal.export()
        done = join_events(journal, BY_ITEM, items=[], until=at(4))
        assert done.added == 0 and len(done.differs) == 1 and "event confirmed" in done.differs[0]
        assert journal.export() == before
    with pytest.raises(ValueError, match="no time zone"):
        join_events(Journal(), BY_ITEM, until="2026-01-05T04:00:00")
    with pytest.raises(TypeError):
        join_events(Journal(), BY_ITEM)  # how far the data is complete must be said


def test_joined_reports_add_up():
    total = Joined(1, 2, 3, ("a",), ("x",)) + Joined(10, 20, 30, ("b",), ())
    assert total == Joined(11, 22, 33, ("a", "b"), ("x",))


# --------------------------------------------- what the independent review found


@pytest.mark.parametrize(
    "move, entry, price, confirmed",
    [
        (0.2, 10.0, 12.0, True),  # in doubles, 12 / 10 - 1 is 0.19999999999999996
        (0.2, 100.0, 120.0, True),
        (0.2, 100.0, 80.0, True),
        (0.1, 100.0, 90.0, True),
        (0.15, 100.0, 115.0, True),
        (0.4, 100.0, 140.0, True),
        (0.07, 100.0, 93.0, True),
        (0.07, 100.0, 107.0, True),
        (0.03, 3203.67, 3299.79, True),  # 3% of 3203.67 is 96.1101
        (0.03, 3203.67, 3299.78, False),
        (0.2, 100.0, 119.99, False),
        (0.2, 100.0, 80.01, False),
        (0.07, 100.0, 106.99, False),
        (1e-9, 1e9, 1e9 + 1, True),
        (1e-9, 1e9, 1e9 + 0.5, False),
    ],
)
def test_a_move_of_exactly_the_stated_size_confirms(move, entry, price, confirmed):
    d = decided(0, agent="news")
    with journal_with(d) as journal:
        rule = EventRule("moved", "4h", move=move)
        assert join_events(journal, rule, until=at(4), prices=[P(0, entry), P(1, price)]) == Joined(added=1)
        [outcome] = journal.outcomes()
        assert outcome.value["confirmed"] is confirmed
        if confirmed:
            assert outcome.value == {"confirmed": True, "by": "move", "move": price / entry - 1.0}


def test_the_decisions_to_judge_can_be_named():
    mine, theirs = decided(0), decided(0, agent="news")
    with journal_with(mine, theirs) as journal:
        data = [P(0, 100.0), P(4, 125.0)]
        assert join_returns(journal, data, "4h", decisions=[mine.id, "f" * 24]) == Joined(added=1)
        assert join_events(journal, BY_ITEM, until=at(4), decisions=iter([mine.id])) == Joined(added=1)
        assert {outcome.decision for outcome in journal.outcomes()} == {mine.id}
        assert join_returns(journal, data, "4h", decisions=[mine.id], agents=["news"]) == Joined()
        # Data that does not cover a decision says nothing about it: no outcome, and no report either.
        assert join_returns(journal, [], "2h", until=at(9), decisions=[]) == Joined()
        assert join_events(journal, BY_MOVE, until=at(9), decisions=[]) == Joined()
        assert len(journal.outcomes()) == 2


def test_data_about_another_day_does_not_contradict_what_is_recorded():
    monday = decided(8, agent="news")
    tuesday = decided(32, agent="news")
    with journal_with(monday) as journal:
        join_events(journal, BY_ITEM, until=at(24), items=[an_item("n-1", 9, 30)], decisions=[monday.id])
        journal.record(tuesday)
        done = join_events(journal, BY_ITEM, until=at(48), items=[], decisions=[tuesday.id])
        assert done == Joined(added=1)
        assert [(o.decision, o.value["confirmed"]) for o in journal.outcomes()] == [
            (monday.id, True),
            (tuesday.id, False),
        ]


def test_one_horizon_goes_by_one_name():
    with journal_with(decided(0)) as journal:
        join_returns(journal, [P(0, 100.0), P(4, 125.0)], "4h")
        with pytest.raises(JournalError, match="'4h'"):
            join_returns(journal, [P(0, 100.0), P(4, 150.0)], "240m")
        assert [outcome.name for outcome in journal.outcomes()] == ["4h"]
        assert join_returns(journal, [P(0, 100.0), P(1, 110.0)], "60m") == Joined(added=1)
        with pytest.raises(JournalError, match="'60m'"):
            join_returns(journal, [], "1h")
        assert join_returns(journal, [P(0, 100.0), P(4, 125.0)], "4h") == Joined(already=1)


def test_a_recorded_return_that_the_data_can_no_longer_give_is_kept_and_counted_as_already_there():
    with journal_with(decided(0)) as journal:
        join_returns(journal, [P(0, 100.0), P(4, 125.0)], "4h")
        assert join_returns(journal, [P(0, 100.0), P(9, 125.0)], "4h") == Joined(already=1)
        assert join_returns(journal, [P(0, 100.0)], "4h") == Joined(already=1)
        assert journal.outcomes()[0].value["return"] == 0.25


def test_a_return_too_large_for_a_number_is_said_and_not_recorded():
    journal = journal_with(decided(0), decided(4))
    joined = join_returns(journal, [P(0, 1e-320), P(1, 1e308), P(4, 100.0), P(5, 101.0)], "1h")
    assert joined.added == 1
    assert joined.without == (
        "trader on BTC-USD at 2026-01-05T00:00:00Z: the return from 1e-320 to 1e+308 is too large to keep as a number",
    )
    assert [stamp(outcome.at) for outcome in journal.outcomes()] == ["2026-01-05T05:00:00Z"]
    assert join_returns(journal, [P(0, 1e-320), P(1, 1e308), P(4, 100.0), P(5, 101.0)], "1h").without == joined.without


def test_a_move_too_large_for_a_number_is_said_and_not_recorded():
    journal = journal_with(decided(0), decided(4))
    rule = EventRule("jump", "1h", move=0.5)
    prices = [P(0, 1e-320), P(1, 1e308), P(4, 100.0), P(5, 200.0)]
    joined = join_events(journal, rule, until=at(6), prices=prices)
    assert joined.added == 1
    assert joined.without == (
        "trader on BTC-USD at 2026-01-05T00:00:00Z: the move from 1e-320 to 1e+308 is too large to keep as a number",
    )
    [kept] = journal.outcomes()
    assert kept.value == {"confirmed": True, "by": "move", "move": 1.0}


def test_one_horizon_has_one_name_and_the_refusal_names_the_journal(tmp_path):
    path = tmp_path / "j.sqlite"
    with Journal(path) as journal:
        journal.record(decided(0))
        join_returns(journal, [P(0, 100.0), P(4, 101.0)], "4h")
        with pytest.raises(JournalError) as refused:
            join_returns(journal, [P(0, 100.0), P(4, 101.0)], "240m")
        assert str(refused.value) == (
            f"{path} holds returns at this horizon under the name '4h', and '240m' would be a second name for them: "
            "write the horizon as '4h'"
        )
        with pytest.raises(JournalError, match="under the name '4h'"):
            one_name_for(journal, "240m")
        one_name_for(journal, "4h")
        one_name_for(journal, "8h")
