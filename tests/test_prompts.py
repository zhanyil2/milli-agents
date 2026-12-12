"""What a language model is shown for one decision, and how its answer is read back."""

from __future__ import annotations

import pytest
from hand_market import market, t

from milli_rl.prompts import first_tokens, messages, parse

pytestmark = pytest.mark.portability

ANSWERS = ["long", "flat", "short"]


def test_the_messages_of_a_state_word_for_word():
    state = market().view(t("12:30")).state("BTC", bars=2, items=5)
    said = messages("trader", state, ANSWERS, position=0.5, others={"sentiment": "positive"})
    assert said == [
        {
            "role": "system",
            "content": "You are the trader agent of a trading team. Answer with one word: long, flat or short.",
        },
        {
            "role": "user",
            "content": (
                "asset: BTC\n"
                "now: 2026-03-02T12:30:00Z\n"
                "position: 0.5 of the account's worth\n"
                "bars, oldest first, each at the time it became known:\n"
                "2026-03-02T11:00:00Z close 110.0\n"
                "2026-03-02T12:00:00Z close 105.0\n"
                "news, oldest first:\n"
                "2026-03-02T10:30:00Z wire BTC: BTC up\n"
                "2026-03-02T11:15:00Z wire: Markets quiet\n"
                "the other agents said:\n"
                "sentiment: positive\n"
                "answer:"
            ),
        },
    ]


def test_what_is_left_out_is_not_mentioned():
    state = market().view(t("10:00")).state("BTC", bars=3, items=0)
    user = messages("sentiment", state, ["negative", "positive"])[1]["content"]
    assert user == (
        "asset: BTC\nnow: 2026-03-02T10:00:00Z\n"
        "bars, oldest first, each at the time it became known:\n2026-03-02T10:00:00Z close 100.0\nanswer:"
    )
    nothing = messages("sentiment", market().view(t("09:00")).state("BTC"), ["no", "yes"])[1]["content"]
    assert "bars, oldest first" not in nothing and "no bars are known yet" in nothing


def test_a_news_text_is_one_line_and_every_field_is_written():
    from milli_agents.market import Market
    from milli_agents.sources import Bar, NewsItem

    m = Market(
        [Bar("BTC", t("10:00"), 100.0, start=t("09:00"), open=99.5, high=101.0, low=99.0, volume=12.0)],
        [NewsItem("x", t("10:00"), "desk", "BTC", title="Halt", text="Trading\nstops\r\nat noon")],
    )
    user = messages("trader", m.view(t("10:00")).state("BTC"), ANSWERS)[1]["content"]
    assert "2026-03-02T10:00:00Z open 99.5 high 101.0 low 99.0 close 100.0 volume 12.0\n" in user
    assert "2026-03-02T10:00:00Z desk BTC: Halt. Trading stops at noon\n" in user


def test_two_answers_are_joined_by_or_and_a_position_of_zero_is_shown():
    state = market().view(t("10:00")).state("BTC")
    system, user = (m["content"] for m in messages("news", state, ["quiet", "alert"], position=0.0))
    assert system.endswith("Answer with one word: quiet or alert.")
    assert "position: 0.0 of the account's worth" in user


def test_an_agent_that_writes_text_is_asked_for_a_few_sentences():
    system = messages("news", market().view(t("10:00")).state("BTC"), [])[0]["content"]
    assert system == "You are the news agent of a trading team. Answer in a few sentences."


@pytest.mark.parametrize(
    ("text", "read"),
    [
        ("long", "long"),
        ("Long", "long"),
        ("  SHORT.", "short"),
        ("**flat** because the trend is weak", "flat"),
        ('"long"', "long"),
        ("longer", None),
        ("go long", None),
        ("", None),
        ("   ", None),
    ],
)
def test_an_answer_is_read_from_its_first_word(text, read):
    assert parse(text, ANSWERS) == read


def test_an_answer_of_several_words_and_the_longest_that_fits():
    answers = ["up", "up strongly", "down"]
    assert parse("Up  strongly, I think", answers) == "up strongly"
    assert parse("up, mildly", answers) == "up"
    assert parse("Upstream", answers) is None


class _Words:
    """A tokenizer that gives each word's letters as tokens: enough to find first tokens."""

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_first_tokens_tell_the_answers_apart_or_refuse():
    assert first_tokens(_Words(), ["long", "flat", "short"]) == [ord("l"), ord("f"), ord("s")]
    with pytest.raises(ValueError, match="'short' and 'sell' begin with the same token"):
        first_tokens(_Words(), ["long", "short", "sell"])
    with pytest.raises(ValueError, match="'' gives no token"):
        first_tokens(_Words(), ["long", ""])
