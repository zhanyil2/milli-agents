"""What a language model is shown for one decision, and how its answer is read back.

A slot learns on these messages and runs on them, so at run time a model is asked exactly
what it was trained on. They are built from a state (`View.state`: what was known at the
moment) and from nothing else of the market, and written the same way on every system:
times as the journal writes them, numbers as Python's shortest form that reads back the same,
the position first rounded to two places (as training draws it: a share after costs is no
number a slot ever saw).

A slot with a fixed set of answers is read by the first token of each answer (`first_tokens`):
the all-answers update raises the probability of those tokens, and the runtime picks the
answer whose first token is the most probable. An outside model's text is read by `parse`. A slot
that writes its decision (grpo) is read whole, as one word, by `milli_rl.rewards.meaning_of`, as its
rewards read it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_FIELDS = ("open", "high", "low", "close", "volume")


def _number(value: Any) -> str:
    return repr(float(value))


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _choices(answers: Sequence[str]) -> str:
    listed = [str(answer) for answer in answers]
    return listed[0] if len(listed) == 1 else f"{', '.join(listed[:-1])} or {listed[-1]}"


def messages(
    agent: str,
    state: Mapping[str, Any],
    answers: Sequence[str],
    position: float | None = None,
    others: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """The chat messages of one decision: what `agent` is asked, given the `state` known at the
    moment, the share of the account's worth it held before (`position`, for a trading slot) and
    what the agents it listens to answered at the same moment (`others`). With no `answers`, the
    agent writes text (a slot trained by grpo)."""
    one_word = all(len(str(answer).split()) == 1 for answer in answers)
    if not answers:
        asked = "Answer with your decision."
    else:
        asked = f"Answer with {'one word' if one_word else 'one of these'}: {_choices(answers)}."
    system = f"You are the {agent} agent of a trading team. {asked}"
    lines = [f"asset: {state['asset']}", f"now: {state['at']}"]
    if position is not None:
        # Two places, as training shows it: a share after costs (0.9966978011010003) is no number
        # a slot ever saw. + 0.0 writes -0.0 as 0.0.
        lines.append(f"position: {_number(round(float(position), 2) + 0.0)} of the account's worth")
    if state["bars"]:
        lines.append("bars, oldest first, each at the time it became known:")
        for bar in state["bars"]:
            shown = " ".join(f"{name} {_number(bar[name])}" for name in _FIELDS if name in bar)
            lines.append(f"{bar['at']} {shown}")
    else:
        lines.append("no bars are known yet")
    if state["items"]:
        lines.append("news, oldest first:")
        for item in state["items"]:
            about = f" {item['asset']}" if item.get("asset") else ""
            title, text = _one_line(item.get("title", "")), _one_line(item.get("text", ""))
            if title and text:
                said = f"{title}{'' if title[-1] in '.!?:' else '.'} {text}"
            else:
                said = title or text
            lines.append(f"{item['at']} {item['source']}{about}: {said}")
    if others:
        lines.append("the other agents said:")
        lines += [f"{name}: {_one_line(others[name])}" for name in sorted(others)]
    lines.append("answer:")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


def parse(text: Any, answers: Sequence[str]) -> str | None:
    """The answer that `text` begins with, as it is listed, or None: case and the spaces between
    words do not count, quotes and stars before it are skipped, and the answer must end where a
    word ends. Of several that fit ("up" and "up strongly"), the longest."""
    said = " ".join(str(text).split()).casefold().lstrip("\"'*`_ ")
    best: str | None = None
    for answer in answers:
        wanted = " ".join(str(answer).split()).casefold()
        if not wanted or not said.startswith(wanted):
            continue
        if len(said) > len(wanted) and said[len(wanted)].isalnum():
            continue  # "longer" is not "long"
        if best is None or len(wanted) > len(" ".join(best.split())):
            best = answer
    return best


def first_tokens(tokenizer: Any, answers: Sequence[str]) -> list[int]:
    """The first token of each answer as a model writes it at the start of its reply. Two answers
    that begin with the same token cannot be told apart this way, and are refused."""
    tokens: list[int] = []
    for answer in answers:
        ids = tokenizer.encode(str(answer), add_special_tokens=False)
        if not ids:
            raise ValueError(f"{answer!r} gives no token")
        if ids[0] in tokens:
            other = answers[tokens.index(ids[0])]
            raise ValueError(f"{other!r} and {answer!r} begin with the same token, so they cannot be told apart")
        tokens.append(ids[0])
    return tokens


def render(tokenizer: Any, said: Sequence[Mapping[str, str]]) -> str:
    """The messages as the text a language model reads, its turn opened: through the tokenizer's
    chat template, or, without one, the messages' text joined by blank lines, after the start
    token if the tokenizer starts every text with it. Either way the text holds every special
    token, so it is encoded without adding any (`add_special_tokens=False`). The trainers and the
    runtime both render with this, so a model is run on the text it was trained on."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(list(said), tokenize=False, add_generation_prompt=True)
    start = getattr(tokenizer, "bos_token_id", None)
    added = tokenizer("x")["input_ids"] if start is not None else []
    first = tokenizer.bos_token if added and added[0] == start else ""
    return first + "\n\n".join(message["content"] for message in said) + "\n"
