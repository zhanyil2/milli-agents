"""The prompt a language-model slot is asked with: built from a state and the position held.

A trainer, the scoring of a round and (later) the runtime must ask a slot in the same words,
or an adapter learns one prompt and is asked another. So the prompt is a function of what was
known at the moment (a market state, `Market.view(t).state(...)`) and of the share of the
worth held, and of nothing else: an episode gives both, and so does an observation of the
environment. A slot may be given its own function with the same arguments; this one is the
default.

A prompt is a list of chat messages, `{"role": ..., "content": ...}`. A model whose tokenizer
has a chat template is asked through it; one without is asked with the messages' text.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from milli_agents.config import KEEP
from milli_agents.journal import utc

Prompt = list[dict[str, str]]
PromptOf = Callable[[Mapping[str, Any], float, Sequence[str] | None], Prompt]


def position_text(position: float | None) -> str:
    """The share of the worth held, written with two decimals: `1.00`, `0.00`, `-0.50`. An
    account worth nothing has no share: `none`."""
    if position is None:
        return "none"
    text = f"{position:.2f}"
    return "0.00" if text == "-0.00" else text


def age_text(at: str, now: str) -> str:
    """How long before `now` something became known, in its largest whole unit: `0m`, `3h`, `2d`."""
    gone = int((utc(now) - utc(at)).total_seconds())
    if gone == 0:
        return "0m"
    for unit, length in (("d", 86400), ("h", 3600), ("m", 60)):
        if gone % length == 0:
            return f"{gone // length}{unit}"
    return f"{gone}s"


def default_prompt(state: Mapping[str, Any], position: float | None, answers: Sequence[str] | None = None) -> Prompt:
    """The system line says what to answer: one of `answers`, or, for a slot that writes text
    (GRPO), a decision. The user line is the state: the asset, the day of the week and the time
    of day (UTC), the share held, the bars shown (how long ago each became known, and its
    close) and the news items shown (how long ago each became known, its source, title and text).

    No date is written. A model that can read the date can tell one stretch of history from
    another by it, and fit each its own way (an earlier round's episodes, replayed beside a
    market that has changed since, are the case seen); a date later than any it trained on is
    then a guess."""
    if answers:
        listed = ", ".join(answers[:-1]) + f" or {answers[-1]}" if len(answers) > 1 else answers[0]
        system = f"You are a trading agent. Reply with exactly one word: {listed}."
    else:
        system = "You are a trading agent. Reply with your decision."
    now = state["at"]
    lines = [
        f"asset: {state.get('asset', '')}",
        f"time: {utc(now).strftime('%A %H:%M')}",
        f"position: {position_text(position)}",
        "bars:",
    ]
    lines += [f"{age_text(bar['at'], now)} ago close {bar['close']!r}" for bar in state.get("bars", ())]
    lines.append("news:")
    for item in state.get("items", ()):
        said = " - ".join(part for part in (item.get("title", ""), item.get("text", "")) if part)
        lines.append(f"{age_text(item['at'], now)} ago {item['source']}: {said}")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


def held(meaning: float | str | None, position: float) -> float | None:
    """The share an answer's meaning holds: `keep` holds `position`. None for no meaning."""
    if meaning is None:
        return None
    return position if meaning == KEEP else float(meaning)
