"""Your own RL code for one slot: two functions, which milli-agents calls in each round.

    train(context) -> artifact    learn from the round, and write what to keep at context.artifact
    load(artifact) -> policy      a policy has act(observation) -> answer

`context` holds the round's episodes (`context.episodes`, each with its `state`, the `position`
held and what came `later`), its validation and replayed episodes, `context.reward(episode,
answer)`, `context.replay(start, end)` (the replayed market, a step at a time), the parent's
artifact (`context.parent`, None in a first round with none), and the slot's `params`. The
round then scores the parent's and the candidate's `act` on a later window, and the gate says
whether the candidate is better. `act` is given what the agent runtime gives it at each
decision: the agent's name, the `state`, its `answers` (None: answer a share from -1 to 1),
the `position` held (the trader's), and what the agents it listens to said.

This example needs nothing but Python. It sorts each state by the latest news item's last word
(up or down), or else by the last bar's move, and learns which answer earned most in each sort
over the round's episodes and the replayed ones: a bandit, the simplest kind of RL.
"""

import json

SHARES = (-1.0, 0.0, 1.0)  # a short, nothing, a long: what a slot without answers chooses from


def sort_of(state):
    """`up` or `down` by the latest news item's last word, or else by the last bar's move."""
    items = state.get("items") or []
    if items:
        word = (items[-1].get("title") or "").split()[-1:] or [""]
        if word[0].lower() in ("up", "down"):
            return "note " + word[0].lower()
    bars = state.get("bars") or []
    if len(bars) >= 2:
        return "rose" if bars[-1]["close"] > bars[-2]["close"] else "fell"
    return "none"


def train(context):
    choices = context.answers or list(SHARES)
    earned = {}
    for episode in context.episodes + context.earlier:
        sums = earned.setdefault(sort_of(episode["state"]), {str(c): [0.0, 0] for c in choices})
        for choice in choices:
            sums[str(choice)][0] += context.reward(episode, choice)
            sums[str(choice)][1] += 1
    best = {
        sort: max(choices, key=lambda c: (sums[str(c)][0] / sums[str(c)][1], -choices.index(c)))
        for sort, sums in earned.items()
    }
    context.artifact.write_text(json.dumps({"best": best, "default": choices[len(choices) // 2]}), encoding="utf-8")
    return context.artifact


class Policy:
    def __init__(self, table):
        self.table = table

    def act(self, observation):
        return self.table["best"].get(sort_of(observation["state"]), self.table["default"])


def load(artifact):
    with open(artifact, encoding="utf-8") as file:
        return Policy(json.load(file))
