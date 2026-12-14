"""The all-answers update: the default for a language-model slot whose answer is one of a few
fixed choices (decided by the owner on 2026-12-10, after spike RL-S1).

A one-decision episode carries what came after its moment, so the reward of every answer is
known, not only that of an answer the model happened to give (`rewards.every_answer`). Each
step takes a batch of episodes, reads the model's next-token scores at the end of each prompt
(the last position only), and moves the model's choice among the answers toward the better ones:

    p      = the probability of each answer's first token, out of the whole vocabulary
    policy = p over the sum of p, the model's choice among the answers
    A      = each answer's reward less the mean of that episode's answers, over the batch's
             standard deviation of rewards
    update "advantage" (the default):  loss = -mean(sum(A * log(policy))) - mean(log(sum of p))
    update "expected" (spike RL-S1's): loss = -mean(sum(policy * A))      - mean(log(sum of p))

With "advantage" each answer's log-probability moves by its advantage, whatever the model now
thinks of it. With "expected" the expected reward over the answers rises; its push on an answer
is that answer's probability times its advantage, so a model nearly sure of one answer, or of
the same answer for every prompt, barely moves. On the tiny model of the tests "expected" missed
a changed signal in round 2 from a confident parent in 2 of 15 seeds, and "advantage" in none.
Neither samples, so no step loses its gradient because sampled answers agreed, as GRPO's did in
the spike. The second term keeps the model's probability on the allowed answers. Both assume
the answer does not move the price, which holds for a one-decision episode in a replayed market.

A step whose episodes give every answer the same reward has no reward gradient (only the
second term moves it); the share of such steps is recorded. Every `states_per_step` episodes
of a step are drawn with replacement: `replay_share` of them from earlier rounds' episodes,
when there are any, and the rest from this round's, those with a larger weight more often.
"""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..episodes import Episode
from ..rewards import every_answer
from ..scoring import mean, single, walk
from . import TrainingError, progress, shown_every
from .llm import TRADER, Llm, PromptOf, decider

CHECKS = 10  # times a round looks at the validation slice, besides before the first step


@dataclass
class Trained:
    llm: Llm
    record: dict[str, Any]

    def save(self, folder: Path) -> None:
        self.llm.save(folder)


def rewards_of(rows: Sequence[Episode], slot: Any) -> list[list[float]]:
    """The reward of each of the slot's answers to each episode, in the order of the answers."""
    table = []
    for row in rows:
        known = every_answer(row.as_data(), slot.answers, slot.reward, slot.env, slot.means)
        table.append([known[answer] for answer in slot.answers])
    return table


def draw(
    rng: random.Random, size: int, now: int, before: int, share: float, weights: Sequence[float] | None
) -> list[tuple[bool, int]]:
    """`size` episodes for a step, each (from an earlier round?, its index): `share` of them,
    rounded to the nearest whole number, from the `before` earlier ones when there are any, the
    rest from this round's `now`, by `weights`."""
    earlier = round(size * share) if before else 0
    picked = [(True, rng.randrange(before)) for _ in range(earlier)]
    if weights is None:
        picked += [(False, rng.randrange(now)) for _ in range(size - earlier)]
    else:
        picked += [(False, n) for n in rng.choices(range(now), weights=weights, k=size - earlier)]
    return picked


def loss_of(torch: Any, log_p: Any, reward: Any, update: str) -> tuple[Any, Any, Any, bool]:
    """A batch's loss, as the module's docstring writes it, from log p of each answer's first
    token and each answer's reward (a row an episode); with the choice among the answers, the
    probability on them, and whether every episode gave all its answers the same reward. In logs,
    so that an answer the model has all but ruled out stays finite."""
    log_mass = torch.logsumexp(log_p, dim=1)
    log_policy = log_p - log_mass.unsqueeze(1)
    centred = reward - reward.mean(dim=1, keepdim=True)
    flat = not bool(centred.abs().max() > 0)
    advantage = centred / (reward.std() + 1e-6)
    moved = log_policy if update == "advantage" else log_policy.exp()
    loss = -(advantage * moved).sum(dim=1).mean() - log_mass.mean()
    return loss, log_policy.exp(), log_mass.exp(), flat


def train(
    llm: Llm,
    slot: Any,
    rows: Sequence[Episode],
    validation: Sequence[Episode],
    *,
    earlier: Sequence[Episode] = (),
    weights: Sequence[float] | None = None,
    seed: int = 0,
    prompt_of: PromptOf = TRADER,
) -> Trained:
    """Train `llm`'s adapter on `rows` (and a share of `earlier`), and leave it at the
    checkpoint that does best on `validation`: the mean reward of its answers there, the
    parent's own weights (step 0) included. Ties keep the earlier checkpoint."""
    torch = llm.torch
    if slot.algo != "all_answers":
        raise TrainingError(f"the all-answers update trains an all_answers slot, not {slot.algo}")
    if not rows:
        raise TrainingError("there are no episodes to train on")
    if not validation:
        raise TrainingError("there are no validation episodes: a validation slice chooses the checkpoint")
    if weights is not None:
        weights = [float(w) for w in weights]
        if len(weights) != len(rows) or any(not w >= 0 for w in weights) or not any(weights):
            raise TrainingError(
                f"weights must be one number of 0 or more for each of the {len(rows)} episodes, not all 0"
            )
    params, answers = slot.params, list(slot.answers)
    ids = llm.first_tokens(answers)
    now, before, checking = rewards_of(rows, slot), rewards_of(earlier, slot), rewards_of(validation, slot)
    texts = [llm.render(prompt_of(r.state, r.position, answers)) for r in rows]
    old_texts = [llm.render(prompt_of(r.state, r.position, answers)) for r in earlier]
    check_texts = [llm.render(prompt_of(r.state, r.position, answers)) for r in validation]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    trainable = [p for p in llm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=params.learning_rate)
    every = max(1, params.steps // CHECKS)

    def check() -> float:
        llm.model.eval()
        picks: list[int] = []
        with torch.no_grad():
            for n in range(0, len(check_texts), 64):
                scores = llm.last_scores(check_texts[n : n + 64])[:, ids]
                if not bool(torch.isfinite(scores).all()):
                    raise TrainingError(
                        "the model's scores on the validation slice are not finite numbers: its weights overflowed; "
                        "try a lower learning_rate"
                    )
                picks += scores.argmax(dim=-1).tolist()
        return mean([checking[n][pick] for n, pick in enumerate(picks)])

    best_score, best_step, best = check(), 0, llm.trainable()
    looked = [[0, best_score]]
    progress("all_answers", 0, params.steps, validation=best_score)
    shown = shown_every(params.steps)
    curve: list[list[float]] = []
    flat_steps, started = 0, time.monotonic()
    for step in range(1, params.steps + 1):
        llm.model.train()
        batch = draw(rng, params.states_per_step, len(rows), len(earlier), slot.replay_share, weights)
        batch_texts = [old_texts[n] if old else texts[n] for old, n in batch]
        reward = torch.tensor([before[n] if old else now[n] for old, n in batch], device=llm.device)
        log_p = torch.log_softmax(llm.last_scores(batch_texts), dim=-1)[:, ids]
        loss, policy, mass, flat = loss_of(torch, log_p, reward, params.update)
        flat_steps += flat
        if not bool(torch.isfinite(loss)):
            raise TrainingError(
                f"the loss is not a finite number at step {step} ({float(loss.detach())}): the weights would turn "
                "to NaN; try a lower learning_rate"
            )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step % every == 0 or step == params.steps:
            expected = float((policy.detach() * reward).sum(dim=1).mean())
            curve.append([step, expected, float(mass.detach().mean())])
            score = check()
            looked.append([step, score])
            if score > best_score:
                best_score, best_step, best = score, step, llm.trainable()
            progress("all_answers", step, params.steps, reward=expected, validation=score)
        elif step % shown == 0:
            progress("all_answers", step, params.steps, reward=float((policy.detach() * reward).sum(dim=1).mean()))
    seconds = time.monotonic() - started
    llm.restore(best)
    decide = decider(llm, slot, prompt_of)
    chosen, walked = single(decide, validation, slot), walk(decide, validation, slot)
    record = {
        "trainer": "all_answers",
        "steps": params.steps,
        "states_per_step": params.states_per_step,
        "update": params.update,
        "learning_rate": params.learning_rate,
        "lora_r": params.lora_r,
        "lora_alpha": params.lora_alpha,
        "episodes": len(rows),
        "earlier_episodes": len(earlier),
        "replay_share": slot.replay_share if earlier else 0.0,
        "weighted": weights is not None,
        "validation_episodes": len(validation),
        "validation": looked,
        "chosen_step": best_step,
        "curve": curve,  # [step, expected reward over the answers on the step's batch, probability on the answers]
        "seconds": round(seconds, 3),
        "chosen_score": chosen.mean,  # what the weights written score on the validation slice
        "health": {  # of those weights on the validation slice, each moment asked with its own share
            "turnover": walked.turnover,
            "spread": walked.spread,
            "steps_without_gradient": flat_steps / params.steps,
        },
    }
    return Trained(llm, record)
