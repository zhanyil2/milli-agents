"""GRPO, through TRL's `GRPOTrainer` called directly: an option for a language-model slot that
writes text, not a default (spike RL-S1: it learned a planted one-word signal in 2 of 9 attempts;
RL-9 looks for settings that learn reliably on a slot that writes text).

For each state of a step the model writes `num_generations` answers; each gets the slot's
reward from the episode's later prices; the model learns from how the answers of one state
differ. When they all get the same reward there is nothing to learn from that state, and when
that holds for every state of a step the step has no gradient. The share of such steps is
recorded: in the spike it reached 60% to 100% once the model had turned deterministic.

An answer means what its whole text means (`rewards.meaning_of`): `long`, `flat`, `short` and
the other common words, in any case and with spaces around. Anything else means nothing, so
only `invalid_answer` judges it. The agent runtime reads such a slot's text the same way.

The states of the round are drawn as the all-answers update draws them (a share from earlier
rounds, the rest by weight), one prompt a state, `prompts_per_step` a step.
"""

from __future__ import annotations

import json
import random
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..episodes import Episode
from ..rewards import Judged, meaning_of, total
from ..scoring import mean, single, walk
from . import TrainingError, need, progress, shown_every
from .all_answers import CHECKS, draw
from .llm import TRADER, Llm, PromptOf, decider, generate


@dataclass
class Trained:
    llm: Llm
    record: dict[str, Any]

    def save(self, folder: Path) -> None:
        self.llm.save(folder)


def text_of(completion: Any) -> str:
    """The text of one of TRL's completions: a string, or chat messages whose last is the answer."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list) and completion:
        return text_of(completion[-1])
    return ""


def reward_function(slot: Any):
    """TRL's reward function for `slot`: it gets each completion and, by name, the `episode`
    column, the episode's moment, position and later prices written as JSON."""

    def rewards(completions, episode, **_):
        out = []
        for completion, written in zip(completions, episode, strict=True):
            row = json.loads(written)
            c = Judged.of(row["at"], row["position"], row["later"], slot.env)
            out.append(total(c, meaning_of(text_of(completion)), slot.reward))
        return out

    rewards.__name__ = "milli_rewards"
    return rewards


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
    """Train `llm`'s adapter by GRPO on `rows` (and a share of `earlier`), and leave it at the
    checkpoint whose greedy answers do best on `validation`, the parent's own weights (step 0)
    included. Ties keep the earlier checkpoint."""
    datasets, transformers, trl = need("rl-llm", "datasets", "transformers", "trl", what="GRPO")
    if slot.algo != "grpo":
        raise TrainingError(f"GRPO trains a grpo slot, not {slot.algo}")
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
    params = slot.params
    rng = random.Random(seed)
    picks = draw(rng, params.steps * params.prompts_per_step, len(rows), len(earlier), slot.replay_share, weights)
    chosen_rows = [earlier[n] if old else rows[n] for old, n in picks]
    # TRL puts chat messages through the tokenizer's chat template; a model without one is given
    # the text it is scored with (`Llm.render`), which TRL reads without adding special tokens.
    chat = bool(getattr(llm.tokenizer, "chat_template", None))

    def prompt(r: Episode) -> Any:
        messages = prompt_of(r.state, r.position, None)
        return messages if chat else llm.render(messages)

    data = datasets.Dataset.from_list(
        [{"prompt": prompt(r), "episode": json.dumps(r.as_data(), sort_keys=True)} for r in chosen_rows]
    )
    check_prompts = [prompt_of(r.state, r.position, None) for r in validation]
    judged = [Judged.of(r.at, r.position, r.later, slot.env) for r in validation]
    every = max(1, params.steps // CHECKS)

    def check() -> float:
        was = llm.model.training
        texts = generate(llm, check_prompts, params.max_completion_length)
        if was:
            llm.model.train()
        return mean([total(c, meaning_of(t), slot.reward) for c, t in zip(judged, texts, strict=True)])

    state: dict[str, Any] = {"score": check(), "step": 0, "weights": llm.trainable()}
    looked = [[0, state["score"]]]
    progress("grpo", 0, params.steps, validation=state["score"])
    shown = shown_every(params.steps)

    class Check(transformers.TrainerCallback):
        def on_step_end(self, args, trainer_state, control, **kwargs):
            step = trainer_state.global_step
            if step % every == 0 or step == params.steps:
                score = check()
                looked.append([step, score])
                if score > state["score"]:
                    state.update(score=score, step=step, weights=llm.trainable())
                progress("grpo", step, params.steps, validation=score)

        def on_log(self, args, trainer_state, control, logs=None, **kwargs):
            step = trainer_state.global_step
            if logs and "grad_norm" in logs and (step % shown == 0 or step == params.steps):
                zero_std = logs.get("frac_reward_zero_std")
                progress("grpo", step, params.steps, reward=logs.get("reward"), zero_std=zero_std)

    with tempfile.TemporaryDirectory() as scratch:
        config = trl.GRPOConfig(
            output_dir=scratch,
            learning_rate=params.learning_rate,
            per_device_train_batch_size=params.prompts_per_step * params.num_generations,
            num_generations=params.num_generations,
            max_completion_length=params.max_completion_length,
            max_steps=params.steps,
            logging_steps=1,
            lr_scheduler_type="constant",
            save_strategy="no",
            report_to="none",
            seed=seed,
            bf16=llm.device == "cuda",
            use_cpu=llm.device == "cpu",
            disable_tqdm=True,
        )
        trainer = trl.GRPOTrainer(
            model=llm.model,
            reward_funcs=[reward_function(slot)],
            args=config,
            train_dataset=data,
            processing_class=llm.tokenizer,
            callbacks=[Check()],
        )
        started = time.monotonic()
        trainer.train()
        seconds = time.monotonic() - started
        logged = [h for h in trainer.state.log_history if "grad_norm" in h]
    llm.model = trainer.model
    llm.restore(state["weights"])
    decide = decider(llm, slot, prompt_of)
    chosen, walked = single(decide, validation, slot), walk(decide, validation, slot)
    norms = [float(h["grad_norm"]) for h in logged]
    record = {
        "trainer": "grpo",
        "steps": params.steps,
        "prompts_per_step": params.prompts_per_step,
        "num_generations": params.num_generations,
        "max_completion_length": params.max_completion_length,
        "learning_rate": params.learning_rate,
        "lora_r": params.lora_r,
        "lora_alpha": params.lora_alpha,
        "episodes": len(rows),
        "earlier_episodes": len(earlier),
        "replay_share": slot.replay_share if earlier else 0.0,
        "weighted": weights is not None,
        "validation_episodes": len(validation),
        "validation": looked,
        "chosen_step": state["step"],
        "curve": [[h.get("step"), h.get("reward"), h.get("frac_reward_zero_std")] for h in logged],
        "seconds": round(seconds, 3),
        "chosen_score": chosen.mean,  # what the weights written score on the validation slice
        "health": {  # of those weights on the validation slice, each moment asked with its own share
            "turnover": walked.turnover,
            "spread": walked.spread,
            "steps_without_gradient": sum(1 for g in norms if g == 0.0) / len(norms) if norms else None,
        },
    }
    return Trained(llm, record)
