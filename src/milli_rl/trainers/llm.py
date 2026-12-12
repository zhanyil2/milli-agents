"""A language model with a LoRA adapter, as the all-answers update and GRPO train it.

The base model is loaded from a folder (or a hub name, which downloads it). The adapter is new
for a first round, or the parent's, read from the folder an earlier round wrote, so a round
continues where its parent ended. Only the adapter learns; it is written as safetensors.

A prompt (`milli_rl.prompts`) is put through the tokenizer's chat template with the turn of the
assistant opened, or, for a tokenizer without one, written as the messages' text one after
another. Prompts of a batch are padded on the left, and each token is given its place in its
own prompt, so a prompt is read the same whatever else is in its batch.

A slot with a fixed set of answers is answered by reading the model's next-token scores at
the end of the prompt only (not at every position, nor over the whole answer): each answer is
known by its first token, and the answer whose first token scores highest is the decision. So
two answers must start with different tokens of the model's tokenizer.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import prompts
from . import TrainingError, need, pick_device

Prompt = list[dict[str, str]]
PromptOf = Callable[[Mapping[str, Any], float | None, Sequence[str] | None], Prompt]

TARGETS = "all-linear"  # every linear layer of the base but its output layer gets an adapter


def asking(agent: str) -> PromptOf:
    """How a slot of `agent` is asked about a state, the share held and its answers: the agent
    runtime's own messages (`milli_rl.prompts.messages`, RL-5's), which `Llm.render` turns into
    the text the model reads. `messages` asks for one of a slot's answers; for a slot that writes
    text (no answers) the system line asks for a decision instead, until `messages` takes such a
    slot. The share held is given to two decimals, as it was drawn for training (-1, 0 or 1), so
    that a share after costs in a sequential replay (0.9967...) reads as the same 1.0."""

    def prompt_of(state: Mapping[str, Any], position: float | None, answers: Sequence[str] | None) -> Prompt:
        position = None if position is None else round(float(position), 2) + 0.0  # + 0.0: no -0.0
        if answers:
            return prompts.messages(agent, state, answers, position)
        made = prompts.messages(agent, state, ["decision"], position)
        made[0] = {
            "role": "system",
            "content": f"You are the {agent} agent of a trading team. Answer with your decision.",
        }
        return made

    prompt_of.__qualname__ = f"asking({agent!r})"
    return prompt_of


TRADER = asking("trader")  # a slot of the agent named trader; run_round asks by its `agent`


class Llm:
    """A model with its adapter, its tokenizer and the device it runs on."""

    def __init__(self, model: Any, tokenizer: Any, device: str):
        (self.torch,) = need("rl-llm", "torch", what="a language-model slot")
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self._first: dict[tuple[str, ...], list[int]] = {}
        # A tokenizer that starts every text with its start token has it written at the start of
        # a prompt without a chat template; one that defines a start token but never adds it does not.
        start = getattr(tokenizer, "bos_token_id", None)
        added = tokenizer("x")["input_ids"] if start is not None else []
        self._start = tokenizer.bos_token if added and added[0] == start else ""

    def render(self, prompt: list[dict[str, str]]) -> str:
        """The prompt as the text the model reads, the assistant's turn opened: through the chat
        template, or, without one, the messages' text, after the start token if the tokenizer
        adds one. Either way the text holds every special token, so it is read without adding any."""
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        return self._start + "\n\n".join(message["content"] for message in prompt) + "\n"

    def encode(self, texts: Sequence[str]) -> dict[str, Any]:
        """Token ids, padded on the left, with the attention mask and each token's place in its
        own text."""
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)
        mask = enc["attention_mask"]
        places = (mask.long().cumsum(-1) - 1).clamp(min=0)
        return {
            "input_ids": enc["input_ids"].to(self.device),
            "attention_mask": mask.to(self.device),
            "position_ids": places.to(self.device),
        }

    def last_scores(self, texts: Sequence[str]) -> Any:
        """The model's next-token scores at the end of each text, a row each, in float32."""
        enc = self.encode(texts)
        cuda = self.device == "cuda"
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16, enabled=cuda):
            try:
                logits = self.model(**enc, logits_to_keep=1).logits
            except TypeError:  # a model whose forward cannot keep the last position alone
                logits = self.model(**enc).logits
        return logits[:, -1, :].float()

    def first_tokens(self, answers: Sequence[str]) -> list[int]:
        """The first token of each answer (`milli_rl.prompts.first_tokens`, as the runtime reads
        it); a TrainingError when an answer gives no token or two answers share one."""
        key = tuple(answers)
        if key not in self._first:
            try:
                self._first[key] = prompts.first_tokens(self.tokenizer, answers)
            except ValueError as error:
                raise TrainingError(
                    f"{error} by this model's tokenizer: an answer is known by its first token, so give one of "
                    "them a word that starts differently"
                ) from None
        return list(self._first[key])

    def trainable(self) -> dict[str, Any]:
        """A copy of the adapter's weights, to go back to."""
        return {k: v.detach().clone() for k, v in self.model.named_parameters() if v.requires_grad}

    def restore(self, weights: dict[str, Any]) -> None:
        """Go back to weights `trainable` copied; a TrainingError if any of them is not found."""
        found = dict(self.model.named_parameters())
        missing = sorted(name for name in weights if name not in found)
        if missing:
            raise TrainingError(
                f"{len(missing)} of the {len(weights)} weights to go back to are not in the model, such as "
                f"{missing[0]}: the model was changed (wrapped?) while it trained"
            )
        with self.torch.no_grad():
            for name, value in weights.items():
                found[name].copy_(value)

    def save(self, folder: Path) -> None:
        """The adapter as safetensors with its settings, and nothing pickled."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(str(folder), safe_serialization=True)
        unsafe = sorted(p.name for p in folder.rglob("*") if p.suffix in (".bin", ".pt", ".pth", ".pkl", ".pickle"))
        if unsafe:
            raise TrainingError(f"the adapter was written with pickled files: {', '.join(unsafe)}")


def load(base: Any, parent: Path | None, params: Any, device: str | None = None, seed: int = 0) -> Llm:
    """The base model from `base` (a folder or a hub name) with a new adapter of the slot's
    `lora_r` and `lora_alpha`, or with the adapter in `parent`, which must have the same."""
    torch, transformers, peft = need("rl-llm", "torch", "transformers", "peft", what="a language-model slot")
    if base is None:
        raise TrainingError("a language-model slot needs its base model: a folder, or a name on the hub")
    device = pick_device(torch, device)
    torch.manual_seed(seed)
    random.seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(base))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise TrainingError(f"the tokenizer of {base} has neither a padding token nor an end token to pad with")
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = transformers.AutoModelForCausalLM.from_pretrained(str(base), dtype=dtype)
    if model.generation_config is not None and model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    if parent is None:
        config = peft.LoraConfig(
            r=params.lora_r,
            lora_alpha=params.lora_alpha,
            lora_dropout=0.0,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        )
        model = peft.get_peft_model(model, config)
    else:
        written = _adapter_settings(Path(parent))
        if (written.get("r"), written.get("lora_alpha")) != (params.lora_r, params.lora_alpha):
            raise TrainingError(
                f"the parent's adapter in {parent} has lora_r {written.get('r')} and lora_alpha "
                f"{written.get('lora_alpha')}, and the slot says {params.lora_r} and {params.lora_alpha}: a round "
                "continues its parent's adapter, so give the slot the same"
            )
        model = peft.PeftModel.from_pretrained(model, str(parent), is_trainable=True)
    model.to(device)
    return Llm(model, tokenizer, device)


def _adapter_settings(folder: Path) -> dict[str, Any]:
    path = folder / "adapter_config.json"
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        raise TrainingError(
            f"{folder} holds no adapter (no adapter_config.json): name an earlier round's candidate"
        ) from None
    except (OSError, ValueError) as error:
        raise TrainingError(f"the adapter settings in {path} cannot be read: {error}") from None


def decider(llm: Llm, slot: Any, prompt_of: PromptOf, batch: int = 64):
    """`decide(cases)` for scoring: for a slot with answers, the answer whose first token scores
    highest; for a slot that writes text, the greedy text of at most `max_completion_length`
    tokens."""
    answers = getattr(slot, "answers", None)
    torch = llm.torch

    def by_answers(cases):
        ids = llm.first_tokens(answers)
        out: list[str] = []
        llm.model.eval()
        with torch.no_grad():
            for n in range(0, len(cases), batch):
                texts = [llm.render(prompt_of(state, position, answers)) for state, position in cases[n : n + batch]]
                scores = llm.last_scores(texts)[:, ids]
                out.extend(answers[int(i)] for i in scores.argmax(dim=-1).tolist())
        return out

    def by_text(cases):
        return generate(
            llm,
            [prompt_of(state, position, None) for state, position in cases],
            slot.params.max_completion_length,
            batch,
        )

    return by_answers if answers else by_text


def generate(llm: Llm, prompts: Sequence[list[dict[str, str]]], most: int, batch: int = 64) -> list[str]:
    """The greedy text the model writes after each prompt, at most `most` tokens."""
    torch = llm.torch
    out: list[str] = []
    llm.model.eval()
    with torch.no_grad():
        for n in range(0, len(prompts), batch):
            enc = llm.encode([llm.render(p) for p in prompts[n : n + batch]])
            enc.pop("position_ids")  # generation works places out from the mask itself
            ids = llm.model.generate(
                **enc,
                max_new_tokens=most,
                do_sample=False,
                pad_token_id=llm.tokenizer.pad_token_id,
            )
            new = ids[:, enc["input_ids"].shape[1] :]
            out.extend(llm.tokenizer.batch_decode(new, skip_special_tokens=True))
    return out
