"""The trainers' tests make their tiny models with the package's own maker (`milli_rl.tiny`):
nothing is downloaded. Here, the skip with its reason where the rl-llm extra is not installed."""

from __future__ import annotations

import extras

from milli_rl.tiny import base, tokenizer

__all__ = ["base", "need_extra", "tokenizer"]


def need_extra() -> None:
    """Skip the test, with the reason, where the rl-llm extra is not installed."""
    extras.need("rl-llm", "torch", "transformers", "peft", "tokenizers", "safetensors")
