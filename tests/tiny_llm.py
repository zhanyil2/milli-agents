"""A tiny language model and its tokenizer, made inside a test from a configuration: nothing is
downloaded.

The tokenizer knows the words of the texts it is made from, split at spaces and punctuation;
any other word is [UNK]. It has a chat template, so the trainers ask it through one, as they
ask a real instruct model. The model is a two-layer Llama with random weights from a seed.
Both are written to a folder, which is what a trainer loads a base model from.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import extras

TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} [EOS] {% endfor %}"
    "{% if add_generation_prompt %}assistant :{% endif %}"
)
SPECIALS = ["[PAD]", "[UNK]", "[EOS]"]


def need_extra() -> None:
    """Skip the test, with the reason, where the rl-llm extra is not installed."""
    extras.need("rl-llm", "torch", "transformers", "peft", "tokenizers", "safetensors")


def tokenizer(texts: Iterable[str], chat: bool = True):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    split = pre_tokenizers.Whitespace()
    words: set[str] = {"system", "user", "assistant", ":"}
    for text in texts:
        words.update(word for word, _ in split.pre_tokenize_str(text))
    vocab = {word: n for n, word in enumerate(SPECIALS + sorted(words - set(SPECIALS)))}
    made = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    made.pre_tokenizer = split
    made.decoder = decoders.WordPiece(prefix="##")  # joins words with spaces
    fast = PreTrainedTokenizerFast(tokenizer_object=made, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    if chat:  # without, a prompt is the messages' text one after another
        fast.chat_template = TEMPLATE
    return fast


def base(
    folder: Path,
    texts: Iterable[str],
    seed: int = 0,
    hidden: int = 64,
    chat: bool = True,
    quiet: Iterable[str] = (),
    by: float = 0.4,
) -> Path:
    """A tiny model and its tokenizer for `texts`, written to `folder`, which is returned.

    The words in `quiet` are seldom the model's most likely next token: their rows of the output
    layer are scaled `by`, and [PAD] and [UNK] get opposite rows, so one of the two scores above
    0 (both decode to nothing). The adapter does not train the output layer, but it can still
    turn the last hidden state toward a quiet word's row, so they can be learned."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    tok = tokenizer(texts, chat)
    config = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=None,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config)
    quieted = [tok.convert_tokens_to_ids(word) for word in quiet]
    if quieted:
        with torch.no_grad():
            rows = model.lm_head.weight
            rows[quieted] *= by
            rows[tok.unk_token_id] = -rows[tok.pad_token_id]
    folder = Path(folder)
    model.save_pretrained(str(folder))
    tok.save_pretrained(str(folder))
    return folder
