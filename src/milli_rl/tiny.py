"""A tiny language model and its tokenizer, made on this machine: nothing is downloaded.

The learning sample's trader starts from one (`milli-agents init --sample learning`), and the
trainers' tests make their own. The tokenizer knows the words of the texts it is made from,
split at spaces and punctuation; any other word is [UNK]. It has a chat template, so the
trainers ask it through one, as they ask a real instruct model. The model is a two-layer Llama
with random weights from a seed. Both are written to a folder, which is what a trainer loads a
base model from. It needs the rl-llm extra.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .trainers import need

TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} [EOS] {% endfor %}"
    "{% if add_generation_prompt %}assistant :{% endif %}"
)
SPECIALS = ["[PAD]", "[UNK]", "[EOS]"]


def tokenizer(texts: Iterable[str], chat: bool = True):
    tokenizers, transformers = need("rl-llm", "tokenizers", "transformers", what="a tiny model")
    split = tokenizers.pre_tokenizers.Whitespace()
    words: set[str] = {"system", "user", "assistant", ":"}
    for text in texts:
        words.update(word for word, _ in split.pre_tokenize_str(text))
    vocab = {word: n for n, word in enumerate(SPECIALS + sorted(words - set(SPECIALS)))}
    made = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    made.pre_tokenizer = split
    made.decoder = tokenizers.decoders.WordPiece(prefix="##")  # joins words with spaces
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=made, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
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
    torch, transformers = need("rl-llm", "torch", "transformers", what="a tiny model")
    tok = tokenizer(texts, chat)
    config = transformers.LlamaConfig(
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
    model = transformers.LlamaForCausalLM(config)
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


def prompts_of(config: Any, folder: Path, slot_name: str) -> list[str]:
    """The text of every prompt the slot `slot_name` is asked over the configuration's data, from
    each position it learns from: the words a tiny model for it must know."""
    from milli_agents.market import Market
    from milli_agents.rounds import positions_of
    from milli_agents.sources import open_sources

    from .episodes import build
    from .trainers.llm import asking

    slot = config.optimize.slots[slot_name]
    agent = config.agents[slot_name]
    market = Market.pull(open_sources(config, folder))
    asked = asking(slot_name, agent.role)
    answers = getattr(slot, "answers", None)
    texts = list(answers or [])
    for asset in agent.assets or market.assets:
        rows = build(market, asset, market.first(asset), market.last(asset), slot.env, positions_of(agent.role))
        for row in rows.rows:
            texts += [m["content"] for m in asked(row.state, row.position, answers)]
    return texts
