"""The models behind agents: rules, an outside LLM, an ONNX file, a folder of weights, own code.

No test here leaves the machine. The outside LLM is given a stand-in for its request, and the
request itself is tested against a server that this file starts on 127.0.0.1. The ONNX and
weights tests build a tiny model in the test, and are skipped where the extras are not installed.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import extras
import pytest
from hand_market import market, t

from milli_agents.runtime.models import Ask, ModelError, load_model, post_json
from milli_rl.prompts import messages

pytestmark = pytest.mark.portability

LFS = ("long", "flat", "short")
SENTIMENT = ("negative", "neutral", "positive")
KEY = "sk-test-0123456789abcdef"
ALSO_ONNX = " and onnx, which these tests build their files with"  # run-onnx does not bring onnx


def ask(clock="13:00", bars=3, answers=LFS, others=None, meant=None, position=None, agent="trader", means=None):
    return Ask(
        agent=agent,
        state=market().view(t(clock)).state("BTC", bars=bars, items=5),
        answers=answers,
        means=means or {},
        position=position,
        others=others or {},
        others_meant=meant or {},
    )


def rule(name: str, tmp_path: Path):
    return load_model(f"rule:{name}", tmp_path, "trader")


# ------------------------------------------------------------------ rules


def test_flat_answers_what_means_zero_or_holds_nothing(tmp_path):
    flat = rule("flat", tmp_path)
    assert flat.answer(ask()) == "flat"
    assert flat.answer(ask(answers=("quiet", "alert"))) == "quiet"
    assert flat.answer(ask(answers=None)) == 0.0
    assert flat.version == "rule:flat"


@pytest.mark.parametrize(
    ("clock", "bars", "said"),
    [
        ("13:00", 3, "long"),  # 110 to 120
        ("12:00", 2, "short"),  # 110 to 105
        ("12:00", 3, "long"),  # 100 to 105, though the last bar fell
        ("10:00", 3, "flat"),  # one bar: no move known
        ("09:00", 3, "flat"),  # no bar at all
    ],
)
def test_momentum_follows_the_move_over_the_bars_shown(tmp_path, clock, bars, said):
    assert rule("momentum", tmp_path).answer(ask(clock, bars)) == said


def test_momentum_as_a_policy_gives_the_share_and_an_unchanged_price_is_flat(tmp_path):
    from milli_agents.market import Market
    from milli_agents.sources import Bar

    still = Market([Bar("BTC", t("10:00"), 100.0, start=t("09:00")), Bar("BTC", t("11:00"), 100.0, start=t("10:00"))])
    asked = Ask("trader", still.view(t("11:00")).state("BTC"), None, {}, None, {}, {})
    assert rule("momentum", tmp_path).answer(asked) == 0.0
    assert rule("momentum", tmp_path).answer(ask(answers=None)) == 1.0


def test_headline_reads_the_latest_item_about_the_asset(tmp_path):
    headline = rule("headline", tmp_path)
    assert headline.answer(ask("11:00", answers=SENTIMENT)) == "positive"  # "BTC up"
    assert headline.answer(ask("10:00", answers=SENTIMENT)) == "neutral"  # no item yet
    # "Markets quiet" (about no asset) and "ETH down" (another) come later and change nothing
    assert headline.answer(ask("12:30", answers=SENTIMENT)) == "positive"


def test_headline_takes_the_agent_s_own_words_as_well(tmp_path):
    from milli_agents.market import Market
    from milli_agents.sources import Bar, NewsItem

    items = [
        NewsItem("w", t("09:30"), "w", "BTC", title="BTC up"),
        NewsItem("x", t("10:00"), "w", "BTC", title="BTC tanks"),
    ]
    m = Market([Bar("BTC", t("10:00"), 100.0, start=t("09:00"))], items)
    asked = Ask("s", m.view(t("10:00")).state("BTC"), SENTIMENT, {"tanks": -1}, None, {}, {})
    assert rule("headline", tmp_path).answer(asked) == "negative"  # the latest of the two


@pytest.mark.parametrize(
    ("meant", "said"),
    [({"sentiment": 1.0}, "long"), ({"sentiment": -0.4}, "short"), ({"sentiment": 0.0}, "flat"), ({}, "flat")],
)
def test_follow_takes_the_way_of_the_first_agent_it_listens_to(tmp_path, meant, said):
    others = {name: "x" for name in meant}
    assert rule("follow", tmp_path).answer(ask(others=others, meant=meant)) == said


def test_follow_holds_what_is_held_when_the_other_says_keep_and_it_can(tmp_path):
    answers = ("long", "flat", "short", "hold")
    asked = ask(answers=answers, means={"hold": "keep"}, others={"s": "hold"}, meant={"s": "keep"})
    assert rule("follow", tmp_path).answer(asked) == "hold"
    assert rule("follow", tmp_path).answer(ask(others={"s": "hold"}, meant={"s": "keep"})) == "flat"
    policy = ask(answers=None, position=0.3, others={"s": "hold"}, meant={"s": "keep"})
    assert rule("follow", tmp_path).answer(policy) == 0.3  # a policy keeps the share it holds


# ------------------------------------------------------------------ what cannot be loaded


def test_an_agent_with_no_model_yet_and_a_version_on_milli_are_refused_with_the_reason(tmp_path):
    with pytest.raises(ModelError, match="trader has no model yet: its first round makes one"):
        load_model(None, tmp_path, "trader")
    with pytest.raises(ModelError, match="pulling it comes with the milli target"):
        load_model("milli/mdl_trader", tmp_path, "trader")


def test_a_file_or_folder_that_is_not_there_is_named(tmp_path):
    with pytest.raises(ModelError, match="no file models.trader.onnx"):
        load_model("models/trader.onnx", tmp_path, "trader")
    with pytest.raises(ModelError, match="no folder models.sentiment"):
        load_model("models/sentiment", tmp_path, "sentiment")


def test_a_model_whose_extra_is_missing_says_which_to_install(tmp_path, monkeypatch):
    (tmp_path / "m.onnx").write_bytes(b"not read")
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "config.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ModelError, match=r"needs the run-onnx extra: pip install 'milli-agents\[run-onnx\]'"):
        load_model("m.onnx", tmp_path, "trader")
    with pytest.raises(ModelError, match=r"needs the run-llm extra: pip install 'milli-agents\[run-llm\]'"):
        load_model("weights", tmp_path, "trader")


# ------------------------------------------------------------------ an outside LLM


class Post:
    """A stand-in for the request: remembers what was asked, and answers in turn with what it was given."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, url, headers, body):
        self.calls.append((url, dict(headers), json.loads(body)))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"content": [{"type": "text", "text": answer}]}).encode()


def llm(tmp_path, post, monkeypatch, most_calls=500, waits=None):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    return load_model(
        "anthropic:claude-haiku-5-5",
        tmp_path,
        "trader",
        most_calls=most_calls,
        post=post,
        wait=(waits if waits is not None else []).append,
    )


def test_an_outside_llm_is_asked_the_messages_of_the_decision(tmp_path, monkeypatch):
    post = Post("Short. The trend turned.")
    model = llm(tmp_path, post, monkeypatch)
    asked = ask(position=0.5, others={"sentiment": "negative"}, meant={"sentiment": -1.0})
    assert model.answer(asked) == "short"
    assert model.version == "anthropic:claude-haiku-5-5"
    url, headers, body = post.calls[0]
    system, user = messages("trader", asked.state, LFS, 0.5, {"sentiment": "negative"})
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers == {"x-api-key": KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    assert body == {
        "model": "claude-haiku-5-5",
        "max_tokens": 16,
        "temperature": 0,
        "system": system["content"],
        "messages": [{"role": "user", "content": user["content"]}],
    }


def test_an_answer_that_names_none_of_the_answers_is_kept_as_written(tmp_path, monkeypatch):
    model = llm(tmp_path, Post("  I would rather not\nsay  "), monkeypatch)
    assert model.answer(ask()) == "I would rather not say"


def test_an_agent_that_writes_text_gets_its_text(tmp_path, monkeypatch):
    post = Post("BTC rose on a quiet day.")
    model = llm(tmp_path, post, monkeypatch)
    assert model.answer(ask(answers=None, agent="news")) == "BTC rose on a quiet day."
    assert post.calls[0][2]["max_tokens"] == 256


def test_without_a_key_nothing_is_asked(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)
    with pytest.raises(ModelError, match="no key for anthropic: set ANTHROPIC_API_KEY"):
        load_model("anthropic:claude-haiku-5-5", tmp_path, "trader", post=Post("long"))


def test_an_outside_llm_is_asked_at_most_most_calls_times_in_a_run(tmp_path, monkeypatch):
    model = llm(tmp_path, Post("long"), monkeypatch, most_calls=2)
    model.answer(ask())
    model.answer(ask())
    with pytest.raises(ModelError, match="trader has been asked 2 times, its most_calls"):
        model.answer(ask())


def test_an_ask_tried_twice_counts_once_against_most_calls(tmp_path, monkeypatch):
    from milli_agents.runtime.models import Unanswered

    post = Post(Unanswered("answered 529 Overloaded"), "flat")
    model = llm(tmp_path, post, monkeypatch, most_calls=2)
    assert model.answer(ask()) == "flat" and len(post.calls) == 2
    assert model.answer(ask()) == "flat" and len(post.calls) == 3
    with pytest.raises(ModelError, match="trader has been asked 2 times, its most_calls"):
        model.answer(ask())
    assert len(post.calls) == 3


def test_a_failed_call_is_tried_once_more_and_then_stops_the_run_without_the_key(tmp_path, monkeypatch):
    from milli_agents.runtime.models import Unanswered

    waits: list[float] = []
    post = Post(Unanswered("answered 529 Overloaded"), "flat")
    assert llm(tmp_path, post, monkeypatch, waits=waits).answer(ask()) == "flat"
    assert waits == [2.0] and len(post.calls) == 2
    failing = Post(Unanswered(f"answered 401 Unauthorized: bad key {KEY}"))
    with pytest.raises(ModelError) as caught:
        llm(tmp_path, failing, monkeypatch).answer(ask())
    assert "anthropic did not answer trader: answered 401 Unauthorized" in str(caught.value)
    assert KEY not in str(caught.value)


def test_an_answer_that_is_not_what_the_provider_sends_is_refused(tmp_path, monkeypatch):
    class Odd(Post):
        def __call__(self, url, headers, body):
            return b'{"content": "no blocks"}'

    with pytest.raises(ModelError, match="anthropic's answer to trader is not in the form its guide gives"):
        llm(tmp_path, Odd(), monkeypatch).answer(ask())


class _Server:
    def __init__(self, status: int, body: bytes):
        outer = self
        self.asked: list[tuple[dict, bytes]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                outer.asked.append((self.headers, self.rfile.read(length)))  # names compared without case
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/messages"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_the_request_itself_posts_json_and_reads_the_answer():
    server = _Server(200, b'{"ok": true}')
    try:
        assert post_json(server.url, {"x-api-key": KEY}, b'{"a": 1}') == b'{"ok": true}'
        headers, body = server.asked[0]
        assert body == b'{"a": 1}' and headers["x-api-key"] == KEY
    finally:
        server.close()


def test_a_refusal_says_what_was_answered_and_never_the_key():
    from milli_agents.runtime.models import Unanswered

    server = _Server(401, f'{{"error": "invalid x-api-key {KEY}"}}'.encode())
    try:
        with pytest.raises(Unanswered) as caught:
            post_json(server.url, {"x-api-key": KEY}, b"{}", hide=KEY)
        assert str(caught.value).startswith("answered 401 Unauthorized")
        assert KEY not in str(caught.value)
    finally:
        server.close()


def test_plain_http_is_only_for_this_machine():
    from milli_agents.runtime.models import Unanswered

    with pytest.raises(Unanswered, match="must start with https://"):
        post_json("http://example.com/v1/messages", {}, b"{}")


# ------------------------------------------------------------------ own code


def test_own_code_loads_its_artifact_and_acts(tmp_path):
    (tmp_path / "my_rl").mkdir()
    (tmp_path / "my_rl" / "policy.py").write_text(
        "def train(context):\n    raise NotImplementedError\n\n"
        "class Policy:\n"
        "    def __init__(self, text):\n        self.text = text\n"
        "    def act(self, observation):\n"
        "        return self.text if observation['answers'] else 0.5\n\n"
        "def load(artifact):\n    return Policy(open(artifact, encoding='utf-8').read().strip())\n",
        encoding="utf-8",
    )
    (tmp_path / "artifact.txt").write_text("short\n", encoding="utf-8")
    own = load_model("artifact.txt", tmp_path, "sizing", code="my_rl/policy.py")
    assert own.answer(ask()) == "short"
    assert own.answer(ask(answers=None)) == 0.5
    assert own.version.startswith("own:sha256:")


# ------------------------------------------------------------------ an ONNX file


def _onnx(path: Path, weights: list[list[float]], bias: list[float], features: str | None = "1") -> Path:
    extras.need("run-onnx", "onnxruntime", "onnx", also=ALSO_ONNX)
    import onnx
    from onnx import TensorProto, helper

    rows, cols = len(weights), len(weights[0])
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["xw"]), helper.make_node("Add", ["xw", "b"], ["y"])],
        "policy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, rows])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cols])],
        [
            helper.make_tensor("w", TensorProto.FLOAT, [rows, cols], [v for row in weights for v in row]),
            helper.make_tensor("b", TensorProto.FLOAT, [cols], bias),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    if features is not None:  # the features it learned on, as the trainers write it
        helper.set_model_props(model, {"features_version": features})
    onnx.save(model, str(path))
    return path


def test_an_onnx_policy_must_say_it_learned_on_the_features_the_runtime_shows(tmp_path):
    from milli_rl.features import VERSION

    _onnx(tmp_path / "said.onnx", [[0.0], [10.0], [0.0]], [0.0], features=str(VERSION))
    assert load_model("said.onnx", tmp_path, "trader", bars=3).answer(ask(answers=None)) is not None
    _onnx(tmp_path / "unsaid.onnx", [[0.0], [10.0], [0.0]], [0.0], features=None)
    with pytest.raises(ModelError) as caught:
        load_model("unsaid.onnx", tmp_path, "trader", bars=3)
    assert str(caught.value) == (
        "unsaid.onnx does not say which features it learned on: an ONNX policy carries features_version "
        f'"{VERSION}" in its metadata, as the trainers write it '
        "(how to add it to a file of your own: https://github.com/zhanyil2/milli-agents/blob/main/docs/agents.md)"
    )
    for other in [str(VERSION + 1), "0", " 1", "1.0", ""]:
        _onnx(tmp_path / "other.onnx", [[0.0], [10.0], [0.0]], [0.0], features=other)
        with pytest.raises(ModelError) as caught:
            load_model("other.onnx", tmp_path, "trader", bars=3)
        assert str(caught.value).startswith(f"other.onnx learned on features version {other!r}, and the runtime")


def _with_metadata(path: Path, entries: list[tuple[bytes, bytes]]) -> Path:
    """The ONNX file at `path` with its metadata replaced by `entries`, in order and byte for byte,
    written straight into the message (ModelProto field 14: key 1, value 2), so not UTF-8 too."""
    import onnx

    model = onnx.load(str(path))
    del model.metadata_props[:]
    data = model.SerializeToString()
    for key, value in entries:
        entry = b"\x0a" + bytes([len(key)]) + key + b"\x12" + bytes([len(value)]) + value
        data += b"\x72" + bytes([len(entry)]) + entry
    path.write_bytes(data)
    return path


def test_an_onnx_policy_whose_version_is_given_twice_or_whose_metadata_is_not_text_is_refused(tmp_path):
    for order in [[b"0", b"1"], [b"1", b"0"], [b"1", b"1"]]:
        _onnx(tmp_path / "twice.onnx", [[0.0], [1.0], [0.0]], [0.0])
        _with_metadata(tmp_path / "twice.onnx", [(b"features_version", value) for value in order])
        with pytest.raises(ModelError, match="twice.onnx gives features_version more than once in its metadata"):
            load_model("twice.onnx", tmp_path, "trader", bars=3)
    for entries in [[(b"features_version", b"\xff\xfe")], [(b"features_version", b"1"), (b"note", b"\xff\xfe")]]:
        _onnx(tmp_path / "bytes.onnx", [[0.0], [1.0], [0.0]], [0.0])
        _with_metadata(tmp_path / "bytes.onnx", entries)
        with pytest.raises(ModelError, match=r"bytes.onnx: its metadata cannot be read \(UnicodeDecodeError\)"):
            load_model("bytes.onnx", tmp_path, "trader", bars=3)
    _onnx(tmp_path / "once.onnx", [[0.0], [1.0], [0.0]], [0.0])
    _with_metadata(tmp_path / "once.onnx", [(b"note", b"x"), (b"features_version", b"1"), (b"other", b"y")])
    assert load_model("once.onnx", tmp_path, "trader", bars=3).answer(ask(answers=None)) is not None


def test_the_docs_way_to_add_the_version_keeps_the_file_s_other_metadata(tmp_path):
    import re

    extras.need("run-onnx", "onnxruntime", "onnx", also=ALSO_ONNX)
    import onnx

    agents = (Path(__file__).resolve().parent.parent / "docs" / "agents.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"`(m = onnx\.load\(path\);[^`]*)`", agents)
    path = _with_metadata(_onnx(tmp_path / "own.onnx", [[0.0], [10.0], [0.0]], [0.0]), [(b"author", b"me")])
    with pytest.raises(ModelError, match="does not say which features"):
        load_model("own.onnx", tmp_path, "trader", bars=3)
    exec(code, {"onnx": onnx, "path": str(path)})
    kept = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
    assert kept == {"author": "me", "features_version": "1"}
    assert load_model("own.onnx", tmp_path, "trader", bars=3).answer(ask(answers=None)) is not None


def test_an_onnx_policy_is_shown_the_features_and_gives_a_share_or_an_answer(tmp_path):
    # bars_shown 3: inputs are the moves 105/110-1 and 120/105-1, then the position
    _onnx(tmp_path / "share.onnx", [[0.0], [10.0], [0.0]], [0.0])
    policy = load_model("share.onnx", tmp_path, "trader", bars=3)
    assert policy.answer(ask(answers=None)) == 1.0  # 10 x 0.1428..., clipped to 1
    assert policy.version.startswith("onnx:sha256:")
    _onnx(tmp_path / "pick.onnx", [[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]], [0.0, 0.0, 0.0])
    picker = load_model("pick.onnx", tmp_path, "trader", bars=3)
    assert picker.answer(ask()) == "short"  # the third score is the highest


def test_a_policy_the_trainers_write_runs_as_they_scored_it(tmp_path):
    # RL-6 writes policy.onnx beside policy.safetensors. Run as an agent's model, it must answer
    # what milli_rl.trainers.policy.decider answers (what a round scored) on the same states and
    # positions, as closely as the trainers check the file themselves: the runtime and the
    # trainers agree on the features (positions past 10 clipped), their version and the output.
    extras.need(
        "rl-policy", "torch", "stable_baselines3", "gymnasium", "safetensors", "onnx", "onnxscript", "onnxruntime"
    )
    from datetime import timedelta

    from milli_agents.config import Env, Ppo, Reward, Sac
    from milli_agents.journal import utc
    from milli_agents.market import Market
    from milli_agents.sources import Bar
    from milli_rl.trainers import policy

    hour, start = timedelta(hours=1), utc("2026-01-05T00:00:00Z")
    closes, price = [], 100.0
    for n in range(60):  # moves of different sizes, up and down
        price *= 1 + 0.004 * ((n * 7) % 11 - 5)
        closes.append(price)
    made = Market([Bar("AAA", start + (n + 1) * hour, c, start=start + n * hour) for n, c in enumerate(closes)])
    cases = [
        (made.view(start + (n + 1) * hour).state("AAA", bars=3), held)
        for n in range(0, 52, 4)
        for held in (-12.0, -1.0, -0.4, 0.0, 0.3, 1.0, 4.0, 12.0)
    ]
    env = Env(step="1h", horizon="2h", bars_shown=3, fees_bps=5, slippage_bps=2)
    for make, algo in ((Ppo, "ppo"), (Sac, "sac")):
        slot = make(algo=algo, reward=[Reward(fn="pnl_net")], env=env, params={"net_arch": [16, 16]})
        written = policy.load(slot, None, seed=5)
        written.save(tmp_path / algo)
        scored = policy.decider(written)(cases)
        run = load_model(f"{algo}/policy.onnx", tmp_path, "trader", bars=3)
        answered = [run.answer(Ask("trader", state, None, position=held)) for state, held in cases]
        assert answered == pytest.approx(scored, abs=policy.ONNX_TOLERANCE), algo
        assert len({round(share, 4) for share in answered}) >= 3, algo  # the numbers themselves are compared


def test_an_onnx_file_of_the_wrong_shape_is_refused(tmp_path):
    _onnx(tmp_path / "two.onnx", [[1.0, 1.0]] * 3, [0.0, 0.0])
    with pytest.raises(ModelError, match="gives 2 numbers: a policy gives 1, and an agent with 3 answers 3"):
        load_model("two.onnx", tmp_path, "trader", bars=3).answer(ask())
    with pytest.raises(ModelError, match="takes 3 numbers, and the agent shows it 5"):
        load_model("two.onnx", tmp_path, "trader", bars=5).answer(ask(bars=5))


# ------------------------------------------------------------------ a folder of weights


WORDS = ["[UNK]", "[PAD]", "long", "flat", "short", "answer:", "negative", "neutral", "positive", "BTC"]
TEMPLATE = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"


def _tiny(folder: Path, template: str | None = TEMPLATE, start: bool = False) -> Path:
    """A tiny model and its word tokenizer; with `start`, one that starts every text with <s>."""
    extras.need("run-llm", "torch", "transformers", "peft", "safetensors")
    import torch
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = WORDS + (["<s>"] if start else [])
    words = Tokenizer(models.WordLevel({w: n for n, w in enumerate(vocab)}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if start:
        words.post_processor = processors.TemplateProcessing(
            single="<s> $A", pair="<s> $A <s> $B", special_tokens=[("<s>", len(WORDS))]
        )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=words, unk_token="[UNK]", pad_token="[PAD]", **({"bos_token": "<s>"} if start else {})
    )
    if template is not None:
        tokenizer.chat_template = template
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        pad_token_id=1,
    )
    model = transformers.LlamaForCausalLM(config)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


def _expected(folder: Path, asked: Ask, adapter: Path | None = None) -> str:
    """The answer worked out here, the long way: the answers' first tokens at the last position."""
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForCausalLM.from_pretrained(folder)
    if adapter is not None:
        import peft

        model = peft.PeftModel.from_pretrained(model, adapter)
    text = tokenizer.apply_chat_template(
        messages(asked.agent, asked.state, asked.answers, asked.position, asked.others),
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        last = model(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"]).logits[0, -1]
    firsts = [tokenizer.encode(a, add_special_tokens=False)[0] for a in asked.answers]
    scores = [float(last[i]) for i in firsts]
    return asked.answers[scores.index(max(scores))]


def test_a_folder_of_weights_answers_by_the_first_token_of_each_answer(tmp_path):
    folder = _tiny(tmp_path / "sentiment")
    model = load_model("sentiment", tmp_path, "trader")
    for clock in ("11:00", "12:00", "13:00", "14:00"):
        asked = ask(clock)
        assert model.answer(asked) == _expected(folder, asked)
    assert model.version.startswith("weights:sha256:")
    assert load_model("sentiment", tmp_path, "trader").version == model.version


def test_a_folder_of_weights_is_shown_the_chat_and_where_its_answer_begins(tmp_path):
    folder = _tiny(tmp_path / "shown")  # skips without the extras
    import transformers

    model = load_model("shown", tmp_path, "trader")
    seen, real = [], model.model

    def recording(**given):
        seen.append(given["input_ids"][0].tolist())
        return real(**given)

    model.model = recording
    asked = ask("13:00", position=0.25, others={"sentiment": "positive"})
    model.answer(asked)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    said = messages("trader", asked.state, LFS, 0.25, {"sentiment": "positive"})
    text = tokenizer.apply_chat_template(said, tokenize=False, add_generation_prompt=True)
    assert text.endswith("answer:\nassistant:")
    assert seen == [tokenizer(text, add_special_tokens=False)["input_ids"]]


def test_equal_scores_give_the_first_answer_listed(tmp_path):
    folder = _tiny(tmp_path / "even")
    import torch
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(folder)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    model.save_pretrained(folder)
    assert load_model("even", tmp_path, "trader").answer(ask()) == "long"
    assert load_model("even", tmp_path, "trader").answer(ask(answers=("short", "long", "flat"))) == "short"


def test_a_changed_weight_is_a_new_version(tmp_path):
    folder = _tiny(tmp_path / "m")
    import transformers

    before = load_model("m", tmp_path, "trader").version
    model = transformers.AutoModelForCausalLM.from_pretrained(folder)
    model.lm_head.weight.data[0, 0] += 1.0
    model.save_pretrained(folder)
    assert load_model("m", tmp_path, "trader").version != before


def test_an_adapter_runs_on_its_base(tmp_path):
    extras.need("run-llm", "torch", "transformers", "peft", "safetensors")
    import peft
    import transformers

    base = _tiny(tmp_path / "base")
    model = transformers.AutoModelForCausalLM.from_pretrained(base)
    lora = peft.get_peft_model(
        model, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    )
    lora.save_pretrained(tmp_path / "adapter")
    adapter = load_model("adapter", tmp_path, "trader")
    asked = ask("13:00")
    assert adapter.answer(asked) == _expected(base, asked, adapter=tmp_path / "adapter")
    assert adapter.version != load_model("base", tmp_path, "trader").version
    changed = transformers.AutoModelForCausalLM.from_pretrained(base)  # the adapter wraps `model` in place
    changed.lm_head.weight.data[0, 0] += 1.0  # a changed base is a new version of the adapter too
    changed.save_pretrained(base)
    assert load_model("adapter", tmp_path, "trader").version != adapter.version


def test_an_agent_that_writes_text_gets_what_the_weights_write(tmp_path):
    _tiny(tmp_path / "writer")
    said = load_model("writer", tmp_path, "news", most_tokens=4).answer(ask(answers=None, agent="news"))
    assert isinstance(said, str) and len(said.split()) <= 4


def test_weights_without_a_chat_template_are_shown_the_messages_as_their_trainer_renders_them(tmp_path):
    folder = _tiny(tmp_path / "plain", template=None)  # skips without the extras
    import transformers

    from milli_rl.prompts import render

    model = load_model("plain", tmp_path, "trader")
    seen, real = [], model.model

    def recording(**given):
        seen.append(given["input_ids"][0].tolist())
        return real(**given)

    model.model = recording
    asked = ask("13:00", position=0.25)
    model.answer(asked)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    text = render(tokenizer, messages("trader", asked.state, LFS, 0.25))
    assert text.endswith("answer:\n") and "\n\nasset: BTC" in text
    assert seen == [tokenizer(text, add_special_tokens=False)["input_ids"]]


def test_weights_whose_tokenizer_adds_a_start_token_read_it_once_when_choosing_and_when_writing(tmp_path):
    folder = _tiny(tmp_path / "started", template=None, start=True)  # skips without the extras
    import transformers

    from milli_rl.prompts import render

    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    first = tokenizer.bos_token_id
    assert tokenizer("x")["input_ids"][0] == first  # it starts every text with it
    seen = []

    def recorded(model):
        real = model.model

        class Recording:
            def __call__(self, **given):
                seen.append(given["input_ids"][0].tolist())
                return real(**given)

            def generate(self, **given):
                seen.append(given["input_ids"][0].tolist())
                return real.generate(**given)

        model.model = Recording()
        return model

    chooser, writer = load_model("started", tmp_path, "trader"), load_model("started", tmp_path, "news", most_tokens=2)
    recorded(chooser).answer(ask("13:00", position=0.25))
    recorded(writer).answer(ask("13:00", answers=None, agent="news"))
    state = ask("13:00").state
    for said, ids in zip([messages("trader", state, LFS, 0.25), messages("news", state, [])], seen, strict=True):
        text = render(tokenizer, said)
        assert text.startswith("<s>")
        assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]
        assert ids.count(first) == 1


# ------------------------------------------------------------------ after the review


@pytest.mark.parametrize("bad", [KEY + "\nabc", KEY + " ", " " + KEY, KEY[:5] + "\x7f" + KEY[5:], KEY + "é"])
def test_a_key_a_request_cannot_carry_is_refused_and_never_shown(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("ANTHROPIC_API_KEY", bad)
    with pytest.raises(ModelError) as caught:
        load_model("anthropic:claude-haiku-5-5", tmp_path, "trader", post=Post("long"))
    said = str(caught.value)
    assert said.startswith("the environment variable ANTHROPIC_API_KEY holds a line end, a space, a control character")
    assert KEY[:12] not in said


def test_a_header_a_request_cannot_carry_is_said_without_its_value():
    from milli_agents.runtime.models import Unanswered

    with pytest.raises(Unanswered) as caught:
        post_json("https://127.0.0.1:9/v1/messages", {"x-api-key": KEY + "\nabc"}, b"{}")
    assert "cannot be asked" in str(caught.value) and KEY not in str(caught.value)


def test_an_answer_that_is_not_http_is_unanswered_not_a_crash():
    import socket

    from milli_agents.runtime.models import Unanswered

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def garbage():
        # The whole request is read before the answer, and the server waits for the client to
        # hang up before it closes: closing with bytes unread sends a reset instead, and Windows
        # then drops the answer the client has not read yet (ConnectionResetError).
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(10)
            asked = b""
            while b"\r\n\r\n" not in asked:
                chunk = connection.recv(65536)
                if not chunk:
                    return
                asked += chunk
            head, _, body = asked.partition(b"\r\n\r\n")
            lengths = (
                int(line.split(b":", 1)[1])
                for line in head.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            size = next(lengths, 0)
            while len(body) < size:
                chunk = connection.recv(65536)
                if not chunk:
                    return
                body += chunk
            connection.sendall(b"garbage\r\n\r\n")
            connection.shutdown(socket.SHUT_WR)
            while connection.recv(65536):
                pass

    threading.Thread(target=garbage, daemon=True).start()
    try:
        with pytest.raises(Unanswered, match=r"broke off its answer \(BadStatusLine\)"):
            post_json(f"http://127.0.0.1:{listener.getsockname()[1]}/v1/messages", {}, b"{}")
    finally:
        listener.close()


def test_own_code_is_loaded_as_an_import_would_load_it(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\nclass Policy:\n    share: float\n"
        "    def act(self, observation) -> float:\n        return self.share\n\n"
        "def load(artifact):\n    return Policy(0.25)\n",
        encoding="utf-8",
    )
    (tmp_path / "a.bin").write_bytes(b"x")
    assert load_model("a.bin", tmp_path, "sizing", code="mine.py").answer(ask(answers=None)) == 0.25
    (tmp_path / "mine").write_text("not python", encoding="utf-8")
    with pytest.raises(ModelError, match="mine cannot be loaded as Python code: name a .py file"):
        load_model("a.bin", tmp_path, "sizing", code="mine")


def test_an_onnx_version_covers_the_weights_it_keeps_apart_and_not_its_name(tmp_path):
    extras.need("run-onnx", "onnxruntime", "onnx", also=ALSO_ONNX)
    import onnx

    versions = []
    for n, weight in enumerate((1.0, -1.0)):
        folder = tmp_path / f"p{n}"
        folder.mkdir()
        _onnx(folder / "policy.onnx", [[0.0], [weight], [0.0]], [0.0])
        model = onnx.load(str(folder / "policy.onnx"))
        for tensor in model.graph.initializer:  # only tensors kept as raw bytes are moved to a file apart
            tensor.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(tensor), tensor.name))
        onnx.save_model(
            model,
            str(folder / "policy.onnx"),
            save_as_external_data=True,
            location="policy.onnx.data",
            size_threshold=0,
        )
        assert (folder / "policy.onnx.data").is_file()
        versions.append(load_model(f"p{n}/policy.onnx", tmp_path, "trader", bars=3).version)
    assert versions[0] != versions[1]  # the same .onnx bytes, other weights beside it
    (tmp_path / "p0" / "policy.onnx").rename(tmp_path / "p0" / "renamed.onnx")
    assert load_model("p0/renamed.onnx", tmp_path, "trader", bars=3).version == versions[0]
    (tmp_path / "p0" / "journal.sqlite").write_bytes(b"a file it does not name")
    assert load_model("p0/renamed.onnx", tmp_path, "trader", bars=3).version == versions[0]


def _apart(onnx, folder: Path, weight: float, name: str, location: str) -> None:
    """An ONNX policy whose weights are kept in `location`, a file apart."""
    folder.mkdir(parents=True, exist_ok=True)
    _onnx(folder / name, [[0.0], [weight], [0.0]], [0.0])
    model = onnx.load(str(folder / name))
    for tensor in model.graph.initializer:
        tensor.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(tensor), tensor.name))
    (folder / location).parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(folder / name), save_as_external_data=True, location=location, size_threshold=0)


def test_an_onnx_version_takes_the_files_its_tensors_name_however_deep_and_no_others(tmp_path):
    extras.need("run-onnx", "onnxruntime", "onnx", also=ALSO_ONNX)
    import onnx

    _apart(onnx, tmp_path / "a", 1.0, "m.onnx", "weights/v1/p.data")
    _apart(onnx, tmp_path / "b", -1.0, "m.onnx", "weights/v1/p.data")
    deep = [load_model(f"{n}/m.onnx", tmp_path, "trader", bars=3).version for n in "ab"]
    assert deep[0] != deep[1]
    _apart(onnx, tmp_path / "c", 1.0, "old_policy.onnx", "old_policy.onnx.data")
    old = load_model("c/old_policy.onnx", tmp_path, "trader", bars=3).version
    _apart(onnx, tmp_path / "c", -1.0, "policy.onnx", "policy.onnx.data")  # a name inside the old one's
    assert load_model("c/old_policy.onnx", tmp_path, "trader", bars=3).version == old


def test_hidden_files_beside_weights_are_not_part_of_their_version(tmp_path):
    _tiny(tmp_path / "w")
    before = load_model("w", tmp_path, "trader").version
    (tmp_path / "w" / ".DS_Store").write_bytes(b"finder")
    (tmp_path / "w" / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / "w" / ".cache" / "huggingface" / "download.lock").write_text("x")
    assert load_model("w", tmp_path, "trader").version == before


def test_an_adapter_s_relative_base_is_read_beside_the_adapter_only(tmp_path, monkeypatch):
    extras.need("run-llm", "torch", "transformers", "peft", "safetensors")
    import peft
    import transformers

    base = _tiny(tmp_path / "base")
    lora = peft.get_peft_model(
        transformers.AutoModelForCausalLM.from_pretrained(base), peft.LoraConfig(r=2, target_modules=["q_proj"])
    )
    lora.save_pretrained(tmp_path / "adapter")
    written = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    written["base_model_name_or_path"] = "base"  # there is a base under this name where the run starts
    (tmp_path / "adapter" / "adapter_config.json").write_text(json.dumps(written))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ModelError, match="adapter is an adapter on 'base', which is not a folder"):
        load_model("adapter", tmp_path, "trader")
    written["base_model_name_or_path"] = "../base"  # and beside the adapter, it is read
    (tmp_path / "adapter" / "adapter_config.json").write_text(json.dumps(written))
    assert load_model("adapter", tmp_path, "trader").version.startswith("weights:sha256:")


def test_an_onnx_or_weights_model_that_fails_stops_the_run_as_a_model_error(tmp_path):
    extras.need("run-onnx", "onnxruntime", "onnx", also=ALSO_ONNX)
    _onnx(tmp_path / "p.onnx", [[0.0], [1.0], [0.0]], [0.0])
    policy = load_model("p.onnx", tmp_path, "trader", bars=3)

    class Broken:
        def run(self, *args, **kwargs):
            raise RuntimeError("Failed to allocate memory")

    policy.session = Broken()
    with pytest.raises(ModelError, match="could not answer: RuntimeError: Failed to allocate memory"):
        policy.answer(ask(answers=None))
    _tiny(tmp_path / "w")
    weights = load_model("w", tmp_path, "trader")

    def broken(**given):
        raise RuntimeError("CUDA out of memory")

    weights.model = broken
    with pytest.raises(ModelError, match="could not answer: RuntimeError: CUDA out of memory"):
        weights.answer(ask())
