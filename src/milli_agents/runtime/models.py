"""The models behind agents, each asked one decision at a time.

`load_model` reads an agent's `model` setting and gives a model with `answer(ask)` and a
`version` (written on every decision it makes):

- `rule:<name>`, a fixed rule (`flat`, `momentum`, `headline`, `follow`): no weights, the base install
- `anthropic:<model>`, an outside LLM asked over its provider's API with your own key; it does not learn
- a `.onnx` file: a policy shown `milli_rl.features` (the `run-onnx` extra)
- a folder of weights, or of an adapter on its base: a language model shown `milli_rl.prompts`
  (the `run-llm` extra)
- with own code (a `custom` slot): the code's `load(artifact)`, whose `act(observation)` answers
- `milli/<name>` names a version on Milli; pulling it comes with the milli target

A language model and an outside LLM are shown the same messages that a slot is trained on. A
language model with a fixed set of answers gives the one whose first token is the most
probable, which is what the all-answers update trains; a tie gives the first listed.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import math
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from milli_rl.features import VERSION as FEATURES
from milli_rl.features import vector
from milli_rl.prompts import first_tokens, messages, parse, render

from .. import __version__
from ..config import KEEP, OUTSIDE_LLMS, model_kind
from ..sources.web import _NoRedirects, _refusal

PROVIDERS = {
    "anthropic": {
        "url": "https://api.anthropic.com/v1/messages",
        "key": "ANTHROPIC_API_KEY",
        "version": "2023-06-01",
    }
}
_MOST_ANSWER = 2**20  # bytes of an outside LLM's answer
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


class ModelError(Exception):
    """A model that cannot be loaded, or that cannot answer."""


class Unanswered(Exception):
    """A request that got no answer that can be used."""


@dataclass(frozen=True)
class Ask:
    """What an agent is asked at one moment about one asset: the `state` known then, what it may
    answer (`answers`; None: a share from -1 to 1 for a policy, or text), what those answers mean,
    the share of the worth held before (`position`, for the trader), and what the agents it
    listens to answered at the same moment (`others`) and meant (`others_meant`), in that order."""

    agent: str
    state: Mapping[str, Any]
    answers: tuple[str, ...] | None
    means: Mapping[str, Any] = field(default_factory=dict)
    position: float | None = None
    others: Mapping[str, Any] = field(default_factory=dict)
    others_meant: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.answers is not None:
            object.__setattr__(self, "answers", tuple(self.answers))

    def observation(self) -> dict[str, Any]:
        """What own code's `act` is given."""
        return {
            "agent": self.agent,
            "state": dict(self.state),
            "answers": None if self.answers is None else list(self.answers),
            "means": dict(self.means),
            "position": self.position,
            "others": dict(self.others),
        }


def meaning_of(answer: Any, means: Mapping[str, Any]) -> Any:
    from milli_rl.rewards import meaning_of as meant

    return meant(answer, means)


def _way(value: float) -> float:
    return 1.0 if value > 0 else -1.0 if value < 0 else 0.0


# ------------------------------------------------------------------ rules


class Rule:
    """A fixed rule. It answers with the answer whose meaning is the way it wants: 1, 0 or -1
    (or keep), and a policy with that share."""

    def __init__(self, name: str):
        self.name, self.version = name, f"rule:{name}"

    def answer(self, ask: Ask) -> Any:
        return self._give(self._wants(ask), ask)

    def _wants(self, ask: Ask) -> float | str:
        if self.name == "momentum":  # the move from the first close shown to the last
            closes = [bar["close"] for bar in ask.state["bars"]]
            return _way(closes[-1] - closes[0]) if len(closes) >= 2 else 0.0
        if self.name == "headline":  # the first word with a meaning in the latest item about the asset
            about = [item for item in ask.state["items"] if item.get("asset") == ask.state["asset"]]
            if not about:
                return 0.0
            title = "".join(c if c.isalpha() else " " for c in about[-1].get("title", ""))
            for word in title.split():
                meant = meaning_of(word, ask.means)
                if meant is not None and meant != KEEP:
                    return _way(meant)
            return 0.0
        if self.name == "follow":  # the way of the first agent it listens to
            for meant in ask.others_meant.values():
                return KEEP if meant == KEEP else 0.0 if meant is None else _way(meant)
            return 0.0
        return 0.0  # flat

    def _give(self, wants: float | str, ask: Ask) -> Any:
        if ask.answers is None:
            return (ask.position or 0.0) if wants == KEEP else wants
        for answer in ask.answers:
            if meaning_of(answer, ask.means) == wants:
                return answer
        if wants == KEEP:  # it cannot say keep: then it holds nothing
            return self._give(0.0, ask)
        raise ModelError(f"rule:{self.name} has no answer that means {wants:g} among {', '.join(ask.answers)}")


# ------------------------------------------------------------------ an outside LLM


def post_json(
    url: str, headers: Mapping[str, str], body: bytes, *, timeout: float = 60.0, hide: str | None = None
) -> bytes:
    """POST `body` as JSON to `url` and give the body of the answer. Raises `Unanswered` for
    anything but a 200. Plain http is for this machine only; a redirect is not followed, so a
    key goes only to the address given; `hide` is a key that no message may say."""
    parts = urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in _LOOPBACK):
        raise Unanswered(f"{parts.scheme}://{parts.hostname} must start with https://")
    handlers: list = [_NoRedirects]
    if parts.scheme == "http":
        handlers.append(urllib.request.ProxyHandler({}))  # a proxy would be sent the key
    asked = {"User-Agent": f"milli-agents/{__version__}", "content-type": "application/json", **headers}
    try:
        request = urllib.request.Request(url, data=body, headers=asked, method="POST")
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as answer:
            read = answer.read(_MOST_ANSWER + 1)
    except urllib.error.HTTPError as error:
        with error:
            raise Unanswered(_refusal(error, hide)) from None
    except TimeoutError:
        raise Unanswered(f"did not answer within {timeout:g} seconds") from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise Unanswered(f"did not answer within {timeout:g} seconds") from None
        why = getattr(error.reason, "strerror", None) or str(error.reason)
        raise Unanswered(f"could not be reached ({why})") from None
    except (http.client.HTTPException, OSError) as error:
        raise Unanswered(f"broke off its answer ({type(error).__name__})") from None
    except ValueError:  # a header or an address that a request cannot carry; it may hold the key
        raise Unanswered("cannot be asked: a header or the address holds a character a request cannot carry") from None
    if len(read) > _MOST_ANSWER:
        raise Unanswered("answered with more than 1 MB")
    return read


def _key(provider: str) -> str:
    """The key for `provider`: from its environment variable, or from the system's own store
    (keyring, when it is installed). A key with a line end, a space, a control character or a
    character a request cannot carry is refused without being shown."""
    variable = PROVIDERS[provider]["key"]
    key, where = os.environ.get(variable, ""), f"the environment variable {variable}"
    if not key:
        where = f"the key stored under milli-agents / {provider}"
        try:
            import keyring

            key = keyring.get_password("milli-agents", provider) or ""
        except Exception:  # no keyring, or no store on this machine: the variable is the way then
            key = ""
    if not key:
        raise ModelError(
            f"no key for {provider}: set {variable}, or store one with keyring under milli-agents / {provider}"
        )
    if not key.isascii() or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in key):
        raise ModelError(
            f"{where} holds a line end, a space, a control character or a character a request cannot carry: "
            "a key has none of these"
        )
    return key


class OutsideLlm:
    """A language model asked over its provider's API with the user's own key. It does not learn,
    and every call costs: it is asked at most `most_calls` times in one run, and each ask is tried
    at most twice (once more after 2 seconds, when it is not answered)."""

    def __init__(self, provider: str, name: str, agent: str, key: str, most_calls: int, post, wait):
        self.provider, self.name, self.agent, self.key = provider, name, agent, key
        self.version = f"{provider}:{name}"
        self.most_calls, self.calls = most_calls, 0
        self.post: Callable[[str, dict, bytes], bytes] = post or (
            lambda url, headers, body: post_json(url, headers, body, hide=key)
        )
        self.wait = wait or __import__("time").sleep

    def answer(self, ask: Ask) -> Any:
        system, user = messages(ask.agent, ask.state, ask.answers or (), ask.position, ask.others)
        body = {
            "model": self.name,
            "max_tokens": 16 if ask.answers else 256,
            "temperature": 0,
            "system": system["content"],
            "messages": [{"role": "user", "content": user["content"]}],
        }
        settings = PROVIDERS[self.provider]
        headers = {"x-api-key": self.key, "anthropic-version": settings["version"], "content-type": "application/json"}
        if self.calls >= self.most_calls:
            raise ModelError(
                f"{self.agent} has been asked {self.calls} times, its most_calls: raise it to ask more in one run"
            )
        self.calls += 1
        raw = None
        for attempt in (1, 2):
            try:
                raw = self.post(settings["url"], headers, json.dumps(body).encode("utf-8"))
                break
            except Unanswered as error:
                if attempt == 2:
                    said = str(error).replace(self.key, "[key]")
                    raise ModelError(f"{self.provider} did not answer {self.agent}: {said}") from None
                self.wait(2.0)
        try:
            blocks = json.loads(raw)["content"]
            text = "".join(block["text"] for block in blocks if block.get("type") == "text")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ModelError(f"{self.provider}'s answer to {self.agent} is not in the form its guide gives") from None
        if not ask.answers:
            return text.strip()
        read = parse(text, ask.answers)
        return read if read is not None else " ".join(text.split())[:200]


# ------------------------------------------------------------------ files and folders


def _digest(paths: list[tuple[str, Path]]) -> str:
    """SHA-256 of files, each under the name given, in the order of their names."""
    total = hashlib.sha256()
    for name, path in sorted(paths):
        total.update(name.encode("utf-8") + b"\0")
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(2**20), b""):
                total.update(chunk)
        total.update(b"\0")
    return total.hexdigest()[:16]


def _files(top: Path, under: str = "", name: str | None = None) -> list[tuple[str, Path]]:
    """The files of `top`, a file (under `name`, or its own) or a folder, each with the name it is
    hashed under. Hidden files and folders (.DS_Store, .git, .cache) are left out: they are not
    the model, and a download or a look in Finder would change its version."""
    if top.is_file():
        return [(under + (name or top.name), top)]
    found = []
    for path in top.rglob("*"):
        inside = path.relative_to(top)
        if path.is_file() and not any(part.startswith(".") for part in inside.parts):
            found.append((under + inside.as_posix(), path))
    return found


def _varint(data: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at += 1
        if byte < 0x80:
            return value, at
        shift += 7


def _parts(data: memoryview):
    """The length-delimited fields of a protobuf message: (field number, bytes). Others are skipped."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        number, kind = key >> 3, key & 7
        if kind == 0:
            _, at = _varint(data, at)
        elif kind == 1:
            at += 8
        elif kind == 5:
            at += 4
        elif kind == 2:
            size, at = _varint(data, at)
            yield number, data[at : at + size]
            at += size
        else:
            raise ValueError(f"wire type {kind}")


def onnx_locations(model: bytes) -> list[str]:
    """The files of weights an ONNX model keeps apart, as its tensors name them (`location` in
    their external data), in the graph, its nodes' attributes and their subgraphs."""
    found: set[str] = set()

    def tensor(data):  # TensorProto: external_data = 13, of StringStringEntryProto (key 1, value 2)
        for number, entry in _parts(data):
            if number == 13:
                said = dict(_parts(entry))
                if bytes(said.get(1, b"")) == b"location" and said.get(2):
                    found.add(bytes(said[2]).decode("utf-8"))

    def sparse(data):  # SparseTensorProto: values = 1, indices = 2
        for number, part in _parts(data):
            if number in (1, 2):
                tensor(part)

    def attribute(data):  # AttributeProto: t 5, g 6, tensors 10, graphs 11, sparse_tensor 22, sparse_tensors 23
        for number, part in _parts(data):
            if number in (5, 10):
                tensor(part)
            elif number in (6, 11):
                graph(part)
            elif number in (22, 23):
                sparse(part)

    def graph(data):  # GraphProto: node 1 (NodeProto: attribute 5), initializer 5, sparse_initializer 15
        for number, part in _parts(data):
            if number == 1:
                for inner, attr in _parts(part):
                    if inner == 5:
                        attribute(attr)
            elif number == 5:
                tensor(part)
            elif number == 15:
                sparse(part)

    for number, part in _parts(memoryview(model)):
        if number == 7:  # ModelProto: graph
            graph(part)
    return sorted(found)


def onnx_metadata_keys(model: bytes) -> list[bytes]:
    """The keys of an ONNX model's metadata, each as often as the file gives it (ModelProto:
    metadata_props = 14, of StringStringEntryProto: key 1, value 2). onnxruntime keeps the last of
    a key given twice, so the runtime counts them here."""
    keys = []
    for number, entry in _parts(memoryview(model)):
        if number == 14:
            keys.append(bytes(dict(_parts(entry)).get(1, b"")))
    return keys


def _onnx_files(path: Path, named: str) -> list[tuple[str, Path]]:
    """An ONNX file, under a fixed name so that a renamed copy is the same version, and the files
    of weights it names, each under the name it gives it."""
    try:
        locations = onnx_locations(path.read_bytes())
    except (ValueError, IndexError, UnicodeDecodeError):
        raise ModelError(f"{named}: which files of weights it keeps apart cannot be read from it") from None
    return [("model.onnx", path)] + [(f"data/{where}", path.parent / where) for where in locations]


def _extra(name: str) -> ModelError:
    return ModelError(f"needs the {name} extra: pip install 'milli-agents[{name}]'")


class OnnxPolicy:
    """A policy in an ONNX file, shown `milli_rl.features` of the latest `bars` bars. Its first
    output is a share for a policy (clipped to -1 to 1), or a score per answer. Its metadata says
    which definition of the features it learned on (`features_version`, as the trainers write it):
    a file without it, or learned on another, is refused rather than run on numbers it never saw."""

    def __init__(self, path: Path, named: str, bars: int):
        try:
            import numpy
            import onnxruntime
        except ImportError:
            raise _extra("run-onnx") from None
        self.numpy, self.named, self.bars = numpy, named, bars
        try:
            self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ModelError(f"{named} cannot be read as ONNX: {type(error).__name__}") from None
        try:
            twice = onnx_metadata_keys(path.read_bytes()).count(b"features_version") > 1
            said = self.session.get_modelmeta().custom_metadata_map.get("features_version")
        except Exception as error:  # metadata that is not UTF-8, or a file onnxruntime read past
            raise ModelError(f"{named}: its metadata cannot be read ({type(error).__name__})") from None
        if twice:
            raise ModelError(f"{named} gives features_version more than once in its metadata")
        if said is None:
            raise ModelError(
                f"{named} does not say which features it learned on: an ONNX policy carries "
                f'features_version "{FEATURES}" in its metadata, as the trainers write it '
                "(how to add it to a file of your own: https://github.com/zhanyil2/milli-agents/blob/main/docs/agents.md)"
            )
        if said != str(FEATURES):
            raise ModelError(
                f"{named} learned on features version {said[:40]!r}, and the runtime shows version "
                f"{FEATURES}: export it again from a policy trained on version {FEATURES}"
            )
        self.input = self.session.get_inputs()[0]
        self.version = f"onnx:sha256:{_digest(_onnx_files(path, named))}"

    def answer(self, ask: Ask) -> Any:
        shown = vector(ask.state, ask.position, self.bars)
        wants = self.input.shape[-1] if self.input.shape else None
        if isinstance(wants, int) and wants != len(shown):
            raise ModelError(
                f"{self.named} takes {wants} numbers, and the agent shows it {len(shown)} (bars_shown {self.bars})"
            )
        try:
            numbers = self.session.run(None, {self.input.name: self.numpy.array([shown], dtype=self.numpy.float32)})[0]
        except Exception as error:  # onnxruntime's own errors, or memory running out
            raise ModelError(f"{self.named} could not answer: {type(error).__name__}: {error}") from None
        out = [float(value) for value in self.numpy.asarray(numbers).reshape(-1)]
        given = 1 if ask.answers is None else len(ask.answers)
        if len(out) != given:
            more = f", and an agent with {len(ask.answers)} answers {len(ask.answers)}" if ask.answers else ""
            raise ModelError(f"{self.named} gives {len(out)} numbers: a policy gives 1{more}")
        if not all(math.isfinite(value) for value in out):
            raise ModelError(f"{self.named} gave a number that is not finite")
        if ask.answers is None:
            return max(-1.0, min(1.0, out[0]))
        return ask.answers[out.index(max(out))]


class Weights:
    """A language model from a folder of weights, or of an adapter on its base folder."""

    def __init__(self, folder: Path, named: str, most_tokens: int):
        try:
            import torch
            import transformers
        except ImportError:
            raise _extra("run-llm") from None
        self.torch, self.named, self.most_tokens = torch, named, most_tokens
        files = _files(folder)
        base = folder
        adapter = folder / "adapter_config.json"
        if adapter.is_file():
            try:
                import peft
            except ImportError:
                raise _extra("run-llm") from None
            written = json.loads(adapter.read_text(encoding="utf-8")).get("base_model_name_or_path") or ""
            base = Path(written).expanduser()
            base = base if base.is_absolute() else folder / base  # beside the adapter, not where it is run from
            if not written or not base.is_dir():
                raise ModelError(
                    f"{named} is an adapter on {written!r}, which is not a folder (a relative one is read from "
                    "the adapter's folder): download the base and write its folder there"
                )
            files += _files(base, "base/")
        tokens_from = folder if (folder / "tokenizer_config.json").is_file() else base
        try:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(tokens_from, local_files_only=True)
            model = transformers.AutoModelForCausalLM.from_pretrained(base, local_files_only=True)
            if base is not folder:
                model = peft.PeftModel.from_pretrained(model, folder, local_files_only=True)
        except (OSError, ValueError) as error:
            raise ModelError(f"{named} cannot be loaded: {' '.join(str(error).split())[:300]}") from None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.version = f"weights:sha256:{_digest(files)}"
        self._firsts: dict[tuple[str, ...], list[int]] = {}

    def answer(self, ask: Ask) -> Any:
        if ask.answers and ask.answers not in self._firsts:
            try:
                self._firsts[ask.answers] = first_tokens(self.tokenizer, ask.answers)
            except ValueError as error:
                raise ModelError(f"{self.named}: {error}") from None
        try:
            return self._answer(ask)
        except Exception as error:  # torch's or transformers' own errors, or memory running out
            raise ModelError(f"{self.named} could not answer: {type(error).__name__}: {error}") from None

    def _answer(self, ask: Ask) -> Any:
        torch = self.torch
        said = messages(ask.agent, ask.state, ask.answers or (), ask.position, ask.others)
        enc = self.tokenizer(render(self.tokenizer, said), return_tensors="pt", add_special_tokens=False)
        ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        with torch.no_grad():
            if not ask.answers:
                pad = (
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id
                )
                out = self.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=self.most_tokens,
                    do_sample=False,
                    pad_token_id=pad,
                )
                return self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
            last = self.model(input_ids=ids, attention_mask=mask).logits[0, -1]
        scores = [float(last[token]) for token in self._firsts[ask.answers]]
        return ask.answers[scores.index(max(scores))]


class OwnCode:
    """The user's own policy: `load(artifact)` from the slot's code, whose `act(observation)` answers."""

    def __init__(self, code: Path, artifact: Path, named: str, agent: str):
        called = f"milli_agents_own_{agent}"
        spec = importlib.util.spec_from_file_location(called, code)
        if spec is None or spec.loader is None:
            raise ModelError(f"{code.name} cannot be loaded as Python code: name a .py file")
        module = importlib.util.module_from_spec(spec)
        sys.modules[called] = module  # as an import does: dataclasses and pickle look the module up
        try:
            spec.loader.exec_module(module)
            policy = module.load(str(artifact))
        except Exception as error:
            raise ModelError(f"{named}: the own code's load failed: {type(error).__name__}: {error}") from None
        if not callable(getattr(policy, "act", None)):
            raise ModelError(f"{named}: what the own code's load gave has no act(observation)")
        self.policy, self.named = policy, named
        self.version = f"own:sha256:{_digest(_files(code, 'code/') + _files(artifact, 'artifact/'))}"

    def answer(self, ask: Ask) -> Any:
        try:
            return self.policy.act(ask.observation())
        except Exception as error:
            raise ModelError(f"{self.named}: act failed: {type(error).__name__}: {error}") from None


# ------------------------------------------------------------------ the way in


def load_model(
    model: str | None,
    folder: Path,
    agent: str,
    *,
    bars: int = 24,
    code: str | None = None,
    most_calls: int = 500,
    most_tokens: int = 64,
    post: Callable[[str, dict, bytes], bytes] | None = None,
    wait: Callable[[float], Any] | None = None,
) -> Any:
    """The model of `agent` as its `model` setting names it, from the configuration's `folder`.
    `bars` is how many bars a state shows (what an ONNX policy is shown), `code` the own code of
    a custom slot, `most_calls` the most an outside LLM is asked, `most_tokens` the longest text
    a language model writes."""
    if model is None:
        raise ModelError(f"{agent} has no model yet: its first round makes one")
    kind, rest = model_kind(model)
    if kind == "rule":
        return Rule(rest)
    if kind in OUTSIDE_LLMS:
        key = _key(kind)
        return OutsideLlm(kind, rest, agent, key, most_calls, post, wait)
    if kind == "milli":
        raise ModelError(
            f"{model} is a version on Milli: pulling it comes with the milli target (step RL-14 of the plan). "
            "Until then, download its weights and name their folder"
        )
    path = Path(model).expanduser()
    path = path if path.is_absolute() else folder / path
    if code is not None:
        if not path.exists():
            raise ModelError(f"no file or folder {model} beside the configuration: what the own code's load is given")
        return OwnCode(folder / code, path, model, agent)
    if kind == "onnx":
        if not path.is_file():
            raise ModelError(f"no file {model} beside the configuration")
        return OnnxPolicy(path, model, bars)
    if not path.is_dir():
        raise ModelError(f"no folder {model} beside the configuration")
    return Weights(path, model, most_tokens)
