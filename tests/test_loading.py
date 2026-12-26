"""Loading: every kind of file that a model may have, from a directory or from Hugging Face.

    pytest tests/test_loading.py          # without network
"""
import base64
import json
import os
import pickle
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")

from huggingface_hub import errors  # noqa: E402

import tuetoken  # noqa: E402
from _small import MESSAGES, SPECIAL, TEXTS, tokenizer_json  # noqa: E402
from tuetoken import _files, _tiktoken  # noqa: E402

SMALL = json.loads(tokenizer_json("gpt2"))  # ids 0 to 3 are special tokens, then come the bytes and the merges
VOCAB = {token: i for token, i in SMALL["model"]["vocab"].items() if i > 3}
PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
PLAIN = [t for t in TEXTS if not any(s in t for s in SPECIAL.values())]
TEMPLATE = "{% for m in messages %}{{ bos_token }}{{ m.content }}{% endfor %}"
KINDS = ("tokenizer.json", "tekken.json", "tiktoken.model", "vocab.json")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Converted files go to `~/.cache/tuetoken`."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    return tmp_path / "home"


def write(folder, files):
    folder.mkdir(exist_ok=True)
    for name, content in files.items():
        (folder / name).write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return str(folder)


def model(folder, kind, **config):
    """The small tokenizer in the files of a model repo. In a `tiktoken.model` all ids are lower by 4."""
    byte = {c: b for b, c in _tiktoken._byte_to_unicode().items()}
    coded = {i - 4: base64.b64encode(bytes(byte[c] for c in token)).decode() for token, i in VOCAB.items()}
    names = list(SPECIAL.values())
    files = {"chat_template.jinja": TEMPLATE, "tokenizer_config.json": {**SPECIAL, "chat_template": "old", **config}}
    if kind == "tokenizer.json":
        files[kind] = tokenizer_json("gpt2")
    elif kind == "tekken.json":
        files[kind] = {
            "config": {"pattern": PATTERN, "default_vocab_size": len(VOCAB) + 4, "default_num_special_tokens": 4},
            "vocab": [{"rank": i, "token_bytes": b} for i, b in sorted(coded.items())],
            "special_tokens": [{"rank": SMALL["model"]["vocab"][t], "token_str": t, "is_control": True} for t in names],
        }
    elif kind == "tiktoken.model":
        files[kind] = "".join(f"{b} {i}\n" for i, b in sorted(coded.items()))
        files["tokenization_small.py"] = f'pat_str = "|".join([r"""{PATTERN[:20]}""" + r"""{PATTERN[20:]}"""])\nraise SystemExit'
        files["tokenizer_config.json"].update(
            auto_map={"AutoTokenizer": ["tokenization_small.Small", None]},
            added_tokens_decoder={str(1000 + k): {"content": t} for k, t in enumerate(names)})
    else:
        merges = [m if isinstance(m, str) else " ".join(m) for m in SMALL["model"]["merges"]]
        files.update({kind: SMALL["model"]["vocab"], "merges.txt": "#version: 0.2\n" + "\n".join(merges) + "\n"})
        files["tokenizer_config.json"]["tokenizer_class"] = "GPT2Tokenizer"
    return write(folder, files)


def right_ids(kind, text):
    reference = pytest.importorskip("tokenizers").Tokenizer.from_str(tokenizer_json("gpt2"))
    return [i - 4 if kind == "tiktoken.model" else i for i in reference.encode(text, add_special_tokens=False).ids]


@pytest.mark.parametrize("kind", KINDS)
def test_formats(tmp_path, kind):
    folder = model(tmp_path / "model", kind)
    tok, core = tuetoken.AutoTokenizer.from_pretrained(folder), tuetoken.Tokenizer.from_pretrained(folder)
    for text in PLAIN:
        ids = right_ids(kind, text)
        assert tok.encode(text, add_special_tokens=False) == core.encode_ordinary(text) == ids, text
        assert tok.decode(ids) == core.decode(ids) == text
    assert {name: getattr(tok, name) for name in SPECIAL} == SPECIAL
    assert tok.encode("</s>", add_special_tokens=False) == [tok.eos_token_id]
    assert tok.apply_chat_template(MESSAGES, tokenize=False) == "<s>Hello<s>the quick fox"


def test_tekken_puts_only_the_start_around_a_text(tmp_path):
    folder = model(tmp_path / "model", "tekken.json")
    path = os.path.join(folder, "tekken.json")
    for tok in (tuetoken.AutoTokenizer.from_pretrained(folder), tuetoken.AutoTokenizer.from_tekken(path)):
        ids = tok.encode("Hello", add_special_tokens=False)
        assert tok.bos_token_id == 1 and tok("Hello").input_ids == [1, *ids]
        assert tok.padding_side == "left" and tok.add_bos_token and not tok.add_eos_token
        assert tok("Hello", "Hello", return_token_type_ids=True) == {
            "input_ids": [1, *ids, 1, *ids], "token_type_ids": [0] * (len(ids) + 1) + [1] * (len(ids) + 1),
            "attention_mask": [1] * (2 * len(ids) + 2)}
    assert tok.chat_template is None  # of one file, only this file counts


def test_a_tiktoken_file_with_other_special_tokens(tmp_path):
    path = os.path.join(model(tmp_path / "model", "tiktoken.model"), "tiktoken.model")
    load = tuetoken.AutoTokenizer.from_tiktoken_model
    assert load(path, PATTERN).get_added_vocab() == {}
    assert load(path, PATTERN, {"<a>": 900}).encode("<a>") == [900]
    assert load(path, PATTERN, {"<a>": 901}).encode("<a>") == [901]
    with pytest.raises(ValueError, match="pattern"):
        load(path, "")


@pytest.mark.parametrize("kind", KINDS)
def test_from_hugging_face(tmp_path, monkeypatch, kind):
    folder, asked, refused = model(tmp_path / "model", kind), [], []

    def download(repo_id, filename, **options):
        assert (repo_id, options) == ("org/model", {"revision": "v1", "token": "secret", "cache_dir": "there"})
        asked.append(filename)
        if filename in refused:
            cause = OSError("429: too many requests")
            cause.response = 429
            raise errors.LocalEntryNotFoundError(filename) from cause
        if not os.path.exists(os.path.join(folder, filename)):
            raise errors.LocalEntryNotFoundError(f"404: {filename}")
        return os.path.join(folder, filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    tok = tuetoken.AutoTokenizer.from_pretrained("org/model", revision="v1", token="secret", cache_dir="there")
    assert tok.encode("Hello world", add_special_tokens=False) == right_ids(kind, "Hello world")
    assert tok.chat_template == TEMPLATE and tok.eos_token == "</s>"
    assert len(asked) == len(set(asked))  # no file twice
    if kind == "tokenizer.json":
        assert sorted(asked) == ["added_tokens.json", "chat_template.jinja", "special_tokens_map.json", "tokenizer.json",
                                 "tokenizer_config.json"]
    # a file that Hugging Face does not give away for now is not a file that does not exist
    for name in (kind, "tokenizer_config.json", "chat_template.jinja"):
        refused[:] = [name]
        with pytest.raises(errors.LocalEntryNotFoundError, match=name):
            tuetoken.AutoTokenizer.from_pretrained("org/model", revision="v1", token="secret", cache_dir="there")
    refused.clear()
    os.remove(os.path.join(folder, kind))
    with pytest.raises(errors.LocalEntryNotFoundError, match="404: tokenizer.json"):
        tuetoken.AutoTokenizer.from_pretrained("org/model", revision="v1", token="secret", cache_dir="there")


def token(content, special=False, **flags):
    return {"content": content, "lstrip": False, "rstrip": False, "normalized": False, "single_word": False,
            "special": special, **flags}


def named(content, **flags):
    return {"__type": "AddedToken", **token(content, True, **flags)}


@pytest.mark.parametrize("config", [
    {"added_tokens_decoder": {"900": token("<tool>"), "901": token("<hidden>", True)}},  # new ones: the next free ids
    {"added_tokens_decoder": {"4": token("!", True), "2": token("</s>", True, lstrip=True)}},  # old ones: other flags
    {"pad_token": "[PAD]", "mask_token": named("<mask>", lstrip=True)},
    {"additional_special_tokens": ["<|im_end|>", named("<|x|>", rstrip=True)]},
    {"extra_special_tokens": {"image_token": "<image>", "eoi_token": "</s>"}, "added_tokens_decoder": {"9": token("<image>")}},
], ids=["new", "flags", "names", "list", "extra"])
@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_tokens_that_only_the_config_has(tmp_path, home, kind, config):
    transformers = pytest.importorskip("transformers")
    config = {**SPECIAL, "tokenizer_class": "PreTrainedTokenizerFast", **config}
    folder = write(tmp_path / "model", {"tokenizer.json": tokenizer_json(kind), "tokenizer_config.json": config})
    reference = transformers.AutoTokenizer.from_pretrained(folder)
    for _ in range(2):  # the second time from ~/.cache/tuetoken
        tok = tuetoken.AutoTokenizer.from_pretrained(folder)
        assert tok.get_added_vocab() == reference.get_added_vocab() and len(tok) == len(reference)
        for new in ("<tool>", "<hidden>", "!", "</s>", "[PAD]", "<mask>", "<|im_end|>", "<|x|>", "<image>"):
            for text in (f"Hello {new} world", f"{new}{new}", f"x{new}\n"):
                ids = reference.encode(text)
                assert tok.encode(text) == ids, text
                for skip in (False, True):
                    assert tok.decode(ids, skip_special_tokens=skip) == reference.decode(
                        ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False), (text, skip)
    assert len(list(home.rglob("added_*.json"))) == 1
    copy = pickle.loads(pickle.dumps(tok))
    assert copy.encode("a <tool> [PAD] <image>") == tok.encode("a <tool> [PAD] <image>")


@pytest.mark.parametrize("numbered", [False, True])
def test_which_file_counts(tmp_path, numbered):
    transformers = pytest.importorskip("transformers")
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}
    if numbered:  # newer files have all in the config, and the others do not count
        config["added_tokens_decoder"] = {"2": token("</s>", True)}
    folder = write(tmp_path / "model", {
        "tokenizer.json": tokenizer_json("gpt2"), "tokenizer_config.json": config,
        "special_tokens_map.json": {"eos_token": "<pad>", "unk_token": {"content": "<unk>", "lstrip": False, "rstrip": False, "normalized": False, "single_word": False}},
        "added_tokens.json": {"<d>": 901, "<c>": 900, "</s>": 2}})
    tok, reference = tuetoken.AutoTokenizer.from_pretrained(folder), transformers.AutoTokenizer.from_pretrained(folder)
    assert (tok.bos_token, tok.eos_token, tok.unk_token) == (reference.bos_token, reference.eos_token, reference.unk_token)
    assert (tok.eos_token, tok.unk_token) == (("</s>", None) if numbered else ("<pad>", "<unk>"))
    assert tok.get_added_vocab() == reference.get_added_vocab()
    for text in ("a <c> b<d>", "x</s><pad>"):
        ids = reference.encode(text)
        assert tok.encode(text) == ids
        assert tok.decode(ids, skip_special_tokens=True) == reference.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


@pytest.mark.parametrize("kind", ["tekken.json", "tiktoken.model", "vocab.json"])
def test_where_nothing_can_be_written(tmp_path, monkeypatch, kind):
    folder = model(tmp_path / "model", kind)
    (tmp_path / "file").write_text("")
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "file"))
    first, second = (tuetoken.AutoTokenizer.from_pretrained(folder) for _ in range(2))
    assert first.encode("Hello") == second.encode("Hello") and first._tokenizer_json == second._tokenizer_json
    assert pickle.loads(pickle.dumps(first)).encode("Hello") == first.encode("Hello")


def test_many_at_once(tmp_path, home):
    folder = model(tmp_path / "model", "tekken.json")
    with ThreadPoolExecutor(8) as pool:
        toks = list(pool.map(lambda _: tuetoken.AutoTokenizer.from_pretrained(folder), range(24)))
    assert {tuple(t.encode("Hello world")) for t in toks} == {(1, *right_ids("tekken.json", "Hello world"))}
    assert [p.suffix for p in (home / ".cache" / "tuetoken").iterdir()] == [".json", ".json"]  # nothing left over


def test_another_process_was_faster(tmp_path, monkeypatch):
    def rename(part, path):  # as on Windows, which does not replace files
        if os.path.exists(path):
            raise FileExistsError(path)
        os.replace(part, path)

    monkeypatch.setattr(_files, "os", types.SimpleNamespace(**{**vars(os), "rename": rename}))
    path = tmp_path / "made.json"

    def make():
        path.write_text('"theirs"')
        return "ours"

    for _ in range(2):
        assert _files.converted("made.json", make, tmp_path) == str(path)
        assert [p.name for p in tmp_path.iterdir()] == ["made.json"] and json.loads(path.read_text()) == "theirs"


@pytest.mark.parametrize("post", [None, {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}])
def test_start_and_end_tokens_that_the_config_asks_for(tmp_path, post):
    config = {**SPECIAL, "add_bos_token": True, "add_eos_token": True, "tokenizer_class": "GPT2Tokenizer"}
    files = {"tokenizer.json": {**json.loads(tokenizer_json("gpt2")), "post_processor": post}, "tokenizer_config.json": config}
    tok = tuetoken.AutoTokenizer.from_pretrained(write(tmp_path / "gpt2", files))  # not in this class
    a, b = (tok.encode(text, add_special_tokens=False) for text in ("Hello", " world"))
    assert tok.encode("Hello") == a and tok.encode("Hello", " world") == a + b and tok.count_tokens("Hello") == len(a)
    config["tokenizer_class"] = "LlamaTokenizerFast"
    tok = tuetoken.AutoTokenizer.from_pretrained(write(tmp_path / "llama", files))
    assert tok.encode("Hello") == [1, *a, 2]
    assert tok("Hello", " world", return_token_type_ids=True) == {
        "input_ids": [1, *a, 2, 1, *b, 2], "token_type_ids": [0] * (len(a) + 2) + [1] * (len(b) + 2),
        "attention_mask": [1] * (len(a) + len(b) + 4)}
    assert tok.count_tokens("Hello") == len(a) + 2


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_changing_the_start_and_end_tokens(tmp_path, kind):
    transformers = pytest.importorskip("transformers")
    files = {"tokenizer.json": tokenizer_json(kind), "tokenizer_config.json": {**SPECIAL, "tokenizer_class": "LlamaTokenizerFast"}}
    folder = write(tmp_path / "model", files)
    # the class that has these flags, and takes the tokenizer.json as it is
    kinds = transformers.LlamaTokenizerFast if transformers.__version__ < "5" else transformers.PreTrainedTokenizerFast
    tok, reference = tuetoken.AutoTokenizer.from_pretrained(folder), kinds.from_pretrained(folder)
    assert (tok.add_bos_token, tok.add_eos_token) == (True, False)  # so it is in the tokenizer.json
    for bos in (False, True):
        for eos in (True, False):
            for t in (tok, reference):
                t.add_bos_token, t.add_eos_token = bos, eos
            assert (tok.add_bos_token, tok.add_eos_token) == (bos, eos)
            for t in (tok, pickle.loads(pickle.dumps(tok))):
                assert t.encode("Hello world") == reference.encode("Hello world")
                assert t("Hello", " world").input_ids == reference("Hello", " world").input_ids
                assert t(["a", "Hello"] * 9, max_length=3, truncation=True).input_ids == reference(["a", "Hello"] * 9, max_length=3, truncation=True).input_ids
                assert t.count_tokens("Hello world") == len(reference.encode("Hello world"))
    del files["tokenizer_config.json"]["bos_token"]
    tok = tuetoken.AutoTokenizer.from_pretrained(write(tmp_path / "none", files))
    with pytest.raises(ValueError, match="other special tokens"):
        tok.add_eos_token = True


@pytest.mark.parametrize("name, kind, side", [
    ("LlamaTokenizer", "llama", "left"), ("LlamaTokenizerFast", "llama", "left"), ("GemmaTokenizer", "llama", "left"),
    ("CohereTokenizerFast", "gpt2", "left"), ("LlamaTokenizerFast", "gpt2", "right"),
    ("PreTrainedTokenizerFast", "llama", "right"), ("GPT2Tokenizer", "gpt2", "right"), (None, "llama", "right")])
def test_side_of_padding(tmp_path, name, kind, side):
    files = {"tokenizer.json": tokenizer_json(kind), "tokenizer_config.json": {**SPECIAL, "tokenizer_class": name}}
    assert tuetoken.AutoTokenizer.from_pretrained(write(tmp_path / "a", files)).padding_side == side
    for said in ("left", "right"):
        files["tokenizer_config.json"]["padding_side"] = said
        assert tuetoken.AutoTokenizer.from_pretrained(write(tmp_path / "b", files)).padding_side == said


def test_what_cannot_be_loaded(tmp_path):
    load = tuetoken.AutoTokenizer.from_pretrained
    with pytest.raises(FileNotFoundError, match="no tokenizer.json, tekken.json"):
        load(write(tmp_path / "empty", {}))
    with pytest.raises(ValueError, match="from_tiktoken_model"):
        load(write(tmp_path / "ranks", {"tiktoken.model": "IQ== 0\n"}))
    with pytest.raises(ValueError):  # not without the special tokens that it should have
        load(write(tmp_path / "broken", {"tokenizer.json": tokenizer_json("gpt2"), "tokenizer_config.json": "{"}))
    alone = json.loads(tokenizer_json("gpt2"))
    alone["added_tokens"][0]["single_word"] = True
    with pytest.raises(ValueError, match="single_word=True, such as '<unk>'"):
        load(write(tmp_path / "alone", {"tokenizer.json": alone}))
    words = {"version": "1.0", "added_tokens": [], "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}}
    with pytest.raises(ValueError):
        load(write(tmp_path / "words", {"tokenizer.json": words}))
