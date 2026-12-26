"""`patch_transformers()` may change the speed of a tokenizer and nothing else. Every test asks the
same questions with and without it: results, warnings and errors have to be equal.

    pytest tests/test_patch_transformers.py          # without network; needs transformers

The tokenizers are small ones, see `_small.py`. `test_patch_and_vllm.py` does this with real models.
"""
import copy
import gc
import itertools
import json
import logging
import pickle
import random
import threading
import warnings
import weakref

import pytest

np = pytest.importorskip("numpy")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

import tuetoken  # noqa: E402
from _small import KINDS, MESSAGES, SPECIAL, TEMPLATE, TEXTS, WORDS, tokenizer_json  # noqa: E402
from tokenizers import AddedToken, decoders, models, normalizers, pre_tokenizers, processors  # noqa: E402
from tuetoken import _patch  # noqa: E402

Fast = getattr(transformers, "TokenizersBackend", None) or transformers.PreTrainedTokenizerFast
V5 = int(transformers.__version__.split(".")[0]) >= 5


def make(kind="gpt2", cls=Fast, **options):
    options = dict(SPECIAL, chat_template=TEMPLATE, model_max_length=30, **options)
    return cls(tokenizer_object=tokenizers.Tokenizer.from_str(tokenizer_json(kind)), **options)


@pytest.fixture(autouse=True)
def _unpatched():
    tuetoken.unpatch_transformers()
    yield
    tuetoken.unpatch_transformers()


# ---- asking the same question twice -----------------------------------------------------------


class Messages(logging.Handler):
    """What transformers logs."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.seen = []

    def emit(self, record):
        self.seen.append(record.getMessage())


def plain(value):
    if hasattr(value, "items"):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return (repr(value.tolist()), str(value.dtype)) if hasattr(value, "tolist") else value


def answers(tok, questions):
    """The results of all questions, with their warnings, or their errors."""
    log, logger, out = Messages(), logging.getLogger("transformers"), []
    forget = getattr(getattr(logger, "warning_once", None), "cache_clear", lambda: None)
    logger.addHandler(log)
    try:
        for name, ask in questions:
            log.seen.clear()
            forget()  # some messages come only once in a process
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                try:
                    result = plain(ask(tok))
                except Exception as e:
                    result = f"{type(e).__name__}: {e}"
            out.append((name, result, list(log.seen), sorted({str(w.message) for w in seen})))
    finally:
        logger.removeHandler(log)
    return out


def results(tok, questions):
    """The same without the warnings: some of them come only once for a tokenizer."""
    return [a[:2] for a in answers(tok, questions)]


def compare(load, questions, change=None, accelerated=True):
    """`load()` a tokenizer, `change(it)`, ask: the same without and with the patch."""
    def run():
        tok = load()
        if change is not None:
            tok("used before the change")
            change(tok)
        return tok, answers(tok, questions)

    _, want = run()
    tuetoken.patch_transformers()
    try:
        tok, got = run()
        if accelerated is not None:
            assert (tok._tue_auto is not None) is accelerated
    finally:
        tuetoken.unpatch_transformers()
    for w, g in zip(want, got):
        assert g == w, f"\n{w[0]}\n  transformers: {w[1:]}\n  patched:      {g[1:]}"
    return want


def ask(method, *args, **options):
    shown = ", ".join([repr(a)[:60] for a in args] + [f"{k}={v!r}" for k, v in options.items()])
    return f"{method}({shown})", lambda tok: getattr(tok, method)(*args, **options)


def ids_of(kind, text):
    return tokenizers.Tokenizer.from_str(tokenizer_json(kind)).encode(text).ids


def usual(kind):
    """A few questions of every kind."""
    out = []
    for text in TEXTS:
        ids = ids_of(kind, text)
        out += [ask("__call__", text), ask("encode", text, add_special_tokens=False), ask("tokenize", text),
                ask("decode", ids), ask("decode", ids, skip_special_tokens=True), ask("decode", ids[1:-1])]
    rows = [ids_of(kind, t) for t in TEXTS[:6]]
    return out + [
        ask("__call__", TEXTS, padding=True, return_tensors="np"),
        ask("__call__", TEXTS, truncation=True, max_length=4),
        ask("__call__", TEXTS[0], TEXTS[3]),
        ask("batch_decode", rows), ask("batch_decode", rows, skip_special_tokens=True),
        ask("apply_chat_template", MESSAGES, tokenize=True),
    ]


@pytest.mark.parametrize("kind", KINDS)
def test_calls(kind):
    questions = usual(kind)
    long = TEXTS[7]
    for text, padding, truncation, most, kind_, verbose in itertools.product(
            ("Hello world", long, ["Hello", "x"], ["Hello", long], ""), (False, True, "max_length", "longest", "foo"),
            (None, True, False, "only_first", "only_second", "foo"), (None, 0, 4, 100, -1), (None, "np"), (True, False)):
        questions.append(ask("__call__", text, padding=padding, truncation=truncation, max_length=most,
                             return_tensors=kind_, verbose=verbose))
        if isinstance(text, str) and verbose:
            questions.append(ask("encode", text, padding=padding, truncation=truncation, max_length=most, return_tensors=kind_))
    for options in (
        {"return_offsets_mapping": True}, {"return_token_type_ids": True}, {"return_attention_mask": False},
        {"return_special_tokens_mask": True}, {"return_length": True}, {"pad_to_multiple_of": 8, "padding": True},
        {"padding_side": "left", "padding": True}, {"padding_side": "up", "padding": "max_length"},
        {"stride": 2, "truncation": True, "max_length": 8, "return_overflowing_tokens": True},
        {"split_special_tokens": True}, {"add_special_tokens": False}, {"text_pair": "x </s>"}, {"text_target": "x"},
        {"is_split_into_words": True},
    ):
        for text in ("Hello</s> world", ["Hello</s>", "world"]):
            questions.append(ask("__call__", text, **options))
    for text in (None, 5, b"abc", ["a", None], [], [[]], [("a", "b")], [["a", "b"]], "\ud800", ["a", "\udfff"], "a\0b"):
        questions += [ask("__call__", text), ask("encode", text)]
    want = compare(lambda: make(kind), questions)
    assert sum(isinstance(w[1], str) for w in want) > 100 and sum(bool(w[2] or w[3]) for w in want) > 5

    def no_padding_token():
        tok = make(kind)
        tok.pad_token = None
        return tok

    compare(no_padding_token, questions[-400:])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cleans", (None, False, True))
def test_decode(kind, cleans):
    ids, more = ids_of(kind, TEXTS[3]), ids_of(kind, TEXTS[4])
    of_bytes = [i for i, t in enumerate(json.loads(tokenizer_json(kind))["model"]["vocab"]) if len(t) == 1 or t[:3] == "<0x"]
    broken = [random.Random(i).choices(of_bytes, k=9) for i in range(20)]
    inputs = [
        ids, tuple(ids), np.array(ids), np.array(ids, np.uint16), [ids, more], (ids, more), [np.array(ids), np.array(more)],
        np.array([ids, ids]), [[]], [], [[], ids], np.zeros((2, 0), int), np.array(5), 5, [np.int64(5)], {"input_ids": ids},
        {"input_ids": [ids, more]}, [-1], [2**31], [2**32 + 5], [10**6, 5], [1.5], ["5"], [None], [5, None], [[5], 6], "5", None,
        np.array([1.0]), np.arange(20)[::3], [True, False], *broken, broken,
    ]
    questions = []
    for x, skip, clean in itertools.product(inputs, (False, True), (None, False, True)):
        options = {"skip_special_tokens": skip, "clean_up_tokenization_spaces": clean}
        questions += [ask("decode", x, **options), ask("batch_decode", x, **options)]
        if clean is None:
            questions += [ask("decode", x, skip), ask("batch_decode", x, skip)]
    questions += [ask("decode", ids, True, True), ask("decode", ids, foo=1), ask("convert_ids_to_tokens", ids)]
    options = {} if cleans is None else {"clean_up_tokenization_spaces": cleans}
    compare(lambda: make(kind, **options), questions)
    if V5:  # newer versions need this too
        options["clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"] = True
        compare(lambda: make(kind, **options), questions)


# ---- changes to a tokenizer that is in use ----------------------------------------------------


def set_(path, value):
    """Set an attribute, or one of a part of the tokenizer: "_tokenizer.model.dropout"."""
    *parts, name = path.split(".")

    def change(tok):
        for part in parts:
            tok = getattr(tok, part)
        setattr(tok, name, value() if callable(value) else value)
    return change


def other_model(tok):
    state = json.loads(tok._tokenizer.to_str())["model"]
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in state["merges"]]
    same = {k: state[k] for k in ("unk_token", "fuse_unk", "byte_fallback") if state.get(k)}
    tok._tokenizer.model = models.BPE(state["vocab"], merges[: len(merges) // 2], **same)


CHANGES = {
    "add_tokens": (lambda tok: tok.add_tokens(["quick brown", "ello"]), None),
    "add_special_tokens": (lambda tok: tok.add_special_tokens({"additional_special_tokens": ["quick"]}), None),
    "token that has to stand alone": (lambda tok: tok.add_tokens([AddedToken("ello", single_word=True)]), False),
    "token with spaces": (lambda tok: tok.add_tokens([AddedToken("quick", lstrip=True, rstrip=True)]), None),
    "tokenizer: add_tokens": (lambda tok: tok._tokenizer.add_tokens(["ello"]), None),
    "post-processor": (set_("_tokenizer.post_processor", lambda: processors.TemplateProcessing(
        single="$A </s>", pair="$A $B", special_tokens=[("</s>", 2)])), True),
    "no post-processor": (set_("_tokenizer.post_processor", None), True),
    "normalizer": (set_("_tokenizer.normalizer", normalizers.Lowercase), None),
    "pre-tokenizer": (set_("_tokenizer.pre_tokenizer", lambda: pre_tokenizers.ByteLevel(add_prefix_space=True)), None),
    "decoder": (set_("_tokenizer.decoder", decoders.Fuse), None),
    "dropout": (set_("_tokenizer.model.dropout", 1.0), False),
    "model": (other_model, True),
    "eos_token": (set_("eos_token", "quick"), None),
    "pad_token": (set_("pad_token", "</s>"), True),
    "no pad_token": (set_("pad_token", None), True),
    "padding_side": (set_("padding_side", "left"), True),
    "truncation_side": (set_("truncation_side", "left"), True),
    "model_max_length": (set_("model_max_length", 3), True),
    "split_special_tokens": (set_("split_special_tokens", True), True),
    "clean_up_tokenization_spaces": (set_("clean_up_tokenization_spaces", True), True),
    "model_input_names": (set_("model_input_names", ["input_ids"]), True),
    "chat_template": (set_("chat_template", "{{ messages[0]['content'] }}"), True),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", CHANGES)
def test_changes_are_noticed(kind, name):
    change, accelerated = CHANGES[name]
    compare(lambda: make(kind), usual(kind), change, accelerated)


@pytest.mark.parametrize("kind", KINDS)
def test_flags_of_added_tokens(kind):
    # (the last two change if they are normalized: the first one has no "<x>" any more)
    texts = ["a<x> b", "a <x>b", "<x>", "\n<x>y", "<x><x>", " <x> ", "a<x>.", "<x>\u0338", "e\u0301 <x>"]
    questions = [ask(m, t) for t in texts for m in ("__call__", "encode", "tokenize")]
    for flags in itertools.product((False, True), repeat=5):
        names = ("normalized", "single_word", "lstrip", "rstrip", "special")
        token = AddedToken("<x>", **dict(zip(names, flags)))
        compare(lambda: make(kind), questions, lambda tok: tok.add_tokens([token], special_tokens=flags[-1]),
                accelerated=False if flags[1] else None)  # (we have no tokens that must stand alone)


@pytest.mark.parametrize("kind", KINDS)
def test_added_words(kind):
    """`add_tokens("word")` makes tokens that are looked for in the normalized text."""
    split = "мои\u0306"  # the same word as "мой", with an accent of its own
    texts = ["это мой мир", f"это {split} мир", f"{split} мой", "мой\u0301", "cafe\u0301", "Hello"]
    questions = [ask(m, t) for t in texts for m in ("__call__", "encode", "tokenize")]
    questions += [ask("__call__", texts), ask("encode", texts[0], texts[1]), ask("batch_decode", [[300], [1, 301]])]
    # "llama" puts a "▁" before each part of a text, and not before those after such a word
    compare(lambda: make(kind), questions, lambda tok: tok.add_tokens(["мой", "Hel"]), accelerated=kind != "llama")
    compare(lambda: make(kind), questions, lambda tok: tok.add_tokens([split]), accelerated=kind == "gpt2")
    # `tokenizers` takes the letters of this one for bytes, and decodes them as such
    compare(lambda: make(kind), questions + [ask("decode", [len(make(kind))])], lambda tok: tok.add_tokens(["größer"]),
            accelerated=False)


def test_back_again():
    tuetoken.patch_transformers()
    tok = make()
    ids, core = tok("Hello world").input_ids, tok._tue_auto._core
    tok._tokenizer.model.dropout = 0.5
    assert tok._tue_auto is None  # random results
    tok._tokenizer.model.dropout = None
    assert tok("Hello world").input_ids == ids
    assert tuetoken.attach_tuetoken(tok) and tok._tue_auto._core is not None
    other = make()
    assert other._tue_auto._core is core or other._tue_auto._core is tok._tue_auto._core  # the same content, one core
    other.add_tokens(["zz"])
    assert tok("Hello world").input_ids == ids and tok._tue_auto is not None


# ---- what a result can do -----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_methods_of_a_result(kind):
    text = "Hello world, привет"

    def of(name, *args, batch=False, **options):
        def ask_(tok):
            result = tok([text, "x"] if batch else text, **options)
            value = getattr(result, name)
            return value(*args) if callable(value) else value
        return f"{name}{args} batch={batch} {options}", ask_

    questions = [
        of("tokens"), of("tokens", 1, batch=True), of("word_ids"), of("word_ids", 1, batch=True), of("sequence_ids"),
        of("char_to_token", 7), of("token_to_chars", 1), of("word_to_tokens", 0), of("is_fast"), of("n_sequences"),
        of("keys"), of("tokens", padding="max_length", max_length=9), of("word_ids", truncation=True, max_length=3),
        ("ids", lambda tok: [e.ids for e in tok([text, "x"]).encodings]), ("[0]", lambda tok: tok(text)[0].tokens),
        ("offsets", lambda tok: tok(text)[0].offsets), ("len", lambda tok: len(tok([text, "x"]).encodings)),
        ("copy", lambda tok: copy.deepcopy(tok(text)).tokens()), ("pickle", lambda tok: pickle.loads(pickle.dumps(tok(text)))),
        ("mask", lambda tok: tok.apply_chat_template(MESSAGES, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)),
    ]
    want = compare(lambda: make(kind), questions)
    assert not any(isinstance(w[1], str) and "Error" in w[1] for w in want), want


# ---- copies, pickles, threads -----------------------------------------------------------------


def test_copies_and_pickles():
    want = results(make(), usual("gpt2"))
    tuetoken.patch_transformers()
    tok = make()
    assert results(tok, usual("gpt2")) == want
    for twin in (copy.copy(tok), copy.deepcopy(tok), pickle.loads(pickle.dumps(tok))):
        assert results(twin, usual("gpt2")) == want
        assert twin._tue_auto._core is tok._tue_auto._core  # copies cost no memory
    data = pickle.dumps(tok)
    assert b"tuetoken" not in data  # it can be opened anywhere, and by `unpatch_transformers()`
    tuetoken.unpatch_transformers()
    assert results(pickle.loads(data), usual("gpt2")) == want
    assert b"tuetoken" not in pickle.dumps(tok) and results(tok, usual("gpt2")) == want


def test_nothing_stays_in_memory():
    tuetoken.patch_transformers()
    tok = make()
    tok("Hello world")
    ref = weakref.ref(tok._tue_auto)
    del tok
    gc.collect()
    assert ref() is None and not _patch._LOADED


def test_threads():
    texts = [" ".join(random.Random(i).choices(WORDS, k=i % 40 + 1)) for i in range(60)]

    def ask_all(tok, text):
        ids = tok(text).input_ids
        return ids, tok.encode(text, truncation=True, max_length=5), tok([text, "a"], padding=True)["input_ids"], tok.decode(ids)

    stock = make()
    want = [ask_all(stock, t) for t in texts]
    tuetoken.patch_transformers()
    for _ in range(5):
        tok, other, wrong, stop = make(), make("qwen"), [], threading.Event()  # nobody has used `tok` yet

        def work(k):
            try:
                for i in random.Random(k).choices(range(60), k=60):
                    if ask_all(tok, texts[i]) != want[i]:
                        wrong.append(texts[i])
            except Exception as e:
                wrong.append(repr(e))

        def change():
            n = 0
            while not stop.is_set():
                n += 1
                other.add_tokens([f"<{n}>"])

        workers, changer = [threading.Thread(target=work, args=(k,)) for k in range(8)], threading.Thread(target=change)
        for t in (*workers, changer):
            t.start()
        for t in workers:
            t.join()
        stop.set()
        changer.join()
        assert not wrong and tok._tue_auto is not None


# ---- classes and versions that we do not know ----------------------------------------------------


class Loud(Fast):
    """Has steps of its own in every place where transformers calls them."""

    def _decode(self, *args, **kwargs):
        return super()._decode(*args, **kwargs).upper()


class Backwards(Fast):
    def _encode_plus(self, text, *args, **kwargs):
        return super()._encode_plus(text[::-1] if isinstance(text, str) else text, *args, **kwargs)


class Marked(Fast):
    def __call__(self, text, **kwargs):
        return super().__call__([t + "!" for t in text] if isinstance(text, list) else text + "!", **kwargs)

    def decode(self, *args, **kwargs):
        return "> " + super().decode(*args, **kwargs)


@pytest.mark.parametrize("cls", (Loud, Backwards, Marked))
@pytest.mark.parametrize("kind", KINDS)
def test_classes_with_steps_of_their_own(cls, kind):
    compare(lambda: make(kind, cls), usual(kind))


def test_other_models_stay_as_they_are():
    def word_piece():
        tok = tokenizers.Tokenizer(models.WordPiece({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        return Fast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[UNK]")

    questions = [ask("__call__", "hello world x"), ask("decode", [1, 2]), ask("__call__", ["hello", "world x"], padding=True)]
    compare(word_piece, questions, accelerated=False)


class PanicException(BaseException):
    """What an error in Rust looks like."""


@pytest.mark.parametrize("error", (ValueError, MemoryError, PanicException))
def test_errors_on_our_side(error, monkeypatch):
    def fail(*args, **kwargs):
        raise error("on purpose")

    questions = usual("gpt2")
    want = answers(make(), questions)
    tuetoken.patch_transformers()
    tok = make()
    assert tok._tue_auto is not None
    for name in ("encode", "__call__", "batch_decode"):
        monkeypatch.setattr(tuetoken.AutoTokenizer, name, fail)
    assert answers(tok, questions) == want
    monkeypatch.setattr(_patch, "_TueAutoTokenizer", fail)  # while loading
    tok = make("qwen")
    assert tok._tue_auto is None and answers(tok, questions[:3]) == answers(make("qwen"), questions[:3])


def test_ctrl_c_is_not_an_error(monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    tuetoken.patch_transformers()
    tok = make()
    tok("a")
    monkeypatch.setattr(tuetoken.AutoTokenizer, "__call__", stop)
    with pytest.raises(KeyboardInterrupt):
        tok("a")


def test_unpatch_leaves_nothing_behind():
    def everything():
        classes = [Fast, tokenizers.Tokenizer, decoders]
        for module in (models, normalizers, pre_tokenizers, processors, decoders):
            classes += [c for c in vars(module).values() if isinstance(c, type)]
        whisper = getattr(transformers, "WhisperTokenizerFast", None)
        return [dict(vars(c)) for c in classes + [whisper] * (whisper is not None)]

    before = everything()
    tok = make()
    want = results(tok, usual("gpt2"))
    for _ in range(3):
        assert tuetoken.patch_transformers() and not tuetoken.patch_transformers()
        assert results(tok, usual("gpt2")) == want and tok._tue_auto is not None  # made before the patch
        assert tuetoken.unpatch_transformers() and not tuetoken.unpatch_transformers()
        assert everything() == before
        assert results(tok, usual("gpt2")) == want
        tok.add_tokens(["ello"])  # nobody counts this change: it has to be seen all the same
        want = results(tok, usual("gpt2"))


# ---- streams --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_streams(kind):
    rng, n = random.Random(2), len(make(kind))
    rows = [ids_of(kind, t) for t in TEXTS] + [[rng.randrange(n) for _ in range(rng.randrange(1, 30))] for _ in range(300)]

    def stream(tok, ids, skip):
        """All steps; from an error on, there is nothing to compare."""
        s, out = decoders.DecodeStream(skip_special_tokens=skip), []
        for i in ids:
            try:
                out.append(s.step(tok._tokenizer, i))
            except Exception:
                return out
        return out

    def run(tok):
        return [stream(tok, ids, skip) for ids in rows for skip in (False, True)]

    want = run(make(kind))
    tuetoken.patch_transformers()
    tok = make(kind)
    tok("x")
    got = run(tok)
    assert [g[: len(w)] for w, g in zip(want, got)] == want
    tok._tokenizer.decoder = decoders.Fuse()  # a stream has to notice this as well
    got = run(tok)
    tuetoken.unpatch_transformers()
    tok = make(kind)
    tok._tokenizer.decoder = decoders.Fuse()
    want = run(tok)
    assert [g[: len(w)] for w, g in zip(want, got)] == want
