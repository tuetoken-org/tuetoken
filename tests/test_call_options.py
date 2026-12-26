"""Every combination of `padding`, `truncation`, `max_length` and so on: the tokenizers of
transformers, the same ones after `tuetoken.patch_transformers()`, and
`tuetoken.AutoTokenizer` have to give the same answers.

Run:  python tests/test_call_options.py   (or pytest); needs transformers and network
"""
import itertools
import logging
import sys
import warnings

import tuetoken

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct")
LIMIT = 30  # `model_max_length`, so that the model's own limit cuts something
LONG = "one two three four fünf шесть 七八 " * 12
TEXTS = (
    ("Hello world, how are you?",),
    (LONG,),
    (["Hello world", "a", "one two three four five six"],),
    ([LONG, "x"],),
    # two texts per row: which one is longer decides what is cut
    ("Hello world, how are", "you today my friend?"),
    (LONG, "x y z"),
    ("x y z", LONG),
    (LONG, LONG[:300]),
    (LONG[:300], LONG),
    (["a b c d e f g h i", "x"], ["q r s t u v w", "y z"]),
)
OPTIONS = {
    "padding": (None, False, True, "max_length", "do_not_pad"),
    "truncation": (None, False, True, "longest_first", "do_not_truncate", "only_first", "only_second"),
    "max_length": (None, 1, 5, 40),
    "add_special_tokens": (None, False),
    "return_tensors": (None, "np"),
}
MORE = (
    {"return_token_type_ids": True},
    {"return_attention_mask": False},
    {"padding_side": "left"},
    {"pad_to_multiple_of": 8},
    {"pad_to_multiple_of": 5, "padding_side": "left"},
)


def calls():
    for texts, *values in itertools.product(TEXTS, *OPTIONS.values()):
        yield texts, {k: v for k, v in zip(OPTIONS, values) if v is not None}
    for texts, more, pad, cut, most, kind in itertools.product(
            TEXTS, MORE, (False, True, "max_length"), (False, True, "only_first"), (None, 5, 40), (None, "np")):
        yield texts, dict(more, padding=pad, truncation=cut, max_length=most, return_tensors=kind)


def plain(value):
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def answer(tok, texts, options):
    try:
        out = tok(*texts, **options)
    except Exception:
        return "an error"
    return {k: (plain(v), str(getattr(v, "dtype", "list"))) for k, v in out.items()}


def load(cls, model, side, pad_token=None):
    tok = cls.from_pretrained(model)
    tok.model_max_length = LIMIT
    tok.truncation_side = side
    if pad_token is not None:
        tok.pad_token = pad_token
    return tok


def test_same_answers_as_transformers():
    if AutoTokenizer is None:
        print("transformers is not installed: skipped")
        return
    logging.getLogger("transformers").setLevel(logging.ERROR)
    warnings.simplefilter("ignore")
    everything = list(calls())
    for model, side in itertools.product(MODELS, ("left", "right")):
        own = load(tuetoken.AutoTokenizer, model, side)
        assert not tuetoken.is_transformers_patched()
        stock = load(AutoTokenizer, model, side)
        want = [answer(stock, *c) for c in everything]
        # tuetoken.AutoTokenizer always has a padding token
        padded = load(AutoTokenizer, model, side, own.pad_token)
        want_own = want if stock.pad_token == own.pad_token else [answer(padded, *c) for c in everything]
        tuetoken.patch_transformers()
        try:
            patched = load(AutoTokenizer, model, side)
            assert patched._tue_auto is not None, f"{model}: not accelerated"
            got = [answer(patched, *c) for c in everything]
        finally:
            tuetoken.unpatch_transformers()
        for c, w, g in zip(everything, want, got):
            assert w == g, (model, side, c, "transformers", w, "patched", g)
        compared, specials = 0, len(own.encode("", ""))
        for c, w in zip(everything, want_own):
            if w == "an error" or w["input_ids"][1] == "object":
                continue  # rows of different lengths: transformers makes an array of arrays or fails
            if len(c[0]) == 2 and (c[1].get("max_length") or LIMIT) < specials:
                continue  # not even the special tokens fit: transformers does not cut at all then
            g = answer(own, *c)
            assert w == g, (model, side, c, "transformers", w, "tuetoken", g)
            compared += 1
        print(f"{model}, cut at the {side}: {len(everything)} calls the same when patched, {compared} in AutoTokenizer")


def test_encode_takes_the_same_options():
    tok = tuetoken.AutoTokenizer.from_pretrained(MODELS[1])
    ids = tok.encode(LONG)
    assert tok.encode(LONG, truncation=True, max_length=7) == tok.encode(LONG, max_length=7) == ids[:7]
    assert tok.encode("a", padding="max_length", max_length=4) == tok.encode("a") + [tok.pad_token_id] * 3
    assert tok.encode(LONG, return_tensors="np").tolist() == [ids]
    assert tok.encode("a", LONG) == tok.encode("a") + ids


def test_unknown_options():
    tok = tuetoken.AutoTokenizer.from_pretrained(MODELS[1])
    for wrong in ({"padding": "longer"}, {"truncation": "yes"}, {"return_tensors": "tf"}, {"max_length": -1},
                  {"split_special_tokens": True}, {"is_split_into_words": True}):
        try:
            tok("a", **wrong)
        except ValueError as e:
            assert next(iter(wrong)) in str(e)
        else:
            raise AssertionError(f"{wrong} was accepted")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        tok("a", return_offsets_mapping=False, verbose=True, stride=0)
        assert not seen
        tok("a", return_offsets_mapping=True)
        assert len(seen) == 1 and "return_offsets_mapping" in str(seen[0].message)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    sys.exit(0)
