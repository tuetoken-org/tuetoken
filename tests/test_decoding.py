"""Decoding as in transformers: every step of a stream, texts that end inside a character, any
other ids, and the special tokens that decoding leaves out.

    pytest tests/test_decoding.py -s                 # downloads the tokenizers of a few models
"""
import copy
import logging
import random

import pytest

transformers = pytest.importorskip("transformers")
import tokenizers
from transformers import AutoTokenizer as HF

import tuetoken

logging.getLogger("transformers").setLevel(logging.ERROR)
# byte-level vocabularies, and SentencePiece ones with byte tokens like <0xE4>
MODELS = [
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "unsloth/gemma-2-2b-it",
]
TEXTS = [
    "Hello world, 1988 年 and 😀😀 👩‍👩‍👧‍👦 more",
    "先日キャブを換え、トンネルは脱しました・・・（笑）\n結局",
    "Größe, naïve café – „Zitat“ … “curly”",
    "Привет, как дела? 你好，世界。",
    " a \n\n  b\t\t c",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 \ufffd \ufffd\ufffd x \ufffd",
]


def sequences(hf, gaps, others):
    """Ids of texts; of parts of them; of texts with tokens missing; and random ones."""
    rng = random.Random(7)
    n = len(hf)
    parts = [i for i in range(min(n, 200_000)) if "\ufffd" in hf.decode([i])]
    special = hf.all_special_ids or [0]
    for text in TEXTS:
        ids = hf.encode(text, add_special_tokens=False)
        yield from (ids[:k] for k in range(1, len(ids) + 1))
        yield from (ids[k:] for k in range(1, len(ids)))
        for _ in range(gaps):
            yield [i for i in ids if rng.random() > 0.2]
    for _ in range(others):
        yield [rng.choice(rng.choice((parts, range(n), special))) for _ in range(rng.randrange(1, 30))]


def steps(stream, backend, ids):
    """What each step returns, up to the first error."""
    out = []
    for i in ids:
        try:
            out.append(stream.step(backend, i))
        except Exception:
            break
    return out


@pytest.mark.parametrize("model", MODELS)
def test_stream(model):
    """`tokenizers.decoders.DecodeStream` after `patch_transformers()` returns the same at every step."""
    hf = HF.from_pretrained(model)
    stock = tokenizers.decoders.DecodeStream
    cases = [(ids, skip) for ids in sequences(hf, 20, 400) for skip in (False, True)]
    want = [steps(stock(skip_special_tokens=skip), hf._tokenizer, ids) for ids, skip in cases]
    # some tokens first, as a server does with the end of the prompt
    seeded = [(ids[:4], ids[4:], skip) for ids, skip in cases if len(ids) > 4][::3]
    want_seeded = [steps(stock(first, skip), hf._tokenizer, rest) for first, rest, skip in seeded]
    tuetoken.patch_transformers()
    try:
        patched = HF.from_pretrained(model)
        backend, ours = patched._tokenizer, tokenizers.decoders.DecodeStream
        assert ours is not stock
        for (ids, skip), w in zip(cases, want):
            assert steps(ours(skip_special_tokens=skip), backend, ids)[: len(w)] == w, (ids, skip)
        for (first, rest, skip), w in zip(seeded, want_seeded):
            assert steps(ours(first, skip), backend, rest)[: len(w)] == w, (first, rest, skip)
        # a copy goes on from the same place
        ids = hf.encode(TEXTS[0], add_special_tokens=False)
        for k in range(len(ids)):
            one = ours()
            steps(one, backend, ids[:k])
            two = copy.deepcopy(one)
            assert steps(one, backend, ids[k:]) == steps(two, backend, ids[k:])
    finally:
        tuetoken.unpatch_transformers()
    print(f"{model}: {sum(map(len, want)) + sum(map(len, want_seeded))} steps the same")


@pytest.mark.parametrize("model", MODELS)
def test_decode(model):
    hf, tok = HF.from_pretrained(model), tuetoken.AutoTokenizer.from_pretrained(model)
    rows = [ids for ids in sequences(hf, 40, 1500) if ids]
    for skip in (False, True):
        # (versions before 5.2 take out spaces if the tokenizer's config says so)
        want = [hf.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False) for ids in rows]
        assert [tok.decode(ids, skip_special_tokens=skip) for ids in rows] == want
        assert tok.batch_decode(rows, skip_special_tokens=skip) == want
        # the pieces of our own stream make up the same text if it is valid
        for ids, w in zip(rows, want):
            stream = tok.decode_stream(skip)
            pieces = "".join(map(stream.step, ids)) + stream.flush()
            assert pieces == w or "\ufffd" in w, (ids, skip)
    print(f"{model}: {len(rows)} rows the same")


@pytest.mark.skipif(int(transformers.__version__.split(".")[0]) < 5, reason="other names before transformers 5")
def test_names_of_special_tokens():
    """The files of older models do not name their special tokens."""
    names = ["bos_token", "eos_token", "unk_token", "sep_token", "cls_token", "mask_token"]
    for model in ["openai-community/gpt2", "FacebookAI/roberta-base", "facebook/bart-base",
                  "EleutherAI/pythia-70m", "unsloth/gemma-2-2b-it", "Qwen/Qwen2.5-0.5B-Instruct"]:
        hf, tok = HF.from_pretrained(model), tuetoken.AutoTokenizer.from_pretrained(model)
        assert [getattr(tok, n) for n in names] == [getattr(hf, n) for n in names], model
        # ours always has a token to pad with
        assert tok.pad_token == (hf.pad_token or tok.eos_token), model
        ids = sorted(set(hf.added_tokens_decoder) | set(hf.all_special_ids))
        for t in (tok, copy.deepcopy(tok)):
            assert [t.decode([i], skip_special_tokens=True) for i in ids] == \
                [hf.decode([i], skip_special_tokens=True) for i in ids], model
