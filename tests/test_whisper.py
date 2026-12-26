"""Whisper: prompts, languages, timestamps, offsets and normalized texts, compared with the tokenizer
of transformers. Both `tuetoken.AutoTokenizer` and `patch_transformers()` have to give the same.

    pytest tests/test_whisper.py          # without network; needs transformers

The tokenizer is a small one, trained here, in the files of a real Whisper repo.
"""
import itertools
import json
import random

import pytest

np = pytest.importorskip("numpy")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

import tuetoken  # noqa: E402
from tokenizers import AddedToken, decoders, models, pre_tokenizers, trainers  # noqa: E402
from tuetoken import _whisper  # noqa: E402

Whisper = getattr(transformers, "WhisperTokenizerFast", None) or transformers.WhisperTokenizer
END = "<|endoftext|>"
SPECIAL = [END, "<|startoftranscript|>", *(f"<|{code}|>" for code in _whisper.LANGUAGES), "<|translate|>", "<|transcribe|>",
           "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]
TEXTS = ["Hello world, it's 12 o'clock.", " Ça va bien ? Oui !", "你好，世界。 Привет, как дела", " 😀 a  b",
         "Mr. Smith's colour TV cost twenty-five dollars [music] (laughs), don't you know"]


@pytest.fixture(autouse=True)
def _unpatched():
    tuetoken.unpatch_transformers()
    yield
    tuetoken.unpatch_transformers()


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("whisper-small")
    tok = tokenizers.Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok.train_from_iterator(TEXTS * 5, trainers.BpeTrainer(vocab_size=330, initial_alphabet=alphabet, show_progress=False))
    tok.model.save(str(folder))  # vocab.json and merges.txt
    tok.add_special_tokens(SPECIAL)
    tok.add_tokens([AddedToken(f"<|{i * 0.02:.2f}|>", normalized=False) for i in range(1501)])
    tok.save(str(folder / "tokenizer.json"))
    names = ("content", "lstrip", "normalized", "rstrip", "single_word", "special")
    added = {str(i): {n: getattr(t, n) for n in names} for i, t in tok.get_added_tokens_decoder().items()}
    config = {"tokenizer_class": "WhisperTokenizer", "added_tokens_decoder": added, "model_max_length": 448,
              "additional_special_tokens": SPECIAL,
              "clean_up_tokenization_spaces": False, **dict.fromkeys(("bos_token", "eos_token", "unk_token", "pad_token"), END)}
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    (folder / "config.json").write_text(json.dumps({"model_type": "whisper"}))
    (folder / "normalizer.json").write_text(json.dumps({"colour": "color"}))
    return str(folder)


def plain(value):
    if hasattr(value, "items"):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def answer(ask, tok):
    try:
        return plain(ask(tok))
    except Exception as e:
        return type(e).__name__


def sequences(tok):
    """Ids as a model makes them: with prompts, timestamps in all places, and cut characters."""
    start, begin = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|0.00|>"])
    before, texts = tok.convert_tokens_to_ids("<|startofprev|>"), [tok(t, add_special_tokens=False)["input_ids"] for t in TEXTS]
    out = [tok(t)["input_ids"] for t in TEXTS] + texts + [[], [begin], [begin + 7, begin + 3]]
    for ids in texts:
        cuts = [ids[:i] + [begin + 50, begin + 60] + ids[i:] for i in range(1, len(ids))]
        out += [[start, begin, *c, begin + 1500, tok.eos_token_id] for c in cuts]
        out += [[begin, *ids, begin + 100], [before, *texts[0], start, *ids], [before, *ids], ids[:-1] + [begin + 9],
                [begin + 1500, begin, begin + 20, *ids, begin + 40, *ids, begin + 90]]
    rng = random.Random(1)
    return out + [[rng.randrange(len(tok)) for _ in range(rng.randrange(1, 30))] for _ in range(60)]


OPTIONS = {
    "skip_special_tokens": (None, True),
    "decode_with_timestamps": (None, True),
    "output_offsets": (None, True),
    "normalize": (None, True),
    "basic_normalize": (None, True),
    "time_precision": (None, 0.04),
    "remove_diacritics": (None, True),
}


def test_decode(repo):
    stock = Whisper.from_pretrained(repo)
    rows, questions = sequences(stock), []
    for k, plan in enumerate(itertools.product(*OPTIONS.values())):
        options = {name: value for name, value in zip(OPTIONS, plan) if value is not None}
        questions += [(ids, options) for ids in (rows if len(options) < 2 else rows[k % 5 :: 5])]
    questions += [(np.array(ids, np.int64), options) for ids, options in questions[:300]]

    def answers(tok):
        return [answer(lambda tok: tok.decode(ids, **options), tok) for ids, options in questions]

    want, own = answers(stock), tuetoken.AutoTokenizer.from_pretrained(repo)
    assert not any(isinstance(w, str) and w.endswith("Error") for w in want)
    tuetoken.patch_transformers()
    patched = Whisper.from_pretrained(repo)
    assert patched._tue_auto is not None
    for tok in (own, patched):
        for question, w, got in zip(questions, want, answers(tok)):
            assert got == w, (type(tok).__module__, question)


def test_batch_decode(repo):
    stock, own = Whisper.from_pretrained(repo), tuetoken.AutoTokenizer.from_pretrained(repo)
    rows, before = sequences(stock), stock.convert_tokens_to_ids("<|startofprev|>")
    no_prompts = [r for r in rows if r[:1] != [before]]
    square = [r[:5] for r in rows if len(r) >= 5]  # with prompts, too
    batches = [rows, no_prompts, np.array(square), np.array([r for r in square if r[0] != before]), [np.array(r) for r in rows], []]
    plans = [{}, {"skip_special_tokens": True}, {"decode_with_timestamps": True},
             {"skip_special_tokens": True, "decode_with_timestamps": True}]
    questions = [lambda tok, b=b, o=o: tok.batch_decode(b, **o) for b in batches for o in plans]
    want = [answer(q, stock) for q in questions]
    for k, options in enumerate(plans):  # ours takes the prompts out of a batch as well
        assert own.batch_decode(rows, **options) == [stock.decode(r, **options) for r in rows], options
    tuetoken.patch_transformers()
    patched = Whisper.from_pretrained(repo)
    for w, ask in zip(want, questions):
        if not (isinstance(w, str) and w.endswith("Error")):  # (5.0 has no timestamps in batches)
            assert answer(ask, patched) == w
    assert sum(isinstance(w, list) for w in want) > len(want) // 2


def test_prompts_and_prefixes(repo):
    stock, own = Whisper.from_pretrained(repo), tuetoken.AutoTokenizer.from_pretrained(repo)
    tuetoken.patch_transformers()
    patched = Whisper.from_pretrained(repo)
    questions = [lambda tok: tok.get_prompt_ids("Kubernetes, gRPC"), lambda tok: tok.prefix_tokens]
    questions += [lambda tok, t=t: tok(t)["input_ids"] for t in TEXTS] + [lambda tok: tok(TEXTS, padding=True)["input_ids"]]
    questions += [lambda tok, t=t: tok(t, truncation=True, max_length=9)["input_ids"] for t in TEXTS]
    settings = list(itertools.product((None, "en", "german", "ZH", "castilian"), (None, "transcribe", "translate"), (False, True)))
    random.Random(3).shuffle(settings)
    for language, task, stamps in settings:
        for tok in (stock, own, patched):
            tok.set_prefix_tokens(language=language, task=task, predict_timestamps=stamps)
        assert patched._tue_auto is not None
        for ask in questions + [lambda tok: tok.get_decoder_prompt_ids(language=language, task=task)]:
            tuetoken.unpatch_transformers()
            want = answer(ask, stock)
            tuetoken.patch_transformers()
            assert answer(ask, own) == answer(ask, patched) == want, (language, task, stamps)
    for wrong in ({"language": "xx"}, {"language": "klingon"}, {"task": "sing"}):
        for tok in (own, Whisper.from_pretrained(repo)):
            with pytest.raises(ValueError, match="Unsupported"):
                tok.set_prefix_tokens(**wrong)


def test_streams_keep_timestamps(repo):
    """Servers find the segments of a transcription by the timestamps in the stream."""
    stock = Whisper.from_pretrained(repo)

    def run(tok):
        out = []
        for ids, skip in itertools.product(sequences(tok)[:40], (False, True)):
            stream = decoders.DecodeStream(skip_special_tokens=skip)
            out.append([stream.step(tok._tokenizer, i) for i in ids])
        return out

    want = run(stock)
    tuetoken.patch_transformers()
    assert run(Whisper.from_pretrained(repo)) == want


def test_basic_normalizer():
    ref = pytest.importorskip("transformers.models.whisper.english_normalizer").BasicTextNormalizer
    rng = random.Random(4)
    blocks = [range(32, 127), range(0xA0, 0x250), range(0x300, 0x370), range(0x370, 0x600), range(0x900, 0xE80),
              range(0x1E00, 0x2C00), range(0x3000, 0x3400), range(0xF900, 0x10000), range(0x1D400, 0x1D500), range(0x1F300, 0x1F700)]
    texts = TEXTS + ["", " ", "ŒØÆß Đð Þþ Łł", "a [b] <c> (d) e", "[unfinished (x"]
    texts += ["".join(rng.choice("[]()<> \t\n'.,$%09aA") if rng.random() < 0.4 else chr(rng.choice(rng.choice(blocks)))
                      for _ in range(rng.randrange(40))) for _ in range(3000)]
    for remove in (False, True):
        stock = ref(remove_diacritics=remove)
        for text in texts:
            assert _whisper.basic_normalize(text, remove) == stock(text), ascii(text)


def test_english_normalizer(repo, tmp_path):
    own = tuetoken.AutoTokenizer.from_pretrained(repo)
    assert own.normalize(TEXTS[4]) == "mister smith is color tv cost $25 do not you know"
    assert own.basic_normalize("Ça va [music] BIEN?") == "ça va bien "
    with pytest.raises(ValueError, match="normalizer.json"):
        _whisper.english_normalize("a", None)
