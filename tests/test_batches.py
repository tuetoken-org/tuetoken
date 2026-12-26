"""Batch calls against single calls: the ids, masks and texts must be the same,
on one thread or several, padded or cut, for short and for very long documents.

Run:  python tests/test_batches.py   (or pytest)
"""
import os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # vendored _tiktoken_json helper

import numpy as np
import tuetoken
from _tiktoken_json import get_cached_tokenizer_path

SAMPLES = [
    "The quick brown fox jumps over the lazy dog, and it's 1,234.56 metres away. ",
    "def f(x: int) -> list[int]:\n    return [x ** 2 for _ in range(10)]  # squares\n",
    "Die Übergrößenträger können schließlich außerhalb übernachten. ",
    "Съешь же ещё этих мягких французских булок, да выпей чаю. ",
    "敏捷的棕色狐狸跳过了懒狗,然后在河边休息了一会儿。",
    "الثعلب البني السريع يقفز فوق الكلب الكسول. ",
    "naïve café 🙂🚀 \t\r\n\n   x\u00a0y ",
]
THREADS = (1, 0, 3)
_tok = None


def tok():
    global _tok
    if _tok is None:
        _tok = tuetoken.Tokenizer(str(get_cached_tokenizer_path("o200k_base")))
    return _tok


def document(rng, chars):
    parts, n = [], 0
    while n < chars:
        s = rng.choice(SAMPLES)
        s = s[rng.randrange(len(s)):] + rng.choice(["", " ", "\n", str(rng.randrange(10**6))])
        parts.append(s)
        n += len(s)
    return "".join(parts)[:chars]


def batches(seed):
    """Batches of very different shapes: a few rows, many short ones, long ones,
    and one with a document that is as long as all others together."""
    rng = random.Random(seed)
    yield [""]
    yield ["", "a", "中", "é", "🙂", " "]
    yield [document(rng, rng.randrange(40)) for _ in range(3000)]
    yield [document(rng, rng.randrange(1, 900)) for _ in range(400)]
    yield [document(rng, rng.choice([5, 700, 9000, 30000])) for _ in range(40)]
    yield [document(rng, 600_000)] + [document(rng, rng.randrange(3000)) for _ in range(300)]


def test_ids_and_texts():
    t = tok()
    for texts in batches(1):
        want = [t.encode_ordinary(x) for x in texts]
        for nt in THREADS:
            assert t.encode_ordinary_batch(texts, nt) == want
            assert t.encode_ordinary_batch(tuple(texts), nt) == want
            assert t.encode_special_batch(texts, nt) == want
            assert t.decode_batch(want, nt) == texts
            out = list(t.encode_ordinary_to_buffer(texts, nt).values())
            flat = next(a for a in out if a.dtype == np.uint32)
            assert flat.tolist() == [i for ids in want for i in ids]


def test_padded_and_cut():
    t, rng = tok(), random.Random(2)
    for texts in batches(3):
        ids = [t.encode_ordinary(x) for x in texts]
        longest = max(map(len, ids))
        for cap in (1, 2, 3, 7, 64, 512, 4000):
            pad_left, cut_left, to_max = (rng.random() < 0.5 for _ in range(3))
            pre, post = rng.choice([([], []), ([11], [22]), ([5, 6], [])])
            if len(pre) + len(post) > cap or cap * len(texts) > 3_000_000:
                continue
            room = cap - len(pre) - len(post)
            rows = [pre + (x[max(0, len(x) - room):] if cut_left else x[:room]) + post for x in ids]
            width = cap if to_max else max(map(len, rows))
            fill = [[9] * (width - len(r)) for r in rows]
            want = [f + r if pad_left else r + f for r, f in zip(rows, fill)]
            ones = [[0] * len(f) + [1] * len(r) if pad_left else [1] * len(r) + [0] * len(f) for r, f in zip(rows, fill)]
            for nt in THREADS:
                got = t.encode_special_padded(texts, pre, post, cap, 9, True, to_max, pad_left, cut_left, nt)
                assert got["input_ids"].dtype == np.int64 and got["input_ids"].shape == (len(texts), width)
                assert got["input_ids"].tolist() == want and got["attention_mask"].tolist() == ones
                assert t.encode_special_post(texts, pre, post, room, cut_left, nt) == rows
                lists, masks = t.encode_special_post_masked(texts, pre, post, room, cut_left, True, nt)
                assert lists == rows and masks == [[1] * len(r) for r in rows]
                got = t.encode_batch(texts, cap, 9, nt)
                assert got["input_ids"].tolist() == [x[:cap] + [9] * (cap - len(x)) for x in ids]
                assert got["attention_mask"].sum(1).tolist() == [min(cap, len(x)) for x in ids]
        if longest * len(texts) < 3_000_000:
            got = t.encode_special_padded(texts, [], [], None, 9, False, False, False, False, 0)
            assert got["input_ids"].tolist() == [x + [9] * (longest - len(x)) for x in ids]


def test_results_are_ordinary_objects():
    t, rng = tok(), random.Random(4)
    texts = [document(rng, rng.choice([30, 2000, 20000])) for _ in range(300)]
    for nt in THREADS:
        for x, ids in zip(texts, t.encode_ordinary_batch(texts, nt)):
            want = t.encode_ordinary(x)
            for l in (ids, want):
                l.append(-1)
                l.extend(range(1000))
                del l[3:50]
                l.insert(0, None)
                l[:] = l[1:]
                l.sort()
                l.pop()
            assert ids == want
        lists = [t.encode_ordinary(x) for x in texts]
        for x, s in zip(texts, t.decode_batch(lists, nt)):
            assert s == x and hash(s) == hash(x) and type(s) is str
            assert s.isascii() == x.isascii() and s.encode() == x.encode()
            assert s + "!" == x + "!" and s[5:-5] == x[5:-5] and {s: 1}[x] == 1
            s += "中"
            assert s == x + "中"


def test_kept_arrays_do_not_change():
    """Memory of freed arrays is used again; that of living ones must not be."""
    t, rng = tok(), random.Random(5)
    texts = [document(rng, rng.randrange(200, 6000)) for _ in range(400)]
    kept = []
    for k in range(60):
        some = rng.sample(texts, rng.choice([50, 200, 400]))
        got = t.encode_special_padded(some, [1], [2], rng.choice([64, 700]), 0, True, False, False, False, k % 3)
        a = next(v for v in t.encode_ordinary_to_buffer(some, k % 3).values() if v.dtype == np.uint32)
        kept += [(v, v.copy()) for v in (*got.values(), a)]
        if k % 4 == 3:
            assert all(np.array_equal(v, c) for v, c in kept)
            kept = [x for x in kept if rng.random() < 0.6]


def test_bad_text_in_a_batch():
    t = tok()
    good = [document(random.Random(6), 5000)] * 40
    calls = (
        lambda b, nt: t.encode_ordinary_batch(b, nt),
        lambda b, nt: t.encode_special_post(b, [], [], 16, False, nt),
        lambda b, nt: t.encode_special_padded(b, [], [], 16, 0, True, False, False, False, nt),
        lambda b, nt: t.encode_batch(b, 16, 0, nt),
    )
    for nt in THREADS:
        for call in calls:
            want = call(good, nt)
            try:
                call(good[:25] + ["x\ud800"] + good, nt)
            except UnicodeEncodeError:
                pass
            else:
                raise AssertionError("a lone surrogate was accepted")
            again = call(good, nt)
            if isinstance(want, dict):
                assert all(np.array_equal(want[k], again[k]) for k in want)
            else:
                assert want == again


# One text of every kind that Python stores differently
STRINGS = [
    "",
    "plain ASCII text, " * 9,
    "Grüße aus München, " * 9,
    "Привет, 你好, שלום, " * 9,
    "with an emoji 😀, " * 9,
    "one “curly” quote in a long English text, " * 300,
    "很长的中文文本。" * 2000,
    "<|endoftext|> and more <|endoftext|>" * 40,
]


def raises(error, call, *args):
    try:
        call(*args)
    except error:
        return True
    return False


def test_one_text_whatever_python_stores_it_in():
    t = tok()

    class Sub(str):
        pass

    for text in STRINGS:
        ids = t.encode_ordinary(text)
        assert ids == t.encode_ordinary_batch([text, "x"])[0] == t.encode_ordinary(Sub(text))
        assert t.decode(ids) == text and t.count_tokens(text) == len(ids)
        assert t.count_special_tokens(text) == len(t.encode_special(text))
        assert "".join(t.chunk_text(text, len(ids) + 1)) == text
        hash(text), text.encode()  # the same object once more
        assert ids == t.encode_ordinary(text)
    for call in (t.encode_ordinary, t.encode_special, t.count_tokens):
        assert raises(UnicodeEncodeError, call, "中\ud800")
        assert raises(TypeError, call, 5)


def test_a_text_is_like_a_list_of_one():
    t, pre, suf = tok(), [1, 2], [3]
    for text in STRINGS:
        for budget in (None, 0, 1, 7, 300):
            for left in (False, True):
                row, ones = t.encode_special_row(text, pre, suf, budget, left, True)
                rows, masks = t.encode_special_post_masked([text, "x"], pre, suf, budget, left, True, 0)
                assert (row, ones) == (rows[0], masks[0]) and ones == [1] * len(row)
                assert t.encode_special_post_masked([text], pre, suf, budget, left, True, 0) == ([row], [ones])
                assert t.encode_special_row(text, pre, suf, budget, left, False) == (row, None)


def test_arrays_decode_like_lists():
    t = tok()
    ids = [i for text in STRINGS for i in t.encode_ordinary(text)]
    for rows, cols in ((1, 9), (3, 50), (40, 500), (90, 300), (4, 0), (0, 4)):
        table = np.resize(np.array(ids, np.int64), (rows, cols))
        want = t.decode_batch(table.tolist(), 1)
        for dtype in (np.int64, np.int32, np.uint32, np.uint64):
            for nt in THREADS:
                assert t.decode_batch(table.astype(dtype), nt) == want
        assert t.decode_batch(np.asfortranarray(table)) == want
        assert t.decode_batch(table[::-1]) == want[::-1]
    for value in (-1, 1 << 40):
        table = np.resize(np.array(ids, np.int64), (64, 512))
        table[60, 500] = value
        assert raises((OverflowError, ValueError), t.decode_batch, table)


def test_lists_of_arrays_decode_like_lists():
    t = tok()
    ids = [t.encode_ordinary(text) for text in STRINGS]
    for rows in (ids[:1], ids, ids * 40, [[]], [[], ids[3], []]):
        want = t.decode_batch(rows, 1)
        assert want == [t.decode(r) for r in rows]
        for dtype in (np.int64, np.int32, np.uint32, np.uint64):
            arrays = [np.array(r, dtype) for r in rows]
            for nt in THREADS:
                assert t.decode_batch(arrays, nt) == want
        # not contiguous; not all of one type; not all arrays
        assert t.decode_batch([np.repeat(np.array(r, np.int64), 2)[::2] for r in rows]) == want
        assert t.decode_batch([np.array(r, (np.int32, np.int64)[k % 2]) for k, r in enumerate(rows)]) == want
        assert t.decode_batch([r if k % 2 else np.array(r, np.int64) for k, r in enumerate(rows)]) == want
    for bad in (np.array([5, -1]), np.array([5, 1 << 40]), np.array([0.5]), np.zeros((2, 2), np.int64)):
        for rows in (1, 3000):
            batch = [np.array(ids[3], np.int64)] * rows + [bad]
            assert raises((OverflowError, ValueError, TypeError), t.decode_batch, batch)


def test_tuples_decode_like_lists():
    t = tok()
    ids = [t.encode_ordinary(text) for text in STRINGS]
    want = t.decode_batch(ids)
    assert [t.decode(tuple(r)) for r in ids] == want
    for nt in THREADS:
        assert t.decode_batch(tuple(ids), nt) == t.decode_batch([tuple(r) for r in ids], nt) == want
        assert t.decode_batch([(tuple, list, np.array)[k % 3](r) for k, r in enumerate(ids) if r], nt) == [x for x in want if x]
    assert raises(OverflowError, t.decode, (5, -1)) and raises(TypeError, t.decode, (5, "a"))
    assert raises(TypeError, t.decode_batch, [(5,), 7])


def test_rows_of_a_few_tokens():
    """Rows of up to ten ids, among them special and unknown ones: each alone,
    all together, as lists, tuples and arrays."""
    rng = random.Random(8)
    t = tok()
    text = [t.decode([i]) for i in range(200_100)]
    assert text[199_999] == "<|endoftext|>" and text[200_018] == "<|endofprompt|>" and text[200_050] == ""
    whole = [i for i in range(199_000) if "\ufffd" not in text[i]]
    rows = [[rng.choice(whole) for _ in range(rng.randrange(11))] for _ in range(20_000)]
    want = ["".join(text[i] for i in r) for r in rows]
    assert [t.decode(r) for r in rows] == want
    for nt in THREADS:
        assert t.decode_batch(rows, nt) == t.decode_batch([tuple(r) for r in rows], nt) == want
    # any ids: also parts of characters
    kinds = (lambda: rng.randrange(200_100), lambda: 199_999, lambda: 200_018, lambda: rng.choice(whole))
    rows = [[rng.choice(kinds)() for _ in range(rng.randrange(11))] for _ in range(4000)]
    for skip in (False, True):
        want = [t.decode(r, skip) for r in rows]
        assert [t.decode(np.array(r, np.int64), skip) for r in rows] == want
        for nt in THREADS:
            assert t.decode_batch(rows, nt, skip) == want
            assert t.decode_batch([np.array(r, np.uint32) for r in rows], nt, skip) == want
    assert want == [t.decode([i for i in r if i not in (199_999, 200_018)]) for r in rows]


def shares(first, second, most):
    """How many tokens of two texts stay, written down as Hugging Face's tokenizers do it."""
    if first + second <= most:
        return first, second
    n1, n2 = sorted((first, second))
    n2 = n1 if n1 > most else max(n1, most - n1)
    if n1 + n2 > most:
        n1 = most // 2
        n2 = n1 + most % 2
    return (n2, n1) if first > second else (n1, n2)


def test_two_texts_per_row():
    t, rng = tok(), random.Random(7)
    firsts = ["", "a", "<|endoftext|>"] + [document(rng, rng.choice([3, 40, 500, 2500])) for _ in range(150)]
    seconds = rng.sample(firsts, len(firsts))
    ids = [[t.encode_special(x) for x in side] for side in (firsts, seconds)]
    parts, kinds = ([1, 2], [3], [4, 5]), [0, 0, 7, 0, 8, 1, 1]
    for budget in (None, 0, 1, 2, 9, 64, 301, 507):
        for left in (False, True):
            rows, types = [], []
            for a, b in zip(*ids):
                if budget is not None:
                    n = shares(len(a), len(b), budget)
                    a, b = (x[len(x) - k:] if left else x[:k] for x, k in zip((a, b), n))
                rows.append([1, 2, *a, 3, *b, 4, 5])
                types.append([0, 0] + [7] * len(a) + [0] + [8] * len(b) + [1, 1])
            ones = [[1] * len(r) for r in rows]
            longest = max(map(len, rows))
            for nt in THREADS:
                args = firsts, seconds, parts, kinds, budget, left
                assert t.encode_special_rows(*args, None, True, True, False, nt) == (rows, ones, types)
                assert t.encode_special_rows(*args, None, False, False, False, nt) == (rows, None, None)
                for width, first in ((0, False), (longest + 3, True), (50, False)):
                    fill = [max(0, (width or longest) - len(r)) for r in rows]
                    pad = lambda table, x: [[x] * n + r if first else r + [x] * n for r, n in zip(table, fill)]
                    want = pad(rows, 9), pad(ones, 0), pad(types, 0)
                    assert t.encode_special_rows(*args, (9, width, first), True, True, False, nt) == want
                    if width != 50:
                        got = t.encode_special_rows(*args, (9, width, first), True, True, True, nt)
                        assert all(g.dtype == np.int64 and g.tolist() == w for g, w in zip(got, want))
    assert raises(ValueError, t.encode_special_rows, ["a", "b"], ["a"], parts, kinds)
    assert raises(ValueError, t.encode_special_rows, ["a", "a b c"], None, parts, kinds, None, False, None, True, False, True)


def test_token_strings():
    path = str(get_cached_tokenizer_path("o200k_base"))
    t = tuetoken.AutoTokenizer.from_file(path, {})
    ids = [i for text in STRINGS for i in t.encode(text)]
    words = t.convert_ids_to_tokens(ids)
    assert words == [t.convert_ids_to_tokens(i) for i in ids] == t.convert_ids_to_tokens(np.array(ids))
    assert t.convert_tokens_to_ids(words) == ids and t.convert_tokens_to_string(words) == t.decode(ids)
    assert [x for text in STRINGS for x in t.tokenize(text)] == words
    assert t.convert_ids_to_tokens([ids[0], 10**6, -1, 1 << 70]) == [words[0], None, None, None]
    special = t.all_special_ids
    plain = [i for i in ids if i not in special]
    assert special and len(plain) < len(ids)
    assert t.convert_ids_to_tokens(ids, skip_special_tokens=True) == t.convert_ids_to_tokens(plain)
    assert t.batch_decode([tuple(ids), (5.0, True)]) == [t.decode(ids), t.decode([5, 1])]


class Changes:
    """An id whose class has code that first changes the lists being read."""

    def __init__(self, change, value=5):
        self.change, self.value = change, value

    def __index__(self):
        self.change()
        return self.value


def test_ids_that_change_their_lists():
    t = tok()
    auto = tuetoken.AutoTokenizer.from_file(str(get_cached_tokenizer_path("o200k_base")), {})

    def attempt(call, *args):
        # any result or a plain exception is fine, but not a crash
        try:
            call(*args)
        except (TypeError, ValueError, OverflowError):
            pass

    for n in (3, 50, 5000):
        for call in (t.decode, lambda x: t.decode_batch([x, [1, 2], x]), auto.convert_ids_to_tokens, lambda x: t.decode_stream().step(x)):
            ids = [7] * n
            ids[1] = Changes(ids.clear)
            attempt(call, ids)
        for change in (lambda r: r.clear(), lambda r: r[-1].extend([11] * 200_000), lambda r: r.__setitem__(slice(1, None), [None] * (n - 1))):
            rows = [[7, 8, 9] for _ in range(n)]
            rows[0] = [Changes(lambda: change(rows))]
            attempt(t.decode_batch, rows)
    # other numbers than plain ints are ids too
    ids = t.encode_ordinary(document(random.Random(8), 3000))
    want = t.decode(ids)
    for kind in (np.int64, np.uint32, type("Id", (int,), {}), lambda i: Changes(lambda: None, i)):
        same = [kind(i) for i in ids]
        assert t.decode(same) == want and t.decode_batch([same, ids, same]) == [want] * 3
        assert auto.convert_ids_to_tokens(same) == auto.convert_ids_to_tokens(ids)
    for bad in (-1, 1 << 40, "7", None, 1.5):
        assert raises((TypeError, ValueError, OverflowError), t.decode, [7, bad])
        assert raises((TypeError, ValueError, OverflowError), t.decode_batch, [[7], [7, bad]])


def test_long_texts_cut_short():
    """Of a long text that is cut, only the beginning is converted and encoded:
    the tokens must be the first ones of the whole text, and characters behind
    it that cannot be encoded are an error all the same."""
    rng = random.Random(9)
    path = str(get_cached_tokenizer_path("o200k_base"))
    # in the second set a place where a text may be divided is inside of tokens
    for special in (["<|endoftext|>", "<|im_start|>"], ["<|endoftext|>", "a b", "。<x>", "x, y"]):
        t = tuetoken.Tokenizer(path)
        n = len(special)
        t.set_special_tokens(special, list(range(199_900, 199_900 + n)), [False] * n, [False] * n, 0)
        texts = []
        for _ in range(60):
            x = document(rng, rng.choice([900, 1500, 4000, 20000]))
            for _ in range(rng.choice([0, 0, 3, 40])):
                at = rng.randrange(len(x))
                x = x[:at] + rng.choice(special + [" a b ", "\u0301", " \u0301", "1a", "中。"]) + x[at:]
            texts.append(x)
        plain = [t.encode_ordinary(x) for x in texts]
        both = [t.encode_special(x) for x in texts]
        for cap in (1, 7, 64, 130, 400):
            want = [[5] + ids[:cap] + [6, 7] for ids in both]
            for threads in THREADS:
                assert t.encode_special_post(texts, [5], [6, 7], cap, False, threads) == want
                rows = t.encode_batch(texts, cap, 0, threads)["input_ids"]
                assert [r[: min(cap, len(ids))].tolist() for r, ids in zip(rows, plain)] == [ids[:cap] for ids in plain]
            for x, ids, row in zip(texts, plain, want):
                assert t.encode_special_row(x, [5], [6, 7], cap, False, True) == (row, [1] * len(row))
                assert t.truncate(x, cap) == (x if len(ids) <= cap else t.decode(ids[:cap]))
    t = tok()
    for x in ("ещё булок " * 500 + "\udc00 x", "ещё " * 900 + "\ud83d" + "🙂 " * 90):
        assert raises(UnicodeEncodeError, t.truncate, x, 20)
        assert raises(UnicodeEncodeError, t.encode_batch, [x, "a"], 20)
        assert raises(UnicodeEncodeError, t.encode_special_post, [x], [], [], 20, False, 0)
        assert raises(UnicodeEncodeError, t.encode_special_row, x, [], [], 20, False, False)


def test_a_long_text_alone_and_with_others():
    t, text = tok(), document(random.Random(9), 700_000)
    want = t.encode_ordinary_batch([text], 1)[0]
    short = t.encode_ordinary("short")
    for nt in THREADS:
        got = t.encode_batch([text], None, 0, nt)
        assert got["input_ids"].tolist() == [want] and got["attention_mask"].all()
        got = t.encode_batch(["short", text], None, 9, nt)["input_ids"]
        assert got[0].tolist() == short + [9] * (len(want) - len(short)) and got[1].tolist() == want
    assert raises(UnicodeEncodeError, t.encode_batch, [text + "\ud800"])
    assert raises(TypeError, t.encode_batch, [text, b"bytes"])


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
