"""`patch_transformers()`: the tokenizers of `transformers`, with tuetoken doing the work.

The classes and objects of transformers stay as they are, down to the `tokenizers.Tokenizer`
inside; only the functions that encode and decode are replaced. The new ones answer a call if
tuetoken gives exactly what the installed version of transformers would, and leave every other
call to the original, also if anything goes wrong on our side:

- tuetoken loads a tokenizer from its state in memory, and a few texts are compared before it is
  used (`_attach`). `_watch` counts all later changes to tokenizers, so that one comparison of two
  numbers tells a call that there was none.
- Rules that differ between versions of transformers, such as the one about spaces before
  punctuation, are not repeated here: its own function applies them to our text (`_Decoded`).
- The `Encoding` objects of a result (tokens, word ids, offsets) are made by transformers when
  somebody asks for them (`_Encodings`).
- A pickled tokenizer has nothing of tuetoken in it, so it can be opened anywhere.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import types
import weakref
from collections.abc import Sequence
from typing import Any
from unicodedata import is_normalized

from ._auto import AutoTokenizer as _TueAutoTokenizer

_log = logging.getLogger("tuetoken")
_LOCK = threading.RLock()
_PATCHED = False
_ORIG_DECODE_STREAM: Any = None
# (class, name, whether the class itself had the attribute, its value), to undo the patch
_SAVED_ATTRS: list[tuple[type, str, bool, Any]] = []


def _new_lock() -> None:
    global _LOCK
    _LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_lock)  # another thread may have held it


def _replace(cls: type, name: str, value: Any) -> None:
    had_own, orig = name in cls.__dict__, cls.__dict__.get(name)
    setattr(cls, name, value)
    _SAVED_ATTRS.append((cls, name, had_own, orig))


# ---- changes to a tokenizer -----------------------------------------------------------

# Grows with every change to any `tokenizers.Tokenizer` or to a part of one.
_EPOCH = 0
_CHANGING = frozenset({"add_tokens", "add_special_tokens", "train", "train_from_iterator", "__setitem__"})


def _counted(change: Any, new_model: bool) -> Any:
    """The function `change`, counted as a change."""

    @functools.wraps(change)
    def counted(self, *args, **kwargs):
        global _EPOCH
        try:
            return change(self, *args, **kwargs)
        finally:
            if new_model:
                self._tue_side = None  # `_state` does not look at the vocabulary
            _EPOCH += 1

    return counted


def _watch() -> None:
    """Count the changes to tokenizers and their parts from now on."""
    import tokenizers
    from tokenizers import decoders, models, normalizers, pre_tokenizers, processors

    classes = {tokenizers.Tokenizer}
    for module in (models, normalizers, pre_tokenizers, processors, decoders):
        classes.update(c for c in vars(module).values()
                       if isinstance(c, type) and c.__module__.startswith("tokenizers"))
    for cls in classes:
        for name, attr in list(vars(cls).items()):
            new_model = name in ("model", "train", "train_from_iterator")
            if name in _CHANGING:
                _replace(cls, name, _counted(attr, new_model))
            # transformers sets `encode_special_tokens` for each call, see `split_special_tokens` below
            elif isinstance(attr, types.GetSetDescriptorType) and not name.startswith("__") and name != "encode_special_tokens":
                _replace(cls, name, property(attr.__get__, _counted(attr.__set__, new_model), doc=attr.__doc__))


# ---- what a tokenizer does to a text ---------------------------------------------------

_MODEL = ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback",
          "ignore_merges")
_ADDED = ("content", "special", "lstrip", "rstrip", "normalized", "single_word")


def _part_state(part: Any) -> bytes | None:
    return None if part is None else part.__getstate__()


def _state(backend: Any) -> bytes:
    """A hash of everything in a `tokenizers.Tokenizer` that can change a result, except for the
    vocabulary itself and the post-processor."""
    model = backend.model
    state = (
        type(model).__name__,
        [getattr(model, name, None) for name in _MODEL],
        [_part_state(getattr(backend, name)) for name in ("normalizer", "pre_tokenizer", "decoder")],
        sorted((i, *(getattr(t, a) for a in _ADDED)) for i, t in backend.get_added_tokens_decoder().items()),
        backend.get_vocab_size(with_added_tokens=False),
    )
    return hashlib.sha256(repr(state).encode()).digest()


# ---- a tokenizer of transformers and its tuetoken side ----------------------------------

# Our functions in the class that is patched.
_OURS: dict[str, Any] = {}

# Tokenizers with the same content share one of ours, so copies cost no memory.
_LOADED: weakref.WeakValueDictionary[Any, _TueAutoTokenizer] = weakref.WeakValueDictionary()

# The steps of transformers between `__call__` or `encode` and the Rust tokenizer.
_STEPS = ("_call_one", "encode_plus", "batch_encode_plus", "_encode_plus", "_batch_encode_plus")


def _fast_class() -> type:
    """The class of all fast tokenizers: `TokenizersBackend` since transformers 5."""
    import transformers

    cls = getattr(transformers, "TokenizersBackend", None) or getattr(transformers, "PreTrainedTokenizerFast", None)
    if cls is None:
        raise ImportError("this version of transformers has no TokenizersBackend or PreTrainedTokenizerFast")
    return cls


def _give_up(e: BaseException, what: str) -> None:
    """After an error on our side, which includes panics in Rust: transformers takes over."""
    if not isinstance(e, Exception) and type(e).__name__ != "PanicException":
        raise e  # Ctrl-C and the like
    _log.debug("%s: %s: %.500s", what, type(e).__name__, e)


class _Side:
    """Our tokenizer for a `tokenizers.Tokenizer`, and what that was like when they were compared.
    It is kept in an attribute of that tokenizer, and has no reference to it: such a circle would
    never be freed."""

    __slots__ = ("tue", "loaded", "state", "post", "epoch", "encodes")

    def __init__(self, loaded: _TueAutoTokenizer, state: bytes, post: bytes | None, epoch: int):
        self.loaded, self.state, self.post, self.epoch, self.encodes = loaded, state, post, epoch, False
        self.tue = loaded._variant(_post=None if post is None else json.loads(post))


class _Link:
    """How a tokenizer of transformers uses tuetoken."""

    __slots__ = ("side", "tue", "cls", "encodes", "picky", "fill", "form", "decodes", "batches", "views", "least")

    def __init__(self, hf_tok: Any, side: _Side):
        self.side, self.tue = side, side.tue
        self.least = len(self.tue._apply_post([], None)[0])  # the special tokens around a text
        self.cls = cls = type(hf_tok)
        base = _fast_class()
        if getattr(cls, "_switch_to_input_mode", None) is not getattr(base, "_switch_to_input_mode", None):
            raise ValueError("translation models set another post-processor in every call")
        # Some classes change the steps that we do in one go. Then the original does them.
        self.encodes, self.fill = True, None
        for name in _STEPS:
            step = getattr(cls, name, None)
            if step is None or step is getattr(base, name, None):
                continue
            module, code = getattr(step, "__module__", None) or "", getattr(step, "__code__", None)
            if module.startswith("transformers.models.code_llama."):
                self.fill = getattr(hf_tok, "fill_token", None)  # a text with this token becomes a prompt to fill in
            elif not (module.startswith("transformers.") and code is not None and code.co_argcount == 1
                      and "is_split_into_words" in code.co_consts):  # (these only check one option)
                self.encodes = False
        # Tokens as `add_tokens("word")` makes them are looked for in the normalized text, by us in the
        # text itself. For Unicode's normal forms that is the same if a text is in this form already.
        self.form = None
        late = [t.content for t in hf_tok._tokenizer.get_added_tokens_decoder().values() if t.normalized]
        if late and hf_tok._tokenizer.normalizer is not None:
            kinds = set(re.findall(rb'"type":\s*"(\w+)"', _part_state(hf_tok._tokenizer.normalizer))) - {b"Sequence"}
            if len(kinds) == 1 and kinds <= {b"NFC", b"NFD", b"NFKC", b"NFKD"}:
                self.form = kinds.pop().decode()
                if not all(is_normalized(self.form, token) for token in late):
                    raise ValueError("a token that is not in the form of the normalized text")
        self.picky = self.fill is not None or self.form is not None
        self.decodes = getattr(cls, "_decode", None) is _OURS.get("_decode")
        self.batches = self.decodes and cls.decode is _OURS.get("decode")
        self.views: dict[Any, _TueAutoTokenizer | None] = {}

    def __reduce__(self):  # nothing for other processes
        return type(None), ()

    def takes(self, texts: Any) -> bool:
        """If this is `picky`: whether we read all of these texts as the original does."""
        fill, form = self.fill, self.form
        return not any(fill is not None and fill in t or form is not None and not is_normalized(form, t) for t in texts)

    def view(self, hf_tok: Any, pad: bool) -> _TueAutoTokenizer | None:
        """Our tokenizer with the settings of `hf_tok`; None if it has another id for padding."""
        key = getattr(hf_tok, "truncation_side", "right"), hf_tok.pad_token if pad else None, pad
        try:
            return self.views[key]
        except KeyError:
            tue = self.tue._variant(truncation_side=key[0], pad_token=key[1])
            if pad and (tue.pad_token_id is None or tue.pad_token_id != hf_tok.pad_token_id):
                tue = None
            self.views[key] = tue
            return tue


def _load(hf_tok: Any) -> _TueAutoTokenizer:
    """Our tokenizer for `hf_tok`, from what that is like in memory."""
    data, name = hf_tok._tokenizer.to_str().encode(), type(hf_tok).__name__
    key = hashlib.sha256(data).digest(), name
    tue = _LOADED.get(key)
    if tue is None:
        fd, path = tempfile.mkstemp(".json", "tuetoken-")
        try:
            with open(fd, "wb") as f:
                f.write(data)
            tue = _LOADED[key] = _TueAutoTokenizer(path, {"tokenizer_class": name, "tuetoken_as_is": True})
        finally:
            os.remove(path)
    return tue


def _current(backend: Any) -> _Side | None:
    """What was compared for this `tokenizers.Tokenizer`, if it is still like that."""
    side, epoch = getattr(backend, "_tue_side", None), _EPOCH
    if side is not None and side.epoch != epoch:
        if _state(backend) != side.state or _part_state(backend.post_processor) != side.post:
            return None
        side.epoch = epoch
    return side


_SAMPLES = (
    "Hello, world! It's 12345 o'clock.",
    "  def f(x):\n\n\t\treturn x  # café\r\n",
    "你好，世界。 Привет, мир! مرحبا 😀👩‍👧 ﬁ Å\u0301",
)


def _compare(hf_tok: Any, link: _Link, only_post: bool) -> None:
    """The last check, which raises an error if a result is not the same: a few texts and ids from
    the whole vocabulary, or just what a new post-processor adds."""
    tue, rows = link.tue, []
    if not only_post:
        # Tokens with these two flags have to stand alone, or are looked for in the normalized text.
        # We ignore that. It makes no difference for most of them, and here we see for which it does.
        names = [str(t) for t in hf_tok.special_tokens_map.values() if not isinstance(t, list)]
        flags = [t.content for t in hf_tok._tokenizer.get_added_tokens_decoder().values()
                 if t.normalized or t.single_word]
        tokens = "".join(f"a{token} b {token}c " for token in dict.fromkeys(names + flags) if token != link.fill)
        rows += [[i] for i in range(0, len(hf_tok), len(hf_tok) // 64 + 1)]
    if link.encodes:
        # Without the steps that the class of `hf_tok` adds to this, and without its warnings
        call = functools.partial(_fast_class().__call__, hf_tok, verbose=False)
        if getattr(hf_tok, "split_special_tokens", False):
            call = functools.partial(call, split_special_tokens=False)
        for text in _SAMPLES[:1] if only_post else (*_SAMPLES, tokens):
            for special in (False, True):
                want, ids = call(text, add_special_tokens=special)["input_ids"], tue.encode(text, None, special)
                if ids != want:
                    raise ValueError(f"{text!r} is {want}, not {ids}")
                rows.append(ids)
    # Whisper's rules for timestamps are part of what we do; those of other classes are not
    keep = {"clean_up_tokenization_spaces": False} if tue._is_whisper else {}
    decode = hf_tok.decode if tue._is_whisper else hf_tok._tokenizer.decode
    for ids in rows:
        for skip in (False, True):
            want, text = decode(ids, skip_special_tokens=skip, **keep), tue._core.decode(ids, skip)
            if text != want:
                raise ValueError(f"{ids} is {want!r}, not {text!r}")


_BUSY = object()  # in the place of a link while `_attach` works on it


def _attach(hf_tok: Any) -> _Link | None:
    """Give a tokenizer its tuetoken side, or bring the one it has up to date. None if there is none
    with the same results; the tokenizer then works as without the patch. Needs `_LOCK`."""
    d = hf_tok.__dict__
    if d.get("_tue_link") in (False, _BUSY):  # busy: `_compare` below asks the original functions
        return None
    d["_tue_link"], result = _BUSY, False
    try:
        epoch, backend = _EPOCH, d["_tokenizer"]
        side = _current(backend)
        if side is None:
            if type(backend.model).__name__ != "BPE" or backend.model.dropout:
                raise ValueError("not BPE, or with dropout")
            old, state = getattr(backend, "_tue_side", None), _state(backend)
            same = old is not None and old.state == state
            side = _Side(old.loaded if same else _load(hf_tok), state, _part_state(backend.post_processor), epoch)
            side.encodes = same and old.encodes
            link = _Link(hf_tok, side)
            _compare(hf_tok, link, only_post=same and link.encodes == side.encodes)
        else:
            link = _Link(hf_tok, side)
            if link.encodes and not side.encodes:  # a class of which we can do more
                _compare(hf_tok, link, only_post=False)
        side.encodes = side.encodes or link.encodes
        backend._tue_side = side
        result = link
    except BaseException as e:
        if "borrowed" in str(e):  # another thread is using the original with other options: next time
            result = None
        _give_up(e, f"{type(hf_tok).__name__} {getattr(hf_tok, 'name_or_path', '')!r} stays with transformers")
    finally:
        d["_tue_link"] = result
    return result or None


def _live(hf_tok: Any) -> _Link | None:
    """The tuetoken side of a tokenizer, up to date, or None if it has none."""
    d = hf_tok.__dict__
    link = d.get("_tue_link")
    if (
        type(link) is _Link
        and link.side.epoch == _EPOCH
        and getattr(d.get("_tokenizer"), "_tue_side", None) is link.side
        and link.cls is type(hf_tok)
    ):
        return link
    if link is False:
        return None
    # Other threads wait here: the original is not made for several calls with different options
    with _LOCK:
        return _attach(hf_tok)


def attach_tuetoken(hf_tok: Any, **_: Any) -> bool:
    """Load the tuetoken side of a tokenizer of `transformers` now, and not with its first use.

    Returns True, or False if tuetoken cannot reproduce this tokenizer. That one works on as
    before; the logger "tuetoken" says why, on level DEBUG. Only `patch_transformers()` makes
    tokenizers use what is loaded here.
    """
    d = getattr(hf_tok, "__dict__", {})
    if d.get("_tokenizer") is None:
        return False
    with _LOCK:
        if d.get("_tue_link") is False:
            d["_tue_link"] = None  # it may have been changed since
        return _attach(hf_tok) is not None


# ---- encoding ---------------------------------------------------------------------------


_PAD = {"do_not_pad": False, "longest": True, "max_length": "max_length"}
_CUT = {"do_not_truncate": False, "longest_first": True, "only_first": True}  # (the same for one text)


def _options(hf_tok: Any, link: _Link, special: Any, padding: Any, truncation: Any, max_length: Any,
             verbose: Any) -> tuple[Any, Any, int | None]:
    """What `padding`, `truncation` and `max_length` mean to transformers, which may also raise an
    error or warn here. The second result is None if this is not for us."""
    if padding is False and not truncation and max_length is None:
        return False, False, None
    pad, cut, limit, _ = hf_tok._get_padding_truncation_strategies(
        padding=padding, truncation=truncation, max_length=max_length, verbose=verbose)
    if limit is not None and limit < 0:
        raise ValueError("a negative length")
    cuts = _CUT.get(cut.value)
    if cuts and special and limit < link.least:
        cuts = None  # not even the special tokens fit: transformers does not cut then
    return _PAD[pad.value], cuts, limit


def _check_length(hf_tok: Any, rows: Any, verbose: Any) -> None:
    """transformers warns, once, about a text with more tokens than the model can take."""
    most = hf_tok.model_max_length
    if (rows.shape[1] if hasattr(rows, "shape") else max(map(len, rows))) > most:
        hf_tok._eventual_warn_about_too_long_sequence(next(r for r in rows if len(r) > most), None, verbose)


class _Encodings(Sequence):
    """The `tokenizers.Encoding` objects of a result: `transformers` makes them on first use."""

    __slots__ = ("_make", "_rows", "_made")

    def __init__(self, make: tuple[Any, ...], rows: int):
        self._make, self._rows, self._made = make, rows, None

    def _all(self) -> Any:
        if self._made is None:
            call, hf_tok, text, special, padding, truncation, max_length, side = self._make
            self._made = call(hf_tok, text, add_special_tokens=special, padding=padding, truncation=truncation,
                              max_length=max_length, padding_side=side).encodings
            self._make = ()
        return self._made

    def __len__(self) -> int:
        return self._rows

    def __getitem__(self, i: Any) -> Any:
        return self._all()[i]

    def __repr__(self) -> str:
        return repr(self._all())

    def __deepcopy__(self, memo: Any) -> _Encodings:
        return self

    def __reduce__(self):  # a batch goes to another process without them
        return type(None), ()


# ---- decoding ---------------------------------------------------------------------------


_CLEAN = frozenset({"clean_up_tokenization_spaces"})
# Of the options that the `decode` of Whisper has: the others are steps in Python after it.
_WHISPER = frozenset({"decode_with_timestamps", "time_precision"})


def _rows(ids: Any) -> int:
    """1 for the ids of one text, 2 for several rows of them, 0 for what transformers sorts out."""
    if type(ids) is list or type(ids) is tuple:
        first = ids[0] if ids else None
        return 1 if type(first) is int else 2 if type(first) is list or getattr(first, "ndim", 0) == 1 else 0
    dims = getattr(ids, "ndim", 0)
    return dims if dims == 1 or dims == 2 else int(type(ids) is int)


def _ids(ids: Any) -> Any:
    """The ids of one text as our core takes them."""
    if hasattr(ids, "detach"):
        return ids.detach().cpu().numpy()
    return [ids] if type(ids) is int else list(ids) if type(ids) is tuple else ids


class _Decoded:
    """Stands in for a tokenizer in the `_decode` of transformers: our text, its rules for spaces."""

    def __init__(self, hf_tok: Any, text: str):
        self.__dict__.update(_hf_tok=hf_tok, _text=text)

    @property
    def __class__(self):
        return type(self._hf_tok)

    @property
    def _tokenizer(self):
        return self

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        return self._text

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hf_tok, name)


# All that the `clean_up_tokenization` of transformers changes.
_UNCLEAN = "a . b ? c ! d , e ' f n't g 'm h 's i 've j 're"


def _wants_clean(hf_tok: Any, option: bool | None) -> bool:
    return bool(getattr(hf_tok, "clean_up_tokenization_spaces", False) if option is None else option)


def _clean(hf_tok: Any, text: str) -> str:
    """What transformers makes of a decoded text if it is asked to clean it up ("Hello ." becomes
    "Hello."). Newer versions ignore that for the tokenizers that we have."""
    return _OURS["_decode"].__wrapped__(_Decoded(hf_tok, text), [], clean_up_tokenization_spaces=True)


def _changes_text(hf_tok: Any) -> bool:
    """Whether `_clean` does anything."""
    own = getattr(type(hf_tok), "clean_up_tokenization", None) is not getattr(
        _fast_class(), "clean_up_tokenization", None)
    return own or _clean(hf_tok, _UNCLEAN) != _UNCLEAN


def _whisper_plain(hf_tok: Any, link: _Link, clean: bool | None, options: dict[str, Any]) -> bool:
    """Whether the `decode` of Whisper gives exactly our text."""
    return (
        link.tue._is_whisper
        and type(hf_tok).decode is _OURS.get("whisper")
        and options.keys() <= _WHISPER
        # the text between two timestamps follows the tokenizer, and not the option
        and not ((_wants_clean(hf_tok, clean) or _wants_clean(hf_tok, None)) and _changes_text(hf_tok))
    )


def _has_prompt(link: _Link, rows: Any) -> bool:
    """Whether a row starts with a prompt for Whisper."""
    mark = link.tue._whisper_sop
    if getattr(rows, "ndim", 0) == 2:
        return bool((rows[:, :1] == mark).any())
    return any(len(row) > 0 and row[0] == mark for row in rows)


class _TuetokenDecodeStream:
    """Drop-in replacement for ``tokenizers.decoders.DecodeStream``.

    Streams of a tokenizer that has a tuetoken side use it, all others are streams of
    ``tokenizers``. Every step returns what the original returns; only where that raises
    "Invalid prefix" (byte tokens that turn out to be no character), the text goes on with U+FFFD.
    """

    __slots__ = ("_init_ids", "_skip_special_tokens", "_tue_stream", "_hf_stream")

    def __init__(self, ids: list[int] | None = None, skip_special_tokens: bool = False):
        self._init_ids = list(ids) if ids else None
        self._skip_special_tokens = bool(skip_special_tokens)
        self._tue_stream: Any = None
        self._hf_stream: Any = None

    @staticmethod
    def _resolve_tue_core(tokenizer: Any) -> Any:
        side = _current(tokenizer)  # of the `tokenizers.Tokenizer` of a tokenizer of transformers
        if side is not None:
            return None if side.tue._is_whisper else side.tue._core  # (ours leaves timestamps out)
        return next((c for c in (getattr(tokenizer, "_core", None), tokenizer) if hasattr(c, "decode_stream")), None)

    def step(self, tokenizer: Any, id: int | list[int]) -> str | None:
        if self._tue_stream is None and self._hf_stream is None:
            core = self._resolve_tue_core(tokenizer)
            if core is not None:
                self._tue_stream = core.decode_stream(self._skip_special_tokens, True)
                if self._init_ids:
                    self._tue_stream.step_many(self._init_ids)
            elif _ORIG_DECODE_STREAM is None:
                raise RuntimeError("Original tokenizers.decoders.DecodeStream is unavailable")
            else:
                self._hf_stream = _ORIG_DECODE_STREAM(
                    ids=self._init_ids, skip_special_tokens=self._skip_special_tokens)

        if self._tue_stream is None:
            return self._hf_stream.step(tokenizer, id)
        if isinstance(id, int) or not hasattr(id, "__len__"):
            return self._tue_stream.step(id) or None
        return self._tue_stream.step_many(id) or None

    def __copy__(self) -> _TuetokenDecodeStream:
        new = type(self)(self._init_ids, self._skip_special_tokens)
        new._tue_stream = copy.copy(self._tue_stream)
        new._hf_stream = copy.copy(self._hf_stream)
        return new

    def __deepcopy__(self, memo: Any) -> _TuetokenDecodeStream:
        return self.__copy__()


# ---- the functions of transformers --------------------------------------------------------


def _patch_fast_class(cls: type, decodes_batches: bool) -> None:
    from transformers.tokenization_utils_base import BatchEncoding

    orig_from_pretrained, orig_encode, orig_call = cls.from_pretrained.__func__, cls.encode, cls.__call__
    orig_decode, orig__decode, orig_batch_decode = cls.decode, cls._decode, cls.batch_decode
    orig_getstate = getattr(cls, "__getstate__", None)  # (every object has one since Python 3.11)

    @functools.wraps(orig_from_pretrained)
    def from_pretrained(c, *args, **kwargs):
        hf_tok = orig_from_pretrained(c, *args, **kwargs)
        attach_tuetoken(hf_tok)
        return hf_tok

    def __getstate__(self):
        state = self.__dict__ if orig_getstate is None else orig_getstate(self)
        return {k: v for k, v in state.items() if k != "_tue_link"} if isinstance(state, dict) else state

    @functools.wraps(orig_encode)
    def encode(self, text, text_pair=None, add_special_tokens=True, padding=False, truncation=None, max_length=None,
               stride=0, padding_side=None, return_tensors=None, **kwargs):
        link = _live(self)
        if (
            link is not None
            and link.encodes
            and isinstance(text, str)
            and (text_pair is None or (isinstance(text_pair, str) and text_pair))
            and not (padding or stride or kwargs)
            and return_tensors is None
            and not getattr(self, "split_special_tokens", False)
            and (not link.picky or link.takes((text, text_pair or "")))
        ):
            try:
                _, cut, limit = _options(self, link, add_special_tokens, False, truncation, max_length, True)
                if cut is False:
                    ids = link.tue.encode(text, text_pair=text_pair, add_special_tokens=bool(add_special_tokens))
                    if limit is None and len(ids) > self.model_max_length:
                        _check_length(self, (ids,), True)
                    return ids
                if cut and text_pair is None:
                    return link.view(self, False)(
                        text, add_special_tokens=bool(add_special_tokens), truncation=True, max_length=limit,
                        return_attention_mask=False)["input_ids"]
            except BaseException as e:
                _give_up(e, "encode")
        return orig_encode(
            self, text, text_pair=text_pair, add_special_tokens=add_special_tokens, padding=padding,
            truncation=truncation, max_length=max_length, stride=stride, padding_side=padding_side,
            return_tensors=return_tensors, **kwargs)

    def fast_call(self, link, text, special, padding, truncation, max_length, side, tensors, mask, types, verbose):
        """The answer to a plain call, or None."""
        single = isinstance(text, str)
        if not single and not (isinstance(text, list) and text and all(isinstance(t, str) for t in text)):
            return None
        if link.picky and not link.takes((text,) if single else text):
            return None
        pad, cut, limit = _options(self, link, special, padding, truncation, max_length, verbose)
        if cut is None:
            return None
        # Rows of different lengths make no array: transformers has its own answers.
        if tensors is not None and not single and (pad is False or (pad == "max_length" and not cut)):
            return None
        tue, side = link.view(self, bool(pad)), side or getattr(self, "padding_side", "right")
        if tue is None or side not in ("right", "left"):
            return None
        inputs = getattr(self, "model_input_names", ("input_ids", "attention_mask"))
        out = tue(
            text,
            add_special_tokens=bool(special),
            padding=pad,
            truncation=cut,
            max_length=limit,
            return_tensors=tensors,
            return_attention_mask="attention_mask" in inputs if mask is None else bool(mask),
            return_token_type_ids="token_type_ids" in inputs if types is None else bool(types),
            padding_side=side,
        )
        if limit is None:
            _check_length(self, (out["input_ids"],) if single and tensors is None else out["input_ids"], verbose)
        rows = _Encodings((orig_call, self, text, special, padding, truncation, max_length, side),
                          1 if single else len(text))
        return BatchEncoding(out, rows, n_sequences=1)

    @functools.wraps(orig_call)
    def __call__(self, text=None, text_pair=None, text_target=None, text_pair_target=None, add_special_tokens=True,
                 padding=False, truncation=None, max_length=None, stride=0, is_split_into_words=False,
                 pad_to_multiple_of=None, padding_side=None, return_tensors=None, return_token_type_ids=None,
                 return_attention_mask=None, return_overflowing_tokens=False, return_special_tokens_mask=False,
                 return_offsets_mapping=False, return_length=False, verbose=True, **kwargs):
        link = _live(self)
        if (
            link is not None
            and link.encodes
            and text_pair is None
            and text_target is None
            and text_pair_target is None
            and not (stride or is_split_into_words or return_overflowing_tokens or return_special_tokens_mask
                     or return_offsets_mapping or return_length)
            and pad_to_multiple_of is None
            and not getattr(self, "split_special_tokens", False)
            # `apply_chat_template` says False
            and (not kwargs or (len(kwargs) == 1 and kwargs.get("sanitize_control_tokens", True) is False))
        ):
            tensors = getattr(return_tensors, "value", return_tensors)
            if tensors is None or tensors in ("np", "pt"):
                try:
                    out = fast_call(self, link, text, add_special_tokens, padding, truncation, max_length, padding_side,
                                    tensors, return_attention_mask, return_token_type_ids, verbose)
                    if out is not None:
                        return out
                except BaseException as e:
                    _give_up(e, "__call__")
        return orig_call(
            self, text=text, text_pair=text_pair, text_target=text_target, text_pair_target=text_pair_target,
            add_special_tokens=add_special_tokens, padding=padding, truncation=truncation, max_length=max_length,
            stride=stride, is_split_into_words=is_split_into_words, pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side, return_tensors=return_tensors, return_token_type_ids=return_token_type_ids,
            return_attention_mask=return_attention_mask, return_overflowing_tokens=return_overflowing_tokens,
            return_special_tokens_mask=return_special_tokens_mask, return_offsets_mapping=return_offsets_mapping,
            return_length=return_length, verbose=verbose, **kwargs)

    @functools.wraps(orig__decode)
    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        link = _live(self)
        if link is not None and not link.tue._is_whisper and not kwargs and _rows(token_ids) == 1:
            try:
                text = link.tue._core.decode(_ids(token_ids), bool(skip_special_tokens))
                return _clean(self, text) if _wants_clean(self, clean_up_tokenization_spaces) else text
            except BaseException as e:
                _give_up(e, "_decode")
        return orig__decode(self, token_ids, skip_special_tokens=skip_special_tokens,
                            clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)

    @functools.wraps(orig_decode)
    def decode(self, token_ids, skip_special_tokens=False, *args, **kwargs):
        link = _live(self)
        if link is not None and link.decodes and not args and (not kwargs or kwargs.keys() <= _CLEAN):
            try:
                rows = _rows(token_ids)
                clean = _wants_clean(self, kwargs.get("clean_up_tokenization_spaces"))
                if rows == 1:
                    text = link.tue._core.decode(_ids(token_ids), bool(skip_special_tokens))
                    return _clean(self, text) if clean else text
                # (what the default is for a batch, if the tokenizer itself says yes, depends on the version)
                if rows == 2 and decodes_batches and not clean:
                    return link.tue.batch_decode(token_ids, bool(skip_special_tokens))
            except BaseException as e:
                _give_up(e, "decode")
        return orig_decode(self, token_ids, skip_special_tokens, *args, **kwargs)

    @functools.wraps(orig_batch_decode)
    def batch_decode(self, sequences, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        link = _live(self)
        if link is not None and _rows(sequences) == 2:
            try:
                if link.batches and not kwargs:
                    texts = link.tue.batch_decode(sequences, bool(skip_special_tokens))
                    if _wants_clean(self, clean_up_tokenization_spaces) and _changes_text(self):
                        return [_clean(self, text) for text in texts]
                    return texts
                if _whisper_plain(self, link, clean_up_tokenization_spaces, kwargs) and not (
                    # transformers 5 takes prompts out of single texts only
                    decodes_batches and skip_special_tokens and _has_prompt(link, sequences)
                ):
                    return link.tue.batch_decode(sequences, bool(skip_special_tokens), **kwargs)
            except BaseException as e:
                _give_up(e, "batch_decode")
        return orig_batch_decode(self, sequences, skip_special_tokens=skip_special_tokens,
                                 clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)

    for function in (__getstate__, encode, __call__, _decode, decode, batch_decode):
        name = function.__name__
        _OURS[name] = function
        _replace(cls, name, function)
    _replace(cls, "from_pretrained", classmethod(from_pretrained))
    _replace(cls, "_tue_auto", property(lambda self: getattr(_live(self), "tue", None)))


def _patch_whisper_class(cls: type) -> None:
    """Whisper has a `decode` of its own, which takes out prompts and timestamps."""
    orig_decode = cls.__dict__.get("decode")
    if orig_decode is None:
        return

    @functools.wraps(orig_decode)
    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        link = _live(self)
        if link is not None and _whisper_plain(self, link, clean_up_tokenization_spaces, kwargs):
            try:
                if _rows(token_ids) == 1:
                    return link.tue.decode(_ids(token_ids), bool(skip_special_tokens), **kwargs)
            except BaseException as e:
                _give_up(e, "decode")
        return orig_decode(self, token_ids, skip_special_tokens=skip_special_tokens,
                           clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)

    _OURS["whisper"] = decode
    _replace(cls, "decode", decode)


# ---- the patch itself -----------------------------------------------------------------------


def patch_transformers() -> bool:
    """Let `transformers` use tuetoken, in the whole process and without other changes.

        tuetoken.patch_transformers()
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    All tokenizers keep their class and their complete interface, but tuetoken does the
    encoding and decoding, with the same results; the same goes for
    `tokenizers.decoders.DecodeStream`. Calls with options that tuetoken does not have
    (two texts, offsets, `stride`, split words, ...) work as before, and so do
    tokenizers that it cannot reproduce.

    Returns True, or False if this was already done.
    """
    global _PATCHED, _ORIG_DECODE_STREAM, _EPOCH
    with _LOCK:
        if _PATCHED:
            return False

        import transformers
        from tokenizers import decoders

        cls = _fast_class()
        try:
            _watch()
            _patch_fast_class(cls, decodes_batches=int(transformers.__version__.split(".")[0]) >= 5)
            whisper = getattr(transformers, "WhisperTokenizerFast", None)
            if whisper is not None and issubclass(whisper, cls):
                _patch_whisper_class(whisper)
        except Exception:
            _restore()
            raise
        _ORIG_DECODE_STREAM = getattr(decoders, "DecodeStream", None)
        if _ORIG_DECODE_STREAM is not None:
            decoders.DecodeStream = _TuetokenDecodeStream
        _EPOCH += 1
        _PATCHED = True
        return True


def _restore() -> None:
    global _EPOCH
    for cls, name, had_own, orig in reversed(_SAVED_ATTRS):
        if had_own:
            setattr(cls, name, orig)
        else:
            delattr(cls, name)
    _SAVED_ATTRS.clear()
    _OURS.clear()
    _EPOCH += 1  # changes go unnoticed from here on


def unpatch_transformers() -> bool:
    """Undo `patch_transformers()`. Returns True, or False if there was nothing to undo."""
    global _PATCHED, _ORIG_DECODE_STREAM
    with _LOCK:
        if not _PATCHED:
            return False
        _restore()
        if _ORIG_DECODE_STREAM is not None:
            from tokenizers import decoders

            decoders.DecodeStream = _ORIG_DECODE_STREAM
            _ORIG_DECODE_STREAM = None
        _PATCHED = False
        return True


def is_transformers_patched() -> bool:
    """Whether `patch_transformers()` is in effect."""
    return _PATCHED
