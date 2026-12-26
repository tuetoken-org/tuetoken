"""Drop-in HuggingFace ``transformers`` + ``tokenizers.decoders.DecodeStream`` shim.

Calling :func:`patch_transformers` patches ``transformers`` fast tokenizers
(both v4 ``PreTrainedTokenizerFast`` and v5 ``TokenizersBackend``) and
``tokenizers.decoders.DecodeStream`` process-globally and idempotently:

* Every subsequently loaded HF fast tokenizer whose ``tokenizer.json`` is
  supported by ``tuetoken`` attaches a ``tuetoken.AutoTokenizer`` and validates
  encode/decode parity on a fast sanity probe (failing closed to stock HF on
  any unsupported model, e.g. Unigram/WordPiece or exotic post-processors).
* ``encode``, ``__call__``, ``decode``, and ``batch_decode`` take ``tuetoken``'s
  GIL-free Rust fast paths whenever parameters match HF semantics, and fall back
  transparently to the original HF implementation for uncommon options
  (``text_pair``, ``return_offsets_mapping``, ``stride``, ``is_split_into_words``,
  ``pad_to_multiple_of``, ``split_special_tokens``, etc.).
* ``tokenizers.decoders.DecodeStream`` (used by vLLM's incremental streaming
  detokenizer) routes through ``tuetoken``'s Rust ``DecodeStream`` while keeping
  ``isinstance(tok._tokenizer, tokenizers.Tokenizer)`` strictly ``True``.
* Mutations via ``add_tokens`` / ``add_special_tokens`` automatically refresh
  (or cleanly detach) the ``tuetoken`` backend so newly added tokens are never
  missed.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
import threading
import weakref
from typing import Any

from ._auto import _PADDING, _TRUNCATION, AutoTokenizer as _TueAutoTokenizer

_LOCK = threading.RLock()
_PATCHED = False

# Map `id(tokenizers.Tokenizer)` -> `(weakref.ref(hf_tok), tuetoken._core.Tokenizer)`
# so `tokenizers.decoders.DecodeStream.step(backend_tok, id)` dispatches in O(1)
# without replacing `hf_tok._tokenizer` (preserving `isinstance(..., Tokenizer)`).
# `tokenizers.Tokenizer` is a PyO3 type without weakref support, so we tie entry
# lifetime to `hf_tok` via `weakref.finalize` and verify `owner._tokenizer is tok`
# on lookup to eliminate any `id()` reuse (ABA) hazard.
_BACKEND_TO_CORE: dict[int, tuple[weakref.ReferenceType[Any], Any]] = {}


def _unregister_backend(backend_id: int, owner_ref: weakref.ReferenceType[Any]) -> None:
    entry = _BACKEND_TO_CORE.get(backend_id)
    if entry is not None and entry[0] is owner_ref:
        _BACKEND_TO_CORE.pop(backend_id, None)


def _register_backend(hf_tok: Any, backend: Any, core: Any) -> None:
    bid = id(backend)
    try:
        owner_ref = weakref.ref(hf_tok)
    except TypeError:
        return
    _BACKEND_TO_CORE[bid] = (owner_ref, core)
    weakref.finalize(hf_tok, _unregister_backend, bid, owner_ref)


def _lookup_backend_core(backend: Any) -> Any:
    entry = _BACKEND_TO_CORE.get(id(backend))
    if entry is None:
        return None
    owner_ref, core = entry
    owner = owner_ref()
    if owner is None or getattr(owner, "_tokenizer", None) is not backend:
        return None
    return core

# Saved originals for clean `unpatch_transformers()`:
# list of (cls, attr_name, had_own_attr, original_value)
_SAVED_ATTRS: list[tuple[type, str, bool, Any]] = []
_ORIG_DECODE_STREAM: Any = None
_PATCHED_CLASSES: tuple[type, ...] = ()

# Cache serialized tokenizer.json temp paths by sha256 so repeated loads of
# in-memory / mutated tokenizers reuse the same file without churning /tmp.
_SERIALIZED_CACHE_DIR = os.path.join(tempfile.gettempdir(), "tuetoken_hf_cache")


def _write_serialized_tokenizer(json_str: str) -> str:
    data = json_str.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()[:24]
    os.makedirs(_SERIALIZED_CACHE_DIR, exist_ok=True)
    path = os.path.join(_SERIALIZED_CACHE_DIR, f"{digest}.json")
    if not os.path.isfile(path):
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return path


def _extract_hf_config(hf_tok: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "tokenizer_class": type(hf_tok).__name__,
        "padding_side": getattr(hf_tok, "padding_side", "right"),
        "truncation_side": getattr(hf_tok, "truncation_side", "right"),
    }
    for attr in (
        "bos_token",
        "eos_token",
        "unk_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "chat_template",
        "add_bos_token",
        "add_eos_token",
        "model_max_length",
    ):
        val = getattr(hf_tok, attr, None)
        if val is not None:
            cfg[attr] = val
    return cfg


def _resolve_tokenizer_json_path(hf_tok: Any, backend: Any) -> str | None:
    """Return an on-disk tokenizer.json matching `backend`'s exact current state."""
    init_kw = getattr(hf_tok, "init_kwargs", None) or {}
    cand = init_kw.get("tokenizer_file")
    if isinstance(cand, (str, os.PathLike)):
        cand_path = os.fspath(cand)
        if os.path.isfile(cand_path):
            return cand_path

    # Fallback: serialize the exact live Rust backend state to a content-addressed file.
    if hasattr(backend, "to_str"):
        return _write_serialized_tokenizer(backend.to_str())
    return None


def _probe_parity(hf_tok: Any, tue: _TueAutoTokenizer, orig_encode: Any, orig_decode: Any) -> bool:
    """Fast load-time parity check (<50 us) to fail closed on any mismatch."""
    probe = "Hello, world! 123 café."
    try:
        for add_sp in (False, True):
            hf_ids = orig_encode(hf_tok, probe, add_special_tokens=add_sp)
            tue_ids = tue.encode(probe, add_special_tokens=add_sp)
            if hf_ids != tue_ids:
                return False
        # Verify decode parity (respecting clean_up_tokenization_spaces=False)
        for skip_sp in (False, True):
            hf_txt = orig_decode(
                hf_tok,
                hf_ids,
                skip_special_tokens=skip_sp,
                clean_up_tokenization_spaces=False,
            )
            tue_txt = tue.decode(hf_ids, skip_special_tokens=skip_sp)
            if hf_txt != tue_txt:
                return False
    except Exception:
        return False
    return True


def _detach_tuetoken(hf_tok: Any) -> None:
    hf_tok.__dict__["_tue_auto"] = None
    hf_tok.__dict__["_tue_backend_id"] = None
    backend = getattr(hf_tok, "_tokenizer", None)
    if backend is not None:
        entry = _BACKEND_TO_CORE.get(id(backend))
        if entry is not None and entry[0]() is hf_tok:
            _BACKEND_TO_CORE.pop(id(backend), None)


def attach_tuetoken(
    hf_tok: Any,
    *,
    orig_encode: Any = None,
    orig_decode: Any = None,
    force_serialize: bool = False,
) -> bool:
    """Attach a ``tuetoken.AutoTokenizer`` backend to an existing HF fast tokenizer.

    Returns ``True`` if attached and verified byte-exact on a quick parity probe,
    or ``False`` if the model is unsupported (leaving ``hf_tok`` unchanged).
    """
    backend = getattr(hf_tok, "_tokenizer", None)
    if backend is None:
        return False

    try:
        if force_serialize and hasattr(backend, "to_str"):
            tj_path = _write_serialized_tokenizer(backend.to_str())
        else:
            tj_path = _resolve_tokenizer_json_path(hf_tok, backend)
        if not tj_path:
            return False

        cfg = _extract_hf_config(hf_tok)
        wh_kw: dict[str, Any] = {}
        if (cfg.get("tokenizer_class") or "").startswith("Whisper"):
            for k in ("language", "task", "predict_timestamps"):
                v = getattr(hf_tok, k, None)
                if v is not None:
                    wh_kw[k] = v

        tue = _TueAutoTokenizer(tj_path, cfg, **wh_kw)

        # If we loaded from tokenizer_file and the live backend had extra
        # post-init mutations (e.g. added_tokens or mutated post_processor),
        # retry once from the exact serialized backend JSON.
        enc_fn = orig_encode or (lambda tok, text, **kw: type(tok).encode(tok, text, **kw))
        dec_fn = orig_decode or (lambda tok, ids, **kw: type(tok).decode(tok, ids, **kw))

        if not _probe_parity(hf_tok, tue, enc_fn, dec_fn):
            if not force_serialize and hasattr(backend, "to_str"):
                tj_path = _write_serialized_tokenizer(backend.to_str())
                tue = _TueAutoTokenizer(tj_path, cfg, **wh_kw)
                if not _probe_parity(hf_tok, tue, enc_fn, dec_fn):
                    _detach_tuetoken(hf_tok)
                    return False
            else:
                _detach_tuetoken(hf_tok)
                return False

        hf_tok.__dict__["_tue_auto"] = tue
        hf_tok.__dict__["_tue_backend_id"] = id(backend)
        _register_backend(hf_tok, backend, tue._core)
        return True
    except Exception:
        _detach_tuetoken(hf_tok)
        return False


def _get_live_tue(hf_tok: Any) -> _TueAutoTokenizer | None:
    """O(1) lookup for the attached tuetoken AutoTokenizer (zero HF backend calls)."""
    d = hf_tok.__dict__
    tue = d.get("_tue_auto")
    if tue is None:
        return None
    # Register copied `_tokenizer` after `copy.deepcopy(hf_tok)` (single int compare on hot path).
    backend = d.get("_tokenizer")
    if backend is not None and id(backend) != d.get("_tue_backend_id"):
        d["_tue_backend_id"] = id(backend)
        _register_backend(hf_tok, backend, tue._core)
    return tue


def _strategies(padding: Any, truncation: Any, max_length: Any) -> tuple[str | bool | None, bool | None]:
    """What ``padding`` and ``truncation`` mean to transformers: False, True or
    ``"max_length"``, and False or True. None is for the values only it handles."""
    if max_length is not None and padding is False and truncation is None:
        truncation = True  # `max_length` alone cuts, too
    try:
        pad = _PADDING.get(getattr(padding, "value", padding))
        cut = _TRUNCATION.get(getattr(truncation, "value", truncation))
    except TypeError:  # not hashable
        return None, None
    # one text is all there is on the fast paths, so it is the first one
    return pad, {"only_first": True, "only_second": None}.get(cut, cut)


def _should_cleanup_spaces(hf_tok: Any, clean_up_tokenization_spaces: Any) -> bool:
    if clean_up_tokenization_spaces is None:
        val = getattr(hf_tok, "clean_up_tokenization_spaces", False)
    else:
        val = bool(clean_up_tokenization_spaces)
    if not val:
        return False
    # transformers v5 ignores clean_up_tokenization_spaces=True on BPE tokenizers
    # unless explicitly forced via the legacy flag.
    if hasattr(hf_tok, "_is_bpe") and getattr(hf_tok, "_is_bpe"):
        return False
    return True


class _TuetokenDecodeStream:
    """Drop-in replacement for ``tokenizers.decoders.DecodeStream``.

    Routes streaming token-by-token decoding through ``tuetoken``'s Rust
    ``DecodeStream`` whenever ``tokenizer`` is backed by ``tuetoken``, and falls
    back transparently to the original HF ``DecodeStream`` otherwise. Every step
    returns what the original returns; only where that raises "Invalid prefix"
    (byte tokens that turn out to be no character), the text goes on with U+FFFD.
    """

    __slots__ = ("_init_ids", "_skip_special_tokens", "_tue_stream", "_hf_stream", "_backend_ref")

    def __init__(self, ids: list[int] | None = None, skip_special_tokens: bool = False):
        self._init_ids = list(ids) if ids else None
        self._skip_special_tokens = bool(skip_special_tokens)
        self._tue_stream: Any = None
        self._hf_stream: Any = None
        self._backend_ref: Any = None

    def _resolve_tue_core(self, tokenizer: Any) -> Any:
        # 1. Direct lookup for real `tokenizers.Tokenizer` instances
        core = _lookup_backend_core(tokenizer)
        if core is not None:
            return core
        # 2. Direct `tuetoken.AutoTokenizer` or `tuetoken.Tokenizer` or custom shim
        core = getattr(tokenizer, "_tue_core", None)
        if core is not None:
            return core
        core = getattr(tokenizer, "_core", None)
        if core is not None and hasattr(core, "decode_stream"):
            return core
        if hasattr(tokenizer, "decode_stream"):
            return tokenizer
        return None

    def step(self, tokenizer: Any, id: int | list[int]) -> str | None:
        if self._tue_stream is None and self._hf_stream is None:
            core = self._resolve_tue_core(tokenizer)
            if core is not None:
                stream = core.decode_stream(self._skip_special_tokens, True)
                if self._init_ids:
                    stream.step_many(self._init_ids)
                self._tue_stream = stream
                self._backend_ref = tokenizer
            else:
                if _ORIG_DECODE_STREAM is None:
                    raise RuntimeError("Original tokenizers.decoders.DecodeStream is unavailable")
                self._hf_stream = _ORIG_DECODE_STREAM(
                    ids=self._init_ids,
                    skip_special_tokens=self._skip_special_tokens,
                )

        if self._tue_stream is not None:
            if isinstance(id, int) or not hasattr(id, "__len__"):
                out = self._tue_stream.step(id)
            else:
                out = self._tue_stream.step_many(id)
            return out if out else None

        return self._hf_stream.step(tokenizer, id)

    def __copy__(self) -> _TuetokenDecodeStream:
        new = type(self)(self._init_ids, self._skip_special_tokens)
        new._tue_stream = copy.copy(self._tue_stream)
        new._hf_stream = copy.copy(self._hf_stream)
        new._backend_ref = self._backend_ref
        return new

    def __deepcopy__(self, memo: Any) -> _TuetokenDecodeStream:
        return self.__copy__()


def _save_and_set(cls: type, name: str, value: Any) -> None:
    had_own = name in cls.__dict__
    orig = cls.__dict__.get(name)
    _SAVED_ATTRS.append((cls, name, had_own, orig))
    setattr(cls, name, value)


def _patch_fast_class(cls: type) -> None:
    from transformers.tokenization_utils_base import BatchEncoding

    orig_init = cls.__init__
    orig_encode = cls.encode
    orig_call = cls.__call__
    orig_decode = cls.decode
    orig_batch_decode = cls.batch_decode
    orig_add_tokens = cls.add_tokens
    orig_add_special_tokens = cls.add_special_tokens

    def _tue_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        attach_tuetoken(self, orig_encode=orig_encode, orig_decode=orig_decode)

    def _tue_add_tokens(self, *args, **kwargs):
        added = orig_add_tokens(self, *args, **kwargs)
        if added and self.__dict__.get("_tue_auto") is not None:
            attach_tuetoken(
                self,
                orig_encode=orig_encode,
                orig_decode=orig_decode,
                force_serialize=True,
            )
        return added

    def _tue_add_special_tokens(self, *args, **kwargs):
        added = orig_add_special_tokens(self, *args, **kwargs)
        if added and self.__dict__.get("_tue_auto") is not None:
            attach_tuetoken(
                self,
                orig_encode=orig_encode,
                orig_decode=orig_decode,
                force_serialize=True,
            )
        return added

    def _tue_encode(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        padding=False,
        truncation=None,
        max_length=None,
        stride=0,
        padding_side=None,
        return_tensors=None,
        **kwargs,
    ):
        tue = _get_live_tue(self)
        if (
            tue is not None
            and isinstance(text, str)
            and (text_pair is None or isinstance(text_pair, str))
            and not padding
            and not stride
            and return_tensors is None
            and not kwargs
        ):
            _, trunc_norm = _strategies(False, truncation, max_length)
            if trunc_norm is False:
                return tue.encode(text, text_pair=text_pair, add_special_tokens=bool(add_special_tokens))
            if trunc_norm is True and text_pair is None:
                eff_max = max_length
                if eff_max is None:
                    mml = getattr(self, "model_max_length", None)
                    if isinstance(mml, int) and mml < int(1e15):
                        eff_max = mml
                tue.truncation_side = getattr(self, "truncation_side", "right")
                if eff_max is not None:
                    return tue(
                        text,
                        add_special_tokens=bool(add_special_tokens),
                        truncation=True,
                        max_length=eff_max,
                        return_attention_mask=False,
                    )["input_ids"]
                return tue.encode(text, add_special_tokens=bool(add_special_tokens))

        return orig_encode(
            self,
            text,
            text_pair=text_pair,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            stride=stride,
            padding_side=padding_side,
            return_tensors=return_tensors,
            **kwargs,
        )

    def _tue_call(
        self,
        text=None,
        text_pair=None,
        text_target=None,
        text_pair_target=None,
        add_special_tokens=True,
        padding=False,
        truncation=None,
        max_length=None,
        stride=0,
        is_split_into_words=False,
        pad_to_multiple_of=None,
        padding_side=None,
        return_tensors=None,
        return_token_type_ids=None,
        return_attention_mask=None,
        return_overflowing_tokens=False,
        return_special_tokens_mask=False,
        return_offsets_mapping=False,
        return_length=False,
        verbose=True,
        **kwargs,
    ):
        tue = _get_live_tue(self)
        pad_norm, trunc_norm = _strategies(padding, truncation, max_length)
        rt = getattr(return_tensors, "value", return_tensors)
        # Rows of different lengths make no array: transformers has its own answers.
        ragged = rt is not None and not isinstance(text, str) and (
            pad_norm is False or (pad_norm == "max_length" and not trunc_norm)
        )
        # transformers >= 5.2x passes sanitize_control_tokens=False from
        # apply_chat_template(tokenize=True); False is a plain call.
        fast_kwargs = not kwargs or (
            len(kwargs) == 1 and "sanitize_control_tokens" in kwargs and not kwargs["sanitize_control_tokens"]
        )

        if (
            tue is not None
            and text is not None
            and text_pair is None
            and text_target is None
            and text_pair_target is None
            and pad_norm is not None
            and trunc_norm is not None
            and not ragged
            and stride == 0
            and not is_split_into_words
            and pad_to_multiple_of is None
            and rt in (None, "np", "pt")
            and not return_overflowing_tokens
            and not return_special_tokens_mask
            and not return_offsets_mapping
            and not return_length
            and fast_kwargs
        ):
            is_str = isinstance(text, str)
            is_str_list = (
                isinstance(text, list)
                and len(text) > 0
                and all(isinstance(x, str) for x in text)
            )
            if is_str or is_str_list:
                # Match HF's ValueError when padding is requested without pad_token.
                if pad_norm and self.pad_token_id is None:
                    pass
                else:
                    eff_max = max_length
                    if (trunc_norm or pad_norm == "max_length") and eff_max is None:
                        mml = getattr(self, "model_max_length", None)
                        if isinstance(mml, int) and mml < int(1e15):
                            eff_max = mml
                        elif pad_norm == "max_length":
                            eff_max = None

                    if not (pad_norm == "max_length" and eff_max is None):
                        side = padding_side or getattr(self, "padding_side", "right")
                        tue.padding_side = side
                        tue.truncation_side = getattr(self, "truncation_side", "right")
                        if self.pad_token is not None:
                            tue.pad_token = self.pad_token

                        # Only use fast padded path if pad_token_id matches HF exactly.
                        if pad_norm and tue.pad_token_id != self.pad_token_id:
                            pass
                        else:
                            model_inputs = getattr(self, "model_input_names", ("input_ids", "attention_mask"))
                            want_mask = (
                                bool(return_attention_mask)
                                if return_attention_mask is not None
                                else ("attention_mask" in model_inputs)
                            )
                            want_types = (
                                bool(return_token_type_ids)
                                if return_token_type_ids is not None
                                else ("token_type_ids" in model_inputs)
                            )
                            out = tue(
                                text,
                                add_special_tokens=bool(add_special_tokens),
                                padding=pad_norm,
                                truncation=trunc_norm and (eff_max is not None),
                                max_length=eff_max,
                                return_tensors=rt,
                                return_attention_mask=want_mask,
                                return_token_type_ids=want_types,
                                padding_side=side,
                            )
                            return BatchEncoding(out)

        return orig_call(
            self,
            text=text,
            text_pair=text_pair,
            text_target=text_target,
            text_pair_target=text_pair_target,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            stride=stride,
            is_split_into_words=is_split_into_words,
            pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side,
            return_tensors=return_tensors,
            return_token_type_ids=return_token_type_ids,
            return_attention_mask=return_attention_mask,
            return_overflowing_tokens=return_overflowing_tokens,
            return_special_tokens_mask=return_special_tokens_mask,
            return_offsets_mapping=return_offsets_mapping,
            return_length=return_length,
            verbose=verbose,
            **kwargs,
        )

    def _tue_decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        tue = _get_live_tue(self)
        if tue is not None and not kwargs:
            text = tue.decode(token_ids, skip_special_tokens=bool(skip_special_tokens))
            if _should_cleanup_spaces(self, clean_up_tokenization_spaces):
                return self.clean_up_tokenization(text)
            return text
        return orig_decode(
            self,
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    _WHISPER_DECODE_KEYS = frozenset(
        {"decode_with_timestamps", "time_precision", "segment_size", "output_offsets", "normalize", "basic_normalize", "remove_diacritics"}
    )

    def _tue_batch_decode(
        self,
        sequences,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        tue = _get_live_tue(self)
        if tue is not None:
            if not kwargs:
                texts = tue.batch_decode(sequences, skip_special_tokens=bool(skip_special_tokens))
                if _should_cleanup_spaces(self, clean_up_tokenization_spaces):
                    return [self.clean_up_tokenization(t) for t in texts]
                return texts
            if tue._is_whisper and set(kwargs).issubset(_WHISPER_DECODE_KEYS):
                res = tue.batch_decode(
                    sequences,
                    skip_special_tokens=bool(skip_special_tokens),
                    **kwargs,
                )
                if not kwargs.get("output_offsets") and _should_cleanup_spaces(self, clean_up_tokenization_spaces):
                    return [self.clean_up_tokenization(t) for t in res]
                return res
        return orig_batch_decode(
            self,
            sequences,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    _save_and_set(cls, "__init__", _tue_init)
    _save_and_set(cls, "add_tokens", _tue_add_tokens)
    _save_and_set(cls, "add_special_tokens", _tue_add_special_tokens)
    _save_and_set(cls, "encode", _tue_encode)
    _save_and_set(cls, "__call__", _tue_call)
    _save_and_set(cls, "decode", _tue_decode)
    _save_and_set(cls, "batch_decode", _tue_batch_decode)
    return orig_encode, orig_decode


def _patch_whisper_class(whisper_cls: type) -> None:
    """Accelerate WhisperTokenizerFast.decode and keep set_prefix_tokens synced."""
    if "decode" in whisper_cls.__dict__:
        orig_wh_decode = whisper_cls.decode
        allowed = frozenset(
            {"decode_with_timestamps", "time_precision", "segment_size", "output_offsets", "normalize", "basic_normalize", "remove_diacritics"}
        )

        def _tue_wh_decode(
            self,
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=None,
            **kwargs,
        ):
            tue = _get_live_tue(self)
            if tue is not None and tue._is_whisper and set(kwargs).issubset(allowed):
                res = tue.decode(
                    token_ids,
                    skip_special_tokens=bool(skip_special_tokens),
                    **kwargs,
                )
                if isinstance(res, str) and _should_cleanup_spaces(self, clean_up_tokenization_spaces):
                    return self.clean_up_tokenization(res)
                return res
            return orig_wh_decode(
                self,
                token_ids,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                **kwargs,
            )

        _save_and_set(whisper_cls, "decode", _tue_wh_decode)

    if hasattr(whisper_cls, "set_prefix_tokens"):
        orig_set_prefix = whisper_cls.set_prefix_tokens

        def _tue_set_prefix_tokens(self, language=None, task=None, predict_timestamps=None):
            res = orig_set_prefix(self, language=language, task=task, predict_timestamps=predict_timestamps)
            tue = self.__dict__.get("_tue_auto")
            if tue is not None and tue._is_whisper:
                try:
                    tue.set_prefix_tokens(
                        language=language,
                        task=task,
                        predict_timestamps=predict_timestamps,
                    )
                except Exception:
                    _detach_tuetoken(self)
            return res

        _save_and_set(whisper_cls, "set_prefix_tokens", _tue_set_prefix_tokens)


def patch_transformers() -> bool:
    """Process-globally and idempotently patch HuggingFace ``transformers`` fast
    tokenizers and ``tokenizers.decoders.DecodeStream`` to use ``tuetoken``.

    Returns ``True`` if the patch was applied on this call, or ``False`` if it
    was already active.
    """
    global _PATCHED, _ORIG_DECODE_STREAM, _PATCHED_CLASSES
    with _LOCK:
        if _PATCHED:
            return False

        import tokenizers.decoders as _tok_decoders
        import transformers

        # Collect distinct fast-tokenizer base classes across transformers v4 & v5.
        # Only patch the highest base class(es) not inheriting from another target
        # so `__init__` and methods are never double-wrapped.
        raw_targets = [
            cls
            for cls in (
                getattr(transformers, "TokenizersBackend", None),
                getattr(transformers, "PreTrainedTokenizerFast", None),
            )
            if cls is not None
        ]
        # Deduplicate while preserving order, then drop subclasses of another target.
        unique_targets = list(dict.fromkeys(raw_targets))
        targets = [
            c
            for c in unique_targets
            if not any(other is not c and issubclass(c, other) for other in unique_targets)
        ]
        if not targets:
            raise ImportError(
                "Could not locate PreTrainedTokenizerFast or TokenizersBackend in transformers"
            )

        _ORIG_DECODE_STREAM = getattr(_tok_decoders, "DecodeStream", None)
        if _ORIG_DECODE_STREAM is not None:
            _tok_decoders.DecodeStream = _TuetokenDecodeStream

        for cls in targets:
            _patch_fast_class(cls)

        whisper_cls = getattr(transformers, "WhisperTokenizerFast", None)
        if whisper_cls is not None:
            _patch_whisper_class(whisper_cls)

        _PATCHED_CLASSES = tuple(targets)
        _PATCHED = True
        return True


def unpatch_transformers() -> bool:
    """Restore original ``transformers`` fast tokenizers and ``DecodeStream``.

    Returns ``True`` if a patch was removed, or ``False`` if not patched.
    """
    global _PATCHED, _ORIG_DECODE_STREAM, _PATCHED_CLASSES
    with _LOCK:
        if not _PATCHED:
            return False

        import tokenizers.decoders as _tok_decoders

        for cls, name, had_own, orig in reversed(_SAVED_ATTRS):
            if had_own:
                setattr(cls, name, orig)
            else:
                try:
                    delattr(cls, name)
                except AttributeError:
                    pass
        _SAVED_ATTRS.clear()

        if _ORIG_DECODE_STREAM is not None:
            _tok_decoders.DecodeStream = _ORIG_DECODE_STREAM
            _ORIG_DECODE_STREAM = None

        _PATCHED_CLASSES = ()
        _PATCHED = False
        return True


def is_transformers_patched() -> bool:
    """Return ``True`` if :func:`patch_transformers` is currently active."""
    return _PATCHED
