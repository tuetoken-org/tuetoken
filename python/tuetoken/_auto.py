"""`AutoTokenizer`: the interface of `transformers` on top of the Rust core.

The core (`tuetoken._core.Tokenizer`) finds the special tokens in a text, encodes, cuts,
pads and decodes. Here are the rest of a model's tokenizer, namely the names of the
special tokens, the tokens to put around a text and the chat template, and the options in
the spelling of `transformers`. All of it comes from the model's own files
(`tokenizer.json`, `tokenizer_config.json`, ...), never from its name.
"""
import copy
import functools
import json
import os
import warnings
from . import _chat, _files, _formats, _tiktoken
from ._core import Tokenizer as _Core


def _tok_str(v):
    """A special token in config may be a plain string or an AddedToken dict."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return v.get("content")
    return None


class _Batch(dict):
    """What encoding returns: a dict whose entries are attributes as well (`batch.input_ids`)."""

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"no {name!r} here, only {', '.join(map(str, self))}") from None

    @property
    def data(self):
        """The dict itself."""
        return self

    def to(self, device, **options):
        """Move all tensors to `device`; returns the batch itself."""
        for k, v in self.items():
            if hasattr(v, "to"):
                self[k] = v.to(device, **options)
        return self


_NO_SPECIALS = ([], [])

# Names of special tokens that the files of a model may leave out, because the tokenizer
# class in transformers has them as defaults: (start of the class name, its defaults)
_GPT2_TOKENS = dict.fromkeys(("bos_token", "eos_token", "unk_token"), "<|endoftext|>")
_ROBERTA_TOKENS = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "sep_token": "</s>",
                   "cls_token": "<s>", "pad_token": "<pad>", "mask_token": "<mask>"}
_CLASS_TOKENS = (
    ("GPT2Tokenizer", _GPT2_TOKENS),
    ("CodeGenTokenizer", _GPT2_TOKENS),
    ("GPTNeoXTokenizer", {**_GPT2_TOKENS, "pad_token": "<|padding|>"}),
    ("RobertaTokenizer", _ROBERTA_TOKENS),
    ("BartTokenizer", _ROBERTA_TOKENS),
    ("GemmaTokenizer", {"mask_token": "<mask>"}),
)

_TOKEN_NAMES = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
_CODE_LLAMA_TOKENS = {"prefix_token": "▁<PRE>", "suffix_token": "▁<SUF>", "middle_token": "▁<MID>", "eot_token": "▁<EOT>"}

# These classes fill up short texts on the left, if the config does not say where
_PAD_LEFT = ("LlamaTokenizer", "CodeLlamaTokenizer", "GemmaTokenizer", "CohereTokenizer")
# and only these look at `add_bos_token` and `add_eos_token`
_START_AND_END = (*_PAD_LEFT, "GPTNeoXTokenizer")


def _tokens_of(config):
    """The added tokens that the files next to a tokenizer.json list, as dicts, each with True if
    its flags count more than those in the tokenizer.json."""
    named = [config.get(name) for name in _TOKEN_NAMES]
    for name in ("additional_special_tokens", "extra_special_tokens"):
        more = config.get(name) or ()
        named += more.values() if isinstance(more, dict) else more
    if (config.get("tokenizer_class") or "").startswith("CodeLlamaTokenizer"):
        named += [config.get(name, token) for name, token in _CODE_LLAMA_TOKENS.items()]
    named = {_tok_str(token): token for token in named if _tok_str(token)}
    numbered = config.get("added_tokens_decoder") or {}
    tokens = {token["content"]: ({**token, "special": bool(token.get("special")) or token["content"] in named}, True)
              for _, token in sorted((int(i), token) for i, token in numbered.items()) if token.get("content")}
    older = config.get("added_tokens.json") or {}
    for content in (*sorted(older, key=older.get), *named):
        if content not in tokens:
            flags = named[content] if isinstance(named.get(content), dict) else {}
            tokens[content] = {**flags, "content": content, "special": content in named}, False
    return tokens.values()


# `padding` and `truncation` in the spellings of transformers
_PADDING = {None: False, False: False, "do_not_pad": False, True: True, "longest": True,
            "max_length": "max_length"}
_TRUNCATION = {None: False, False: False, "do_not_truncate": False, True: True, "longest_first": True,
               "only_first": "only_first", "only_second": "only_second"}


def _strategy(table, name, value):
    value = getattr(value, "value", value)  # an enum of transformers
    try:
        return table[value]
    except (KeyError, TypeError):
        known = ", ".join(repr(k) for k in table if isinstance(k, str))
        raise ValueError(f"{name}={value!r}: use True, False or one of {known}") from None


def _share(first, second, most):
    """How many of `most` tokens two texts of these lengths keep. As in Hugging Face's
    tokenizers: only the longer one is cut, unless both have more than half of `most`."""
    short, long = min(first, second), max(first, second)
    if 2 * short > most:
        short, long = most // 2, most - most // 2
    else:
        long = min(long, most - short)
    return (short, long) if first <= second else (long, short)


def _not_here(options):
    """Say it when an option of transformers has no effect here: with an error if the ids
    would be other ones, else with a warning."""
    names = [k for k, v in options.items() if v and k != "verbose"]
    if not names:
        return
    other = ("The tokenizers of transformers support it, also when tuetoken.patch_transformers() "
             "makes them faster.")
    if "split_special_tokens" in names or "is_split_into_words" in names:
        raise ValueError(f"tuetoken.AutoTokenizer has no {', '.join(names)}. {other}")
    warnings.warn(f"tuetoken.AutoTokenizer ignores {', '.join(names)}. {other}", stacklevel=3)


class AutoTokenizer:
    """The tokenizer of a model, with the interface of `transformers.AutoTokenizer`.

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        tok("Hello world")                                  # input_ids, attention_mask
        tok.decode(ids, skip_special_tokens=True)
        tok.apply_chat_template(messages, add_generation_prompt=True)

    It gives the same ids and texts, and takes the same options. What differs:

    - If a model names no token to pad with, its end-of-sequence token is used.
    - Arrays and tensors are always filled up to one length.
    - `vocab_size` counts the added tokens too, like `len(tok)`, and `all_special_ids`
      has every token marked as special, not only those with a name.
    - Texts are decoded as they are; `clean_up_tokenization_spaces` is ignored, as in
      current versions of transformers.
    - The start and end tokens that a config asks for (`add_bos_token`) are added, as in
      transformers 4: a text for DeepSeek begins with BOS. Version 5 leaves them out.
    - Special tokens count wherever they are in a text. If a file marks them as
      `normalized` (older ones of Llama 2), the ids around them can differ, as they do
      from version to version of transformers.
    - The vocabulary cannot be changed, and `pad`, `save_pretrained`, offsets,
      `split_special_tokens` and the `<FILL_ME>` of CodeLlama are missing. For these,
      load the model with `transformers` after `tuetoken.patch_transformers()`.

    Any number of threads can share one tokenizer; copying and pickling work.
    """

    is_fast = True
    # filled by `_post_prefix_suffix`
    _start_and_end = (False, False)
    _ps_cache = None
    _ps_exact = False
    _pair_cache = None
    _token_table_cache = None
    _named_special = ()

    # ---- construction -------------------------------------------------------
    def __init__(self, tokenizer_json, config=None, warmup=None,
                 language=None, task=None, predict_timestamps=None,
                 normalizer_json=None):
        self._cfg = config or {}
        self._normalizer_json = normalizer_json

        # Fast metadata extracted during the single Rust parse (avoids re-parsing
        # the full 12+ MB tokenizer.json in Python; full id<->token dicts are
        # built lazily only if get_vocab/convert_*_to_* are called).
        self._core = _Core(tokenizer_json)
        meta = self._core._auto_meta()
        if not self._cfg.get("tuetoken_as_is"):
            # some tokens of a model are only in its config, and transformers adds them
            known = {content: tuple(map(bool, flags)) for content, _, *flags in meta[0]}
            missing = [token for token, counts in _tokens_of(self._cfg) if token["content"] not in known or (
                counts and known[token["content"]] != tuple(bool(token.get(k)) for k in ("special", "lstrip", "rstrip")))]
            if missing:
                tokenizer_json = _formats.with_added_tokens(tokenizer_json, missing)
                self._core = _Core(tokenizer_json)
                meta = self._core._auto_meta()
        self._tokenizer_json = tokenizer_json
        added_rows, post_json, prepend_scheme, known_ids, alone = meta
        if alone is not None:
            raise ValueError(f"tuetoken has no added tokens with single_word=True, such as {alone!r}")
        self._id_to_token_cache = None
        self._token_to_id_cache = None
        self._added = [
            {"content": c, "id": int(i), "special": sp, "lstrip": ls, "rstrip": rs}
            for (c, i, sp, ls, rs) in added_rows
        ]
        self._added_content_to_id = {}
        self._special_ids = set()
        self._fast_id_to_token = {}
        self._fast_token_to_id = {t: int(i) for (t, i) in known_ids}
        for c, i, sp, _, _ in added_rows:
            ii = int(i)
            self._fast_id_to_token[ii] = c
            self._fast_token_to_id[c] = ii
            self._added_content_to_id[c] = ii
            if sp:
                self._special_ids.add(ii)

        self._post = json.loads(post_json) if post_json else None
        self._prepend_scheme = prepend_scheme

        # special tokens / chat template / limits from tokenizer_config.json
        c = self._cfg
        defaults = self._class_tokens()

        def named(name):
            if name in c:
                return _tok_str(c[name])
            token = defaults.get(name)
            return token if token in self._fast_token_to_id else None

        self.bos_token = named("bos_token")
        self.eos_token = named("eos_token")
        self.unk_token = named("unk_token")
        self.pad_token = named("pad_token") or self.eos_token
        self.sep_token = named("sep_token")
        self.cls_token = named("cls_token")
        self.mask_token = named("mask_token")
        self.chat_template = c.get("chat_template")
        kind = c.get("tokenizer_class") or ""
        flags = c if not kind or kind.startswith(_START_AND_END) else {}
        self._start_and_end = bool(flags.get("add_bos_token")), bool(flags.get("add_eos_token"))
        mml = c.get("model_max_length")
        self.model_max_length = mml if isinstance(mml, int) and mml < int(1e15) else None
        # (DeepSeek's is a "LlamaTokenizer" with byte-level tokens: there transformers takes its general class)
        left = kind.startswith(_PAD_LEFT) and not (kind.startswith("Llama") and prepend_scheme == "none")
        self.padding_side = c.get("padding_side") or ("left" if left else "right")
        self.truncation_side = c.get("truncation_side", "right")
        # Some tokenizers (RoBERTa/BERT family) keep their pad token only in the
        # transformers class default, not any config file. Fall back to the common
        # pad-token surfaces by content (convention, not model name).
        if self.pad_token is None:
            for cand in ("<pad>", "[PAD]", "<|pad|>", "<|endoftext|>"):
                if cand in self._fast_token_to_id:
                    self.pad_token = cand
                    break

        # Hand the added tokens to the Rust core so `encode_special` splits + BPEs a
        # whole chat string in one pass (no Python regex / per-fragment crossing).
        _scheme_map = {"none": 0, "always": 1, "first": 2, "never": 3}
        if self._prepend_scheme not in _scheme_map:
            raise ValueError(
                f"unsupported SentencePiece prepend_scheme {self._prepend_scheme!r}: "
                "tuetoken cannot reproduce this tokenizer"
            )
        scheme = _scheme_map[self._prepend_scheme]
        self._special_scheme = scheme
        self._core.set_special_tokens(
            [a["content"] for a in self._added],
            [int(a["id"]) for a in self._added],
            [bool(a.get("lstrip", False)) for a in self._added],
            [bool(a.get("rstrip", False)) for a in self._added],
            scheme,
        )
        # A token with a name is special even if the file does not mark it
        # (`patch_transformers()` has a tokenizer in which transformers has marked them already).
        names = () if c.get("tuetoken_as_is") else (
            self.bos_token, self.eos_token, self.unk_token, self.pad_token,
            self.sep_token, self.cls_token, self.mask_token)
        self._named_special = tuple(sorted(
            {self._added_content_to_id[t] for t in names if t in self._added_content_to_id} - self._special_ids))
        if self._named_special:
            self._special_ids.update(self._named_special)
            self._core._mark_special(self._named_special)

        # Config-driven Whisper support (timestamps, prefix tokens, prompt strip).
        from . import _whisper as _wh
        self._is_whisper = _wh.is_whisper_tokenizer(self._cfg, self._added_content_to_id)
        self.language = language
        self.task = task
        self.predict_timestamps = bool(predict_timestamps) if predict_timestamps is not None else False
        self._whisper_ts_begin = None
        self._whisper_sop = None
        self._whisper_sot = None
        if self._is_whisper:
            ts0 = self._added_content_to_id.get("<|0.00|>")
            if ts0 is None and self._special_ids:
                ts0 = max(self._special_ids) + 1
            if ts0 is not None:
                self._whisper_ts_begin = int(ts0)
                sop = int(self._added_content_to_id.get("<|startofprev|>", 0xFFFF_FFFF))
                sot = int(self._added_content_to_id.get("<|startoftranscript|>", 0xFFFF_FFFF))
                self._whisper_sop = sop
                self._whisper_sot = sot
                self._core.set_whisper_decode(self._whisper_ts_begin, sop, sot)
            if language is not None or task is not None or predict_timestamps is not None:
                self.set_prefix_tokens(language=language, task=task, predict_timestamps=predict_timestamps)

        if warmup is True:
            self.warmup()
        elif warmup:
            self.warmup(warmup)

    def _class_tokens(self):
        """The special tokens that this kind of tokenizer has if its files name none."""
        cls = self._cfg.get("tokenizer_class")
        if cls:
            return next((tokens for start, tokens in _CLASS_TOKENS if cls.startswith(start)), {})
        # repos of older models do not even name the class
        if (self._post or {}).get("type") == "RobertaProcessing":
            return _ROBERTA_TOKENS
        return _GPT2_TOKENS if list(self._added_content_to_id) == ["<|endoftext|>"] else {}

    def _ensure_vocab_maps(self):
        if self._id_to_token_cache is not None:
            return
        with open(self._tokenizer_json, encoding="utf-8") as f:
            tj = json.load(f)
        id2t = {}
        vocab = tj.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict):
            for tok, i in vocab.items():
                id2t[int(i)] = tok
        for a in self._added:
            id2t[int(a["id"])] = a["content"]
        self._id_to_token_cache = id2t
        self._token_to_id_cache = {t: i for i, t in id2t.items()}

    @property
    def _id_to_token(self):
        self._ensure_vocab_maps()
        return self._id_to_token_cache

    @property
    def _token_to_id(self):
        self._ensure_vocab_maps()
        return self._token_to_id_cache

    def _token_table(self):
        """The token of each id, as a list (None: no such id)."""
        if self._token_table_cache is None:
            tokens = self._id_to_token
            # (a few ids far away are left to the dict)
            size = min(max(tokens, default=-1) + 1, 2 * len(tokens) + 1024)
            self._token_table_cache = list(map(tokens.get, range(size)))
        return self._token_table_cache

    def warmup(self, texts=None, num_threads=0):
        """Do the work of the first calls now, for example before a server starts to
        answer. Never needed for correct results.

        `warmup()` starts the threads; `warmup(texts)` also learns the words of
        typical texts (a few MB are plenty), so that the first real calls are as
        fast as later ones. Returns the number of learned entries.
        """
        return self._core.warmup(texts, num_threads)

    @classmethod
    def from_file(cls, tokenizer_json, config=None, warmup=None,
                  language=None, task=None, predict_timestamps=None,
                  normalizer_json=None):
        """Load a `tokenizer.json` from disk.

        `config` is the model's `tokenizer_config.json`, as a path or a dict: it has
        the names of the special tokens, the chat template and the length limit.
        `language`, `task` and `predict_timestamps` are for Whisper models.
        """
        cfg = None
        if isinstance(config, str):
            with open(config, encoding="utf-8") as f:
                cfg = json.load(f)
        elif isinstance(config, dict):
            cfg = config
        return cls(tokenizer_json, cfg, warmup=warmup, language=language,
                   task=task, predict_timestamps=predict_timestamps,
                   normalizer_json=normalizer_json)

    @classmethod
    def from_tiktoken_model(cls, source, pattern, special_tokens=None, revision=None, warmup=None):
        """Load a tiktoken-format model (ships a `tiktoken.model` rank file + a
        custom split regex, e.g. Kimi-K2) that has no `tokenizer.json`.

        `source` is the path of the file, a directory or a repo id. `pattern` is the
        model's tiktoken split regex — its `pat_str`, found in the model's
        tokenization_*.py (it lives in no config file, so it must be supplied).
        Special tokens default to the repo's tokenizer_config.json. Returns a full
        AutoTokenizer with specials + chat template wired, like `from_pretrained`.
        """
        if not pattern:
            raise ValueError(
                "from_tiktoken_model requires the model's tiktoken split `pattern` "
                "(its pat_str, from the model's tokenization_*.py); it is not stored "
                "in any config file"
            )
        tj_path = _tiktoken.get_tiktoken_model_path(source, pattern, special_tokens, revision)
        cfg = {} if os.path.isfile(source) else _files.read_config(_files.fetcher(source, revision=revision))
        return cls(tj_path, cfg, warmup=warmup)

    @classmethod
    def from_tekken(cls, source, revision=None, warmup=None):
        """Load a Mistral `tekken.json` model (e.g. Devstral-Small, Mistral-Small-3.2,
        Magistral-Small): the path of the file, a directory or a repo id."""
        res = _formats.try_load_tekken_repo(source, revision=revision)
        if res is None:
            raise FileNotFoundError(f"no tekken.json found for {source!r}")
        tj_path, cfg = res
        return cls(tj_path, cfg, warmup=warmup)

    @classmethod
    def from_pretrained(cls, repo_id, revision=None, warmup=None,
                        language=None, task=None, predict_timestamps=None,
                        local_files_only=False, cache_dir=None, token=None, **_):
        """Load the tokenizer of a model: a Hugging Face repo id, or a directory.

            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

        Reads `tokenizer.json`, or `tekken.json`, `tiktoken.model` or `vocab.json` +
        `merges.txt` if there is no such file, and the special tokens and the chat
        template next to it. Repos need `huggingface_hub`; `revision`, `cache_dir`,
        `token` and `local_files_only` are passed on to it. `warmup` may be True or
        sample texts, see `warmup()`. `language`, `task` and `predict_timestamps` are
        for Whisper models.

        Raises an error if tuetoken cannot reproduce the tokenizer exactly.
        """
        fetch = _files.fetcher(repo_id, revision=revision, local_files_only=local_files_only or None,
                               cache_dir=cache_dir, token=token)

        def load(tokenizer_json, config):
            whisper = (config.get("tokenizer_class") or "").startswith("Whisper")
            return cls(tokenizer_json, config, warmup=warmup, language=language, task=task,
                       predict_timestamps=predict_timestamps,
                       normalizer_json=_files.find(fetch, "normalizer.json") if whisper else None)

        tokenizer_json = _files.find(fetch, "tokenizer.json")
        if tokenizer_json is not None:
            return load(tokenizer_json, _files.read_config(fetch))
        found = _formats.load_without_tokenizer_json(repo_id, fetch)
        if found is not None:
            return load(*found)
        if _files.find(fetch, "tiktoken.model"):
            raise ValueError(
                f"{repo_id!r} has a tiktoken.model, but no split pattern could be found for it: use "
                "AutoTokenizer.from_tiktoken_model(repo_id, pattern=<the model's pat_str>)")
        if os.path.isdir(repo_id):
            raise FileNotFoundError(
                f"no tokenizer.json, tekken.json, tiktoken.model or vocab.json with merges.txt in {os.fspath(repo_id)!r}")
        return fetch("tokenizer.json")  # raises the error of Hugging Face

    # ---- token <-> id helpers ----------------------------------------------
    def get_vocab(self):
        """The vocabulary as a dict from token to id, added tokens included."""
        return dict(self._token_to_id)

    def get_added_vocab(self):
        """The tokens added to the vocabulary, such as special tokens: token to id."""
        return dict(self._added_content_to_id)

    def convert_tokens_to_string(self, tokens):
        """The text of a list of tokens, as `tokenize` returns them."""
        ids = list(map(self._token_to_id.get, tokens))
        if None in ids:
            ids = [i for i in ids if i is not None]
        return self._core.decode(ids)

    @property
    def vocab_size(self):
        """Size of the vocabulary, added tokens included (the same as `len(tok)`)."""
        return self._core.n_vocab

    def __len__(self):
        return self._core.n_vocab

    def _id(self, tok):
        if tok is None:
            return None
        tid = self._fast_token_to_id.get(tok)
        if tid is not None:
            return tid
        return self._token_to_id.get(tok)

    @property
    def bos_token_id(self):
        """Id of the beginning-of-sequence token, or None if the model has none."""
        return self._id(self.bos_token)

    @bos_token_id.setter
    def bos_token_id(self, value):
        self.bos_token = None if value is None else self.convert_ids_to_tokens(value)

    @property
    def eos_token_id(self):
        """Id of the end-of-sequence token, or None if the model has none."""
        return self._id(self.eos_token)

    @eos_token_id.setter
    def eos_token_id(self, value):
        self.eos_token = None if value is None else self.convert_ids_to_tokens(value)

    @property
    def pad_token_id(self):
        """Id of the padding token, or None if the model has none."""
        return self._id(self.pad_token)

    @pad_token_id.setter
    def pad_token_id(self, value):
        self.pad_token = None if value is None else self.convert_ids_to_tokens(value)

    @property
    def unk_token_id(self):
        """Id of the unknown token, or None if the model has none."""
        return self._id(self.unk_token)

    @unk_token_id.setter
    def unk_token_id(self, value):
        self.unk_token = None if value is None else self.convert_ids_to_tokens(value)

    @property
    def all_special_ids(self):
        """Ids of all tokens marked as special, in ascending order (transformers lists
        only those with a name, such as the EOS token)."""
        return sorted(self._special_ids)

    @property
    def all_special_tokens(self):
        """All special tokens, in the order of their ids."""
        return [self._fast_id_to_token[i] for i in sorted(self._special_ids)]

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        """The token of an id, or the tokens of a list of ids; None for unknown ids.

        These are the vocabulary's own spellings (`Ġworld`); for text use `decode`.
        """
        if isinstance(ids, int):
            return self._id_to_token.get(ids)
        if type(ids) is list:
            keep = ids
            if skip_special_tokens and not self._special_ids.isdisjoint(ids):
                keep = [i for i in ids if i not in self._special_ids]
            out = self._core._take(self._token_table(), keep)
            if out is not None:
                return out
        out = []
        for i in ids:
            if skip_special_tokens and i in self._special_ids:
                continue
            out.append(self._id_to_token.get(int(i)))
        return out

    def convert_tokens_to_ids(self, tokens):
        """The id of a token, or the ids of a list of tokens. Unknown ones have the id of
        `unk_token`, or None if the model has no such token."""
        if tokens is None:
            return None
        unknown = self.unk_token_id
        if isinstance(tokens, str):
            i = self._id(tokens)
            return unknown if i is None else i
        table = self._token_to_id
        return [table.get(t, unknown) for t in tokens]

    def tokenize(self, text, add_special_tokens=False):
        """Split a text into tokens, in the vocabulary's own spelling (`Ġworld`)."""
        return self.convert_ids_to_tokens(self.encode(text, add_special_tokens=add_special_tokens))

    # ---- core encode (special-token aware) ----------------------------------
    def _encode_pieces(self, text):
        """Special-token-aware encode (no post-processor): one Rust pass that splits
        on the registered added tokens, BPEs each gap, and splices the special ids."""
        return self._core.encode_special(text)

    def _special_id_for(self, name):
        # TemplateProcessing.special_tokens[name].ids, else the configured token
        if self._post:
            pp = self._post
            tables = []
            if pp.get("type") == "Sequence":
                tables = [p for p in pp.get("processors", [])]
            else:
                tables = [pp]
            for p in tables:
                st = p.get("special_tokens") or {}
                if name in st and st[name].get("ids"):
                    return list(st[name]["ids"])
        tid = self._id(name)
        return [tid] if tid is not None else []

    def _apply_post(self, ids_a, ids_b=None):
        """Add special tokens per the model's post_processor. Returns (ids, type_ids)."""
        # find the processor that actually adds specials
        for p in self._post_processors():
            t = p.get("type")
            if t == "TemplateProcessing":
                tmpl = p.get("pair" if ids_b is not None else "single", [])
                ids, types = [], []
                for piece in tmpl:
                    if "SpecialToken" in piece:
                        sid = piece["SpecialToken"]["id"]
                        ti = piece["SpecialToken"].get("type_id", 0)
                        st = (p.get("special_tokens") or {}).get(sid, {})
                        for x in st.get("ids", []):
                            ids.append(x)
                            types.append(ti)
                    elif "Sequence" in piece:
                        which = piece["Sequence"]["id"]
                        ti = piece["Sequence"].get("type_id", 0)
                        seq = ids_a if which == "A" else (ids_b or [])
                        ids.extend(seq)
                        types.extend([ti] * len(seq))
                return ids, types
            if t == "RobertaProcessing":
                cls = self._special_id_for(p.get("cls", ["<s>"])[0] if isinstance(p.get("cls"), list) else "<s>")
                sep = self._special_id_for(p.get("sep", ["</s>"])[0] if isinstance(p.get("sep"), list) else "</s>")
                cls = cls[:1] or [self._id("<s>")]
                sep = sep[:1] or [self._id("</s>")]
                if ids_b is None:
                    ids = cls + ids_a + sep
                else:
                    ids = cls + ids_a + sep + sep + ids_b + sep
                return ids, [0] * len(ids)
            if t == "BertProcessing":
                clsid = self._id("[CLS]")
                sepid = self._id("[SEP]")
                if ids_b is None:
                    ids = [clsid] + ids_a + [sepid]
                    return ids, [0] * len(ids)
                ids = [clsid] + ids_a + [sepid] + ids_b + [sepid]
                types = [0] * (len(ids_a) + 2) + [1] * (len(ids_b) + 1)
                return ids, types
        # No template in the tokenizer.json: some models (DeepSeek) ask for BOS and EOS around
        # each text with `add_bos_token` and `add_eos_token` in their config.
        start, end = self._start_and_end
        bos = [self.bos_token_id] if start and self.bos_token_id is not None else []
        eos = [self.eos_token_id] if end and self.eos_token_id is not None else []
        ids = bos + list(ids_a) + eos
        types = [0] * len(ids)
        if ids_b is not None:
            ids += bos + list(ids_b) + eos
            types += [1] * (len(ids) - len(types))
        return ids, types

    def _post_processors(self):
        pp = self._post or {}
        return pp.get("processors", []) if pp.get("type") == "Sequence" else [pp]

    def _pair_kinds(self):
        """The type ids of a first and a second text, without special tokens."""
        for p in self._post_processors():
            if p.get("type") == "TemplateProcessing":
                kinds = {q["Sequence"]["id"]: q["Sequence"].get("type_id", 0) for q in p.get("pair", []) if "Sequence" in q}
                return [kinds.get("A", 0), kinds.get("B", 1)]
            if p.get("type") == "RobertaProcessing":
                return [0, 0]
        return [0, 1]

    def encode(self, text, text_pair=None, add_special_tokens=True, padding=False,
               truncation=None, max_length=None, return_tensors=None, **ignored):
        """The token ids of a text, or of two texts that belong together.

        Special tokens in the text are recognized. `add_special_tokens` also adds the
        ones the model expects around a text (BOS, EOS), if there are any. The other
        options are those of a normal call, `tok(text)["input_ids"]`.
        """
        if padding or truncation or max_length is not None or return_tensors or ignored:
            if ignored:
                _not_here(ignored)
            return self(text, text_pair, add_special_tokens, padding, truncation, max_length,
                        return_tensors, return_attention_mask=False)["input_ids"]
        if text_pair is None:
            if not add_special_tokens:
                return self._core.encode_special(text)
            prefix, suffix = self._ps_cache or self._post_prefix_suffix()
            if self._ps_exact:
                if not prefix and not suffix:
                    return self._core.encode_special(text)
                return self._core.encode_special_row(text, prefix, suffix, None, False, False)[0]
            ids, _ = self._apply_post(self._encode_pieces(text), None)
            return ids
        ids_a = self._encode_pieces(text)
        ids_b = self._encode_pieces(text_pair)
        if add_special_tokens:
            ids, _ = self._apply_post(ids_a, ids_b)
            return ids
        return ids_a + ids_b

    # ---- Whisper helpers (prefix tokens, timestamps, prompts, normalizers) --
    @property
    def prefix_tokens(self):
        """Whisper: ids that start every sequence (language, task, no timestamps)."""
        if not self._is_whisper:
            raise AttributeError("prefix_tokens is only defined for Whisper tokenizers")
        from . import _whisper as _wh
        return _wh.whisper_prefix_tokens(
            self._added_content_to_id, self.language, self.task, self.predict_timestamps
        )

    def set_prefix_tokens(self, language=None, task=None, predict_timestamps=None):
        """Whisper: set the language ("german" or "de"), the task ("transcribe" or
        "translate") and whether timestamps are wanted. None leaves a setting as it is.
        """
        if not self._is_whisper:
            raise AttributeError("set_prefix_tokens is only defined for Whisper tokenizers")
        from . import _whisper as _wh
        if language is not None:
            self.language = language
        if task is not None:
            self.task = task
        if predict_timestamps is not None:
            self.predict_timestamps = bool(predict_timestamps)
        prefix_ids = self.prefix_tokens
        eos = self.eos_token or "<|endoftext|>"
        eos_id = self.eos_token_id
        self._post = _wh.whisper_post_processor(self._fast_id_to_token, eos, eos_id, prefix_ids)
        self.__dict__.pop("_ps_cache", None)
        self.__dict__.pop("_ps_exact", None)

    def get_decoder_prompt_ids(self, task=None, language=None, no_timestamps=True):
        """Whisper: `(position, id)` of the tokens the decoder has to start with."""
        self.set_prefix_tokens(task=task, language=language, predict_timestamps=not no_timestamps)
        forced = self.prefix_tokens[1:]
        return [(rank + 1, tok) for rank, tok in enumerate(forced)]

    def get_prompt_ids(self, text, return_tensors="np"):
        """Whisper: ids of a prompt that gives the model context (names, spelling)."""
        if not self._is_whisper:
            raise AttributeError("get_prompt_ids is only defined for Whisper tokenizers")
        sop_id = self._added_content_to_id["<|startofprev|>"]
        prompt_ids = self._encode_pieces(" " + text.strip())
        min_special = min(self._special_ids) if self._special_ids else 0
        for x in prompt_ids:
            if x >= min_special:
                tok = self.convert_ids_to_tokens(x)
                raise ValueError(
                    f"Encountered text in the prompt corresponding to disallowed special token: {tok}."
                )
        ids = [sop_id] + prompt_ids
        if return_tensors == "np":
            import numpy as np
            return np.array(ids)
        if return_tensors == "pt":
            import torch
            return torch.tensor(ids)
        return ids

    def timestamp_ids(self, time_precision=0.02):
        """Whisper: ids of the 1,501 timestamp tokens, `<|0.00|>` to `<|30.00|>`."""
        if not self._is_whisper:
            raise AttributeError("timestamp_ids is only defined for Whisper tokenizers")
        return self.convert_tokens_to_ids(["<|%.2f|>" % (i * time_precision) for i in range(1501)])

    def normalize(self, text):
        """Whisper: OpenAI's normalization of English text, for word error rates."""
        from . import _whisper as _wh
        return _wh.english_normalize(text, self._normalizer_json)

    @staticmethod
    def basic_normalize(text, remove_diacritics=False):
        """Whisper: OpenAI's normalization for other languages, for word error rates."""
        from . import _whisper as _wh
        return _wh.basic_normalize(text, remove_diacritics=remove_diacritics)

    def _cleaner(self, normalize, basic_normalize, remove_diacritics):
        """What `decode` does to a text for these options, or None. It gets the text with its
        timestamps, and takes them out like everything else in brackets (as transformers does)."""
        if normalize:
            return self.normalize
        if basic_normalize:
            return functools.partial(self.basic_normalize, remove_diacritics=remove_diacritics)
        return None

    # ---- decode -------------------------------------------------------------
    def decode(self, ids, skip_special_tokens=False, decode_with_timestamps=False,
               output_offsets=False, time_precision=0.02, segment_size=1500,
               normalize=False, basic_normalize=False, remove_diacritics=False, **_):
        """The text of token ids: a list, an array, a tensor or a single id.

        `skip_special_tokens` leaves special tokens out. The other options are for
        Whisper models: `decode_with_timestamps` writes timestamps as `<|1.20|>`,
        `output_offsets` returns a dict with the text and its timed segments, and
        `normalize` / `basic_normalize` clean the text up for word error rates.
        """
        if isinstance(ids, int):
            ids = [ids]
        if type(ids) is list and not (decode_with_timestamps or output_offsets or normalize or basic_normalize):
            return self._core.decode(ids, bool(skip_special_tokens))
        if hasattr(ids, "ndim"):
            # Zero-copy buffer fast path for 1D (or [1, N]) numpy arrays / torch CPU tensors
            # (skips Python `.tolist()` int-boxing completely!).
            if hasattr(ids, "detach"):
                ids = ids.detach().cpu().numpy()
            if ids.ndim == 2 and ids.shape[0] == 1:
                ids = ids[0]
            elif ids.ndim != 1:
                ids = ids.tolist()
        elif hasattr(ids, "tolist"):
            ids = ids.tolist()
            if ids and isinstance(ids[0], list) and len(ids) == 1:
                ids = ids[0]
        elif not isinstance(ids, list):
            ids = self._int_list(ids)
        clean = None if decode_with_timestamps else self._cleaner(normalize, basic_normalize, remove_diacritics)
        text = self._core.decode(
            ids, bool(skip_special_tokens), bool(decode_with_timestamps) or clean is not None,
            float(time_precision), int(segment_size),
        )
        if clean is not None:
            text = clean(text)
        if output_offsets and self._is_whisper and self._whisper_ts_begin is not None:
            from . import _whisper as _wh
            id_list = ids.tolist() if hasattr(ids, "tolist") else ids
            offsets = _wh.whisper_compute_offsets(
                id_list, self._core, self._whisper_ts_begin, float(time_precision), int(segment_size)
            )
            return {"text": text, "offsets": offsets}
        return text

    @staticmethod
    def _int_list(ids):
        ids = list(ids)
        return ids if set(map(type, ids)) <= {int} else [int(i) for i in ids]

    def batch_decode(self, sequences, skip_special_tokens=False, decode_with_timestamps=False,
                     output_offsets=False, time_precision=0.02, segment_size=1500,
                     normalize=False, basic_normalize=False, remove_diacritics=False, **_):
        """`decode` for many sequences, in parallel: a list of texts. Same options."""
        if hasattr(sequences, "ndim"):
            if hasattr(sequences, "detach"):
                sequences = sequences.detach().cpu().numpy()
            if sequences.ndim != 2:
                sequences = sequences.tolist()
        elif hasattr(sequences, "tolist"):
            sequences = sequences.tolist()
        elif sequences and not isinstance(sequences[0], list):
            # rows of a tensor or array are read where they are
            keep = not output_offsets
            rows = []
            for s in sequences:
                if keep and hasattr(s, "detach"):
                    s = s.detach().cpu().numpy()
                if not (keep and getattr(s, "ndim", 0) == 1 and s.dtype.kind in "iu"):
                    s = s.tolist() if hasattr(s, "tolist") else self._int_list(s)
                rows.append(s)
            sequences = rows
        clean = None if decode_with_timestamps else self._cleaner(normalize, basic_normalize, remove_diacritics)
        texts = self._core.decode_batch(
            sequences, 0, bool(skip_special_tokens), bool(decode_with_timestamps) or clean is not None,
            float(time_precision), int(segment_size),
        )
        if clean is not None:
            texts = list(map(clean, texts))
        if output_offsets and self._is_whisper and self._whisper_ts_begin is not None:
            from . import _whisper as _wh
            seq_lists = sequences.tolist() if hasattr(sequences, "tolist") else sequences
            return [
                {
                    "text": t,
                    "offsets": _wh.whisper_compute_offsets(
                        s, self._core, self._whisper_ts_begin, float(time_precision), int(segment_size)
                    ),
                }
                for t, s in zip(texts, seq_lists)
            ]
        return texts

    def decode_stream(self, skip_special_tokens=False, whole_tokens=False):
        """A `DecodeStream`: decodes ids one by one while a model generates them.

        A token may end inside a character, like ` ` plus the first byte of `年`.
        Its finished part is returned at once; with `whole_tokens=True` it waits
        for the rest, as in the `DecodeStream` of Hugging Face tokenizers.
        """
        return self._core.decode_stream(bool(skip_special_tokens), bool(whole_tokens))

    def count_tokens(self, text, add_special_tokens=True):
        """`len(encode(text))`, without building the list."""
        if not add_special_tokens:
            return self._core.count_special_tokens(text)
        prefix, suffix = self._post_prefix_suffix()
        if self._ps_exact:
            return len(prefix) + self._core.count_special_tokens(text) + len(suffix)
        return len(self.encode(text, add_special_tokens=True))

    def count_tokens_batch(self, texts, add_special_tokens=True, num_threads=0):
        """`count_tokens` for many texts, in parallel."""
        if not add_special_tokens:
            return self._core.count_special_tokens_batch(texts, int(num_threads))
        prefix, suffix = self._post_prefix_suffix()
        if self._ps_exact:
            extra = len(prefix) + len(suffix)
            counts = self._core.count_special_tokens_batch(texts, int(num_threads))
            return [c + extra for c in counts] if extra else counts
        return [len(self.encode(t, add_special_tokens=True)) for t in texts]

    def encode_file_to_buffer(self, path, num_threads=0, separator=None, dtype=None):
        """Encode a UTF-8 file in parallel, without reading it into Python first.

        Special tokens in the file are read as plain characters. With `separator`
        the file is split into documents on it. Returns `{"data": ids, "offsets":
        int64}`; the ids of document `i` are `data[offsets[i]:offsets[i + 1]]`.
        """
        return self._core.encode_file_to_buffer(path, int(num_threads), separator, dtype)

    def count_tokens_file(self, path, num_threads=0, separator=None):
        """Count the tokens of a UTF-8 file, read as `encode_file_to_buffer` does: one
        int, or with `separator` a list with the count of every document."""
        return self._core.count_tokens_file(path, int(num_threads), separator)

    def truncate(self, text, max_tokens, side="right", add_special_tokens=False):
        """Cut a text to at most `max_tokens` tokens and return what is left of it.

        `side` says where to cut: "right" keeps the beginning, "left" the end.
        `add_special_tokens=True` leaves room for the tokens that `encode` adds.
        """
        max_tokens = int(max_tokens)
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', not {side!r}")
        if not add_special_tokens:
            return self._core.truncate(text, max_tokens, side, True)
        prefix, suffix = self._post_prefix_suffix()
        if self._ps_exact:
            budget = max(0, max_tokens - len(prefix) - len(suffix))
            return self._core.truncate(text, budget, side, True)
        ids = self.encode(text, add_special_tokens=True)
        if len(ids) <= max_tokens:
            return text
        if max_tokens == 0:
            return ""
        sub = ids[:max_tokens] if side == "right" else ids[-max_tokens:]
        return self.decode(sub, skip_special_tokens=True)

    def chunk_text(self, text, max_tokens, overlap=0, add_special_tokens=False):
        """Split a text into pieces of at most `max_tokens` tokens, for example for
        retrieval. Neighbouring pieces share `overlap` tokens.
        `add_special_tokens=True` leaves room for the tokens that `encode` adds.
        """
        max_tokens = int(max_tokens)
        overlap = int(overlap)
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
        if overlap < 0 or overlap >= max_tokens:
            raise ValueError("overlap must satisfy 0 <= overlap < max_tokens")
        if not add_special_tokens:
            return self._core.chunk_text(text, max_tokens, overlap, True)
        prefix, suffix = self._post_prefix_suffix()
        if self._ps_exact:
            budget = max_tokens - len(prefix) - len(suffix)
            if budget <= 0:
                raise ValueError(
                    f"max_tokens ({max_tokens}) must exceed post-processor special tokens ({len(prefix) + len(suffix)})"
                )
            if overlap >= budget:
                raise ValueError(
                    f"overlap ({overlap}) must be < effective content budget ({budget})"
                )
            return self._core.chunk_text(text, budget, overlap, True)
        return self._core.chunk_text(text, max_tokens, overlap, True)

    def _post_prefix_suffix(self):
        """Special ids the post-processor adds before/after a single sequence
        (computed once via a sentinel; covers TemplateProcessing/Bert/Roberta/
        add_bos/eos — all of which put the content in one contiguous slot)."""
        if self._ps_cache is not None:
            return self._ps_cache
        sentinel = -987654321
        out, _ = self._apply_post([sentinel], None)
        if sentinel in out:
            i = out.index(sentinel)
            ps = (out[:i], out[i + 1:])
            # exact iff the content appears exactly once (prefix + content + suffix)
            self._ps_exact = out.count(sentinel) == 1
        else:
            ps = ([], [])
            self._ps_exact = False
        self._ps_cache = ps
        return ps

    @property
    def add_bos_token(self):
        """Whether each text gets the BOS token before it. It can be changed:
        `tok.add_bos_token = False`."""
        return self.bos_token_id in self._post_prefix_suffix()[0]

    @add_bos_token.setter
    def add_bos_token(self, value):
        self._put_around(bool(value), self.add_eos_token)

    @property
    def add_eos_token(self):
        """Whether each text gets the EOS token after it. It can be changed:
        `tok.add_eos_token = True`."""
        return self.eos_token_id in self._post_prefix_suffix()[1]

    @add_eos_token.setter
    def add_eos_token(self, value):
        self._put_around(self.add_bos_token, bool(value))

    def _put_around(self, bos, eos):
        prefix, suffix = self._post_prefix_suffix()
        if prefix not in ([], [self.bos_token_id]) or suffix not in ([], [self.eos_token_id]):
            raise ValueError("this tokenizer puts other special tokens around a text than BOS and EOS")
        if (bos and self.bos_token_id is None) or (eos and self.eos_token_id is None):
            raise ValueError(f"this tokenizer has no {'BOS' if bos and self.bos_token_id is None else 'EOS'} token")
        self._post, self._start_and_end = None, (bos, eos)
        self._ps_cache = self._pair_cache = None

    def _pair_frame(self):
        """What the post-processor adds to two texts: the ids before, between and
        after them, and the type ids of all of this in order, one for each text.
        None if it does not put them together in this way."""
        if self._pair_cache is None or self._pair_cache[0] is not self._post:
            a, b = -987654321, -987654322
            ids, kinds = self._apply_post([a], [b])
            frame = None
            if ids.count(a) == ids.count(b) == 1 and ids.index(a) < ids.index(b):
                i, j = ids.index(a), ids.index(b)
                parts = (ids[:i], ids[i + 1:j], ids[j + 1:])
                # the same for longer texts
                same = (parts[0] + [a] * 2 + parts[1] + [b] * 3 + parts[2],
                        kinds[:i] + kinds[i:i + 1] * 2 + kinds[i + 1:j] + kinds[j:j + 1] * 3 + kinds[j + 1:])
                if all(isinstance(t, int) and t >= 0 for p in parts for t in p) and self._apply_post([a] * 2, [b] * 3) == same:
                    frame = parts, kinds
            self._pair_cache = self._post, frame
        return self._pair_cache[1]

    # ---- __call__ : padding / truncation / tensors --------------------------
    def _limits(self, padding, truncation, max_length):
        """`padding`, `truncation` and `max_length` as transformers understands them.

        Returns padding (False, True or "max_length"), truncation (False, True,
        "only_first" or "only_second"), and a `max_length` if one of the two needs it.
        """
        if max_length is not None and padding is False and truncation is None:
            truncation = True  # `max_length` alone cuts, too
        padding = _strategy(_PADDING, "padding", padding)
        truncation = _strategy(_TRUNCATION, "truncation", truncation)
        if max_length is None and (truncation or padding == "max_length"):
            max_length = self.model_max_length
            if max_length is None:  # no limit: nothing to cut, nothing to fill up to
                return padding is True, False, None
        if max_length is not None and max_length < 0:
            raise ValueError(f"max_length={max_length}: use 0 or more")
        if max_length == 0 and padding == "max_length":
            padding = False  # nothing to fill up
        return padding, truncation, max_length

    def __call__(self, text, text_pair=None, add_special_tokens=True, padding=False,
                 truncation=None, max_length=None, return_tensors=None,
                 return_attention_mask=True, return_token_type_ids=False,
                 padding_side=None, pad_to_multiple_of=None, **ignored):
        """Encode one text or a batch, as models take it: a dict with `input_ids` and
        `attention_mask`, which are attributes as well.

            tok("Hello world").input_ids
            tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")

        - `text_pair`: second text(s), for models that take two.
        - `padding`: True fills rows up to the longest one, "max_length" to
          `max_length`. `pad_to_multiple_of` rounds the width up, `padding_side`
          ("left", "right") is where to fill up if not on the tokenizer's own side.
        - `truncation`: True cuts rows to `max_length` tokens, special tokens
          included; of two texts the longer one is cut first ("only_first" and
          "only_second" cut only that one).
        - `max_length`: without it, the model's own limit counts
          (`model_max_length`). Given alone, it cuts like `truncation=True`.
        - `return_tensors`: None for lists, "np" for NumPy arrays, "pt" for PyTorch.
          Rows of an array have one length, so they are always filled up.

        Names and results are those of transformers. An option of transformers that is
        not listed here (`return_offsets_mapping`, `stride`, ...) has no effect, and a
        warning says so; one that changes the ids (`split_special_tokens`) is an error.
        """
        if ignored:
            _not_here(ignored)
        if padding or truncation or max_length is not None:
            padding, truncation, max_length = self._limits(padding, truncation, max_length)
            if truncation == "only_first" and text_pair is None:
                truncation = True
        cut_left = self.truncation_side == "left"
        single = isinstance(text, str)
        if (single and text_pair is None and return_tensors is None and not padding and not return_token_type_ids
                and truncation != "only_second"):
            # one text, one row: a single Rust call
            prefix, suffix = (self._ps_cache or self._post_prefix_suffix()) if add_special_tokens else _NO_SPECIALS
            if self._ps_exact or not add_special_tokens:
                budget = max(0, max_length - len(prefix) - len(suffix)) if truncation else None
                if return_attention_mask:
                    ids, mask = self._core.encode_special_row(text, prefix, suffix, budget, cut_left, True)
                    return _Batch({"input_ids": ids, "attention_mask": mask})
                return _Batch({"input_ids": self._core.encode_special_row(text, prefix, suffix, budget, cut_left, False)[0]})

        if return_tensors is not None and return_tensors not in ("np", "pt"):
            raise ValueError(f"return_tensors={return_tensors!r}: use None (lists), 'np' or 'pt'")
        matrix = return_tensors is not None
        pad_left = (padding_side or self.padding_side) == "left"
        pad_id = self.pad_token_id or 0
        texts = [text] if single else (text if type(text) is list else list(text))
        pairs = ([text_pair] if single else list(text_pair)) if text_pair is not None else [None] * len(texts)
        # "only_first", "only_second" and other widths take the general path at the end
        simple = truncation in (False, None, True) and not (padding and pad_to_multiple_of)

        out = None
        if simple and text_pair is None:
            prefix, suffix = self._post_prefix_suffix() if add_special_tokens else _NO_SPECIALS
            exact = not add_special_tokens or self._ps_exact  # special tokens only around the text
            if exact and matrix and (truncation or padding != "max_length"):
                # arrays: encoding, special tokens, truncation, padding and mask in one Rust pass
                out = self._core.encode_special_padded(
                    texts, prefix, suffix, max_length, pad_id, bool(truncation), padding == "max_length",
                    pad_left, cut_left, 0)
                if return_token_type_ids:
                    import numpy as np
                    out["token_type_ids"] = np.zeros_like(out["input_ids"])
                if not return_attention_mask:
                    del out["attention_mask"]
            elif exact and not padding and not matrix:
                # lists of different lengths: one Rust pass
                budget = max(0, max_length - len(prefix) - len(suffix)) if truncation else None
                ids, masks = self._core.encode_special_post_masked(
                    texts, list(prefix), list(suffix), budget, cut_left, bool(return_attention_mask), 0)
                out = {"input_ids": ids}
                if return_attention_mask:
                    out["attention_mask"] = masks
                if return_token_type_ids:
                    out["token_type_ids"] = [[0] * len(q) for q in ids]
        if simple and out is None:
            # two texts per row, and rows filled up: one Rust pass as well
            frame = None
            if text_pair is None:
                if exact:
                    frame = (prefix, [], suffix), [0] * (len(prefix) + len(suffix) + 2)
            elif len(texts) == len(pairs) and not any(p is None for p in pairs):
                frame = self._pair_frame() if add_special_tokens else (([], [], []), self._pair_kinds())
            if frame is not None:
                parts, kinds = frame
                budget = max(0, max_length - sum(map(len, parts))) if truncation else None
                pad = (pad_id, max_length if padding == "max_length" else 0, pad_left) if padding or matrix else None
                rows = self._core.encode_special_rows(
                    texts, None if text_pair is None else pairs, parts, kinds, budget, cut_left, pad,
                    bool(return_attention_mask), bool(return_token_type_ids), matrix)
                out = {k: v for k, v in zip(("input_ids", "attention_mask", "token_type_ids"), rows) if v is not None}
        if out is None:
            out = self._call_general(texts, pairs, add_special_tokens, padding, truncation, max_length, pad_id, pad_left,
                                     pad_to_multiple_of, matrix)
            if not return_attention_mask:
                del out["attention_mask"]
            if not return_token_type_ids:
                del out["token_type_ids"]
        if return_token_type_ids and return_attention_mask:
            out["attention_mask"] = out.pop("attention_mask")  # last, as in transformers

        if return_tensors == "pt":
            import torch
            return _Batch({k: torch.as_tensor(v) for k, v in out.items()})
        if single and not matrix:
            return _Batch({k: v[0] for k, v in out.items()})
        return _Batch(out)

    def _call_general(self, texts, pairs, add_special_tokens, padding, truncation, max_length, pad_id, pad_left,
                      multiple, matrix):
        """Everything the fast paths of `__call__` leave out: texts with and without a
        second one in the same batch, "only_first" and "only_second", widths that are
        rounded up, and post-processors that put special tokens into the text."""
        cut_left = self.truncation_side == "left"

        def keep(ids, n):
            return ids if n >= len(ids) else ids[len(ids) - n:] if cut_left else ids[:n]

        if len(texts) != len(pairs):
            raise ValueError(f"{len(texts)} texts, but {len(pairs)} in text_pair")
        firsts = self._core.encode_special_batch(texts, 0)
        seconds = [None if p is None else self._core.encode_special(p) for p in pairs]
        ids, types = [], []
        for a, b in zip(firsts, seconds):
            if truncation:
                # only the texts are cut: the special tokens around them stay
                most = max_length
                if add_special_tokens:
                    most -= len(self._apply_post([], None if b is None else [])[0])
                x, y = len(a), len(b or ())
                if most <= 0:
                    a, b = [], None if b is None else []
                elif x + y > most:
                    if truncation is not True:
                        target, other = (x, y) if truncation == "only_first" else (y, x)
                        if target <= x + y - most:
                            raise ValueError(f"truncation={truncation!r}: that text is too short to cut the row to "
                                             f"max_length={max_length}")
                        a, b = (keep(a, most - other), b) if truncation == "only_first" else (a, keep(b, most - other))
                    elif b is None:
                        a = keep(a, most)
                    else:
                        a, b = (keep(t, n) for t, n in zip((a, b), _share(x, y, most)))
            if add_special_tokens:
                row, kind = self._apply_post(a, b)
            else:
                first, second = (0, 0) if b is None else self._pair_kinds()
                row, kind = a + (b or []), [first] * len(a) + [second] * len(b or [])
            ids.append(row)
            types.append(kind)
        masks = [[1] * len(r) for r in ids]
        if padding or matrix:
            width = max_length if padding == "max_length" else max(map(len, ids), default=0)
            if padding and multiple:
                if truncation and max_length % multiple:
                    raise ValueError(f"max_length={max_length} is not a multiple of pad_to_multiple_of={multiple}")
                width = -(-width // multiple) * multiple
            for rows, fill in ((ids, pad_id), (masks, 0), (types, 0)):
                for k, r in enumerate(rows):
                    more = [fill] * (width - len(r))
                    rows[k] = more + r if pad_left else r + more
        out = {"input_ids": ids, "attention_mask": masks, "token_type_ids": types}
        if matrix:
            if len({len(r) for r in ids}) > 1:
                raise ValueError("rows of different lengths make no array: use padding and truncation")
            import numpy as np
            out = {k: np.array(v, dtype=np.int64).reshape(len(v), len(v[0]) if v else 0) for k, v in out.items()}
        return out

    # ---- chat templates -----------------------------------------------------
    def get_chat_template(self, chat_template=None, tools=None):
        """The chat template as text: the model's own one, or `chat_template`, which may
        also be the name of one if the model has several."""
        own = self.chat_template
        if isinstance(own, list):
            own = {t["name"]: t["template"] for t in own}
        if isinstance(own, dict):
            name = chat_template
            if name is None:
                name = "tool_use" if tools is not None and "tool_use" in own else "default"
                if name not in own:
                    raise ValueError(f"this model has several chat templates and no default: name one of {sorted(own)}")
            return own.get(name, chat_template)
        if not (chat_template or own):
            raise ValueError("this tokenizer has no chat_template")
        return chat_template or own

    def apply_chat_template(self, conversation, tools=None, add_generation_prompt=False,
                            tokenize=True, padding=False, truncation=False, max_length=None,
                            return_tensors=None, return_dict=True, documents=None, chat_template=None,
                            continue_final_message=False, tokenizer_kwargs=None, **kwargs):
        """Turn a conversation (or a batch of them) into the model's input, with the
        chat template that comes with the model.

            messages = [{"role": "user", "content": "Hi!"}]
            tok.apply_chat_template(messages, add_generation_prompt=True)

        - `add_generation_prompt`: end with the start of the assistant's answer.
        - `continue_final_message`: leave the last message open, so that the model goes
          on with it.
        - `tools`: JSON schemas, or functions with type hints and a docstring (these need
          `transformers`). `documents`: dicts with a title and a text. Both are for
          templates that support them.
        - `chat_template`: another template, or the name of one if the model has several.
        - `tokenize=False` returns the text instead of ids.
        - `return_dict=False` returns only the ids, without the attention mask.
        - `padding`, `truncation`, `max_length`, `return_tensors`: as in a normal call;
          `tokenizer_kwargs` has more options for it.

        All other keywords are passed on to the template (`enable_thinking=False`).
        Needs `jinja2`.
        """
        if kwargs or "sanitize_control_tokens" in self._cfg:
            mask = kwargs.pop("return_assistant_tokens_mask", False)
            if kwargs.pop("sanitize_control_tokens", tokenize and self._cfg.get("sanitize_control_tokens")) or mask:
                raise ValueError("tuetoken.AutoTokenizer has no return_assistant_tokens_mask and no "
                                 "sanitize_control_tokens. The tokenizers of transformers support them, also when "
                                 "tuetoken.patch_transformers() makes them faster.")
        template = self.get_chat_template(chat_template, tools)
        tokens = (self.bos_token, self.eos_token, self.unk_token, self.sep_token, self.pad_token, self.cls_token,
                  self.mask_token)
        prompt, fast = bool(add_generation_prompt), None
        if tools is None and documents is None and not continue_final_message and not kwargs:
            fast = _chat.learn(template, tokens)
        batch = isinstance(conversation, (list, tuple)) and len(conversation) > 0 and (
            isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages"))
        texts = []
        for chat in conversation if batch else [conversation]:
            text = None if fast is None else fast(chat, prompt)
            if text is None:
                text = _chat.render(template, tokens, chat, tools, documents, prompt, continue_final_message, kwargs)
            texts.append(text)
        texts = texts if batch else texts[0]
        if not tokenize:
            return texts
        # (the template has put in the special tokens)
        options = dict(tokenizer_kwargs) if tokenizer_kwargs else {}
        mask = options.pop("return_attention_mask", True) if options else True
        out = self(texts, None, False, padding, truncation, max_length, return_tensors, mask and return_dict, **options)
        return out if return_dict else out["input_ids"]

    def _restore_core_state(self):
        """After unpickling: tell the core again which tokens are special. It only knows
        what is in the tokenizer.json."""
        scheme = getattr(self, "_special_scheme", None)
        if scheme is None:
            scheme = {"none": 0, "always": 1, "first": 2, "never": 3}.get(
                getattr(self, "_prepend_scheme", "none"), 0
            )
            self._special_scheme = scheme
        self._core.set_special_tokens(
            [a["content"] for a in self._added],
            [int(a["id"]) for a in self._added],
            [bool(a.get("lstrip", False)) for a in self._added],
            [bool(a.get("rstrip", False)) for a in self._added],
            scheme,
        )
        if self._named_special:
            self._core._mark_special(self._named_special)
        if getattr(self, "_is_whisper", False) and self._whisper_ts_begin is not None:
            sop = getattr(self, "_whisper_sop", None)
            sot = getattr(self, "_whisper_sot", None)
            if sop is None:
                sop = int(self._added_content_to_id.get("<|startofprev|>", 0xFFFF_FFFF))
            if sot is None:
                sot = int(self._added_content_to_id.get("<|startoftranscript|>", 0xFFFF_FFFF))
            self._core.set_whisper_decode(self._whisper_ts_begin, sop, sot)

    def _variant(self, **changes):
        """The same tokenizer with other attributes. Both share the core."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.__dict__.update(changes)
        if "_post" in changes:
            for name in ("_ps_cache", "_ps_exact", "_pair_cache"):
                new.__dict__.pop(name, None)
        return new

    def __getstate__(self):
        # Without what is made on demand: a copy makes it again, and the pickle of a tokenizer
        # does not depend on what it was used for (`datasets` looks for that).
        state = self.__dict__.copy()
        for name in ("_token_table_cache", "_pair_cache", "_ps_cache", "_ps_exact"):
            state.pop(name, None)
        state["_id_to_token_cache"] = state["_token_to_id_cache"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._restore_core_state()

    def __deepcopy__(self, memo):
        new = object.__new__(type(self))
        memo[id(self)] = new
        state = self.__getstate__()
        # Any number of threads can use one core, so the copy shares it: a pool of copies (as in
        # vLLM) takes no more memory, and all of them know the words that one has seen.
        core = state.pop("_core")
        new.__dict__.update(copy.deepcopy(state, memo), _core=core)
        return new

    def __repr__(self):
        return f"AutoTokenizer(vocab_size={self.vocab_size}, core={self._core!r})"
