"""Converters for HuggingFace BPE tokenizer formats that do not ship `tokenizer.json`.

Currently supports:
  1. Mistral `tekken.json` (v3-v13+, used by Devstral-Small, Mistral-Small-3.2,
     Magistral-Small, Pixtral, Voxtral, etc.) — pure Python, zero `mistral_common`
     dependency; converts to a cached `tokenizer.json` that hits tuetoken's full
     SIMD CamelCase fast path.
  2. Legacy ByteLevel BPE (`vocab.json` + `merges.txt`, e.g. `facebook/opt-125m`
     and older GPT-2/RoBERTa/BART/CodeGen repos) — strictly fail-closed unless
     the repo metadata confirms a standard ByteLevel BPE configuration.
"""

import base64
import functools
import json
import os

from . import _tiktoken
from ._files import converted, fetcher, find, key_of, read_config, read_json
from ._tiktoken import _bytes_to_str

# Standard special tokens for Tekken <= v7 (when `special_tokens` is omitted
# from `tekken.json`). Mirrors `mistral_common.tokens.tokenizers.tekken`.
_TEKKEN_V7_SPECIALS = (
    (0, "<unk>"),
    (1, "<s>"),
    (2, "</s>"),
    (3, "[INST]"),
    (4, "[/INST]"),
    (5, "[AVAILABLE_TOOLS]"),
    (6, "[/AVAILABLE_TOOLS]"),
    (7, "[TOOL_RESULTS]"),
    (8, "[/TOOL_RESULTS]"),
    (9, "[TOOL_CALLS]"),
    (10, "[IMG]"),
    (11, "<pad>"),
    (12, "[IMG_BREAK]"),
    (13, "[IMG_END]"),
    (14, "[PREFIX]"),
    (15, "[MIDDLE]"),
    (16, "[SUFFIX]"),
    (17, "[SYSTEM_PROMPT]"),
    (18, "[/SYSTEM_PROMPT]"),
    (19, "[TOOL_CONTENT]"),
)


def _bpe_merge_fast(token_bytes, ranks):
    """Reconstruct the final BPE merge (left, right) for `token_bytes`."""
    if len(token_bytes) == 2:
        return (token_bytes[:1], token_bytes[1:])
    parts = [bytes([b]) for b in token_bytes]
    while len(parts) > 2:
        best_rank = None
        best_idx = -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
        parts.pop(best_idx + 1)
    if len(parts) == 2:
        return (parts[0], parts[1])
    return None


def _parse_tekken_specials(raw):
    """Return ordered list of `(rank, token_str)` of length `default_num_special_tokens`."""
    cfg = raw["config"]
    num_special = int(cfg["default_num_special_tokens"])
    spec_list = raw.get("special_tokens")
    if spec_list is None:
        specials = [(r, s) for r, s in _TEKKEN_V7_SPECIALS if r < num_special]
    else:
        specials = [(int(s["rank"]), s["token_str"]) for s in spec_list]
    seen = {r for r, _ in specials}
    for i in range(num_special):
        if i not in seen:
            specials.append((i, f"<SPECIAL_{i}>"))
    specials.sort(key=lambda x: x[0])
    return specials


def build_tekken_tokenizer_json(raw):
    """Convert a parsed `tekken.json` dict to `(tokenizer_json_dict, default_cfg)`."""
    cfg = raw["config"]
    pattern = cfg["pattern"]
    vocab_size = int(cfg["default_vocab_size"])
    num_special = int(cfg["default_num_special_tokens"])
    inner_vocab_size = vocab_size - num_special

    raw_vocab = raw["vocab"][:inner_vocab_size]
    ranks = {}
    ordered_bytes = []
    for entry in raw_vocab:
        tb = base64.b64decode(entry["token_bytes"])
        rk = int(entry["rank"])
        ranks[tb] = rk
        ordered_bytes.append((rk, tb))
    ordered_bytes.sort(key=lambda x: x[0])

    # Build ByteLevel vocab (BPE tokens live at id = rank + num_special)
    b2u_str = {}
    vocab = {}
    for rk, tb in ordered_bytes:
        s = _bytes_to_str(tb)
        b2u_str[tb] = s
        vocab[s] = rk + num_special

    # Reconstruct merges in ascending rank order
    merges = []
    for rk, tb in ordered_bytes:
        if len(tb) <= 1:
            continue
        pair = _bpe_merge_fast(tb, ranks)
        if pair is not None:
            merges.append(f"{b2u_str[pair[0]]} {b2u_str[pair[1]]}")

    specials = _parse_tekken_specials(raw)
    added_tokens = []
    spec_by_str = {}
    for sid, content in specials:
        spec_by_str[content] = sid
        if content not in vocab:
            vocab[content] = sid
        added_tokens.append({
            "id": sid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    # `<s>` before a text and nothing after it, as in transformers 5 with mistral-common
    bos_id = spec_by_str.get("<s>")
    post_processor = None
    if bos_id is not None:
        post_processor = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<s>", "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [bos_id], "tokens": ["<s>"]}},
        }

    tj = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": post_processor,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "added_tokens": added_tokens,
    }

    names = {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}
    default_cfg = {name: token for name, token in names.items() if token in spec_by_str}
    default_cfg["padding_side"] = "left"
    return tj, default_cfg


def get_tekken_tokenizer_path(tekken_path, cache_dir=None):
    """Convert a local `tekken.json` to a cached `tokenizer.json`.

    Returns `(cached_tokenizer_json_path, default_cfg_dict)`.
    """
    key = key_of([tekken_path], "v2")

    @functools.lru_cache(maxsize=None)
    def make():
        with open(tekken_path, encoding="utf-8") as f:
            return build_tekken_tokenizer_json(json.load(f))

    tj_path = converted(f"tekken_{key}.json", lambda: make()[0], cache_dir)
    with open(converted(f"tekken_{key}.cfg.json", lambda: make()[1], cache_dir), encoding="utf-8") as f:
        return tj_path, json.load(f)


# --- Legacy vocab.json + merges.txt (OPT, GPT-2, RoBERTa, BART, CodeGen) ----

_LEGACY_BYTELEVEL_CLASSES = {
    "GPT2Tokenizer",
    "GPT2TokenizerFast",
    "RobertaTokenizer",
    "RobertaTokenizerFast",
    "BartTokenizer",
    "BartTokenizerFast",
    "CodeGenTokenizer",
    "CodeGenTokenizerFast",
    "OPTTokenizer",
    "WhisperTokenizer",
    "WhisperTokenizerFast",
}

_LEGACY_BYTELEVEL_MODEL_TYPES = {"gpt2", "roberta", "bart", "opt", "codegen", "whisper"}


def _tok_content(v):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return v.get("content")
    return None


def try_load_legacy_bpe_repo(repo_id, revision=None, cache_dir=None, fetch=None):
    """Best-effort converter for HF repos (or local directories) shipping
    `vocab.json` + `merges.txt` without `tokenizer.json` (e.g. `facebook/opt-125m`
    or legacy/fine-tuned Whisper repos).

    Strictly fail-closed: returns `None` unless the repo metadata unambiguously
    identifies a standard ByteLevel BPE model.
    """
    fetch = fetch or fetcher(repo_id, revision=revision)
    vocab_path = find(fetch, "vocab.json")
    merges_path = vocab_path and find(fetch, "merges.txt")
    if merges_path is None:
        return None

    cfg = read_config(fetch)
    tok_cls = cfg.get("tokenizer_class") or ""
    model_type = (read_json(fetch, "config.json").get("model_type") or "").lower()
    if tok_cls not in _LEGACY_BYTELEVEL_CLASSES and model_type not in _LEGACY_BYTELEVEL_MODEL_TYPES:
        return None

    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    if not isinstance(vocab, dict) or "\u0120" not in vocab:
        return None

    whisper = model_type == "whisper" or tok_cls.startswith("Whisper")
    key = key_of([vocab_path, merges_path], "v4", model_type, {k: v for k, v in cfg.items() if k != "chat_template"})
    return converted(f"legacy_bpe_{key}.json", lambda: _legacy_json(vocab, merges_path, cfg, model_type, tok_cls, whisper), cache_dir), cfg


def _legacy_json(vocab, merges_path, cfg, model_type, tok_cls, whisper):
    merges = []
    with open(merges_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#version"):
                continue
            merges.append(line)

    # {token: (id, special, single_word, lstrip, rstrip, normalized)}
    added_map = {}
    for content, tid in (cfg.get("added_tokens.json") or {}).items():
        # Whisper's are special, but not the timestamps (`<|0.00|>`)
        timestamp = content.startswith("<|") and content.endswith("|>") and "." in content
        added_map[content] = (int(tid), whisper and not timestamp, False, False, False, False)
    for sid, info in (cfg.get("added_tokens_decoder") or {}).items():
        if isinstance(info, dict) and info.get("content"):
            added_map[info["content"]] = (
                int(sid),
                bool(info.get("special", False)),
                bool(info.get("single_word", False)),
                bool(info.get("lstrip", False)),
                bool(info.get("rstrip", False)),
                bool(info.get("normalized", False)),
            )

    for field in ("bos_token", "eos_token", "unk_token", "pad_token", "cls_token", "sep_token", "mask_token"):
        c = _tok_content(cfg.get(field))
        if c and c in vocab and c not in added_map:
            added_map[c] = (int(vocab[c]), True, False, False, False, False)
    for item in cfg.get("additional_special_tokens") or []:
        c = _tok_content(item)
        if c and c in vocab and c not in added_map:
            added_map[c] = (int(vocab[c]), True, False, False, False, False)

    added_tokens = [
        {
            "id": tid,
            "content": content,
            "single_word": sw,
            "lstrip": ls,
            "rstrip": rs,
            "normalized": nm,
            "special": is_spec,
        }
        for content, (tid, is_spec, sw, ls, rs, nm) in sorted(added_map.items(), key=lambda x: x[1][0])
    ]

    add_prefix_space = bool(cfg.get("add_prefix_space", False))
    post_processor = None
    if whisper:
        sot = added_map.get("<|startoftranscript|>")
        nts = added_map.get("<|notimestamps|>")
        eot_tok = _tok_content(cfg.get("eos_token")) or "<|endoftext|>"
        eot_id = added_map[eot_tok][0] if eot_tok in added_map else vocab.get(eot_tok)
        if sot is not None and nts is not None and eot_id is not None:
            from . import _whisper as _wh
            id2t = {sot[0]: "<|startoftranscript|>", nts[0]: "<|notimestamps|>", int(eot_id): eot_tok}
            post_processor = _wh.whisper_post_processor(id2t, eot_tok, int(eot_id), [sot[0], nts[0]])
    elif model_type == "opt":
        bos = _tok_content(cfg.get("bos_token")) or "</s>"
        if cfg.get("add_bos_token", True) and bos in vocab:
            post_processor = {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": bos, "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                ],
                "pair": [
                    {"SpecialToken": {"id": bos, "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": bos, "type_id": 1}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                ],
                "special_tokens": {
                    bos: {"id": bos, "ids": [int(vocab[bos])], "tokens": [bos]},
                },
            }
    elif model_type in ("roberta", "bart") or tok_cls.startswith(("Roberta", "Bart")):
        cls_t = _tok_content(cfg.get("cls_token")) or "<s>"
        sep_t = _tok_content(cfg.get("sep_token")) or "</s>"
        if cls_t in vocab and sep_t in vocab:
            post_processor = {
                "type": "RobertaProcessing",
                "cls": [cls_t, int(vocab[cls_t])],
                "sep": [sep_t, int(vocab[sep_t])],
                "trim_offsets": True,
                "add_prefix_space": add_prefix_space,
            }

    return {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": add_prefix_space,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": post_processor,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "added_tokens": added_tokens,
    }


def try_load_tekken_repo(source, revision=None, cache_dir=None, fetch=None):
    """Convert a `tekken.json` to a cached `tokenizer.json`. `source` is the path of the file, a
    directory or a repo id. Returns `(tj_path, cfg_dict)`, or `None` if there is no such file."""
    if os.path.isfile(source):
        return get_tekken_tokenizer_path(source, cache_dir=cache_dir)
    fetch = fetch or fetcher(source, revision=revision)
    path = find(fetch, "tekken.json")
    if path is None:
        return None
    tj_path, default_cfg = get_tekken_tokenizer_path(path, cache_dir=cache_dir)
    return tj_path, {**default_cfg, **read_config(fetch)}


def with_added_tokens(tokenizer_json, tokens, cache_dir=None):
    """The path of a copy of a tokenizer.json that also has these added tokens (dicts with
    `content` and the flags). Ids are given as by `add_tokens` of Hugging Face's tokenizers."""
    def make():
        with open(tokenizer_json, encoding="utf-8") as f:
            tj = json.load(f)
        vocab = tj["model"]["vocab"]
        added = {token["content"]: token for token in tj.get("added_tokens") or []}
        new_id = max([len(vocab)] + [token["id"] + 1 for token in added.values()])
        for token in tokens:
            content, special = token["content"], bool(token.get("special"))
            i = added[content]["id"] if content in added else vocab.get(content)
            if i is None:
                i, new_id = new_id, new_id + 1
            flags = {name: bool(token.get(name)) for name in ("single_word", "lstrip", "rstrip")}
            added[content] = {"id": i, "content": content, **flags, "special": special,
                              "normalized": bool(token.get("normalized", not special))}
        tj["added_tokens"] = sorted(added.values(), key=lambda token: token["id"])
        return tj

    return converted(f"added_{key_of([tokenizer_json], 'v1', tokens)}.json", make, cache_dir)


def load_without_tokenizer_json(source, fetch, cache_dir=None):
    """`(tj_path, cfg_dict)` for a model that has other files instead of a `tokenizer.json`:
    `tekken.json`, `tiktoken.model`, or `vocab.json` + `merges.txt`. `None` if it has none of them."""
    found = try_load_tekken_repo(source, cache_dir=cache_dir, fetch=fetch)
    if found is None and find(fetch, "tiktoken.model"):
        pattern = _tiktoken.tiktoken_pattern_from_repo(source, fetch=fetch)
        if pattern is not None:
            path = _tiktoken.get_tiktoken_model_path(source, pattern, cache_dir=cache_dir, fetch=fetch)
            found = path, read_config(fetch)
    return found or try_load_legacy_bpe_repo(source, cache_dir=cache_dir, fetch=fetch)


def resolve_non_json_repo(repo_id, revision=None, cache_dir=None):
    """For `Tokenizer.from_pretrained`, if Hugging Face has no `tokenizer.json` for `repo_id`: the
    path of one that was made from other files, or the one in the directory `repo_id`, or `None`."""
    fetch = fetcher(repo_id, revision=revision)
    if os.path.isdir(repo_id) and find(fetch, "tokenizer.json"):
        return fetch("tokenizer.json")
    found = load_without_tokenizer_json(repo_id, fetch, cache_dir)
    return found and found[0]
