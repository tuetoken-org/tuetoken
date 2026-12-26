"""Tests for tuetoken.patch_transformers(), DecodeStream shim, and vLLM plugin."""

from __future__ import annotations

import copy
import glob
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import huggingface_hub
import tokenizers
import transformers
from transformers import AutoTokenizer as HFAutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding

import tuetoken
from tuetoken import (
    attach_tuetoken,
    is_transformers_patched,
    patch_transformers,
    unpatch_transformers,
)
from tuetoken import _vllm


def _find_cached_model_dir(pattern: str) -> str | None:
    root = huggingface_hub.constants.HF_HUB_CACHE
    matches = sorted(glob.glob(os.path.join(root, f"models--{pattern}", "snapshots", "*")))
    for d in matches:
        if os.path.isfile(os.path.join(d, "tokenizer.json")) and os.path.isfile(
            os.path.join(d, "tokenizer_config.json")
        ):
            # Verify stock HF AutoTokenizer can load this local snapshot offline.
            try:
                HFAutoTokenizer.from_pretrained(d, local_files_only=True)
                return d
            except Exception:
                continue
    return None


@pytest.fixture(autouse=True)
def _clean_patch_state():
    """Ensure every test starts and ends unpatched."""
    unpatch_transformers()
    yield
    unpatch_transformers()


def test_patch_unpatch_idempotency():
    orig_ds = tokenizers.decoders.DecodeStream
    assert not is_transformers_patched()
    assert unpatch_transformers() is False

    assert patch_transformers() is True
    assert is_transformers_patched() is True
    assert patch_transformers() is False
    assert tokenizers.decoders.DecodeStream is not orig_ds

    assert unpatch_transformers() is True
    assert not is_transformers_patched()
    assert tokenizers.decoders.DecodeStream is orig_ds
    assert unpatch_transformers() is False


def _get_test_model_dirs() -> list[tuple[str, str]]:
    candidates = [
        ("qwen2.5", "*Qwen2.5*"),
        ("smollm2", "*SmolLM2*"),
        ("mistral", "*Mistral-Small*"),
        ("gemma2", "*gemma-2*"),
        ("llama3", "*Llama-3*"),
        ("whisper", "*whisper*"),
    ]
    found = []
    for label, pat in candidates:
        d = _find_cached_model_dir(pat)
        if d is not None:
            found.append((label, d))
    return found


@pytest.mark.parametrize("label,model_dir", _get_test_model_dirs())
def test_patched_hf_parity_cached_models(label: str, model_dir: str):
    # Load baseline unpatched HF tokenizer
    ref = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    patch_transformers()
    patched = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    assert isinstance(patched._tokenizer, tokenizers.Tokenizer)
    assert getattr(patched, "_tue_auto", None) is not None, f"tuetoken did not attach for {label}"

    samples = [
        "Hello, world!",
        "Real-time conversational AI with UTF-8 café, 日本語, and emojis 🚀🔥.",
        "def foo(x: int) -> int:\n    return x * 42  # edge case\n",
        "   leading spaces and\ttabs\n\nmultiple newlines   ",
    ]
    if ref.eos_token:
        samples.append(f"First turn {ref.eos_token} Second turn")

    # 1. encode parity (add_special_tokens True/False + truncation)
    for text in samples:
        for add_sp in (False, True):
            assert patched.encode(text, add_special_tokens=add_sp) == ref.encode(
                text, add_special_tokens=add_sp
            )
        assert patched.encode(text, truncation=True, max_length=6) == ref.encode(
            text, truncation=True, max_length=6
        )

    # 2. __call__ single & batch, padding, truncation, numpy tensors
    if ref.pad_token is None and ref.eos_token is not None:
        ref.pad_token = ref.eos_token
        patched.pad_token = patched.eos_token

    for padding_side in ("right", "left"):
        ref.padding_side = padding_side
        patched.padding_side = padding_side

        r_single = ref(samples[1])
        p_single = patched(samples[1])
        assert isinstance(p_single, BatchEncoding)
        assert p_single["input_ids"] == r_single["input_ids"]
        assert p_single["attention_mask"] == r_single["attention_mask"]

        if ref.pad_token_id is not None:
            r_batch = ref(samples, padding=True, truncation=True, max_length=12, return_tensors="np")
            p_batch = patched(samples, padding=True, truncation=True, max_length=12, return_tensors="np")
            assert isinstance(p_batch, BatchEncoding)
            assert np.array_equal(p_batch["input_ids"], r_batch["input_ids"])
            assert np.array_equal(p_batch["attention_mask"], r_batch["attention_mask"])

    # 3. Fallback options (return_offsets_mapping, text_pair) stay exact
    r_off = ref(samples[1], return_offsets_mapping=True)
    p_off = patched(samples[1], return_offsets_mapping=True)
    assert p_off["input_ids"] == r_off["input_ids"]
    assert p_off["offset_mapping"] == r_off["offset_mapping"]

    # 4. decode & batch_decode parity
    batch_ids = [ref.encode(s, add_special_tokens=True) for s in samples]
    for skip_sp in (False, True):
        for ids in batch_ids:
            assert patched.decode(ids, skip_special_tokens=skip_sp) == ref.decode(
                ids, skip_special_tokens=skip_sp
            )
        assert patched.batch_decode(batch_ids, skip_special_tokens=skip_sp) == ref.batch_decode(
            batch_ids, skip_special_tokens=skip_sp
        )

    # 5. DecodeStream shim hits tuetoken Rust DecodeStream and reproduces exact text
    # (streams of Whisper stay with the original, which keeps the timestamps)
    whisper = patched._tue_auto._is_whisper
    stream_ids = ref.encode("Hello café 🚀 world! How are you?", add_special_tokens=False)
    ds = tokenizers.decoders.DecodeStream(skip_special_tokens=True)
    chunks = [ds.step(patched._tokenizer, tid) for tid in stream_ids]
    assert (ds._tue_stream is None) is whisper
    assert "".join(c for c in chunks if c is not None) == ref.decode(
        stream_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    # Also test DecodeStream with init ids prefix and batch list step
    ds_init = tokenizers.decoders.DecodeStream(ids=stream_ids[:2], skip_special_tokens=True)
    chunk_batch = ds_init.step(patched._tokenizer, stream_ids[2:])
    assert (ds_init._tue_stream is None) is whisper
    assert chunk_batch is not None


def test_add_special_tokens_refreshes_backend():
    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")

    ref = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    patch_transformers()
    patched = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert patched._tue_auto is not None

    # Mirrors vLLM's `_ensure_prompt_embeds_placeholder_token`
    placeholder = "<|vllm_prompt_embeds_test_placeholder|>"
    n_ref = ref.add_special_tokens({"additional_special_tokens": [placeholder]})
    n_pat = patched.add_special_tokens({"additional_special_tokens": [placeholder]})
    assert n_ref == n_pat == 1

    text = f"before {placeholder} after"
    assert patched.encode(text, add_special_tokens=False) == ref.encode(
        text, add_special_tokens=False
    )
    assert patched._tue_auto is not None


def test_copy_and_deepcopy_keep_tuetoken_working():
    import pickle

    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")

    ref = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    patch_transformers()
    tok = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tok._tue_auto is not None

    shallow = copy.copy(tok)
    deep = copy.deepcopy(tok)
    unpickled_auto = pickle.loads(pickle.dumps(tuetoken.AutoTokenizer.from_pretrained(model_dir)))

    # Include special tokens (<|im_start|>, eos_token) to verify deepcopy/pickle
    # preserves the Rust special-token table (used by vLLM's TokenizerPool).
    eos = ref.eos_token or ""
    text = f"{eos}Testing copy and deepcopy for vLLM TokenizerPool 🚀{eos}"
    expected = ref.encode(text, add_special_tokens=False)
    assert tok.encode(text, add_special_tokens=False) == expected
    assert shallow.encode(text, add_special_tokens=False) == expected
    assert deep.encode(text, add_special_tokens=False) == expected
    assert unpickled_auto.encode(text, add_special_tokens=False) == expected

    # Deep-copied tokenizer's `_tokenizer` should also work with DecodeStream
    plain_text = "Testing copy and deepcopy for vLLM TokenizerPool 🚀"
    plain_ids = ref.encode(plain_text, add_special_tokens=False)
    ds = tokenizers.decoders.DecodeStream(skip_special_tokens=True)
    out = ds.step(deep._tokenizer, plain_ids)
    assert ds._tue_stream is not None
    assert out == plain_text


def test_unsupported_wordpiece_fails_closed_cleanly():
    # Build an in-memory WordPiece tokenizer (not BPE -> tuetoken must fail closed)
    wp_backend = tokenizers.Tokenizer(
        tokenizers.models.WordPiece({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
    )
    wp_backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    patch_transformers()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=wp_backend, unk_token="[UNK]")
    assert getattr(tok, "_tue_auto", None) is None
    assert tok.encode("hello world", add_special_tokens=False) == [1, 2]

    # DecodeStream must transparently fall back to HF DecodeStream for unattached backends
    ds = tokenizers.decoders.DecodeStream(skip_special_tokens=True)
    assert ds.step(tok._tokenizer, [1, 2]) is not None
    assert ds._tue_stream is None
    assert ds._hf_stream is not None


def test_attach_tuetoken_on_existing_instance():
    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")

    tok = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert attach_tuetoken(tok) is True
    assert not hasattr(tok, "_tue_auto")  # nothing changes without the patch
    patch_transformers()
    assert tok._tue_auto is not None


def test_concurrent_patched_encode_decode_stream():
    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")

    ref = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    patch_transformers()
    tok = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    text = "Concurrent voice AI prompt with numbers 12345 and café 🚀. " * 20
    expected_ids = ref.encode(text, add_special_tokens=False)
    expected_dec = ref.decode(expected_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def worker(_):
        for _ in range(15):
            ids = tok.encode(text, add_special_tokens=False)
            assert ids == expected_ids
            assert tok.decode(ids, skip_special_tokens=True) == expected_dec
            ds = tokenizers.decoders.DecodeStream(skip_special_tokens=True)
            assert ds.step(tok._tokenizer, ids) == expected_dec
        return True

    with ThreadPoolExecutor(max_workers=16) as ex:
        assert all(ex.map(worker, range(16)))


def test_vllm_plugin_register_and_env_toggle(monkeypatch):
    # Create a lightweight fake `vllm.tokenizers` module to test `register()`
    class FakeRegistry:
        tokenizers: dict[str, tuple[str, str]] = {}
        calls: int = 0

        @classmethod
        def register(cls, tokenizer_mode: str, module: str, class_name: str) -> None:
            cls.calls += 1
            cls.tokenizers[tokenizer_mode] = (module, class_name)

    fake_vllm = types.ModuleType("vllm")
    fake_tok_mod = types.ModuleType("vllm.tokenizers")
    fake_tok_mod.TokenizerRegistry = FakeRegistry
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers", fake_tok_mod)

    # 1. Default env: registers tokenizer mode only, does NOT mutate transformers globally
    monkeypatch.delenv("VLLM_USE_TUETOKEN", raising=False)
    monkeypatch.delenv("TUETOKEN_PATCH_TRANSFORMERS", raising=False)
    _vllm.register()
    _vllm.register()  # idempotent, no duplicate register call

    assert FakeRegistry.tokenizers["tuetoken"] == ("tuetoken._vllm", "TuetokenVllmTokenizer")
    assert FakeRegistry.calls == 1
    assert not is_transformers_patched()

    # 2. VLLM_USE_TUETOKEN=1 activates patch_transformers()
    monkeypatch.setenv("VLLM_USE_TUETOKEN", "1")
    _vllm.register()
    assert is_transformers_patched() is True

    # 3. TUETOKEN_PATCH_TRANSFORMERS=1 alias also activates patch_transformers()
    unpatch_transformers()
    monkeypatch.delenv("VLLM_USE_TUETOKEN", raising=False)
    monkeypatch.setenv("TUETOKEN_PATCH_TRANSFORMERS", "true")
    _vllm.register()
    assert is_transformers_patched() is True


def test_apply_chat_template_tokenize_uses_fast_path(monkeypatch):
    # transformers 5.2x calls the tokenizer with sanitize_control_tokens=False
    # from apply_chat_template(tokenize=True); that must not force the slow path.
    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")
    ref = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if not getattr(ref, "chat_template", None):
        pytest.skip("model has no chat template")
    patch_transformers()
    tok = HFAutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    msgs = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "Real-time café, 日本語 🚀 " * 50 + str(ref.eos_token or "")},
    ]
    want = ref.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)

    calls = []
    backend = tok._tokenizer
    for name in ("encode", "encode_batch"):
        if hasattr(backend, name):
            orig = getattr(backend, name)

            def spy(*a, _orig=orig, _name=name, **k):
                calls.append(_name)
                return _orig(*a, **k)

            try:
                monkeypatch.setattr(backend, name, spy)
            except (AttributeError, TypeError):
                pytest.skip("cannot spy on the backend tokenizer")
    got = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
    assert got == want
    assert calls == [], f"apply_chat_template fell back to the HF backend: {calls}"
    # An explicit False keeps exact parity on a plain call.
    try:
        want_s = ref(ref.apply_chat_template(msgs, tokenize=False), add_special_tokens=False, sanitize_control_tokens=False)
    except TypeError:
        return  # older transformers without the argument
    got_s = tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False, sanitize_control_tokens=False)
    assert got_s["input_ids"] == want_s["input_ids"]


def test_vllm_plugin_registers_renderer(monkeypatch):
    # vLLM >= 0.35 refuses to start `--tokenizer-mode tuetoken` unless a
    # renderer is registered under the same mode name.
    class FakeRendererRegistry:
        def __init__(self):
            self.renderers = {"hf": ("vllm.renderers.hf", "HfRenderer")}
            self.calls = 0

        def register(self, renderer_mode, module, class_name):
            self.calls += 1
            self.renderers[renderer_mode] = (module, class_name)

    reg = FakeRendererRegistry()
    mods = {name: types.ModuleType(name) for name in ("vllm", "vllm.tokenizers", "vllm.renderers", "vllm.renderers.registry")}
    mods["vllm.tokenizers"].TokenizerRegistry = type("R", (), {"tokenizers": {}, "register": classmethod(lambda cls, **kw: None)})
    mods["vllm.renderers.registry"].RENDERER_REGISTRY = reg
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("VLLM_USE_TUETOKEN", raising=False)
    monkeypatch.delenv("TUETOKEN_PATCH_TRANSFORMERS", raising=False)
    _vllm.register()
    _vllm.register()
    assert reg.renderers["tuetoken"] == reg.renderers["hf"]
    assert reg.calls == 1


def test_vllm_real_renderer_registry():
    registry = pytest.importorskip("vllm.renderers.registry")
    _vllm.register()
    hf = registry.RENDERER_REGISTRY.load_renderer_cls("hf")
    assert registry.RENDERER_REGISTRY.load_renderer_cls("tuetoken") is hf


def test_vllm_tokenizer_mode_loader():
    model_dir = _find_cached_model_dir("*Qwen2.5*") or _find_cached_model_dir("*SmolLM2*")
    if model_dir is None:
        pytest.skip("No cached BPE model found")

    tok = _vllm.TuetokenVllmTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert is_transformers_patched() is True
    assert getattr(tok, "_tue_auto", None) is not None
    assert tok.encode("Hello vLLM!") == tok._tue_auto.encode("Hello vLLM!")


def test_pyproject_declares_vllm_general_plugin_entry_point():
    pyproject_path = os.path.join(os.path.dirname(__file__), "..", "pyproject.toml")
    with open(pyproject_path, encoding="utf-8") as f:
        text = f.read()
    assert '[project.entry-points."vllm.general_plugins"]' in text
    assert 'tuetoken = "tuetoken._vllm:register"' in text
