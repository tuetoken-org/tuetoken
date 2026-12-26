"""The plugin for vLLM, which finds it by itself once tuetoken is installed (the entry point
`vllm.general_plugins` in `pyproject.toml`). There are two ways to use it:

    vllm serve Qwen/Qwen3-8B --tokenizer-mode tuetoken

    TUETOKEN_PATCH_TRANSFORMERS=1 vllm serve Qwen/Qwen3-8B

The second one is `tuetoken.patch_transformers()` in every process of vLLM. It works with all
tokenizer modes that are built on Hugging Face tokenizers. `VLLM_USE_TUETOKEN=1` does the
same, but vLLM warns about a variable that it does not know.

Whatever fails here ends in a warning, and vLLM works on with its own tokenizer.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from ._patch import attach_tuetoken, patch_transformers

logger = logging.getLogger(__name__)

_VARIABLES = ("VLLM_USE_TUETOKEN", "TUETOKEN_PATCH_TRANSFORMERS")


def _env_enabled(*names: str) -> bool:
    return any(os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on") for name in names)


def _patch() -> None:
    try:
        patch_transformers()
    except Exception as exc:  # a version of transformers that does not exist yet
        logger.warning("tuetoken cannot make the tokenizers of transformers faster: %s", exc)


class TuetokenVllmTokenizer:
    """Loads the tokenizer for `--tokenizer-mode tuetoken`.

    The result is vLLM's own `CachedHfTokenizer`, so that chat templates, tool calls, reasoning
    parsers and streaming work as always; only its encoding and decoding are done by tuetoken.
    """

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *args: Any,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs: Any,
    ) -> Any:
        _patch()
        kwargs.update(trust_remote_code=trust_remote_code, revision=revision)
        try:
            from vllm.tokenizers.hf import CachedHfTokenizer
        except ImportError:  # without vLLM, or with a version that has another structure
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(path_or_repo_id, *args, cache_dir=download_dir, **kwargs)
        else:
            tokenizer = CachedHfTokenizer.from_pretrained(path_or_repo_id, *args, download_dir=download_dir, **kwargs)
        if not attach_tuetoken(tokenizer):
            logger.warning("tuetoken cannot reproduce the tokenizer of %r, so vLLM uses the original one.",
                           path_or_repo_id)
        return tokenizer


def register() -> None:
    """The entry point: vLLM calls it in each of its processes."""
    try:
        from vllm.tokenizers import TokenizerRegistry

        if "tuetoken" not in getattr(TokenizerRegistry, "tokenizers", {}):
            TokenizerRegistry.register(tokenizer_mode="tuetoken", module="tuetoken._vllm",
                                       class_name="TuetokenVllmTokenizer")
    except Exception as exc:
        logger.debug("No tokenizer mode for tuetoken: %s", exc)

    # vLLM >= 0.35 also has a renderer (chat template and tokenization) for every tokenizer mode.
    # Our tokenizer is a `CachedHfTokenizer`, so the one for Hugging Face tokenizers is right.
    try:
        from vllm.renderers.registry import RENDERER_REGISTRY

        if "tuetoken" not in RENDERER_REGISTRY.renderers:
            RENDERER_REGISTRY.register("tuetoken", "vllm.renderers.hf", "HfRenderer")
    except Exception as exc:
        logger.debug("No renderer for tuetoken: %s", exc)

    if _env_enabled(*_VARIABLES):
        _patch()
