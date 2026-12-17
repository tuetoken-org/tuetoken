"""vLLM out-of-tree plugin for ``tuetoken`` (``vllm.general_plugins``).

Discovered automatically by vLLM in every API server and worker process once
``tuetoken`` is installed (via the ``vllm.general_plugins`` entry point in
``pyproject.toml``). Supports two zero-fork ways to accelerate vanilla vLLM:

1. Explicit tokenizer mode (registers ``"tuetoken"`` in ``TokenizerRegistry``)::

       vllm serve Qwen/Qwen3-8B --tokenizer-mode tuetoken

2. Process-global env-var patch (accelerates all HF-backed modes — ``hf``,
   ``deepseek_v32``, ``deepseek_v4``, ``glm5_next``, ``kimi_k3``, etc. — and
   ``tokenizers.decoders.DecodeStream``)::

       VLLM_USE_TUETOKEN=1 vllm serve Qwen/Qwen3-8B
       # or (without triggering vLLM's unknown-VLLM_*-var warning):
       TUETOKEN_PATCH_TRANSFORMERS=1 vllm serve Qwen/Qwen3-8B
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from ._patch import attach_tuetoken, patch_transformers

logger = logging.getLogger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_enabled(*names: str) -> bool:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip().lower() in _TRUTHY:
            return True
    return False


class TuetokenVllmTokenizer:
    """``TokenizerLike`` loader registered under ``--tokenizer-mode tuetoken``.

    Ensures :func:`tuetoken.patch_transformers` is active (accelerating encode,
    decode, batch_decode, and ``tokenizers.decoders.DecodeStream``) and returns
    vLLM's ``CachedHfTokenizer`` backed by ``tuetoken``, preserving full
    compatibility with chat templates, tool calling, reasoning flags, and
    vLLM's ``FastIncrementalDetokenizer``.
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
        patch_transformers()

        try:
            from vllm.tokenizers.hf import CachedHfTokenizer

            tokenizer = CachedHfTokenizer.from_pretrained(
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                download_dir=download_dir,
                **kwargs,
            )
        except ImportError:
            from transformers import AutoTokenizer as HFAutoTokenizer

            tokenizer = HFAutoTokenizer.from_pretrained(
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                cache_dir=download_dir,
                **kwargs,
            )

        if getattr(tokenizer, "_tue_auto", None) is None:
            attached = attach_tuetoken(tokenizer)
            if not attached:
                logger.warning(
                    "tuetoken does not support %r (failed closed on load/parity check); "
                    "falling back to stock HuggingFace tokenizer.",
                    path_or_repo_id,
                )

        return tokenizer


def register() -> None:
    """Entry point invoked by vLLM's ``load_general_plugins()``."""
    # 1. Register `--tokenizer-mode tuetoken` without mutating default behavior.
    try:
        from vllm.tokenizers import TokenizerRegistry

        if "tuetoken" not in getattr(TokenizerRegistry, "tokenizers", {}):
            TokenizerRegistry.register(
                tokenizer_mode="tuetoken",
                module="tuetoken._vllm",
                class_name="TuetokenVllmTokenizer",
            )
    except Exception as exc:
        logger.debug("Skipping tuetoken TokenizerRegistry registration: %s", exc)

    # vLLM >= 0.35 also looks up a renderer (chat template + tokenization) by
    # the tokenizer mode; ours returns a CachedHfTokenizer, so use the HF one.
    try:
        from vllm.renderers.registry import RENDERER_REGISTRY

        if "tuetoken" not in RENDERER_REGISTRY.renderers:
            RENDERER_REGISTRY.register("tuetoken", "vllm.renderers.hf", "HfRenderer")
    except Exception as exc:
        logger.debug("Skipping tuetoken RendererRegistry registration: %s", exc)

    # 2. If explicitly requested via env var, activate the process-global HF +
    #    DecodeStream patch so every HF-backed mode gets tuetoken automatically.
    if _env_enabled("VLLM_USE_TUETOKEN", "TUETOKEN_PATCH_TRANSFORMERS"):
        try:
            patch_transformers()
        except Exception as exc:
            logger.warning("Failed to apply tuetoken transformers patch in vLLM: %s", exc)
