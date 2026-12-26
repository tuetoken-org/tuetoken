"""tuetoken: a fast tokenizer for language models, with a core written in Rust.

It gives the same token ids as Hugging Face `transformers` / `tokenizers` and
OpenAI's `tiktoken`, and refuses to load a tokenizer that it cannot reproduce.

`AutoTokenizer` does what `transformers.AutoTokenizer` does: special tokens, chat
templates, padding and truncation.

    from tuetoken import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    batch = tok(["Hello world", "Hi"], padding=True, return_tensors="np")

`Tokenizer` is the core: text to ids and back, for OpenAI's encodings, whole
corpora and token counts.

    from tuetoken import Tokenizer
    enc = Tokenizer.from_tiktoken("o200k_base")
    ids = enc.encode_ordinary("Hello world")

`patch_transformers()` makes the tokenizers of `transformers` themselves faster,
without other changes to the code; vLLM has `--tokenizer-mode tuetoken`.

Guide: https://github.com/tuetoken-org/tuetoken#readme
"""
from ._core import DecodeStream, Tokenizer, __version__
from ._auto import AutoTokenizer
from ._patch import (
    attach_tuetoken,
    is_transformers_patched,
    patch_transformers,
    unpatch_transformers,
)

try:
    # The buffer/array APIs (encode_ordinary_to_buffer, encode_batch, ...) hand
    # their results to numpy. Import it here, once, rather than inside the first
    # such call, where it added ~25 ms to that call. No-op if already imported.
    import numpy as _np  # noqa: F401
except ImportError:  # numpy is optional; only those APIs need it
    pass

__all__ = [
    "Tokenizer",
    "AutoTokenizer",
    "DecodeStream",
    "patch_transformers",
    "unpatch_transformers",
    "is_transformers_patched",
    "attach_tuetoken",
    "__version__",
]
