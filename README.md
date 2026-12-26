# tuetoken

[![PyPI](https://img.shields.io/pypi/v/tuetoken)](https://pypi.org/project/tuetoken/)
[![Python versions](https://img.shields.io/pypi/pyversions/tuetoken)](https://pypi.org/project/tuetoken/)
[![CI](https://github.com/tuetoken-org/tuetoken/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tuetoken-org/tuetoken/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/tuetoken-org/tuetoken/blob/main/LICENSE)

**The fastest BPE tokenizer for modern LLMs: 4.5 GB/s cold, up to 9.0 GB/s warm — 2.5–24× faster than `gigatoken`, 71× faster than `tiktoken`, and up to 4,381× faster than 🤗 `tokenizers`/`transformers`.**

tuetoken is a BPE tokenizer with a fast, safe Rust core. It is a drop-in replacement
for 🤗 `transformers.AutoTokenizer`: it loads any model's own `tokenizer.json` in
**7–20 ms** (13–24× faster than `gigatoken`, 12–29× faster than 🤗 `tokenizers`) and
reproduces tokenization **bit-for-bit** (special tokens, chat templates, padding, exact
O(`max_tokens`) right & left truncation, Whisper timestamps). It also loads OpenAI/tiktoken
encodings natively, and its O(n) merger stays fast even on adversarial inputs (hashes,
base64, minified code) where other tokenizers degrade to O(n²).

```python
from tuetoken import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

tok("Hello world").input_ids                                      # [9707, 1879]
tok(["Hello world", "Hi"], padding=True, return_tensors="np")     # padded arrays; "pt" for tensors

messages = [{"role": "user", "content": "Hi!"}]
tok.apply_chat_template(messages, add_generation_prompt=True)     # input_ids and attention_mask
```

Detection is 100% config-driven (the model's `tokenizer.json`, never its name), so
the same code works across families: Llama, Qwen, Mistral/Mixtral, DeepSeek, Gemma,
Phi, GPT-OSS, GLM, Kimi, Whisper, and more.

**Contents:** [Install](#install) ·
[Three ways to use it](#three-ways-to-use-it) ·
[vLLM](#vllm) ·
[Performance](#performance) ·
[AutoTokenizer](#autotokenizer) ·
[Tokenizer](#tokenizer) ·
[Whisper](#whisper) ·
[Threads and memory](#threads-and-memory) ·
[Supported models](#supported-models) ·
[Development](#development) ·
[Changelog](https://github.com/tuetoken-org/tuetoken/blob/main/CHANGELOG.md)

## Install

```bash
pip install "tuetoken[auto]"    # with what models from Hugging Face need: downloads, chat templates, NumPy
pip install tuetoken            # the tokenizer alone, without dependencies
```

The second line is enough if `transformers` or vLLM is installed already, or for OpenAI's
encodings and tokenizer files on disk.

There are ready-made wheels for CPython 3.10 to 3.14 on Linux (x86-64), macOS (Apple
silicon) and Windows (x64). Elsewhere, such as on ARM Linux, pip builds tuetoken from
source, which takes a [Rust toolchain](https://rustup.rs) and a few minutes.

## Three ways to use it

**1. Keep `transformers`, only faster.** One call at the start of the program:

```python
import tuetoken
tuetoken.patch_transformers()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")    # class and interface of transformers, encoding by tuetoken
```

Every tokenizer in the process encodes and decodes with tuetoken from then on, and so does
`tokenizers.decoders.DecodeStream`. The results are the same, down to warnings and errors, also
after you add tokens or change a setting. Calls with options that tuetoken does not have (two
texts per row, offsets, `stride`, split words) and tokenizers that it cannot reproduce go on as
before. `tuetoken.unpatch_transformers()` undoes it. This is also the way for SGLang and for
servers of your own.

`tuetoken.attach_tuetoken(tok)` says whether a tokenizer is one of the fast ones. If not, the
logger `tuetoken` has the reason, on level `DEBUG`.

**2. `tuetoken.AutoTokenizer`** has the same interface without needing `transformers`: see
[AutoTokenizer](#autotokenizer).

**3. `tuetoken.Tokenizer`** is the core, for OpenAI's encodings, whole corpora and token
counts: see [Tokenizer](#tokenizer).

## vLLM

Install tuetoken next to vLLM, and vLLM finds it as a plugin; no fork is needed:

```bash
vllm serve Qwen/Qwen3-8B --tokenizer-mode tuetoken

# or for every tokenizer mode that is built on transformers:
TUETOKEN_PATCH_TRANSFORMERS=1 vllm serve Qwen/Qwen3-8B
```

Tokens and answers stay the same. If tuetoken cannot reproduce the tokenizer of a model,
vLLM uses the original one and logs a warning. Tested with vLLM 0.35 and 0.36.

How much it helps depends on the traffic. In short chats the GPU does nearly all of the work,
and the speed is the same. With long prompts that vLLM has in its prefix cache, the
tokenizer is what the user waits for:

| Questions about 4 documents of about 15,000 tokens | 🤗 `tokenizers` | tuetoken 0.1.14 |
|---|---:|---:|
| Requests per second, 32 users | 73.7 | **102.3** |
| Time to first token, 32 users: median / 99th percentile | 389 / 496 ms | **210 / 282 ms** |
| Time to first token, a single user | 88 ms | **22 ms** |
| `/tokenize` with 60,000 characters | 64 ms | **3.6 ms** |

<sub>vLLM 0.36.0, Qwen2.5-0.5B-Instruct on an RTX A4000, English documents, medians of 4 rounds.</sub>

## Performance

### By language

![Speed by language: encoding and decoding with tuetoken, Hugging Face tokenizers and tiktoken](https://raw.githubusercontent.com/tuetoken-org/tuetoken/main/tools/bench/bench_languages.png)

How many times as fast tuetoken 0.1.14 is as the faster one of 🤗 `tokenizers` 1.0.1 and
`tiktoken` 0.14.0, with the same ids from all three:

| `o200k_base` | English | German | Russian | Arabic | Chinese | Japanese |
|---|---:|---:|---:|---:|---:|---:|
| Encode new text, 1 thread | 3.3× | 2.8× | 2.6× | 2.8× | 3.0× | 3.0× |
| Encode new text, 10 threads | 8.8× | 6.2× | 4.3× | 5.5× | 5.0× | 5.2× |
| Encode the same text again, 1 thread | 5.7× | 8.0× | 7.1× | 6.6× | 3.0× | 2.9× |
| Encode the same text again, 10 threads | 20× | 19× | 17× | 19× | 5.6× | 5.5× |
| Encode new text into NumPy arrays, 1 thread | 2.3× | 2.3× | 2.3× | 2.3× | 2.5× | 2.5× |
| Encode new text into NumPy arrays, 10 threads | 2.5× | 2.1× | 2.2× | 2.3× | 1.8× | 1.9× |
| Decode, 1 thread | 4.9× | 5.1× | 4.0× | 4.7× | 3.8× | 4.2× |
| Decode, 10 threads | 14× | 17× | 6.8× | 7.1× | 8.3× | 7.5× |

20 MB of web documents per language (FineWeb-Edu, FineWeb-2) on 10 threads of an AMD EPYC
7K62. New text comes to a fresh process; after that, tuetoken remembers the words it has seen.
[`tools/bench/bench_languages.py`](https://github.com/tuetoken-org/tuetoken/blob/main/tools/bench/bench_languages.py)
runs it again on your machine.

![Performances](https://raw.githubusercontent.com/tuetoken-org/tuetoken/main/bench_tokenizers.png)

### Head-to-head: `tuetoken 0.1.10` vs `gigatoken 0.11.0`, `fastokens 0.3.7`, `tiktoken`, and 🤗 `tokenizers`

| Benchmark (Apple M4 Max, 14 cores · identical token IDs) | `tuetoken` | `gigatoken` | `tiktoken` | 🤗 `tokenizers` / `transformers` | `tuetoken` speedup |
|---|---:|---:|---:|---:|---|
| **Cold 1 GB corpus** (`o200k_base`, fresh process, 14T) | **4.50 GB/s** | 1.79 GB/s | 63 MB/s | 9.5 MB/s | **2.5× vs gt** · **7.7× vs ft** · **71× vs tk** · **474× vs HF** |
| **Warm 100 MB corpus** (`o200k_base`, 14T) | **8.70 GB/s** | 2.76 GB/s | — | — | **3.1× vs gt** · **5.5× vs fastokens** |
| **Frontier LLMs (25 MB, 14T):** `Llama-4-Scout` / `Qwen3-8B` | **9.00 / 6.77 GB/s** | 2.38 / 1.64 GB/s | — | 20 / 7.3 MB/s | **3.8–4.1× vs gt** · **446–927× vs HF** |
| **SentencePiece (25 MB, 14T):** `Gemma-3-4B` / `Mistral-7B` | **5.07 / 4.93 GB/s** | 0.50 / 0.54 GB/s | — | 55 / 83 MB/s | **9.2–10.2× vs gt** · **59–93× vs HF** |
| **DeepSeek-V3 / Seed-Coder / Falcon-H1 (25 MB, 14T)** | **3.77 / 6.83 / 2.76 GB/s** | 1.81 GB/s / unsupp. / unsupp. | — | 9.2 / 9.5 / 7.8 MB/s | **2.1× vs gt** · **354–719× vs HF** |
| **Startup (`o200k` / `Qwen3` / `DeepSeek` / `Gemma-3`)** | **7.1–20.0 ms** | 139–260 ms | — | 84–348 ms | **13–24× vs gt** · **12–29× vs HF** |
| **Decode p50 (`50` / `1K` / `12K` tok, `list[int]`)** | **0.46 / 4.3 / 48.3 µs** | 1.67 / 16.3 / 228 µs | 2.1 / 29 / 322 µs | 6.7 / 105 / 1,247 µs | **3.6–4.7× vs gt** · **4.6–6.8× vs tk** · **15–26× vs HF** |
| **10K docs padded** (`max_length=512`, NumPy) | **6.81 GB/s** | 0.66 GB/s | — | — | **10.4× vs gt** |
| **50 MB truncation** (`1000×50KB`, `Qwen2.5`, `max_length=512`) | **2.42 ms (R) / 2.57 ms (L)** | 14.23 ms (R only) | — | 10,602 ms | **5.9× vs gt** · **4,381× vs HF** (up to **11,842×** on mixed logs) |
| **Whisper batch decode** (`whisper-large-v3`, `decode_with_timestamps`) | **0.098 ms** | — | — | 31.67 ms | **323× vs HF** |
| **1 MB byte offsets** (`encode_with_offsets_buffer`, Qwen2.5) | **1.16 ms** | — | — | 249.4 ms | **215× vs HF** |

<sub>Measured with version 0.1.10 by
[`tools/bench/bench_vs_all.py`](https://github.com/tuetoken-org/tuetoken/blob/main/tools/bench/bench_vs_all.py):
Python 3.12.9, `tiktoken` 0.12.0, `tokenizers` 0.22.2, `transformers` 4.57.6.</sub>

### The right call for the job

| You need | Use |
|---|---|
| the ids of one text or chat | `tok(text)`, `tok.apply_chat_template(messages)`, `enc.encode_ordinary(text)` |
| the ids of many texts | `tok(texts)` or `enc.encode_ordinary_batch(texts)`: in parallel, faster than a loop |
| arrays for a model | `tok(texts, padding=True, return_tensors="np")`: no Python object per token |
| a whole corpus | `enc.encode_ordinary_to_buffer([data], separator=...)` or `enc.encode_file_to_buffer(path)` |
| only the number of tokens | `count_tokens`, `count_tokens_batch`, `count_tokens_file` |
| a text that fits into a limit | `truncate`: encodes only about as much as it keeps |
| the text of a running generation | `decode_stream()` |

## AutoTokenizer

The interface of `transformers.AutoTokenizer`, with the same ids and texts:

```python
from tuetoken import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")    # or a directory with the files of a model

ids = tok.encode("Hello <|im_end|> world")              # special tokens are recognized
text = tok.decode(ids, skip_special_tokens=True)
texts = tok.batch_decode([ids, ids])

batch = tok(["Hello world", "Hi"], padding=True, truncation=True, max_length=512, return_tensors="np")
batch.input_ids.shape                                   # (2, 2); batch["input_ids"] works too

messages = [{"role": "user", "content": "Hi!"}]
tok.apply_chat_template(messages, add_generation_prompt=True)                      # input_ids, attention_mask
tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)   # only the ids
tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)      # the text

tok.tokenize("Hello world")                             # ['Hello', 'Ġworld']
tok.eos_token, tok.eos_token_id, tok.pad_token_id, len(tok)
```

`padding`, `truncation`, `max_length`, `padding_side` and `pad_to_multiple_of` mean what
they mean in `transformers`. A few things differ:

- If a model names no token to pad with, its end-of-sequence token is used.
- Arrays and tensors are always filled up to one length.
- `vocab_size` counts the added tokens too, like `len(tok)`, and `all_special_ids` has every
  token marked as special, not only those with a name.
- DeepSeek's texts start with the BOS token that the config of the model asks for, as in
  `transformers` 4. Version 5 leaves it out. `tok.add_bos_token = False` does so here.
- The vocabulary cannot be changed, and there is no `pad()`, `save_pretrained()`,
  `return_offsets_mapping` or `split_special_tokens`. If you need these, use
  `patch_transformers()`: there, everything that `transformers` can do stays.

Chat templates see the same tools, documents and functions as in `transformers`, so tool calls,
dates and `enable_thinking=False` work as there:

```python
weather = {"type": "function", "function": {"name": "weather", "description": "The weather in a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
tok.apply_chat_template(messages, tools=[weather], add_generation_prompt=True, enable_thinking=False)

started = messages + [{"role": "assistant", "content": "Hello, I am"}]
tok.apply_chat_template(started, continue_final_message=True)      # the model goes on after "I am"
```

More of what it can do:

```python
long_text = "tuetoken makes tokens. " * 1000

tok.count_tokens(long_text)                                        # 6001
short = tok.truncate(long_text, 512)                               # side="left" keeps the end
parts = tok.chunk_text(long_text, max_tokens=512, overlap=64)      # overlapping pieces, for retrieval

stream = tok.decode_stream(skip_special_tokens=True)               # while a model generates
for token_id in ids:
    print(stream.step(token_id), end="")
print(stream.flush())
```

A stream never shows half a character: an emoji or a Chinese character that is spread over
several tokens appears when it is complete.

## Tokenizer

The core: text to ids and back. It loads OpenAI's encodings, a model from Hugging Face or a
`tokenizer.json`:

```python
from tuetoken import Tokenizer

enc = Tokenizer.from_tiktoken("o200k_base")             # or "cl100k_base", "gpt2", "gpt-4o", ...
enc = Tokenizer.from_pretrained("Qwen/Qwen3-8B")
enc = Tokenizer("tokenizer.json")
```

The `tiktoken` package is not needed: the first call downloads OpenAI's file, checks it and
keeps it in `~/.cache/tuetoken`.

```python
enc = Tokenizer.from_tiktoken("o200k_base")

ids = enc.encode_ordinary("Hello world")                # [13225, 2375]
enc.decode(ids)                                         # 'Hello world'
enc.count_tokens("Hello world")                         # 2
enc.encode_ordinary_batch(["Hello world", "Hi"])        # [[13225, 2375], [12194]], in parallel
enc.decode_batch([[13225, 2375], [12194]])              # ['Hello world', 'Hi']
```

`Tokenizer` reads special tokens such as `<|endoftext|>` as plain characters, so nobody can
smuggle them in with a text (`encode_ordinary` in `tiktoken`). `AutoTokenizer` recognizes them.

### Corpora and training data

Bytes from a file go in, one flat NumPy array comes out: encoded in parallel, with no Python
object per token and no copy.

```python
data = b"First document<|endoftext|>Second document"
out = enc.encode_ordinary_to_buffer([data], separator=b"<|endoftext|>", num_threads=0)
ids, offsets = out["data"], out["offsets"]
ids[offsets[1]:offsets[2]]                              # the ids of the second document

out = enc.encode_file_to_buffer("corpus.txt", separator=b"<|endoftext|>")   # reads the file itself
enc.count_tokens_file("corpus.txt")
```

`separator` splits the input into documents, as `data.split(separator)` would.
`dtype="uint16"` halves the memory, for vocabularies of up to 65,536 ids such as GPT-2's.

```python
batch = enc.encode_batch(["Hello world", "Hi"], max_length=512, pad_id=0)   # input_ids, attention_mask

ids, offsets = enc.encode_with_offsets("Hello café")    # where each token is, in bytes of the text
enc.encode_with_offsets_buffer("Hello café")            # the same as arrays, for long texts
```

## Whisper

Whisper models have 1,501 timestamp tokens (`<|0.00|>` to `<|30.00|>`) and rules of their own
for prompts. `AutoTokenizer` does what `WhisperTokenizerFast` does, with `set_prefix_tokens`,
`get_decoder_prompt_ids`, `get_prompt_ids`, `timestamp_ids`, `output_offsets`, `basic_normalize`
and `normalize` (this last one takes OpenAI's rules for English from `transformers`):

```python
from tuetoken import AutoTokenizer

tok = AutoTokenizer.from_pretrained("openai/whisper-large-v3-turbo", language="spanish", task="transcribe")
batch = tok(["Hola, ¿qué tal?", "Muy bien."], padding=True, return_tensors="np")
texts = tok.batch_decode(batch.input_ids, skip_special_tokens=True, decode_with_timestamps=True)
```

| `openai/whisper-large-v3-turbo` | Apple M4 Max (vs 🤗 `WhisperTokenizerFast`) | Ubuntu Zen 4 x86_64 (vs bare 🤗 `tokenizers` Rust) |
|---|---:|---:|
| Encode 1K utterances (batch) | **31.4x** (0.43 ms vs 13.57 ms) | **37.8x** (0.44 ms vs 16.79 ms) |
| Encode 1K timestamped utterances (batch) | **41.4x** (0.62 ms vs 25.73 ms) | **44.9x** (0.67 ms vs 30.28 ms) |
| Encode 10K utterances (padded `np`, 1 MB) | **180.1x** (1.21 ms vs 217.23 ms) | **61.7x** (2.47 ms vs 152.52 ms) |
| Encode single long transcript (102 KB) | **74.1x** (0.19 ms vs 14.23 ms) | **100.0x** (0.21 ms vs 21.07 ms) |
| Decode 1K sequences (`skip_special_tokens=True`) | **32.0x** (0.36 ms vs 11.43 ms) | **9.2x** (0.40 ms vs 3.71 ms) |
| Decode 1K sequences (`decode_with_timestamps=True`) | **151.3x** (0.42 ms vs 64.01 ms) | **7.8x** (0.56 ms vs 4.37 ms) |
| Decode 10K sequences (`skip_special_tokens=True`) | **51.2x** (1.39 ms vs 71.32 ms) | **9.5x** (2.28 ms vs 21.75 ms) |

## Threads and memory

- **Threads.** `num_threads=0`, the default, uses every CPU that the process may use
  (`RAYON_NUM_THREADS` changes that). Texts of 256 KB and more are split over several
  threads as well.
- **The GIL** is released for batches and for texts of 8 KB and more, so other Python threads go
  on. One tokenizer can be shared by any number of threads.
- **Processes.** Tokenizers can be pickled and sent to worker processes
  (`datasets.map(num_proc=...)`). After a `fork()`, a child of a process that already worked in
  parallel uses one thread; for more, start workers with `spawn`.
- **Memory.** A tokenizer remembers the words it has seen, which makes later calls faster and
  never changes a result. This takes up to 128 MB (`enc.cache_limit_mb`,
  `enc.set_cache_limit_mb(512)`; 0 turns it off). Up to 64 MB of result memory is kept for the
  next call.
- **The first call** starts the threads and learns the first words. `tok.warmup(texts)` does
  that before a server takes requests; it is never needed for correct results.

Environment variables, all optional:

| Variable | Effect |
|---|---|
| `TUETOKEN_PATCH_TRANSFORMERS=1` | vLLM: use tuetoken in every tokenizer mode built on `transformers` (`VLLM_USE_TUETOKEN=1` does the same) |
| `RAYON_NUM_THREADS=8` | the number of threads for `num_threads=0` |
| `TUETOKEN_DOWNLOAD_TIMEOUT=60` | seconds to wait for OpenAI's files (30 if not set) |
| `TUETOKEN_RAW_OBJECTS=0` | make Python lists and strings only with the GIL held. On Linux with CPython 3.12 to 3.14, large batches are otherwise written without it, which is faster |

## Supported models

tuetoken works with essentially every modern LLM and ASR BPE tokenizer: ByteLevel BPE (Llama,
Qwen, DeepSeek, Mistral/Mixtral, GPT-OSS, GLM, Phi, OLMo, Yi, Whisper, …), SentencePiece
(Llama-2, Mistral, Phi-3, CodeLlama, Gemma, …), and OpenAI/tiktoken encodings. Besides
`tokenizer.json` it reads Mistral's `tekken.json`, `vocab.json` with `merges.txt`, and
`tiktoken.model` (Kimi; `AutoTokenizer.from_tiktoken_model` for others). WordPiece (BERT) and
Unigram (T5, XLM-RoBERTa) are not supported.

Anything tuetoken can't reproduce exactly **fails closed** (raises at load) rather
than mistokenizing, so you never get silently wrong tokens. If a tokenizer you need is
missing, please [open an issue](https://github.com/tuetoken-org/tuetoken/issues).

### Linear time on any input

Classic BPE is O(n²) per chunk and collapses on long, poorly-merging content (random
identifiers, hashes, base64, minified code), tiktoken included. tuetoken's merger is
O(n), so adversarial inputs that hang other tokenizers for minutes stay in the
millisecond range, byte-identical.

### Correctness

The ids are compared with the reference tokenizers (`transformers`, `tokenizers`, `tiktoken`)
before every release: for 0.1.14 on 132 million characters in 8 languages, for 32 model families,
and on Linux, Windows and macOS, x86 and ARM. The
[tests](https://github.com/tuetoken-org/tuetoken/tree/main/tests) also compare thousands of
combinations of padding and truncation options, and the decoding of cut-off and random ids. The
reference libraries are needed only there, never to run tuetoken.

## Development

```bash
git clone https://github.com/tuetoken-org/tuetoken && cd tuetoken
python -m venv .venv && source .venv/bin/activate
pip install maturin pytest
maturin develop --release --extras test     # builds the Rust core and installs the package

cargo test --release                        # the core
pytest tests/test_auto_tokenizer.py tests/test_loading.py tests/test_patch_transformers.py tests/test_whisper.py tests/test_docs.py
```

These tests need no network; [`tests/`](https://github.com/tuetoken-org/tuetoken/tree/main/tests)
has more of them, with real models.

Bug reports with a text and the name of the model are especially welcome:
[issues](https://github.com/tuetoken-org/tuetoken/issues).

## License

[MIT](https://github.com/tuetoken-org/tuetoken/blob/main/LICENSE)
