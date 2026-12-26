# Tests

tuetoken has to give the same answers as the reference tokenizers: `transformers`,
`tokenizers` and `tiktoken`. The tests ask both sides the same questions and compare ids,
texts, warnings and errors.

## Without network

These take a few seconds and run on every push. The tokenizers are small ones, trained by the
tests themselves.

| File | What it compares |
|---|---|
| `test_auto_tokenizer.py` | `tuetoken.AutoTokenizer`: ids, texts, special tokens, chat templates, copies and pickles |
| `test_loading.py` | every kind of file a model may have, tokens that only its config lists, files that Hugging Face does not give away |
| `test_patch_transformers.py` | tokenizers of `transformers` with and without `patch_transformers()`: options, batches, streams, warnings, changes after loading, threads |
| `test_whisper.py` | Whisper: prompts, languages, timestamps, offsets, normalized texts |
| `test_docs.py` | the documentation against the package: docstrings, type stub, README, changelog |
| `_small.py` | the small tokenizers |

`cargo test --release` tests the core: scanning, merging, tables, decoding. Some of its tests also
take real tokenizers and texts, if you name files: `TUETOKEN_TOKENIZERS=a.json,b.json`,
`TUETOKEN_CORPORA=text.txt`.

## With real models

These download tokenizers (no weights) from Hugging Face and OpenAI, once.

| File | What it compares |
|---|---|
| `test_tuetoken.py` | ids of OpenAI's encodings and of many models with `tiktoken` and `tokenizers`, loading, offsets, truncation, streams |
| `test_batches.py` | batches with single calls: threads, padding, truncation, very long documents |
| `test_call_options.py` | every combination of `padding`, `truncation`, `max_length` and the like, for three models |
| `test_decoding.py` | every step of a stream, texts that end inside a character, random ids, special tokens |
| `test_patch_and_vllm.py` | `patch_transformers()` and the vLLM plugin |
| `stress_diverse.py` | many kinds of text, from one character to 200,000 (a script) |
| `_tiktoken_json.py` | makes a `tokenizer.json` of OpenAI's files |

## Running them

```bash
pip install maturin
maturin develop --release --extras test     # in the root of the repository
pytest tests/test_auto_tokenizer.py tests/test_loading.py tests/test_patch_transformers.py tests/test_whisper.py tests/test_docs.py
pytest tests                                # everything
```

## Benchmarks

The numbers of the README come from
[`tools/bench`](https://github.com/tuetoken-org/tuetoken/tree/main/tools/bench). The scripts here
are older and smaller: `bench_three_way_rust.py` (threads, latency and batches against `tiktoken` and
`tokenizers`, with a plot), `bench_models.py` (encoding and decoding with different models) and
`bench_chat.py` (chats).
