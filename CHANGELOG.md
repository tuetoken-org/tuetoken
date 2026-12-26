# Changelog

What is new for users of tuetoken. Speeds are compared with the version before. The ids of a text
stay the same from version to version, unless a fix says otherwise.

## 0.1.14 (2026-12-26)

### Faster

MB/s of text with `o200k_base` on one thread, 0.1.13 → 0.1.14:

| | AVX-512¹, English | AVX-512¹, other languages² | AVX2³, English | AVX2³, other languages² |
|---|---:|---:|---:|---:|
| Encode to arrays | 1036 → **1579** | 275 → **948** | 784 → **866** | 196 → **526** |
| Encode to lists | 455 → **1217** | 168 → **775** | 363 → **711** | 127 → **415** |
| Encode text never seen before | 514 → **715** | 107 → **299** | 405 → **458** | 84 → **146** |
| Decode | 874 → **2094** | 550 → **1741** | 720 → **1348** | 448 → **1248** |

<sub>¹ Threadripper 7960X. ² Chinese, German, Russian and Arabic in equal parts. ³ Threadripper PRO 5955WX.</sub>

- Apple silicon and ARM Linux: Russian and Arabic 2.6 to 4 times, Chinese 1.5 to 1.9 times as fast
  into arrays, decoding 1.6 to 5 times. English and German into arrays on one thread are a few percent
  slower.
- Long single texts are split over threads in every language and script.
- Short calls: a new text of 1,000 characters 3.9 → 1.8 µs, decoding it 1.3 → 0.6 µs, `tokenize()`
  24 → 2.2 µs.
- Truncation: a batch of 256 text pairs 6.5 → 0.15 ms; 15,000 Russian characters cut to 128 tokens
  90 → 2.7 µs.
- Not faster: `decode_stream()` takes up to 20 ns more per token, and `apply_chat_template` up to 20%
  longer with templates such as Llama 3.1's.

### Fixed: vLLM and `patch_transformers()`

- Every step of a stream is now the one that `tokenizers` gives. Before, part of a character could come
  one step early, and an answer that stopped there ended with one character more.
- With Llama 3 and Whisper, `decode` left out spaces before punctuation in current versions of
  `transformers`, and raised an error with 5.0.
- Changes to a tokenizer after loading were ignored: added tokens, `add_eos_token`, another normalizer
  or post-processor, `split_special_tokens`. They now count from the next call on.
- Results of batches can do all that the original ones can: `tokens()`, `word_ids()`,
  `char_to_token()`, `batch[0]`, `is_fast`, and the mask of the assistant's answers in
  `apply_chat_template`. `decode` takes batches, and `batch_decode` a flat list of ids.
- CodeLlama's `<FILL_ME>`, Llama 2 with `transformers` 4.57 and 5.0 (an extra space token), the
  tokenizers of Parakeet and Lasr, and added tokens with `single_word=True`.
- Warnings and errors are those of `transformers`, such as the one for texts longer than the model allows.
- Tokenizers that were loaded before `patch_transformers()` are used as well.

### Fixed: `AutoTokenizer`

- Tokens that only `tokenizer_config.json` lists were read as plain text: `<tool_response>` of Hermes 2
  Pro, the audio tokens of Qwen3.6, the infilling tokens of CodeLlama.
- Mistral models with a `tekken.json` get `<s>` before a text, but no longer `</s>` after it, as in
  `transformers` 5.
- Padding, truncation and `max_length` do what they do in `transformers`: `truncation=True` alone cuts
  at the model's limit (it did not cut), `max_length` alone cuts, `padding="max_length"` no longer cuts
  longer rows, and `"only_first"`, `"only_second"`, `"do_not_pad"` and `"do_not_truncate"` work.
- Chat templates: `{% generation %}`, `{% break %}`, `tojson(indent=4)` and `strftime_now` work, tools
  may be Python functions, and a `chat_template.jinja` counts more than the template in the config. 66
  templates of popular models give the same text as in `transformers`.
- `add_bos_token` and `add_eos_token` can be changed after loading (this had no effect), and count for
  text pairs as well.
- Llama 2, CodeLlama, Gemma and Mistral fill up short texts on the left, unless the config says otherwise.
- Special tokens that the files of GPT-2, RoBERTa, BART, Pythia and Gemma leave out, such as `eos_token`.
- Bytes that form no complete character become one `�` each, as in `tokenizers`.
- Whisper: `normalize` and `basic_normalize` follow OpenAI's rules exactly, also in texts with timestamps.
- `convert_tokens_to_ids` gives the id of `unk_token` for unknown tokens.
- If Hugging Face refuses a request while a tokenizer is loaded (too many requests), this is an error.
  Before, the tokenizer came without its special tokens.
- Models with `tekken.json`, `tiktoken.model` or `vocab.json` can be loaded from a directory, keep
  their chat template, and follow `token`, `cache_dir` and `local_files_only`. Nothing has to be
  writable: if `~/.cache/tuetoken` is not, converted files go to a temporary directory.
- `from_tiktoken_model` with other `special_tokens` than the first time returned the first ones.

### Fixed: the core

- `decode()` could crash Python if the class of an id changed the list while it was read.
- Falcon-H1: wrong ids for some rare mixtures of Chinese and Latin letters.
- Tables did not grow when two tokenizers were used in turn.
- `num_threads=1` was ignored when padded batches were filled.

### New

- `AutoTokenizer`: `padding_side` and `pad_to_multiple_of` for a call; `continue_final_message`,
  `documents`, `chat_template` and `tokenizer_kwargs` in `apply_chat_template`; `get_chat_template`;
  results also allow `batch.input_ids`; `encode()` takes the options of a call.
- `Tokenizer.decode_stream(whole_tokens=True)` returns the same steps as `tokenizers`. Streams can be copied.
- `Tokenizer.from_tiktoken` knows all model names of `tiktoken` 0.14.
- Documentation for every class and method, in Python and in the type stubs; a new README; this changelog.

### Changed

- `AutoTokenizer` raises an error, not a warning, for options that it does not have and that would change
  the ids (`split_special_tokens`, `is_split_into_words`), for a negative `max_length`, and for models with
  `single_word=True` tokens. `normalize=True` of Whisper needs `transformers`.
- `attention_mask` comes after `token_type_ids` in results, as in `transformers`.
- Empty NumPy results for text pairs are `int64`, like all others.
- Up to 64 MB of result memory is kept for the next call.
- CPython 3.12 to 3.14 on Linux: lists and strings of large batches are made without holding the GIL.
  `TUETOKEN_RAW_OBJECTS=0` turns this off.

## 0.1.13 (2026-12-17)

- Fixed: an out-of-bounds write on CPUs with AVX-512 VBMI2 (AMD Zen 4, Intel Ice Lake and newer). If you
  use tuetoken there, please update.
- Fixed: `--tokenizer-mode tuetoken` did not start with vLLM 0.35.
- Fixed: Falcon-style tokenizers with documents of more than 8 KiB.
- `apply_chat_template(tokenize=True)` is fast after `patch_transformers()` as well.
- Faster: new Chinese text +57–78%, numbers +16–18%, very long words 3–4 times, lists of ids +12–44%, long
  single documents of hex, base64 or CSV 3–5 times on 14 threads.
- Unicode 16. Wheels for CPython 3.14.

## 0.1.12 (2026-12-03)

- Fixed: copies (`copy.deepcopy`, `pickle`) of an `AutoTokenizer` lost its special tokens. Copies share
  their memory now.

## 0.1.11 (2026-12-03)

- vLLM finds tuetoken as a plugin: `--tokenizer-mode tuetoken`, or `VLLM_USE_TUETOKEN=1`.
- `patch_transformers()`, `unpatch_transformers()`, `is_transformers_patched()` and `attach_tuetoken()`.

## 0.1.10 (2026-11-28)

- Truncation reads only as much of a text as it keeps: 10 MB cut to 512 tokens takes 3 µs.
- Loading is 5 to 15 times as fast.
- New: `decode_stream()`, `encode_file_to_buffer()`, `count_tokens_file()`, `truncate()`, `chunk_text()`,
  `count_special_tokens()`, `encode_with_offsets_buffer()`, `from_pretrained` with a local directory, and
  type stubs.

## 0.1.9 (2026-11-27)

- Whisper: prompts, languages, timestamps, offsets.
- Normalizers and pre-tokenizers in any combination (Qwen3.6, DeepSeek-V3, Falcon, Seed-Coder, CLIP),
  Mistral's `tekken.json`, and `vocab.json` with `merges.txt`.
- Loading is 4.5 times as fast. New: `warmup()`.

## 0.1.8 (2026-11-18)

- Batches of Python strings with non-ASCII characters are converted on all cores: 1 GB as a list of strings
  1.7 → 4.1 GB/s.

## 0.1.7 (2026-11-17)

- 21 to 26% faster.
- New: `separator=` splits the input into documents, `dtype="uint16"` halves the memory of the result.

## 0.1.6 (2026-11-17)

- Large inputs are encoded 2 to 3 times as fast.

## 0.1.5 (2026-11-17)

- About 10 times as fast on one core, with NEON, SSE2 and a memory of words that were seen before
  (`set_cache_limit_mb`). Long single documents are split over threads.
- `bytes` as input and NumPy arrays as output, without copies.
- Fixed: `multiprocessing` with `fork` could hang.

## 0.1.3 (2026-07-22)

- New: `encode_ordinary_to_buffer()`, one flat array for a whole batch.

## 0.1.2 (2026-06-02)

- Links to the repository on PyPI.

## 0.1.1 (2026-06-02)

- `apply_chat_template` returns `input_ids` and `attention_mask`, as `transformers` 5 does.

## 0.1.0 (2026-06-02)

- First release.
