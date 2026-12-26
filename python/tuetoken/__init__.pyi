from os import PathLike
from typing import Any, Iterable, Literal, Mapping, Sequence, final, overload

__version__: str

@final
class Tokenizer:
    """Text to token ids and back, for one vocabulary.

        Tokenizer("tokenizer.json")                       a file on disk
        Tokenizer.from_pretrained("Qwen/Qwen3-8B")        a Hugging Face repo
        Tokenizer.from_tiktoken("o200k_base")             an OpenAI encoding

    This is the fast core: it reads special tokens in a text (`<|endoftext|>`)
    as plain characters, like tiktoken's `encode_ordinary`. For special tokens,
    chat templates and padding as in `transformers`, use `AutoTokenizer`.

    Any number of threads can share one tokenizer. Long texts and larger batches
    are encoded without the GIL, on all cores unless `num_threads` says
    otherwise. Words it has seen are remembered (up to `cache_limit_mb`), which
    makes later calls faster and never changes a result.
    """

    def __new__(cls, path: str) -> Tokenizer: ...
    @staticmethod
    def from_pretrained(repo_id: str, revision: str | None = None, warmup: Any = None) -> Tokenizer:
        """Load the tokenizer of a Hugging Face repo (needs `huggingface_hub`).

        Reads `tokenizer.json`, or converts `tekken.json`, `tiktoken.model` or
        `vocab.json` + `merges.txt` if the repo has no such file. `warmup` may be
        True or sample texts, see `warmup()`.
        """

    @staticmethod
    def from_tiktoken(name: str, warmup: Any = None) -> Tokenizer:
        """Load an OpenAI encoding by its name ("o200k_base", "cl100k_base", "gpt2",
        ...) or by the name of a model that uses it ("gpt-4o").

        The first call downloads OpenAI's file, checks its hash and keeps the
        result in `~/.cache/tuetoken`. The `tiktoken` package is not needed.
        """

    @staticmethod
    def from_tekken(source: str, revision: str | None = None, warmup: Any = None) -> Tokenizer:
        """Load a Mistral `tekken.json`, from a local path or a Hugging Face repo."""

    # text to ids
    def encode_ordinary(self, text: str) -> list[int]:
        """The token ids of a text. Special tokens in it are read as plain
        characters.
        """

    def encode_ordinary_batch(self, texts: Sequence[str | bytes], num_threads: int = 0) -> list[list[int]]:
        """`encode_ordinary` for many texts (`str` or UTF-8 `bytes`), in parallel:
        one list of ids for each. `num_threads=0` uses all cores.

        For a whole corpus, `encode_ordinary_to_buffer` is faster still: it
        returns one array instead of a Python int per token.
        """

    def encode_ordinary_to_buffer(
        self,
        texts: Sequence[str | bytes],
        num_threads: int = 0,
        separator: bytes | None = None,
        dtype: Any = None,
    ) -> dict[str, Any]:
        """Encode texts (`str` or UTF-8 `bytes`) into one flat NumPy array, in
        parallel. The fastest way through a whole corpus: no Python object is made
        per token, and NumPy gets the array without a copy.

        Returns `{"data": ids, "offsets": int64 [documents + 1]}`; the ids of
        document `i` are `data[offsets[i]:offsets[i + 1]]`. Ids are `uint32`, or
        with `dtype="uint16"` half as large, for vocabularies of up to 65,536 ids.
        With `separator` (`bytes`) every text is first split into documents on it,
        as `text.split(separator)` would.
        """

    def encode_file_to_buffer(
        self,
        path: str | PathLike[str],
        num_threads: int = 0,
        separator: str | bytes | None = None,
        dtype: Any = None,
    ) -> dict[str, Any]:
        """Encode a UTF-8 file in parallel, without reading it into Python first.

        With `separator` the file is split into documents on it. Returns the same
        dict of NumPy arrays as `encode_ordinary_to_buffer`.
        """

    def encode_batch(
        self,
        texts: Sequence[str],
        max_length: int | None = None,
        pad_id: int = 0,
        num_threads: int = 0,
    ) -> dict[str, Any]:
        """Encode texts into one padded batch of NumPy arrays, for training.

        Rows are `max_length` ids wide: longer texts are cut, shorter ones filled
        up with `pad_id`. Without `max_length` the longest text sets the width.
        Returns `{"input_ids": uint32 [rows, width], "attention_mask": uint8}`,
        with 1 in the mask for tokens and 0 for padding.
        """

    def encode_to_bytes(self, text: str) -> bytes:
        """`encode_ordinary` as raw memory instead of a list: `bytes` of native
        `uint32`, for `numpy.frombuffer(out, dtype=numpy.uint32)`. Saves making a
        Python int per token. `decode_array` is the way back.
        """

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode, and say where each token is in the text: `(ids, offsets)`.

        An offset is `(start, end)` in bytes of the UTF-8 text. SentencePiece
        models (Llama 2, Mistral 7B, Gemma) change the text before they split it,
        so they raise a ValueError here.
        """

    def encode_with_offsets_buffer(self, text: str) -> dict[str, Any]:
        """`encode_with_offsets` as NumPy arrays, much faster for long texts:
        `{"input_ids": uint32 [n], "offsets": int64 [n, 2]}`.
        """

    def encode_special(self, text: str) -> list[int]:
        """Like `encode_ordinary`, but recognizes the special tokens registered with
        this tokenizer, without adding any (BOS, EOS).

        `AutoTokenizer` registers the ones of its model and uses this method; a
        `Tokenizer` on its own has none.
        """

    def encode_special_batch(self, texts: Sequence[str], num_threads: int = 0) -> list[list[int]]:
        """`encode_special` for many texts, in parallel (`num_threads=0`: all cores)."""

    # counting, cutting
    def count_tokens(self, text: str) -> int:
        """`len(encode_ordinary(text))`, without building the list."""

    def count_tokens_batch(
        self, texts: Sequence[str | bytes], num_threads: int = 0, separator: bytes | None = None
    ) -> list[int]:
        """`count_tokens` for many texts (`str` or UTF-8 `bytes`), in parallel.

        With `separator` (`bytes`) every text is first split into documents on it,
        as `text.split(separator)` would, and each document gets its own count.
        """

    @overload
    def count_tokens_file(self, path: str | PathLike[str], num_threads: int = 0, separator: None = None) -> int:
        """Count the tokens of a UTF-8 file: one int, or with `separator` a list with
        the count of every document.
        """

    @overload
    def count_tokens_file(
        self, path: str | PathLike[str], num_threads: int = 0, *, separator: str | bytes
    ) -> list[int]: ...
    def count_special_tokens(self, text: str) -> int:
        """`len(encode_special(text))`, without building the list."""

    def count_special_tokens_batch(self, texts: Sequence[str], num_threads: int = 0) -> list[int]:
        """`count_special_tokens` for many texts, in parallel."""

    def truncate(
        self, text: str, max_tokens: int, side: Literal["right", "left"] = "right", special: bool = False
    ) -> str:
        """Cut a text to at most `max_tokens` tokens and return what is left of it.

        `side` says where to cut: "right" keeps the beginning, "left" the end. Only
        about as much text as is kept gets encoded, however long the rest is.
        `special=True` recognizes registered special tokens (`encode_special`).
        """

    def chunk_text(self, text: str, max_tokens: int, overlap: int = 0, special: bool = False) -> list[str]:
        """Split a text into pieces of at most `max_tokens` tokens, for example for
        retrieval. Neighbouring pieces share `overlap` tokens. `special=True`
        recognizes registered special tokens (`encode_special`).
        """

    # ids to text
    def decode(
        self,
        tokens: Any,
        skip_special_tokens: bool = False,
        decode_with_timestamps: bool = False,
        time_precision: float = 0.02,
        segment_size: int = 1500,
    ) -> str:
        """The text of token ids: a list, a one-dimensional integer array or a CPU
        tensor.

        Ids that the vocabulary does not have are left out, and bytes that are not
        valid UTF-8 (half a character) become U+FFFD. `skip_special_tokens` leaves
        out the special tokens registered by `AutoTokenizer`. The other options
        are for Whisper models: write timestamp tokens as `<|1.20|>`.
        """

    def decode_batch(
        self,
        sequences: Any,
        num_threads: int = 0,
        skip_special_tokens: bool = False,
        decode_with_timestamps: bool = False,
        time_precision: float = 0.02,
        segment_size: int = 1500,
    ) -> list[str]:
        """`decode` for many sequences, in parallel: a list of lists of ids, or a
        two-dimensional integer array or CPU tensor. Same options as `decode`.
        """

    def decode_array(self, tokens: Any) -> str:
        """Decode a contiguous `uint32` buffer (a NumPy array, `array.array("I")`).
        `decode` takes these too; this one accepts nothing else.
        """

    def decode_stream(self, skip_special_tokens: bool = False, whole_tokens: bool = False) -> DecodeStream:
        """A `DecodeStream`: decodes ids one by one while a model generates them.

        A token may end inside a character, like ` ` plus the first byte of `年`.
        Its finished part is returned at once; with `whole_tokens=True` it waits
        for the rest, as in the `DecodeStream` of Hugging Face tokenizers.
        """

    # the tokenizer itself
    @property
    def n_vocab(self) -> int:
        """Size of the vocabulary, special tokens included."""

    @property
    def cache_limit_mb(self) -> int:
        """Most memory, in MiB, that this tokenizer may use to remember the words it
        has seen (default: 128). It starts at 512 KiB and grows as needed; all
        threads share it. Change it with `set_cache_limit_mb`.
        """

    @property
    def learned_entries(self) -> int:
        """Number of words remembered so far, those of the vocabulary included
        (approximate while other threads are encoding).
        """

    def set_cache_limit_mb(self, mb: int) -> None:
        """Set `cache_limit_mb`. 0 turns remembering off; a larger limit helps when
        a corpus has very many different words. Results are the same either way.
        """

    def warmup(self, texts: str | bytes | Iterable[str | bytes] | None = None, num_threads: int = 0) -> int:
        """Do the work of the first calls now, for example before a server starts to
        answer. Never needed for correct results.

        - `warmup()` starts the threads and builds the table of Python ints.
        - `warmup(texts)` also learns the words of typical texts (`str`, `bytes`,
          or an iterable of them; a few MB are plenty), so that the first real
          calls are as fast as later ones.

        Returns the number of learned entries.
        """

    def __len__(self) -> int:
        """`len(tok)` -> vocab size."""

@final
class DecodeStream:
    """Decodes ids one by one, as a model generates them.

        stream = tok.decode_stream()
        for token_id in generated:
            print(stream.step(token_id), end="", flush=True)
        print(stream.flush())

    A character whose bytes are spread over several tokens (emoji, Chinese) is
    held back until it is complete, so nothing has to be taken back later.
    """

    def step(self, token_id: int) -> str:
        """Take the next token id and return the text that is now complete: `""` for
        a part of a character, or for a special token that is left out.
        """

    def step_many(self, tokens: Any) -> str:
        """`step` for several ids at once: a list, a one-dimensional integer array or
        a CPU tensor.
        """

    def flush(self) -> str:
        """The end of the stream: return what is still held back. A character that
        was never completed becomes U+FFFD, as in `decode`.
        """

    def reset(self) -> None:
        """Start again, for the next sequence."""

    @property
    def pending_bytes(self) -> int:
        """Number of bytes that are held back."""

    def __copy__(self) -> DecodeStream: ...
    def __deepcopy__(self, _memo: Any) -> DecodeStream: ...

class _Batch(dict[str, Any]):
    """What encoding returns: a dict whose entries are attributes as well (`batch.input_ids`)."""

    @property
    def data(self) -> _Batch:
        """The dict itself."""

    def __getattr__(self, name: str) -> Any: ...
    def to(self, device: Any, **options: Any) -> _Batch:
        """Move all tensors to `device`; returns the batch itself."""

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

    is_fast: bool
    bos_token: str | None
    eos_token: str | None
    unk_token: str | None
    pad_token: str | None
    sep_token: str | None
    cls_token: str | None
    mask_token: str | None
    chat_template: Any
    @property
    def add_bos_token(self) -> bool:
        """Whether each text gets the BOS token before it. It can be changed:
        `tok.add_bos_token = False`.
        """

    @add_bos_token.setter
    def add_bos_token(self, value: bool) -> None: ...
    @property
    def add_eos_token(self) -> bool:
        """Whether each text gets the EOS token after it. It can be changed:
        `tok.add_eos_token = True`.
        """

    @add_eos_token.setter
    def add_eos_token(self, value: bool) -> None: ...
    model_max_length: int | None
    padding_side: str
    truncation_side: str

    def __init__(
        self,
        tokenizer_json: str,
        config: Mapping[str, Any] | None = None,
        warmup: Any = None,
        language: str | None = None,
        task: str | None = None,
        predict_timestamps: bool | None = None,
        normalizer_json: str | None = None,
    ) -> None: ...
    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | PathLike[str],
        revision: str | None = None,
        warmup: Any = None,
        language: str | None = None,
        task: str | None = None,
        predict_timestamps: bool | None = None,
        local_files_only: bool = False,
        cache_dir: str | None = None,
        token: str | bool | None = None,
        **_: Any,
    ) -> AutoTokenizer:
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

    @classmethod
    def from_file(
        cls,
        tokenizer_json: str,
        config: str | Mapping[str, Any] | None = None,
        warmup: Any = None,
        language: str | None = None,
        task: str | None = None,
        predict_timestamps: bool | None = None,
        normalizer_json: str | None = None,
    ) -> AutoTokenizer:
        """Load a `tokenizer.json` from disk.

        `config` is the model's `tokenizer_config.json`, as a path or a dict: it has
        the names of the special tokens, the chat template and the length limit.
        `language`, `task` and `predict_timestamps` are for Whisper models.
        """

    @classmethod
    def from_tiktoken_model(
        cls,
        source: str,
        pattern: str,
        special_tokens: Mapping[str, int] | None = None,
        revision: str | None = None,
        warmup: Any = None,
    ) -> AutoTokenizer:
        """Load a tiktoken-format model (ships a `tiktoken.model` rank file + a
        custom split regex, e.g. Kimi-K2) that has no `tokenizer.json`.

        `source` is the path of the file, a directory or a repo id. `pattern` is the
        model's tiktoken split regex — its `pat_str`, found in the model's
        tokenization_*.py (it lives in no config file, so it must be supplied).
        Special tokens default to the repo's tokenizer_config.json. Returns a full
        AutoTokenizer with specials + chat template wired, like `from_pretrained`.
        """

    @classmethod
    def from_tekken(cls, source: str, revision: str | None = None, warmup: Any = None) -> AutoTokenizer:
        """Load a Mistral `tekken.json` model (e.g. Devstral-Small, Mistral-Small-3.2,
        Magistral-Small): the path of the file, a directory or a repo id.
        """

    # text to ids
    def __call__(
        self,
        text: str | Sequence[str],
        text_pair: str | Sequence[str] | None = None,
        add_special_tokens: bool = True,
        padding: bool | Literal["longest", "max_length", "do_not_pad"] = False,
        truncation: bool
        | Literal["longest_first", "only_first", "only_second", "do_not_truncate"]
        | None = None,
        max_length: int | None = None,
        return_tensors: Literal["np", "pt"] | None = None,
        return_attention_mask: bool = True,
        return_token_type_ids: bool = False,
        padding_side: Literal["left", "right"] | None = None,
        pad_to_multiple_of: int | None = None,
        **ignored: Any,
    ) -> _Batch:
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

    def encode(
        self,
        text: str,
        text_pair: str | None = None,
        add_special_tokens: bool = True,
        padding: bool | Literal["longest", "max_length", "do_not_pad"] = False,
        truncation: bool
        | Literal["longest_first", "only_first", "only_second", "do_not_truncate"]
        | None = None,
        max_length: int | None = None,
        return_tensors: Literal["np", "pt"] | None = None,
        **ignored: Any,
    ) -> Any:
        """The token ids of a text, or of two texts that belong together.

        Special tokens in the text are recognized. `add_special_tokens` also adds the
        ones the model expects around a text (BOS, EOS), if there are any. The other
        options are those of a normal call, `tok(text)["input_ids"]`.
        """

    def get_chat_template(self, chat_template: str | None = None, tools: Sequence[Any] | None = None) -> str:
        """The chat template as text: the model's own one, or `chat_template`, which may
        also be the name of one if the model has several.
        """

    def apply_chat_template(
        self,
        conversation: Sequence[Any] | Sequence[Sequence[Any]],
        tools: Sequence[Any] | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        padding: bool | str = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        return_tensors: Literal["np", "pt"] | None = None,
        return_dict: bool = True,
        documents: Sequence[Mapping[str, Any]] | None = None,
        chat_template: str | None = None,
        continue_final_message: bool | str = False,
        tokenizer_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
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

    def encode_file_to_buffer(
        self,
        path: str | PathLike[str],
        num_threads: int = 0,
        separator: str | bytes | None = None,
        dtype: Any = None,
    ) -> dict[str, Any]:
        """Encode a UTF-8 file in parallel, without reading it into Python first.

        Special tokens in the file are read as plain characters. With `separator`
        the file is split into documents on it. Returns `{"data": ids, "offsets":
        int64}`; the ids of document `i` are `data[offsets[i]:offsets[i + 1]]`.
        """

    # counting, cutting
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        """`len(encode(text))`, without building the list."""

    def count_tokens_batch(
        self, texts: Sequence[str], add_special_tokens: bool = True, num_threads: int = 0
    ) -> list[int]:
        """`count_tokens` for many texts, in parallel."""

    @overload
    def count_tokens_file(self, path: str | PathLike[str], num_threads: int = 0, separator: None = None) -> int:
        """Count the tokens of a UTF-8 file, read as `encode_file_to_buffer` does: one
        int, or with `separator` a list with the count of every document.
        """

    @overload
    def count_tokens_file(
        self, path: str | PathLike[str], num_threads: int = 0, *, separator: str | bytes
    ) -> list[int]: ...
    def truncate(
        self,
        text: str,
        max_tokens: int,
        side: Literal["right", "left"] = "right",
        add_special_tokens: bool = False,
    ) -> str:
        """Cut a text to at most `max_tokens` tokens and return what is left of it.

        `side` says where to cut: "right" keeps the beginning, "left" the end.
        `add_special_tokens=True` leaves room for the tokens that `encode` adds.
        """

    def chunk_text(
        self, text: str, max_tokens: int, overlap: int = 0, add_special_tokens: bool = False
    ) -> list[str]:
        """Split a text into pieces of at most `max_tokens` tokens, for example for
        retrieval. Neighbouring pieces share `overlap` tokens.
        `add_special_tokens=True` leaves room for the tokens that `encode` adds.
        """

    # ids to text
    def decode(
        self,
        ids: Any,
        skip_special_tokens: bool = False,
        decode_with_timestamps: bool = False,
        output_offsets: bool = False,
        time_precision: float = 0.02,
        segment_size: int = 1500,
        normalize: bool = False,
        basic_normalize: bool = False,
        remove_diacritics: bool = False,
        **_: Any,
    ) -> Any:
        """The text of token ids: a list, an array, a tensor or a single id.

        `skip_special_tokens` leaves special tokens out. The other options are for
        Whisper models: `decode_with_timestamps` writes timestamps as `<|1.20|>`,
        `output_offsets` returns a dict with the text and its timed segments, and
        `normalize` / `basic_normalize` clean the text up for word error rates.
        """

    def batch_decode(
        self,
        sequences: Any,
        skip_special_tokens: bool = False,
        decode_with_timestamps: bool = False,
        output_offsets: bool = False,
        time_precision: float = 0.02,
        segment_size: int = 1500,
        normalize: bool = False,
        basic_normalize: bool = False,
        remove_diacritics: bool = False,
        **_: Any,
    ) -> list[Any]:
        """`decode` for many sequences, in parallel: a list of texts. Same options."""

    def decode_stream(self, skip_special_tokens: bool = False, whole_tokens: bool = False) -> DecodeStream:
        """A `DecodeStream`: decodes ids one by one while a model generates them.

        A token may end inside a character, like ` ` plus the first byte of `年`.
        Its finished part is returned at once; with `whole_tokens=True` it waits
        for the rest, as in the `DecodeStream` of Hugging Face tokenizers.
        """

    # tokens and their ids
    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[str]:
        """Split a text into tokens, in the vocabulary's own spelling (`Ġworld`)."""

    @overload
    def convert_ids_to_tokens(self, ids: int, skip_special_tokens: bool = False) -> str | None:
        """The token of an id, or the tokens of a list of ids; None for unknown ids.

        These are the vocabulary's own spellings (`Ġworld`); for text use `decode`.
        """

    @overload
    def convert_ids_to_tokens(self, ids: Sequence[int], skip_special_tokens: bool = False) -> list[str | None]: ...
    @overload
    def convert_tokens_to_ids(self, tokens: str) -> int | None:
        """The id of a token, or the ids of a list of tokens. Unknown ones have the id of
        `unk_token`, or None if the model has no such token.
        """

    @overload
    def convert_tokens_to_ids(self, tokens: list[str] | tuple[str, ...]) -> list[int | None]: ...
    def convert_tokens_to_string(self, tokens: Sequence[str]) -> str:
        """The text of a list of tokens, as `tokenize` returns them."""

    def get_vocab(self) -> dict[str, int]:
        """The vocabulary as a dict from token to id, added tokens included."""

    def get_added_vocab(self) -> dict[str, int]:
        """The tokens added to the vocabulary, such as special tokens: token to id."""

    @property
    def vocab_size(self) -> int:
        """Size of the vocabulary, added tokens included (the same as `len(tok)`)."""

    @property
    def all_special_tokens(self) -> list[str]:
        """All special tokens, in the order of their ids."""

    @property
    def all_special_ids(self) -> list[int]:
        """Ids of all tokens marked as special, in ascending order (transformers lists
        only those with a name, such as the EOS token).
        """

    @property
    def bos_token_id(self) -> int | None:
        """Id of the beginning-of-sequence token, or None if the model has none."""

    @bos_token_id.setter
    def bos_token_id(self, value: int | None) -> None: ...
    @property
    def eos_token_id(self) -> int | None:
        """Id of the end-of-sequence token, or None if the model has none."""

    @eos_token_id.setter
    def eos_token_id(self, value: int | None) -> None: ...
    @property
    def pad_token_id(self) -> int | None:
        """Id of the padding token, or None if the model has none."""

    @pad_token_id.setter
    def pad_token_id(self, value: int | None) -> None: ...
    @property
    def unk_token_id(self) -> int | None:
        """Id of the unknown token, or None if the model has none."""

    @unk_token_id.setter
    def unk_token_id(self, value: int | None) -> None: ...

    # Whisper
    @property
    def prefix_tokens(self) -> list[int]:
        """Whisper: ids that start every sequence (language, task, no timestamps)."""

    def set_prefix_tokens(
        self, language: str | None = None, task: str | None = None, predict_timestamps: bool | None = None
    ) -> None:
        """Whisper: set the language ("german" or "de"), the task ("transcribe" or
        "translate") and whether timestamps are wanted. None leaves a setting as it is.
        """

    def get_decoder_prompt_ids(
        self, task: str | None = None, language: str | None = None, no_timestamps: bool = True
    ) -> list[tuple[int, int]]:
        """Whisper: `(position, id)` of the tokens the decoder has to start with."""

    def get_prompt_ids(self, text: str, return_tensors: str = "np") -> Any:
        """Whisper: ids of a prompt that gives the model context (names, spelling)."""

    def timestamp_ids(self, time_precision: float = 0.02) -> list[int]:
        """Whisper: ids of the 1,501 timestamp tokens, `<|0.00|>` to `<|30.00|>`."""

    def normalize(self, text: str) -> str:
        """Whisper: OpenAI's normalization of English text, for word error rates."""

    @staticmethod
    def basic_normalize(text: str, remove_diacritics: bool = False) -> str:
        """Whisper: OpenAI's normalization for other languages, for word error rates."""

    def warmup(self, texts: str | bytes | Iterable[str | bytes] | None = None, num_threads: int = 0) -> int:
        """Do the work of the first calls now, for example before a server starts to
        answer. Never needed for correct results.

        `warmup()` starts the threads; `warmup(texts)` also learns the words of
        typical texts (a few MB are plenty), so that the first real calls are as
        fast as later ones. Returns the number of learned entries.
        """

    def __len__(self) -> int: ...

def patch_transformers() -> bool:
    """Let `transformers` use tuetoken, in the whole process and without other changes.

        tuetoken.patch_transformers()
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    All tokenizers keep their class and their complete interface, but tuetoken does the
    encoding and decoding, with the same results; the same goes for
    `tokenizers.decoders.DecodeStream`. Calls with options that tuetoken does not have
    (two texts, offsets, `stride`, split words, ...) work as before, and so do
    tokenizers that it cannot reproduce.

    Returns True, or False if this was already done.
    """

def unpatch_transformers() -> bool:
    """Undo `patch_transformers()`. Returns True, or False if there was nothing to undo."""

def is_transformers_patched() -> bool:
    """Whether `patch_transformers()` is in effect."""

def attach_tuetoken(hf_tok: Any, **_: Any) -> bool:
    """Load the tuetoken side of a tokenizer of `transformers` now, and not with its first use.

    Returns True, or False if tuetoken cannot reproduce this tokenizer. That one works on as
    before; the logger "tuetoken" says why, on level DEBUG. Only `patch_transformers()` makes
    tokenizers use what is loaded here.
    """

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
