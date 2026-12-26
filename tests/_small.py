"""Small tokenizers of the usual kinds, trained here in a moment: tests that need no network."""
import functools
import json
import os
import random

import tokenizers
from tokenizers import Regex, decoders, models, normalizers, pre_tokenizers, processors, trainers

WORDS = ("Hello world, the quick brown fox doesn't jump over 12 lazy dogs. größer Straße привет мир "
         "как дела 你好 世界 😀 café naïve\n\n  indented\tcode(x) = [1, 2];").split(" ")
SPECIAL = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"}
TEXTS = ["Hello world", "", " ", "It 's 12 , or ? \n\n x", "привет 你好世界 😀 café", "a</s> b <s>c", "<s>Hello</s>\n<pad>",
         "Hello world, " * 20, "cafe\u0301 \u212b"]
TEMPLATE = "{% for m in messages %}<s>{{ m['role'] }}\n{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}</s>{% endgeneration %}{% else %}{{ m['content'] }}</s>{% endif %}{% endfor %}"
MESSAGES = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "the quick fox"}]


@functools.lru_cache(maxsize=None)
def tokenizer_json(kind):
    rng = random.Random(1)
    corpus = [" ".join(rng.choices(WORDS, k=30)) for _ in range(200)]
    tok = tokenizers.Tokenizer(models.BPE(unk_token=None))
    if kind == "llama":  # SentencePiece: "▁" for spaces, bytes for characters without a token
        tok.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
        alphabet = []
    else:  # bytes, as in GPT-2; "qwen" also has a normalizer and another pattern
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        alphabet = pre_tokenizers.ByteLevel.alphabet()
    if kind == "qwen":
        tok.normalizer = normalizers.NFC()
        pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(pattern), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    trainer = trainers.BpeTrainer(vocab_size=700, initial_alphabet=alphabet, show_progress=False,
                                  special_tokens=["<unk>", "<s>", "</s>", "<pad>"])
    tok.train_from_iterator(corpus, trainer)
    data = json.loads(tok.to_str())
    if kind == "llama":
        vocab = data["model"]["vocab"]
        first = ["<unk>", "<s>", "</s>", "<pad>"] + [f"<0x{b:02X}>" for b in range(256)]
        rest = [t for t in sorted(vocab, key=vocab.get) if t not in first]
        data["model"].update(vocab={t: i for i, t in enumerate(first + rest)}, byte_fallback=True, fuse_unk=True,
                             unk_token="<unk>")
        data["decoder"] = {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}]}
    tok = tokenizers.Tokenizer.from_str(json.dumps(data))
    if kind != "llama":
        tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", pair="<s> $A </s> $B", special_tokens=[(t, tok.token_to_id(t)) for t in ("<s>", "</s>")])
    return tok.to_str()


KINDS = ("gpt2", "qwen", "llama")


def save(folder, kind="gpt2", **config):
    """The files of a model repo with this tokenizer. Returns the path as a string."""
    config = dict(SPECIAL, chat_template=TEMPLATE, tokenizer_class="PreTrainedTokenizerFast", **config)
    for name, text in (("tokenizer.json", tokenizer_json(kind)), ("tokenizer_config.json", json.dumps(config))):
        with open(os.path.join(str(folder), name), "w", encoding="utf-8") as f:
            f.write(text)
    return str(folder)
