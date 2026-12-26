"""`tuetoken.AutoTokenizer` against the tokenizers of transformers: the same ids, texts and names.

    pytest tests/test_auto_tokenizer.py          # without network; needs transformers

The tokenizers are small ones, see `_small.py`. `test_call_options.py` compares all options for
padding and truncation with real models, `test_whisper.py` what only Whisper has.
"""
import copy
import dataclasses
import enum
import json
import pickle
import random

import pytest

np = pytest.importorskip("numpy")
transformers = pytest.importorskip("transformers")

import tuetoken  # noqa: E402
from _small import KINDS, MESSAGES, SPECIAL, TEXTS, save  # noqa: E402

Fast = getattr(transformers, "TokenizersBackend", None) or transformers.PreTrainedTokenizerFast


@pytest.fixture(params=KINDS)
def pair(request, tmp_path):
    """The tokenizer of transformers, and ours, from the same files."""
    folder = save(tmp_path, request.param, model_input_names=["input_ids", "attention_mask"])
    return Fast.from_pretrained(folder), tuetoken.AutoTokenizer.from_pretrained(folder)


def plain(value):
    if hasattr(value, "items"):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def test_same_answers(pair):
    stock, own = pair
    pairs = [(a, b) for a in TEXTS[:4] for b in TEXTS[3:6]]
    questions = [
        *(lambda tok, t=t: tok(t) for t in TEXTS),
        *(lambda tok, t=t: tok.encode(t) for t in TEXTS),
        *(lambda tok, t=t: tok.encode(t, add_special_tokens=False) for t in TEXTS),
        *(lambda tok, t=t: tok.tokenize(t) for t in TEXTS),
        *(lambda tok, p=p: tok(*p) for p in pairs),
        *(lambda tok, p=p: tok(*p, return_token_type_ids=True, padding="max_length", max_length=40) for p in pairs),
        lambda tok: tok(TEXTS), lambda tok: tok(TEXTS, padding=True, return_tensors="np"),
        lambda tok: tok(TEXTS, padding=True, truncation=True, max_length=5, return_token_type_ids=True),
        lambda tok: list(tok("a", return_token_type_ids=True).keys()),
        lambda tok: tok(TEXTS, padding="max_length", max_length=0),
        lambda tok: tok.apply_chat_template(MESSAGES, tokenize=False),
        lambda tok: tok.apply_chat_template(MESSAGES, tokenize=True, return_dict=False),
        lambda tok: len(tok), lambda tok: tok.get_vocab(), lambda tok: tok.get_added_vocab(),
        lambda tok: tok.convert_tokens_to_ids(["Hello", "<s>", "not a token"]), lambda tok: tok.convert_tokens_to_ids("?!?"),
        lambda tok: tok.convert_ids_to_tokens(list(range(len(tok)))), lambda tok: tok.convert_ids_to_tokens(1),
        *(lambda tok, name=name: [getattr(tok, name), getattr(tok, name + "_id")] for name in SPECIAL),
    ]
    for k, ask in enumerate(questions):
        assert plain(ask(own)) == plain(ask(stock)), k
    for text in TEXTS:
        ids = stock.encode(text)
        for row in (ids, np.array(ids), tuple(ids), ids[:-1], ids[1:]):
            for skip in (False, True):
                want = stock.decode(row, skip_special_tokens=skip, clean_up_tokenization_spaces=False)
                assert own.decode(row, skip_special_tokens=skip) == want, (row, skip)
                assert own.batch_decode([row, []], skip_special_tokens=skip) == [want, ""]


TEMPLATES = {
    "plain": "{{ bos_token }}{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{{ eos_token }}\n{% endfor %}"
             "{% if add_generation_prompt %}[assistant]{% endif %}",
    "with a system prompt of its own": "{% if messages[0].role != 'system' %}[system]Be nice.\n{% endif %}"
                                       "{% for m in messages %}[{{ m.role }}]{{ m.content }}\n{% endfor %}",
    "in turns": "{% for m in messages %}{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}"
                "{{ raise_exception('in turns, please') }}{% endif %}<{{ m.role }}>{{ m.content }}{% endfor %}",
    "trims": "{% for m in messages %}{{ m.role }}: {{ m.content | trim }}\n{% endfor %}",
    "looks into the text": "{% for m in messages %}{% if '[x]' in m.content %}(x){% else %}{{ m.content }}{% endif %}{% endfor %}",
    "last one is special": "{% for m in messages %}{{ '>' if loop.last else '|' }}{{ m.content }}{% endfor %}",
    "marks": "{% for m in messages %}{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{% endgeneration %}"
             "{% else %}{{ m.content }}{% endif %}\n{% endfor %}",
    "stops": "{% for m in messages %}{% if loop.index > 2 %}{% break %}{% endif %}{{ m.content }}{% endfor %}",
    "date": "{{ strftime_now('%d %B %Y') }}{% for m in messages %}{{ m.content }}{% endfor %}",
    "tools": "{% for t in tools or [] %}{{ t | tojson(indent=4) }}{{ t | tojson }}{% endfor %}"
             "{% if documents %}{{ documents[0].title }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
    "options": "{% if thoughts is defined and thoughts %}Think!{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
}
TOOL = {"type": "function", "function": {"name": "add", "description": "a < b & größer", "parameters": {"type": "object"}}}


@pytest.mark.parametrize("name", TEMPLATES)
def test_chat_templates(pair, name):
    rng = random.Random(name)
    texts = ["Hi!", " two  spaces \n", "a [x] b", "\n", "", "Hello</s>", "你好 {{ x }}"]

    def chat():
        roles = rng.choice((["system", "user", "assistant", "user"], ["user", "assistant", "user"], ["user", "user"], ["user"],
                            ["user", "assistant"], ["assistant", "user"], ["user", "assistant", "assistant"]))
        return [{"role": r, "content": rng.choice(texts)} for r in roles]

    questions = [((chat(),), {"add_generation_prompt": k % 2 == 0}) for k in range(150)]
    questions += [((chat(),), {"continue_final_message": True}) for _ in range(30)]
    questions += [((chat(), [TOOL] * (k % 3)), {}) for k in range(9)] + [((chat(),), {"thoughts": True})]
    questions += [((chat(),), {"documents": [{"title": "T", "text": "x"}]}), (([chat(), chat()],), {}), (([],), {}),
                  ((chat(),), {"chat_template": TEMPLATES["plain"]}),
                  ((chat(),), {"continue_final_message": True, "add_generation_prompt": True})]

    def answers(tok):
        tok.chat_template, out = TEMPLATES[name], []
        for args, options in questions:
            for more in ({"tokenize": False}, {"return_dict": False}, {"return_dict": True, "tokenizer_kwargs": {"padding": True}}):
                more = {k: v for k, v in more.items() if k != "tokenizer_kwargs"} if len(args[0]) and type(args[0][0]) is dict else more
                try:
                    out.append((args, options, more, plain(tok.apply_chat_template(*copy.deepcopy(args), **options, **more))))
                except Exception as e:
                    out.append((args, options, more, type(e).__name__.replace("KeyError", "ValueError").replace("IndexError", "ValueError")))
        return out

    stock, own = pair
    for want, got in zip(answers(stock), answers(own)):
        assert got == want
    assert sum(not str(a[-1]).endswith("Error") for a in answers(own)) > len(questions)


def test_several_templates(pair, tmp_path):
    _, tok = pair
    tok.chat_template = [{"name": "default", "template": "one"}, {"name": "tool_use", "template": "two"}]
    asks = ({}, {"tools": []}, {"chat_template": "tool_use"}, {"chat_template": "three"})
    assert [tok.apply_chat_template(MESSAGES, tokenize=False, **k) for k in asks] == ["one", "two", "two", "three"]
    tok.chat_template = tok.chat_template[1:]
    with pytest.raises(ValueError, match="tool_use"):
        tok.apply_chat_template(MESSAGES)
    (tmp_path / "chat_template.jinja").write_text("four")  # counts more than the one in the config
    tok = tuetoken.AutoTokenizer.from_pretrained(str(tmp_path))
    assert tok.apply_chat_template(MESSAGES, tokenize=False) == "four"
    for option in ("return_assistant_tokens_mask", "sanitize_control_tokens"):
        with pytest.raises(ValueError, match=option):
            tok.apply_chat_template(MESSAGES, **{option: True})


def test_messages_of_other_kinds(pair):
    """Objects of client libraries, None, and thoughts under any name."""
    _, tok = pair
    tok.chat_template = "{% for m in messages %}{{ m.role }}|{{ m.content }}|{{ m.reasoning_content }}|{{ m.thinking }};{% endfor %}"

    class Role(str, enum.Enum):
        user = "user"

    @dataclasses.dataclass
    class Message:
        role: str
        content: object
        reasoning: object = None

    chat = [Message(Role.user, "Hi"), {"role": "assistant", "content": None, "tool_calls": None}, Message("assistant", "Yes", "hm"),
            {"role": "user", "content": [object()]}]
    want = "user|Hi||;assistant|||;assistant|Yes|hm|hm;user|['<object>']||;"
    assert tok.apply_chat_template(chat, tokenize=False) == want
    with pytest.raises(TypeError, match="dict"):
        tok.apply_chat_template(["Hi"], tokenize=False)


def test_a_batch_is_a_dict_with_attributes(pair):
    _, tok = pair
    batch = tok(TEXTS, padding=True, return_tensors="np")
    assert isinstance(batch, dict) and dict(**batch).keys() == {"input_ids", "attention_mask"}
    assert batch.input_ids is batch["input_ids"] and batch.data == dict(batch)
    with pytest.raises(AttributeError, match="offset_mapping"):
        batch.offset_mapping
    for twin in (copy.copy(batch), copy.deepcopy(batch), pickle.loads(pickle.dumps(batch))):
        assert type(twin) is type(batch) and (twin.input_ids == batch.input_ids).all()


def test_errors_instead_of_other_ids(pair, tmp_path):
    _, tok = pair
    for option in ({"split_special_tokens": True}, {"is_split_into_words": True}, {"max_length": -1}, {"padding": "a"},
                   {"truncation": "a"}, {"return_tensors": "tf"}):
        with pytest.raises(ValueError, match=next(iter(option))):
            tok(["a"], **option)
    with pytest.warns(UserWarning, match="return_offsets_mapping"):
        tok("a", return_offsets_mapping=True)
    path = tmp_path / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["added_tokens"][-1]["single_word"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="single_word"):
        tuetoken.AutoTokenizer.from_pretrained(str(tmp_path))


def test_other_special_tokens(pair):
    stock, own = pair
    for tok in pair:
        tok.pad_token, tok.eos_token_id = "<unk>", 1
    assert (own.pad_token_id, own.eos_token) == (stock.pad_token_id, stock.eos_token)
    assert plain(own(TEXTS, padding=True)) == plain(stock(TEXTS, padding=True))


def test_copies(pair):
    _, tok = pair
    want = [plain(tok(TEXTS)), tok.batch_decode(tok(TEXTS)["input_ids"], skip_special_tokens=True), tok.apply_chat_template(MESSAGES)]
    for twin in (copy.copy(tok), copy.deepcopy(tok), pickle.loads(pickle.dumps(tok))):
        ids = twin(TEXTS)["input_ids"]
        assert [plain(twin(TEXTS)), twin.batch_decode(ids, skip_special_tokens=True), twin.apply_chat_template(MESSAGES)] == want
