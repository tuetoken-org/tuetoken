"""Chat templates: from a list of messages to the text that a model expects.

A template is a small Jinja program that comes with the model. `render` runs it as current
versions of `transformers` do, with the same tags, filters and functions. Most templates only put
fixed strings around the messages; `learn` finds out which do, and answers without Jinja then.
"""

import functools
import json
import types
from collections.abc import Mapping

# The names under which templates look for the thoughts of a model
_REASONING = ("reasoning_content", "thinking", "reasoning")
# Marks the end of a message that is to be continued
_TAG = "CONTINUE_FINAL_MESSAGE_TAG "
_TOKENS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
_SCALARS = frozenset((str, int, float, bool, type(None)))


# ---- Jinja ----------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _environment():
    """The sandbox for templates: they come from the internet, like the model."""
    from datetime import datetime

    try:
        import jinja2
        from jinja2 import ext, nodes
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as e:
        raise ImportError('chat templates need jinja2: pip install "tuetoken[auto]"') from e

    class Generation(ext.Extension):
        """`{% generation %}` marks the words of the assistant, for training. The text is the same."""

        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_same"), [], [], body).set_lineno(line)

        def _same(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, ext.loopcontrols])
    env.filters["tojson"] = tojson  # (the one of Jinja escapes HTML)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda form: datetime.now().strftime(form)
    return env


@functools.lru_cache(maxsize=64)
def _compiled(template):
    return _environment().from_string(template)


# ---- what a template gets to see ----------------------------------------------------------------


def _plain(value):
    """`value` as in JSON. What JSON does not have, like an image, becomes a string that names it:
    templates only ask whether it is there, and code from the internet must not touch it."""
    kind = type(value)
    if kind in _SCALARS or (kind is dict and _SCALARS.issuperset(map(type, value.values()))
                            and _SCALARS.issuperset(map(type, value))):
        return value  # nearly all messages
    for base, convert in ((str, str.__str__), (int, int.__int__), (float, float.__float__)):
        if isinstance(value, base):  # an enum, for example
            return convert(value)
    if isinstance(value, Mapping):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return (tuple if kind is tuple else list)(map(_plain, value))
    if hasattr(kind, "__dataclass_fields__"):
        from dataclasses import fields

        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if callable(getattr(value, "model_dump", None)):  # pydantic
        return _plain(value.model_dump())
    if kind.__module__ == "numpy" and getattr(value, "shape", None) == ():
        return _plain(value.item())
    return f"<{kind.__name__}>"


def _messages(chat):
    """The messages as dicts without None, and with thoughts under all names that templates know."""
    messages = []
    for message in getattr(chat, "messages", chat):
        plain = _plain(message)
        if not isinstance(plain, dict):
            raise TypeError(f"a message of a chat has to be a dict, not {message!r}")
        if None in plain.values():
            plain = {k: v for k, v in plain.items() if v is not None}
        if not plain.keys().isdisjoint(_REASONING):
            thoughts = next(plain[name] for name in _REASONING if name in plain)
            plain = {"thinking": thoughts, **plain, "reasoning_content": thoughts}
        messages.append(plain)
    return messages


def _tools(tools):
    """Tools as JSON schemas. `transformers` makes them from functions."""
    schemas = []
    for tool in tools:
        if isinstance(tool, (types.FunctionType, types.MethodType)):
            try:
                from transformers.utils import get_json_schema
            except ImportError as e:
                raise ImportError("a function as a tool needs `transformers`, which makes its JSON schema; "
                                  "a schema works without it") from e
            tool = get_json_schema(tool)
        elif not isinstance(tool, dict):
            raise ValueError(f"a tool has to be a JSON schema (a dict) or a function, not {tool!r}")
        schemas.append(tool)
    return _plain(schemas)


# ---- running a template ---------------------------------------------------------------------------


def _copy(value):
    return {k: _copy(v) for k, v in value.items()} if type(value) is dict else (
        list(map(_copy, value)) if type(value) is list else value)


def _mark_end(messages, field, template):
    """Put `_TAG` behind the text in `field` of the last message. Returns that text."""
    last = messages[-1] = _copy(messages[-1])
    text = last.get(field)
    if text is None:
        raise ValueError(f"continue_final_message: the last message has no {field!r}")
    same = [name for name in _REASONING if last.get(name) == text] if field in _REASONING else [field]
    if not any(name in template for name in same):
        raise ValueError(f"continue_final_message: the chat template does not use {field!r}")
    if isinstance(text, str):
        last.update((name, text + _TAG) for name in same)
        return text
    for part in reversed(text):  # parts of a message: the last one that is a text
        if "text" in part:
            text, part["text"] = part["text"], part["text"] + _TAG
            return text
    raise ValueError("continue_final_message: the last message has no text")


def _named(tokens):
    """The special tokens that a tokenizer has, by the names that templates use."""
    return {name: token for name, token in zip(_TOKENS, tokens) if token}


def render(template, tokens, chat, tools=None, documents=None, add_generation_prompt=False,
           continue_final_message=False, more=None):
    """The text of a conversation. `tokens` are the special tokens in the order of `_TOKENS`, `more` has
    other variables for the template."""
    variables = _named(tokens)
    if more:
        variables.update(_plain(more))
    run = _compiled(template).render
    messages = _messages(chat)
    if not messages:
        raise ValueError("a chat template needs at least one message")
    if documents is not None and not all(isinstance(d, dict) for d in documents):
        raise TypeError("documents have to be dicts with a 'title' and a 'text'")
    final = None
    if continue_final_message:
        if add_generation_prompt:
            raise ValueError("continue_final_message goes on with the last message, add_generation_prompt starts "
                             "a new one: use one of them")
        final = _mark_end(messages, continue_final_message if isinstance(continue_final_message, str) else "content",
                          template)
    text = run(messages=messages, tools=None if tools is None else _tools(tools), documents=_plain(documents),
               add_generation_prompt=add_generation_prompt, **variables)
    if final is None:
        return text
    end = text.rfind(_TAG.strip())
    if end < 0 or final.strip() not in text:
        raise ValueError("continue_final_message: the chat template leaves out the last message, or parts of it")
    # (if the template takes away spaces at the end of a message, there must be none)
    return text[:end] if text.startswith(_TAG, end) else text[:end].rstrip()


# ---- templates that only put strings around the messages ----------------------------------------------

# With one of these, a template does more than that, or gives another text tomorrow.
_MORE = ("strftime", "now(", "date_string", "random", ".strip(", ".lstrip(", ".rstrip(", ".replace(", ".split(",
         ".lower(", ".upper(", "think", "reasoning")
# Conversations from which the strings are learned. The same string has to be in all of the places
# where it can be; two messages of one role in a row are left to Jinja.
_LEARN = (("system", "user", "assistant", "user"), ("user", "assistant", "user", "assistant", "user"),
          ("system", "user", "assistant"), ("user", "assistant"), ("system", "user"), ("user",))


@functools.lru_cache(maxsize=64)
def learn(template, tokens):
    """A function `(messages, add_generation_prompt)` that returns what the template gives, or None
    for empty messages, those with more than a role and a text, and other special cases. None if the
    template does more than to put fixed strings around the texts. `tokens` as for `render`."""
    if any(word in template.lower() for word in _MORE):
        return None
    run, given = _compiled(template).render, _named(tokens)

    def jinja(roles, texts, prompt):
        messages = [{"role": r, "content": t} for r, t in zip(roles, texts)]
        try:
            return run(messages=messages, tools=None, documents=None, add_generation_prompt=prompt, **given)
        except Exception:
            return None

    start, between, end, known = {}, {}, {}, []
    for roles in _LEARN:
        for prompt in (False, True):
            marks = [f"@tuetoken-{i}@" for i in range(len(roles))]
            text = jinja(roles, marks, prompt)
            if text is None:
                break  # not allowed, such as a system prompt: Jinja has the message for it
            strings = []
            for mark in marks:
                before, found, text = text.partition(mark)
                if not found or mark in text:
                    return None
                strings.append(before)
            learned = [(start, roles[0], strings[0]), (end, (roles[-1], prompt), text)]
            learned += [(between, pair, s) for pair, s in zip(zip(roles, roles[1:]), strings[1:])]
            if any(table.setdefault(key, s) != s for table, key, s in learned):
                return None
        else:
            known.append(roles)

    def fast(messages, prompt):
        if type(messages) is not list or not messages:
            return None
        parts, last = [], None
        for m in messages:
            if type(m) is not dict or len(m) != 2:
                return None
            role, text = m.get("role"), m.get("content")
            if type(role) is not str or type(text) is not str or not text:
                return None
            string = start.get(role) if last is None else between.get((last, role))
            if string is None:
                return None
            parts += (string, text)
            last = role
        string = end.get((last, prompt))
        return None if string is None else "".join((*parts, string))

    # A template may also look into the texts. If it does, then for something that it names itself.
    from jinja2 import nodes

    texts = {node.value for node in _environment().parse(template).find_all(nodes.Const) if type(node.value) is str}
    texts |= {"  spaces around \n ", "\n", "x" * 5000, *given.values()}
    for text in texts - {""}:
        for roles in known[:3]:
            messages = [{"role": r, "content": text} for r in roles]
            if any(fast(messages, prompt) != jinja(roles, [text] * len(roles), prompt) for prompt in (False, True)):
                return None
    return fast
