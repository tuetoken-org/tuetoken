"""The files of a model, in a directory or in a repo on Hugging Face, and files made of them."""

import atexit
import contextlib
import functools
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path


def fetcher(source, **options):
    """A function from the name of a file to its path; it raises an error if the model has no
    such file. `source` is a directory or a repo id, `options` are those of `hf_hub_download`."""
    source = os.fspath(source)
    if os.path.isdir(source):
        def get(name):
            path = os.path.join(source, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"no {name} in {source!r}")
            return path
    else:
        from huggingface_hub import hf_hub_download

        options = {name: value for name, value in options.items() if value is not None}

        def get(name):
            return hf_hub_download(source, name, **options)

    answers = {}  # one request for each file, also if it does not exist

    def fetch(name):
        if name not in answers:
            try:
                answers[name] = get(name)
            except Exception as e:
                answers[name] = e
        if isinstance(answers[name], Exception):
            raise answers[name]
        return answers[name]

    return fetch


def find(fetch, name):
    """The path of a file, or None if the model does not have it.

    Without a connection only the files count that were downloaded before. But if Hugging Face
    refuses to answer (too many requests, no access), this is an error: a tokenizer that has lost
    its special tokens would give wrong ids."""
    try:
        return fetch(name)
    except FileNotFoundError as e:
        if getattr(e.__cause__, "response", None) is not None:
            raise
    except Exception as e:
        if not type(e).__name__.endswith("EntryNotFoundError"):
            raise
    return None


def read_json(fetch, name):
    """What is in a file, or an empty dict if the model does not have it."""
    path = find(fetch, name)
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_config(fetch):
    """What the files next to a tokenizer say about it: names of special tokens, limits, the
    chat template. As in transformers, the other files count only if the config does not list
    the added tokens, as those of older models."""
    config = read_json(fetch, "tokenizer_config.json")
    if "added_tokens_decoder" not in config:
        config = {**config, **read_json(fetch, "special_tokens_map.json"),
                  "added_tokens.json": read_json(fetch, "added_tokens.json")}
    template = find(fetch, "chat_template.jinja")
    if template is not None:
        with open(template, encoding="utf-8") as f:
            config["chat_template"] = f.read()
    return config


def key_of(paths, *more):
    """A name for what is made of these files and values: another one if any of them changes."""
    files = [(os.path.abspath(path), os.stat(path).st_size, os.stat(path).st_mtime_ns) for path in paths]
    return hashlib.sha1(json.dumps([files, more], sort_keys=True).encode()).hexdigest()[:16]


_not_kept = {}  # name: path in a temporary directory


@functools.lru_cache(maxsize=None)
def _temporary_folder():
    folder, process = tempfile.mkdtemp(prefix="tuetoken-"), os.getpid()
    atexit.register(lambda: os.getpid() == process and shutil.rmtree(folder, ignore_errors=True))
    return folder


def converted(name, make, cache_dir=None):
    """The path of a JSON file with what `make()` returns: made once and kept in `~/.cache/tuetoken`.
    If nothing can be written there, it is made for this process, in a temporary directory."""
    try:
        folder = os.fspath(cache_dir or Path.home() / ".cache" / "tuetoken")
    except RuntimeError:  # a user without a home
        folder = os.devnull
    path = os.path.join(folder, name)
    if name not in _not_kept and not _can_be_read(path):
        data = make()
        try:
            os.makedirs(folder, exist_ok=True)
            _write(path, data)
        except OSError:
            if cache_dir:
                raise
            path = os.path.join(_temporary_folder(), name)
            _write(path, data)
            _not_kept[name] = path
    return _not_kept.get(name, path)


def _write(path, data):
    # other processes and threads see all of the file or nothing
    part = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(part, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.rename(part, path)
    except FileExistsError:  # Windows: another one was faster, and may be reading its file already
        if not _can_be_read(path):
            raise
    finally:
        with contextlib.suppress(OSError):
            os.remove(part)


def _can_be_read(path):
    # Windows refuses it for a moment after a file got its name
    for pause in (0.001, 0.01, 0.1, 1, None) if os.name == "nt" else (None,):
        try:
            with open(path, "rb"):
                return True
        except PermissionError:
            if pause is None:
                return False
            time.sleep(pause)
        except OSError:
            return False
