"""The documentation fits the package: docstrings, type stub, README, changelog and test table.

    pytest tests/test_docs.py          # without network
"""
import ast
import inspect
import pathlib
import re

import pytest

import tuetoken

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = "https://github.com/tuetoken-org/tuetoken/"
STUB = ast.parse((pathlib.Path(tuetoken.__file__).parent / "__init__.pyi").read_text(encoding="utf-8"))
CLASSES = {node.name: node for node in STUB.body if isinstance(node, ast.ClassDef) and node.name in tuetoken.__all__}


def read(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"no {name} here")
    return path.read_text(encoding="utf-8")


def functions(body):
    return [node for node in body if isinstance(node, ast.FunctionDef)]


def documented():
    """(name, what it is at runtime, its nodes in the stub) of everything that is public."""
    for name in tuetoken.__all__:
        if name in CLASSES:
            cls = getattr(tuetoken, name)
            yield name, cls, [CLASSES[name]]
            for member in {f.name for f in functions(CLASSES[name].body) if not f.name.startswith("__")}:
                nodes = [f for f in functions(CLASSES[name].body) if f.name == member]
                yield f"{name}.{member}", inspect.getattr_static(cls, member), nodes
        elif name != "__version__":
            yield name, getattr(tuetoken, name), [f for f in functions(STUB.body) if f.name == name]


def test_docstrings_are_the_same_in_the_stub():
    seen = 0
    for name, thing, nodes in documented():
        texts = [ast.get_docstring(node) for node in nodes]
        want = inspect.getdoc(getattr(thing, "__func__", thing))
        assert want and want in texts, f"{name}: other text in the stub, or none"
        assert len(want.splitlines()[0]) <= 100, name
        seen += 1
    assert seen > 70


def test_everything_public_is_in_the_stub():
    for name, node in CLASSES.items():
        here = {f.name for f in functions(node.body)} | {a.target.id for a in node.body if isinstance(a, ast.AnnAssign)}
        # functions of the core that only `AutoTokenizer` uses
        internal = {m for m in dir(tuetoken.Tokenizer) if re.match("encode_special_|set_|encode_ordinary_no_prefix", m)}
        there = {m for m in dir(getattr(tuetoken, name)) if not m.startswith("_")}
        assert there - here <= (internal if name == "Tokenizer" else set()), name


# ---- README ------------------------------------------------------------------------------------


def blocks(language):
    return re.findall(rf"^```{language}\n(.*?)^```", read("README.md"), re.M | re.S)


def parameters(cls, method):
    """The names of all parameters of a method, or None if it takes any keyword."""
    out = set()
    for f in functions(CLASSES[cls].body):
        if f.name == method:
            if f.args.kwarg is not None:
                return None
            out |= {a.arg for a in (*f.args.args, *f.args.kwonlyargs)}
    return out


def test_readme_examples_use_what_exists():
    kinds, calls = {"tok": "AutoTokenizer", "enc": "Tokenizer", "stream": "DecodeStream"}, 0
    assert blocks("python")
    for block in blocks("python"):
        tree = ast.parse(block)  # raises an error if it is no Python
        kind = dict(kinds, tok="transformers") if "from transformers" in block else kinds
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "tuetoken":
                assert all(a.name in tuetoken.__all__ for a in node.names), block
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
                continue
            owner, name = node.value.id, node.attr
            if owner == "tuetoken":
                assert name in tuetoken.__all__, name
            cls = owner if owner in CLASSES else kind.get(owner)
            if cls in CLASSES:
                known = {f.name for f in functions(CLASSES[cls].body)}
                known |= {a.target.id for a in CLASSES[cls].body if isinstance(a, ast.AnnAssign)}
                assert name in known, f"{cls}.{name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                owner = node.func.value.id
                cls = owner if owner in CLASSES else kind.get(owner)
                if cls in CLASSES:
                    names = parameters(cls, node.func.attr)
                    calls += 1
                    assert names is None or {k.arg for k in node.keywords} <= names, ast.unparse(node)
    assert calls > 25


def test_readme_links():
    text = read("README.md")
    headings = {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.*)$", text, re.M)}
    anchors = re.findall(r"\]\(#([^)]+)\)", text)
    assert anchors and set(anchors) <= headings
    raw = REPO.replace("github.com", "raw.githubusercontent.com")
    paths = re.findall(rf"(?:{re.escape(REPO)}(?:blob|tree)/main/|{re.escape(raw)}main/)([^)\"#\s]+)", text)
    assert paths
    for path in paths:
        assert (ROOT / path).exists(), path
    assert not re.findall(r"\]\((?!https?://|#)", text), "PyPI cannot follow links inside of the repo"


# ---- changelog, versions, tests -------------------------------------------------------------------


def test_versions():
    project = re.search(r'^version = "(.+)"$', read("pyproject.toml"), re.M)[1]
    assert re.search(r'^version = "(.+)"$', read("Cargo.toml"), re.M)[1] == project
    log = read("CHANGELOG.md")
    versions = re.findall(r"^## ([\d.]+) \((\d{4}-\d\d-\d\d)\)$", log, re.M)
    assert versions[0][0] == project
    order = [tuple(map(int, v.split("."))) for v, _ in versions]
    assert order == sorted(order, reverse=True) and [d for _, d in versions] == sorted((d for _, d in versions), reverse=True)


def test_every_test_file_is_in_the_table():
    table = read("tests/README.md")
    for path in (ROOT / "tests").glob("*.py"):
        assert f"`{path.name}`" in table, path.name
