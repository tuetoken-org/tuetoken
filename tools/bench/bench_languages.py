"""Speed by language: tuetoken, tiktoken and Hugging Face tokenizers on the same documents.

    pip install tuetoken tiktoken tokenizers pyarrow huggingface_hub
    python tools/bench/bench_languages.py                       # all languages
    python tools/bench/bench_languages.py --mb 20 --threads 8 en zh

Writes tools/bench/results_languages.json and prints it as Markdown tables;
tools/bench/plot_languages.py draws bench_languages.png from it.

How it is measured:
- Text: the first documents of FineWeb-Edu (English) and FineWeb-2 (the other
  languages), `--mb` MB of UTF-8 each.
- All libraries use OpenAI's `o200k_base`. Their ids, and the texts decoded from
  them, are compared before any timing.
- "lists": every document as a Python list of ids. "arrays": no Python int per
  token, each library's own way: one NumPy array (tuetoken), one NumPy array per
  document (tiktoken), `Encoding` objects whose ids are not read (Hugging Face).
- Every cell is a fresh process that loads the tokenizer and encodes all
  documents once ("first": nothing has been seen before), then again ("repeat").
  The table shows the median of `--runs` processes.
- MB/s are 10^6 bytes of UTF-8 text per second, loading not included.
"""

import argparse
import importlib.metadata as md
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_languages.json")
FINEWEB2 = "datasets/HuggingFaceFW/fineweb-2/data/%s/train/000_00000.parquet"
LANGUAGES = {
    "en": ("English", "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"),
    "de": ("German", FINEWEB2 % "deu_Latn"),
    "ru": ("Russian", FINEWEB2 % "rus_Cyrl"),
    "ar": ("Arabic", FINEWEB2 % "arb_Arab"),
    "zh": ("Chinese", FINEWEB2 % "cmn_Hani"),
    "ja": ("Japanese", FINEWEB2 % "jpn_Jpan"),
}
LIBRARIES = {"tuetoken": "tuetoken", "tiktoken": "tiktoken", "hf": "tokenizers"}


def download(lang, mb, path):
    """The first `mb` MB of documents of a language, as a JSON list."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    docs, size = [], 0
    with HfFileSystem().open(LANGUAGES[lang][1], block_size=8 << 20) as fh:
        for batch in pq.ParquetFile(fh).iter_batches(batch_size=1000, columns=["text"]):
            for text in batch["text"]:
                docs.append(text.as_py())
                size += len(docs[-1].encode())
                if size >= mb * 1e6:
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(docs, f)
                    return


def load(lib, threads):
    """The calls of a library: texts to lists of ids, texts to arrays, lists of ids to texts."""
    if lib == "tuetoken":
        import tuetoken

        tok = tuetoken.Tokenizer.from_tiktoken("o200k_base")
        return {
            "lists": lambda docs: tok.encode_ordinary_batch(docs, num_threads=threads),
            "arrays": lambda docs: tok.encode_ordinary_to_buffer(docs, num_threads=threads),
            "decode": lambda ids: tok.decode_batch(ids, num_threads=threads),
        }
    if lib == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")

        def to_numpy(doc):
            return enc.encode_to_numpy(doc, disallowed_special=())

        if threads == 1:
            return {
                "lists": lambda docs: [enc.encode_ordinary(d) for d in docs],
                "arrays": lambda docs: [to_numpy(d) for d in docs],
                "decode": lambda ids: [enc.decode(i) for i in ids],
            }
        pool = ThreadPoolExecutor(threads)
        return {
            "lists": lambda docs: enc.encode_ordinary_batch(docs, num_threads=threads),
            "arrays": lambda docs: list(pool.map(to_numpy, docs)),
            "decode": lambda ids: enc.decode_batch(ids, num_threads=threads),
        }
    import tokenizers
    from huggingface_hub import hf_hub_download

    tok = tokenizers.Tokenizer.from_file(hf_hub_download("Xenova/gpt-4o", "tokenizer.json"))
    if hasattr(tok, "compile"):  # tokenizers 1.0; older ones take RAYON_NUM_THREADS
        tok = tok.compile()
        tokenizers.set_max_threads(threads)
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)

    def decode(ids):
        if hasattr(tok, "decode_batch"):
            return tok.decode_batch(ids, skip_special_tokens=False)
        return [tok.decode(i, skip_special_tokens=False) for i in ids]  # 1.0 has no parallel decoding

    return {
        "lists": lambda docs: [e.ids for e in encode(docs, add_special_tokens=False)],
        "arrays": lambda docs: encode(docs, add_special_tokens=False),
        "decode": decode,
    }


def worker(lib, threads, kind, path):
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)
    mb = sum(len(d.encode()) for d in docs) / 1e6
    calls = load(lib, threads)

    def timed(fn, arg):
        t0 = time.perf_counter()
        out = fn(arg)
        return mb / (time.perf_counter() - t0), out

    first, out = timed(calls[kind], docs)
    speed = {"first": first, "repeat": timed(calls[kind], docs)[0]}
    if kind == "lists":
        speed["decode"] = timed(calls["decode"], out)[0]
    print(json.dumps(speed))


def verify(langs, threads, path):
    """Same ids and same texts from every library, on every document."""
    libs = {lib: load(lib, threads) for lib in LIBRARIES}
    for lang in langs:
        with open(path(lang), encoding="utf-8") as f:
            docs = json.load(f)
        ids = {lib: calls["lists"](docs) for lib, calls in libs.items()}
        for lib, calls in libs.items():
            assert ids[lib] == ids["tuetoken"], f"{lang}: ids of {lib} differ"
            assert calls["decode"](ids[lib]) == docs, f"{lang}: texts of {lib} differ"
        print(f"{LANGUAGES[lang][0]}: {len(docs)} documents, {sum(map(len, ids['tuetoken']))} tokens, all equal", flush=True)


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def usable_cpus():
    """CPUs this process may use: affinity and, in a container, its quota."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        return n if quota == "max" else max(1, min(n, int(quota) // int(period)))
    except (OSError, ValueError):
        return n


# what a table shows: title, kind of output, pass
TABLES = (
    ("Encode new text to lists", "lists", "first"),
    ("Encode the same text again, to lists", "lists", "repeat"),
    ("Encode new text to arrays", "arrays", "first"),
    ("Encode the same text again, to arrays", "arrays", "repeat"),
    ("Decode", "lists", "decode"),
)


def show(results):
    meta, rows = results["meta"], results["languages"]
    versions = ", ".join(f"{LIBRARIES[k]} {v}" for k, v in meta["versions"].items())
    print(f"\n{meta['cpu']}, up to {meta['threads']} threads; {versions}; MB/s\n")
    for title, kind, what in TABLES:
        for threads in ("1", str(meta["threads"])):
            print(f"| {title}, {threads} thread{'s' * (threads != '1')} | Hugging Face | tiktoken | tuetoken | against the faster one |\n|---|---:|---:|---:|---:|")
            for lang, row in rows.items():
                hf, tk, tt = (row[lib][threads][kind][what] for lib in ("hf", "tiktoken", "tuetoken"))
                print(f"| {LANGUAGES[lang][0]} | {hf:,.0f} | {tk:,.0f} | {tt:,.0f} | {tt / max(hf, tk):.1f}x |")
            print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("languages", nargs="*", metavar="language", help=f"of {', '.join(LANGUAGES)}; default: all")
    ap.add_argument("--mb", type=float, default=20, help="text per language (default: 20)")
    ap.add_argument("--threads", type=int, default=usable_cpus(), help="for the parallel runs (default: all CPUs)")
    ap.add_argument("--runs", type=int, default=3, help="processes per cell (default: 3)")
    ap.add_argument("--text", default=os.path.join(tempfile.gettempdir(), "tuetoken-bench-languages"), help="where the downloaded text is kept")
    ap.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker[0], int(a.worker[1]), *a.worker[2:])
    langs = a.languages or list(LANGUAGES)
    if set(langs) - set(LANGUAGES):
        ap.error(f"unknown language: {', '.join(sorted(set(langs) - set(LANGUAGES)))}")

    os.makedirs(a.text, exist_ok=True)

    def path(lang):
        return os.path.join(a.text, f"{lang}-{a.mb:g}mb.json")

    for lang in langs:
        if not os.path.exists(path(lang)):
            download(lang, a.mb, path(lang))
    verify(langs, a.threads, path)

    cells = [(lang, lib, th, kind) for lang in langs for lib in LIBRARIES for th in (1, a.threads) for kind in ("lists", "arrays")]
    runs = {c: [] for c in cells}
    for r in range(a.runs):
        for lang, lib, th, kind in cells if r % 2 == 0 else cells[::-1]:
            env = dict(os.environ, RAYON_NUM_THREADS=str(th), TOKENIZERS_PARALLELISM="false" if th == 1 else "true")
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", lib, str(th), kind, path(lang)]
            out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
            runs[lang, lib, th, kind].append(json.loads(out.splitlines()[-1]))
        print(f"run {r + 1} of {a.runs} done", flush=True)

    def median(cell):
        return {what: round(statistics.median(x[what] for x in runs[cell]), 1) for what in runs[cell][0]}

    results = {
        "meta": {
            "cpu": cpu_name(), "machine": platform.machine(), "threads": a.threads, "python": platform.python_version(),
            "mb": a.mb, "runs": a.runs, "encoding": "o200k_base", "versions": {k: md.version(v) for k, v in LIBRARIES.items()},
        },
        "languages": {
            lang: {lib: {str(th): {kind: median((lang, lib, th, kind)) for kind in ("lists", "arrays")} for th in (1, a.threads)} for lib in LIBRARIES}
            for lang in langs
        },
    }
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
        f.write("\n")
    show(results)


if __name__ == "__main__":
    main()
