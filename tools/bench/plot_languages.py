"""Draw bench_languages.svg and .png (2x) from results_languages.json.

    python tools/bench/bench_languages.py     # measure
    python tools/bench/plot_languages.py      # draw
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results_languages.json")) as f:
    R = json.load(f)
META = R["meta"]
THREADS = str(META["threads"])
NAMES = {"en": "English", "de": "German", "ru": "Russian", "ar": "Arabic", "zh": "Chinese", "ja": "Japanese"}

# the look of plot_vs_all.py
INK, BLUE, TICK = "#0F172A", "#1D4ED8", "#64748B"
DARK, LIGHT, BASELINE = "#94A3B8", "#CBD5E1", "#E2E8F0"
COLORS = {"tuetoken": BLUE, "hf": DARK, "tiktoken": LIGHT}
LABELS = {"tuetoken": "tuetoken", "hf": "Hugging Face tokenizers", "tiktoken": "tiktoken"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none",
    "svg.hashsalt": "tuetoken",
})


def bar(ax, y, length, height, color, radius=3.0):
    """A bar from x = 0 with a rounded end (`radius` in points)."""
    box, fig = ax.get_position(), ax.figure
    rx = radius * ax.get_xlim()[1] / (box.width * fig.get_figwidth() * 72)
    ry = radius * abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / (box.height * fig.get_figheight() * 72)
    rx, ry = min(rx, length / 2), min(ry, height / 2)
    top, bottom = y - height / 2, y + height / 2
    points = [(0, bottom), (length - rx, bottom), (length, bottom), (length, bottom - ry), (length, top + ry),
              (length, top), (length - rx, top), (0, top), (0, bottom)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(points, codes), facecolor=color, edgecolor="none"))


def panel(fig, box, title, kind, what, threads, step):
    rows = [(NAMES[lang], {lib: row[lib][threads][kind][what] for lib in COLORS}) for lang, row in R["languages"].items()]
    ax = fig.add_axes(box)
    limit = max(r["tuetoken"] for _, r in rows) * 1.02
    ax.set_xlim(0, limit)
    ax.set_ylim(len(rows) - 0.42, -0.5)
    for i, (_, r) in enumerate(rows):
        bar(ax, i - 0.16, r["tuetoken"], 0.36, BLUE)
        bar(ax, i + 0.13, r["hf"], 0.13, DARK, 1.6)
        bar(ax, i + 0.30, r["tiktoken"], 0.13, LIGHT, 1.6)
        value = ax.annotate(f"{r['tuetoken']:,.0f}" + (" MB/s" if i == 0 else ""), (r["tuetoken"], i - 0.16), (7, 0),
                            textcoords="offset points", fontsize=11, fontweight="medium", color=INK, va="center")
        ax.annotate(f"{r['tuetoken'] / max(r['hf'], r['tiktoken']):.1f}×", (1, 0.5), (7, 0), xycoords=value,
                    textcoords="offset points", fontsize=10, color=TICK, va="center")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=10.5)
    ticks = range(0, int(limit) + 1, step)
    ax.set_xticks(ticks, ["0"] + [f"{t:,}" for t in ticks[1:]], fontsize=9.5)
    ax.tick_params(length=0, pad=8, colors=TICK)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    fig.text(box[0], box[1] + box[3] + 0.018, title, fontsize=14, fontweight="medium", color=INK, va="bottom")


fig = plt.figure(figsize=(16, 9), facecolor="white")
fig.text(0.048, 0.925, "tuetoken by language", fontsize=24, fontweight="bold", color=INK, va="center")
fig.text(0.048, 0.878, "MB of text per second, o200k_base, the same token ids from all three · "
         "× against the faster one of the other two", fontsize=11.5, color=TICK, va="center")

LEFT, RIGHT, WIDTH, HEIGHT = 0.115, 0.605, 0.285, 0.292
panel(fig, (LEFT, 0.500, WIDTH, HEIGHT), "Encode new text, 1 thread", "lists", "first", "1", 50)
panel(fig, (RIGHT, 0.500, WIDTH, HEIGHT), f"Encode new text, {THREADS} threads", "lists", "first", THREADS, 200)
panel(fig, (LEFT, 0.108, WIDTH, HEIGHT), "Decode, 1 thread", "lists", "decode", "1", 200)
panel(fig, (RIGHT, 0.108, WIDTH, HEIGHT), f"Decode, {THREADS} threads", "lists", "decode", THREADS, 500)

# legend, on the line of the title, up to the right margin
def width(text):
    return text.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width


x = 0.955
for lib, logo in (("tiktoken", "openai.png"), ("hf", "huggingface.png"), ("tuetoken", None)):
    label = fig.text(x, 0.925, f"{LABELS[lib]} {META['versions'][lib]}", fontsize=11, color=INK, ha="right", va="center",
                     fontweight="bold" if lib == "tuetoken" else "normal")
    x -= width(label) + 0.006
    if logo:
        img = Image.open(os.path.join(HERE, "assets", logo)).convert("RGBA")
        fig.add_artist(AnnotationBbox(OffsetImage(img, zoom=13 / img.height), (x - 0.0035, 0.9255),
                                      xycoords=fig.transFigure, frameon=False, pad=0))
        x -= 0.012
    fig.add_artist(Rectangle((x - 0.011, 0.918), 0.011, 0.0145, facecolor=COLORS[lib], edgecolor="none",
                             transform=fig.transFigure))
    x -= 0.029

cpu = META["cpu"].replace(" 48-Core Processor", "")
fig.text(0.048, 0.028, f"{cpu}, {META['threads']} threads · Python {META['python']} · FineWeb-Edu and FineWeb-2, "
         f"{META['mb']:.0f} MB of documents per language, to Python lists of ids · median of {META['runs']} fresh processes",
         fontsize=9.5, color=TICK, va="center")

fig.savefig(os.path.join(HERE, "bench_languages.svg"), metadata={"Date": None})
fig.savefig(os.path.join(HERE, "bench_languages.png"), dpi=200)
print("wrote bench_languages.svg and .png")
