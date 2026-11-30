"""Generate Swiss-minimalist 1280x640 GitHub Social Preview (Open Graph) image.

    python tools/bench/make_social_preview.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import matplotlib.patches as mpatches
from matplotlib.path import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
R = json.load(open(os.path.join(HERE, "results_vs_all.json")))


def setup_fonts():
    ttc = "/System/Library/Fonts/HelveticaNeue.ttc"
    if os.path.exists(ttc):
        try:
            from fontTools.ttLib import TTCollection
            cache_dir = os.path.expanduser("~/.cache/tuetoken/fonts")
            os.makedirs(cache_dir, exist_ok=True)
            faces = [
                (0, "HelveticaNeue-Regular.ttf"),
                (10, "HelveticaNeue-Medium.ttf"),
                (1, "HelveticaNeue-Bold.ttf"),
            ]
            ttc_obj = None
            for idx, fname in faces:
                out_p = os.path.join(cache_dir, fname)
                if not os.path.exists(out_p):
                    if ttc_obj is None:
                        ttc_obj = TTCollection(ttc)
                    ttc_obj.fonts[idx].save(out_p)
                fm.fontManager.addfont(out_p)
            return ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
        except Exception:
            pass
    return ["Inter", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]


FONT_STACK = setup_fonts()

# Exact same palette as bench_tokenizers.png — pure white Swiss editorial
BG = "#FFFFFF"
INK = "#0F172A"
SUB = "#475569"
MUTED = "#64748B"
RULE = "#E2E8F0"
BLUE = "#1D4ED8"
ORANGE = "#E4572E"
GRAY_BAR = "#CBD5E1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": FONT_STACK,
    "text.color": INK,
    "figure.facecolor": BG,
})

LOGO_OPENAI = np.asarray(Image.open(os.path.join(ASSETS, "openai.png")).convert("RGBA"))
LOGO_HF = np.asarray(Image.open(os.path.join(ASSETS, "huggingface.png")).convert("RGBA"))


def rounded_bar_right_fig(fig, x, y, w, h, r, facecolor, zorder=3):
    """Flat-left, rounded-right horizontal bar in figure coords (2:1 canvas)."""
    rx = min(r / 2.0, w * 0.48)
    ry = min(r, h * 0.48)
    k = 0.55228475
    verts = [
        (x, y),
        (x + w - rx, y),
        (x + w - rx * (1 - k), y), (x + w, y + ry * (1 - k)), (x + w, y + ry),
        (x + w, y + h - ry),
        (x + w, y + h - ry * (1 - k)), (x + w - rx * (1 - k), y + h), (x + w - rx, y + h),
        (x, y + h),
        (x, y),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]
    fig.patches.append(mpatches.PathPatch(
        Path(verts, codes), transform=fig.transFigure,
        facecolor=facecolor, edgecolor="none", zorder=zorder,
    ))


def rounded_box_fig(fig, x, y, w, h, r, facecolor, edgecolor, lw=0.9, zorder=3):
    rx = r / 2.0
    ry = r
    k = 0.55228475
    verts = [
        (x + rx, y),
        (x + w - rx, y),
        (x + w - rx * (1 - k), y), (x + w, y + ry * (1 - k)), (x + w, y + ry),
        (x + w, y + h - ry),
        (x + w, y + h - ry * (1 - k)), (x + w - rx * (1 - k), y + h), (x + w - rx, y + h),
        (x + rx, y + h),
        (x + rx * (1 - k), y + h), (x, y + h - ry * (1 - k)), (x, y + h - ry),
        (x, y + ry),
        (x, y + ry * (1 - k)), (x + rx * (1 - k), y), (x + rx, y),
        (x + rx, y),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    fig.patches.append(mpatches.PathPatch(
        Path(verts, codes), transform=fig.transFigure,
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder,
    ))


def place_logo(fig, img, xy, size_pt=14.0, zorder=6):
    zoom = size_pt / img.shape[0]
    ab = AnnotationBbox(
        OffsetImage(img, zoom=zoom, interpolation="lanczos"),
        xy, xycoords=fig.transFigure, frameon=False, pad=0.0, zorder=zorder,
    )
    fig.add_artist(ab)


# ── Exact 2:1 Swiss Print Canvas (rendered 2x -> Lanczos to 1280x640) ─────
fig = plt.figure(figsize=(12.8, 6.4), facecolor=BG)

ML, MR = 0.056, 0.944
DIV_X = 0.548

# Crisp top header line (Swiss editorial metadata — zero pills, zero chrome)
fig.text(ML, 0.905, "tuetoken-org / tuetoken", fontsize=11.0, fontweight="medium",
         family="Menlo", color=MUTED, va="center")
fig.text(MR, 0.905, "Rust + Python  ·  MIT", fontsize=11.0, fontweight="normal",
         color=MUTED, ha="right", va="center")
fig.add_artist(mlines.Line2D([ML, MR], [0.855, 0.855], transform=fig.transFigure, color=RULE, lw=1.0))

# Vertical Swiss column hairline
fig.add_artist(mlines.Line2D([DIV_X, DIV_X], [0.105, 0.805], transform=fig.transFigure, color=RULE, lw=1.0))

# ── LEFT COLUMN: Bold solid typography + real BPE token slices ────────────
# Solid pitch-black wordmark (no two-tone SaaS color split)
fig.text(ML - 0.004, 0.680, "tuetoken", fontsize=72, fontweight="bold", color=INK, va="center")

fig.text(
    ML, 0.515,
    "Drop-in AutoTokenizer.\nByte-exact BPE at up to 9 GB/s.",
    fontsize=18.0, fontweight="normal", color=SUB, va="center", linespacing=1.38,
)

# Real o200k_base tokenization of "pip install tuetoken" — authentic BPE visual motif!
fig.text(ML, 0.352, "o200k_base", fontsize=9.5, fontweight="medium", family="Menlo", color=MUTED, va="center")

tokens = [
    ("pip", "113064", "#EFF6FF", "#BFDBFE", BLUE),
    ("·install", "5657", "#F8FAFC", "#CBD5E1", INK),
    ("·tu", "3334", "#EFF6FF", "#BFDBFE", BLUE),
    ("et", "292", "#FFF7ED", "#FED7AA", ORANGE),
    ("oken", "2488", "#F8FAFC", "#CBD5E1", INK),
]

cx = ML
chip_y = 0.232
chip_h = 0.088
pad_x = 0.011
gap_x = 0.0065

for tok_txt, tok_id, fill, edge, tcol in tokens:
    t = fig.text(cx + pad_x, chip_y + chip_h / 2.0, tok_txt,
                 fontsize=14.5, fontweight="medium", family="Menlo", color=tcol, va="center", zorder=5)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    w = (bb.x1 - cx) + pad_x
    rounded_box_fig(fig, cx, chip_y, w, chip_h, 0.010, facecolor=fill, edgecolor=edge, lw=1.0, zorder=3)
    # Token ID cleanly centered underneath each slice
    fig.text(cx + w / 2.0, chip_y - 0.032, tok_id,
             fontsize=9.5, fontweight="normal", family="Menlo", color=MUTED, ha="center", va="center")
    cx += w + gap_x

# Quiet bottom editorial line on left
fig.text(ML, 0.112, "Zero-copy Rust core · never quadratic · Linux / macOS / Windows",
         fontsize=10.2, fontweight="normal", color=MUTED, va="center")

# ── RIGHT COLUMN: Bare Swiss Benchmark Bars (ink on white paper, no box) ──
RX = DIV_X + 0.042
RW = MR - RX

fig.text(RX, 0.785, "Cold 1 GB corpus encode", fontsize=14.5, fontweight="medium", color=INK, va="center")
fig.text(MR, 0.785, "o200k_base · M4 Max", fontsize=10.0, fontweight="normal", color=MUTED, ha="right", va="center")

cold = R["corpus"]["cold"]
tue_mb = cold["tuetoken"][-1]["mbps"]
gt_mb = cold["gigatoken"][-1]["mbps"]
ft_mb = cold["fastokens"][-1]["mbps"]
tk_mb = cold["tiktoken"][-1]["mbps"]
hf_mb = cold["hf"][-1]["mbps"]

rows = [
    ("tuetoken", tue_mb, "4.50 GB/s", None, BLUE, None),
    ("gigatoken", gt_mb, "1.79 GB/s", "2.5×", ORANGE, None),
    ("fastokens", ft_mb, "584 MB/s", "7.7×", GRAY_BAR, None),
    ("tiktoken", tk_mb, "63 MB/s", "71×", GRAY_BAR, LOGO_OPENAI),
    ("HF tokenizers", hf_mb, "10 MB/s", "474×", GRAY_BAR, LOGO_HF),
]

row_top = 0.692
row_step = 0.104
bar_h = 0.028

# Faint baseline spine flush with top bar to bottom bar
fig.add_artist(mlines.Line2D(
    [RX, RX], [row_top - 4 * row_step - 0.028, row_top],
    transform=fig.transFigure, color=RULE, lw=1.0, zorder=2,
))

for i, (name, val, rate_str, sp_str, col, logo) in enumerate(rows):
    ry = row_top - i * row_step
    lbl_x = RX + 0.004
    if logo is not None:
        place_logo(fig, logo, (RX + 0.011, ry + 0.016), size_pt=13.5, zorder=6)
        lbl_x = RX + 0.025

    fig.text(
        lbl_x, ry + 0.016, name,
        fontsize=12.0 if i == 0 else 11.2,
        fontweight="bold" if i == 0 else "normal",
        color=BLUE if i == 0 else INK,
        va="center", zorder=4,
    )

    if sp_str is None:
        fig.text(MR, ry + 0.016, rate_str, fontsize=13.0, fontweight="bold",
                 color=BLUE, ha="right", va="center", zorder=4)
    else:
        t_sp = fig.text(MR, ry + 0.016, sp_str, fontsize=11.0, fontweight="medium",
                        color=BLUE if i >= 3 else MUTED, ha="right", va="center", zorder=4)
        fig.canvas.draw()
        bb_sp = t_sp.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb_sp.x0 - 0.012, ry + 0.016, rate_str, fontsize=11.0, fontweight="normal",
                 color=MUTED, ha="right", va="center", zorder=4)

    # Bare ink-on-paper horizontal bar (no track box!)
    bw = max(0.008, RW * (val / tue_mb))
    rounded_bar_right_fig(fig, RX, ry - 0.028, bw, bar_h, 0.008, facecolor=col, zorder=3)

# Bottom clean 3-stat Swiss footer strip under the right column
fig.add_artist(mlines.Line2D([RX, MR], [0.205, 0.205], transform=fig.transFigure, color=RULE, lw=1.0))

mini = [
    ("9.0 GB/s", "Llama-4-Scout"),
    ("7–20 ms", "cold startup"),
    ("4,381×", "truncation vs HF"),
]
mw = RW / 3.0
for idx, (v, l) in enumerate(mini):
    mx = RX + idx * mw
    fig.text(mx, 0.148, v, fontsize=16.5, fontweight="bold", color=BLUE, va="center")
    fig.text(mx, 0.105, l, fontsize=9.8, fontweight="normal", color=MUTED, va="center")

# 2x supersampled render -> crisp 1280x640 PNG
out = os.path.join(ASSETS, "social_preview.png")
tmp = out + ".2x.png"
fig.savefig(tmp, dpi=200, facecolor=BG)
im = Image.open(tmp).resize((1280, 640), Image.LANCZOS)
im.save(out, optimize=True)
os.remove(tmp)
print("Saved", out, im.size)
