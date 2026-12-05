"""Общий стиль рисунков: три размера шрифта, десятичная запятая на осях, буквы панелей."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SIZES = (8, 7, 6.5)          # заголовки и подписи осей / легенда и пояснения / деления
WIN, EMC, CRBC, TRUE = "#1f5fa8", "#c0392b", "#555555", "#111111"
HCOL = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]


def setup():
    mpl.rcParams.update({
        "font.size": SIZES[0], "axes.titlesize": SIZES[0], "axes.labelsize": SIZES[0],
        "legend.fontsize": SIZES[1], "xtick.labelsize": SIZES[2], "ytick.labelsize": SIZES[2],
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "font.family": "DejaVu Sans", "savefig.dpi": 300, "figure.dpi": 110, "legend.frameon": False,
        "axes.unicode_minus": True,
    })


def _fmt(v, _):
    s = f"{v:g}"
    return s.replace(".", ",").replace("-", "\u2212")


COMMA = FuncFormatter(_fmt)


def comma_axes(ax, x=True, y=True):
    if x and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(COMMA)
    if y and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(COMMA)


def _logfmt(v, _):
    if v <= 0:
        return ""
    if v < 1e-3 or v >= 1e5:
        e = int(round(np.log10(v)))
        return f"$10^{{{e}}}$" if abs(v / 10 ** e - 1) < 1e-6 else ""
    return f"{v:g}".replace(".", ",")


def comma_log(ax, axis="both"):
    from matplotlib.ticker import NullFormatter
    f = FuncFormatter(_logfmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(f); ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(f); ax.yaxis.set_minor_formatter(NullFormatter())


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=SIZES[0] + 2, fontweight="bold", va="bottom", ha="left")


def num(v, nd=3):
    return f"{v:.{nd}f}".replace(".", ",")
