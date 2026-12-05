# -*- coding: utf-8 -*-
# EN: Figure 3 and highdim_numbers.json for chapter 8 of main.tex (high dimension).
"""
Рисунок и числа к главе 8 записки (большая размерность): fig_highdim.png и highdim_numbers.json.
Использует только сохранённые результаты прежних расчётов:
  orbit_localization_results.json  --- Монте-Карло: n*_CR/n*_known и P̄ при d = 16..256 (orbit_localization_checks.py);
  fisher_mra_data/exponent_table.json --- точная квадратура посаженной модели (fisher_mra_checks.py);
и формулу p_d(A) из fisher_mra.py (квадратура, без моделирования).

    python figures_highdim.py
"""
import json, math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from orbitrec import fisher as fm

C_F = "#1f6fb4"                                    # показатели f, g
C_D = {64: "#9ecae1", 128: "#4292c6", 256: "#08519c"}
GREY = "#7f7f7f"


def f_exp(a):
    a = np.asarray(a, float)
    return np.where(a <= 2 / 3, 1 - a, np.where(a < 2, (2 - a) ** 2 / (8 * a), 0.0))


def g_exp(a):
    a = np.asarray(a, float)
    return np.where(a <= 2, 0.0, np.where(a <= 8, (np.sqrt(a) - np.sqrt(2)) ** 2 / 2, a / 4 - 1))


def _letter(ax, s, fn):
    if fn is not None:
        fn(ax, s)
    else:
        ax.text(-0.1, 1.04, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
                fontsize=matplotlib.rcParams.get("font.size", 8) + 1)


def load():
    OL = json.load(open("orbit_localization_results.json"))
    ET = json.load(open("fisher_mra_data/exponent_table.json"))
    return OL["phase_transition"], ET


def numbers(PT, ET, dims=(64, 128, 256), alphas=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)):
    rows = []
    for d in dims:
        for a in alphas:
            v = PT[f"{d}_{a}"]; A = a * math.log(d); Pb = 1 - v["miss"]
            lp = fm.rem_logp(math.log(d), a)[0]
            rows.append(dict(d=d, alpha=a, ratio=v["ratio"], inv_pbar=1 / Pb, inv_pd=math.exp(-lp),
                             lower=1 / (Pb + 8 * A / d), map_hit=v["hit"]))
    ex = [dict(alpha=r["alpha"], ext=r["ext"], pred=r["pred"]) for r in ET["rows"]]
    return dict(rows=rows, exponents=ex, logd=ET["logd"])


def make_figure(PT, ET, fname="fig_highdim.png", letter=None):
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw=dict(wspace=0.36))
    # (a) показатели f и g
    ax = axs[0]
    a1 = np.linspace(0.02, 2, 300); a2 = np.linspace(2, 12, 300)
    ax.plot(a1, f_exp(a1), color=C_F, lw=1.8, zorder=2)
    ax.plot(a2, g_exp(a2), color=C_F, lw=1.8, ls=(0, (4, 2)), zorder=2)
    pts = [(r["alpha"], r["ext"]) for r in ET["rows"] if r["ext"] is not None and r["alpha"] <= 12]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=3.0, mfc="white", mec=C_F, mew=0.9, ls="none", zorder=3,
            label="exact quadrature")
    ax.axvline(2, color=GREY, ls=":", lw=0.9, zorder=1)
    ax.text(2.15, 1.93, r"$\alpha=2$", color=GREY, fontsize=fs, ha="left", va="top")
    ax.text(0.78, 0.5, r"$f(\alpha)$", color=C_F, fontsize=fs, ha="left", va="center")
    ax.text(7.25, 0.6, r"$g(\alpha)$", color=C_F, fontsize=fs, ha="left", va="center")
    ax.set_xlim(0, 12.3); ax.set_ylim(-0.04, 2.05)
    ax.set_xlabel(r"signal-to-noise $\alpha=\|\theta\|^2/(\sigma^2\log d)$")
    ax.set_ylabel("exponent")
    ax.set_title("Alignment probability: exact exponents", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=fs, handletextpad=0.3, borderaxespad=0.1, bbox_to_anchor=(0.27, 0.99))
    _letter(ax, "a", letter)
    # (b) цена неизвестных сдвигов
    ax = axs[1]
    agrid = np.exp(np.linspace(math.log(0.45), math.log(8.5), 60))
    for d in (64, 128, 256):
        al = sorted({v["alpha"] for k, v in PT.items() if v["d"] == d})
        y = [PT[f"{d}_{a}"]["ratio"] for a in al]
        yp = [math.exp(-fm.rem_logp(math.log(d), a)[0]) for a in agrid]
        ax.plot(agrid, yp, color=C_D[d], lw=1.2, zorder=2)
        ax.plot(al, y, "o", color=C_D[d], ms=3.4, ls="-", lw=1.2, zorder=3, label=f"$d={d}$")
        ax.lines[-1].set_linestyle("none")
    ax.axhline(1, color=GREY, lw=0.8, zorder=1)
    ax.axvline(2, ymax=0.6, color=GREY, ls=":", lw=0.9, zorder=1)
    ax.text(0.32, 1.03, "known shifts", color=GREY, fontsize=fs, ha="left", va="bottom")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=C_D[d], marker="o", ms=3.4, lw=1.2, label=f"$d={d}$") for d in (64, 128, 256)]
    ax.legend(handles=hs, frameon=False, loc="upper right", fontsize=fs, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1,
              title="points: Monte Carlo\nlines: $1/p_d(A)$", title_fontsize=fs, alignment="left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlim(0.3, 10.5); ax.set_ylim(0.9, 34)
    ax.set_xlabel(r"signal-to-noise $\alpha$")
    ax.set_ylabel("price of unknown shifts")
    ax.set_title(r"Above $\alpha=2$ unknown shifts cost almost nothing", loc="left")
    _letter(ax, "b", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                                "xtick.labelsize": 6, "ytick.labelsize": 6,
                                "axes.spines.top": False, "axes.spines.right": False})
    PT, ET = load()
    json.dump(numbers(PT, ET), open("highdim_numbers.json", "w"), indent=1)
    make_figure(PT, ET)
    print("fig_highdim.png highdim_numbers.json")
