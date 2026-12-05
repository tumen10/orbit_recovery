# -*- coding: utf-8 -*-
# EN: Figure first_order_simple.png for the note "First order instead of third"; reads first_order_simple.json.
"""
Рисунок к записке «Первый порядок вместо третьего»: first_order_simple.png.
Нужны first_order_simple_checks.py (рядом) и first_order_simple.json (его вывод).

    python first_order_simple_figure.py
"""
import json, math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import first_order_simple_checks as ck

C_TH, C_REF = "#1f4e79", "#d95f02"            # сигнал и его отражение
C_WIN, C_WIN1, C_BIS = "#1b9e77", "#7fc9b4", "#7570b3"   # окно по орбите, одно окно, биспектр
GREY = "#7f7f7f"
N_PT = 200_000                                 # наблюдений на точку Монте-Карло в панели (a)


def _letter(ax, s, fn):
    if fn is not None:
        fn(ax, s)
    else:
        ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
                fontsize=matplotlib.rcParams.get("font.size", 8) + 1)


def make_figure(R, fname="first_order_simple.png", letter=None, seed=11):
    th, thr = ck.THETA, ck.reflect(ck.THETA)
    u = th / np.linalg.norm(th)
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.5))

    # (a) значение окна вдоль прямой центров x = t u
    ax = axs[0]
    tt = np.linspace(-2.5, 7.5, 400)
    for t_, c, lw, ls in ((th, C_TH, 1.6, "-"), (thr, C_REF, 1.6, "--")):
        ax.plot(tt, [ck.psi(t_, t * u, ck.S, ck.SIG) for t in tt], color=c, lw=lw, ls=ls, zorder=2)
    rng = np.random.default_rng(seed); tp = np.arange(-2, 8)
    for t_, c, mk in ((th, C_TH, "o"), (thr, C_REF, "s")):
        mc = np.array([ck.mc_window(t_, t * u, ck.S, ck.SIG, N_PT, rng) for t in tp])
        ax.errorbar(tp, mc[:, 0], yerr=2 * mc[:, 1], fmt=mk, ms=3.2, mfc="white", mec=c, mew=0.9,
                    ecolor=c, elinewidth=0.8, capsize=0, zorder=3)
    xt = float(np.linalg.norm(th))
    ax.axvline(xt, color=GREY, ls=":", lw=0.8, zorder=1)
    ax.text(xt + 0.15, 0.003, r"$x=\theta$", color=GREY, fontsize=fs, ha="left", va="bottom")
    ax.text(1.0, 0.071, r"signal $\theta$", color=C_TH, fontsize=fs, ha="right", va="center")
    ax.text(4.15, 0.058, "reflection\n" r"$\theta'$", color=C_REF, fontsize=fs, ha="left", va="bottom")
    ax.set_xlim(-2.7, 7.7); ax.set_ylim(0, 0.082); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel(r"centre position $t$")
    ax.set_ylabel(r"window mean $\mathbb{E}\,K((Y-x)/s)$")
    ax.set_title("The window separates them", loc="left")
    _letter(ax, "a", letter)

    # (b) различие членов степени k
    ax = axs[1]
    ps = np.array(R["powsums"])
    k = np.arange(1, ps.shape[1] + 1)
    diff = 100 * (ps[1] - ps[0]) / ps[0]
    diff[np.abs(diff) < 1e-9] = 0.0
    ax.axhline(0, color=GREY, lw=0.8)
    ax.vlines(k, 0, diff, color=C_REF, lw=1.6)
    ax.plot(k, diff, "o", color=C_REF, ms=4.5, zorder=3)
    for kk, v in zip(k, diff):
        if v == 0:
            ax.text(kk, 2.2, "0", color=C_REF, fontsize=fs, ha="center", va="bottom")
        else:
            ax.text(kk + 0.18, v, f"{v:.0f}%", color=C_REF, fontsize=fs, ha="left", va="center")
    ax.set_xticks(k); ax.set_xlim(0.4, k[-1] + 1.3); ax.set_ylim(min(diff) * 1.15, 9)
    ax.set_yticks([0, -10, -20, -30])
    ax.set_xlabel(r"degree $k$ of the term")
    ax.set_ylabel(r"$\theta'$ vs $\theta$, % difference")
    ax.set_title("First difference at degree 3", loc="left")
    _letter(ax, "b", letter)

    # (c) цена в наблюдениях
    ax = axs[2]
    C = R["cost"]; sg = np.array(C["sigma"])
    for key, c, lw, ls, mk, ms, lab in (("loc", C_WIN1, 1.2, "--", "o", 2.6, "one window"),
                                         ("sym", C_WIN, 1.8, "-", "o", 3.2, "orbit-averaged window"),
                                         ("bisp", C_BIS, 1.4, "-", "s", 3.0, "one bispectrum entry")):
        y = np.array(C[key]) / sg ** 6
        ax.loglog(sg, y, color=c, lw=lw, ls=ls, marker=mk, ms=ms, label=lab)
        ax.text(sg[-1] * 1.22, y[-1], f"{y[-1]:.2g}", color=c, fontsize=fs, ha="left", va="center")
    ax.legend(frameon=False, loc="upper right", fontsize=fs, handlelength=1.5, borderaxespad=0.2)
    ax.set_xlim(0.4, 210); ax.set_ylim(0.25, 5000)
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64"])
    ax.set_yticks([0.3, 1, 10, 100]); ax.set_yticklabels(["0.3", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel(r"noise level $\sigma$")
    ax.set_ylabel(r"observations needed, $n^*/\sigma^6$")
    ax.set_title(r"All level off: the price is $\sigma^6$", loc="left")
    _letter(ax, "c", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                                "xtick.labelsize": 6, "ytick.labelsize": 6,
                                "axes.spines.top": False, "axes.spines.right": False})
    make_figure(json.load(open("first_order_simple.json")))
    print("first_order_simple.png")
