# -*- coding: utf-8 -*-
# EN: Two figures of the explanatory note: explain_alignment.png and explain_cost.png (reads explain_data.json).
"""
Два рисунка пояснительной записки: explain_alignment.png и explain_cost.png.
Данные --- explain_data.json (пишет explain_calcs.py).

    python explain_figures.py
"""
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm

BLUE, DEEP, GREY, GREY_FILL, DARK = "#1f6fb4", "#08306b", "#7f7f7f", "#d4d4d4", "#333333"
RAMP = {"0.5": "#6baed6", "1.0": "#3182bd", "1.5": "#08519c", "2.0": "#6a51a3", "3.0": "#252525"}


def _letter(ax, s, fn):
    if fn is not None:
        fn(ax, s)
    else:
        ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
                fontsize=matplotlib.rcParams.get("font.size", 8) + 1)


def fig_alignment(D, fname="explain_alignment.png", letter=None):
    S, H, LT = D["scores"], D["pi0_hist"], D["lottery"]
    A, b, d = S["A"], S["b"], S["d"]
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig = plt.figure(figsize=(6.3, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.62, wspace=0.36)

    # (a) one observation as a lottery: the true score against the crowd of wrong shifts
    ax = fig.add_subplot(gs[0, :])
    x = np.linspace(-9, 21, 900)
    ax.fill_between(x, 0, norm.pdf(x, 0, b), color=GREY_FILL, lw=0)
    ax.vlines(S["competitors"], 0, 0.009, color=GREY, lw=0.35, alpha=0.7)
    pdf = norm.pdf(x, A, b)
    ax.fill_between(x, 0, pdf, where=x >= S["max_score"], color=BLUE, alpha=0.22, lw=0)
    ax.fill_between(x, 0, pdf, where=x >= S["logZ_med"], color=BLUE, alpha=0.62, lw=0)
    ax.plot(x, pdf, color=BLUE, lw=1.6)
    ax.axvline(S["max_score"], color=GREY, ls="--", lw=0.9)
    ax.axvline(S["logZ_med"], color=DARK, ls="-", lw=0.9)
    ax.set_xlim(-9, 21); ax.set_ylim(0, 0.30)
    hand = [Patch(color=GREY_FILL, label=f"{d - 1} wrong shifts: score " r"$\sqrt{A}\,V_h$"),
            Line2D([], [], color=BLUE, lw=1.6, label=r"true shift: score $A+\sqrt{A}\,V_0$"),
            Line2D([], [], color=GREY, ls="--", lw=0.9, label="typical best wrong score"),
            Line2D([], [], color=DARK, lw=0.9, label=r"typical $\log Z$, $Z$ = sum of the wrong weights")]
    ax.legend(handles=hand, loc="upper left", frameon=False, fontsize=fs, handlelength=1.6, borderaxespad=0.1)
    ax.text(11.2, 0.285, f"template matching is right: {S['pmap']:.2f}\n" "(≈ area right of dashed line)",
            color=BLUE, ha="left", va="top", fontsize=fs)
    ax.text(11.2, 0.215, r"posterior weight $\pi_0>1/2$: " f"{H['frac_big']:.2f}\n" "(≈ area right of solid line)",
            color=DEEP, ha="left", va="top", fontsize=fs)
    ax.text(11.2, 0.145, "average weight on the true shift:\n" r"$\bar P=$" f"{S['p']:.3f}",
            color=DARK, ha="left", va="top", fontsize=fs)
    ax.set_xlabel(r"score $\langle G_h\theta, Y\rangle/\sigma^2$ = log-weight of shift $h$ in the posterior")
    ax.set_ylabel("density")
    ax.set_title(f"d = {d}, " r"$\alpha=1$: the true shift must beat the whole crowd, not only the best rival",
                 loc="left")
    _letter(ax, "a", letter)

    # (b) distribution of pi_0 over observations
    ax = fig.add_subplot(gs[1, 0])
    e = 10**np.array(H["edges"]); c = np.array(H["counts"], float); c /= c.sum()
    k = int(np.searchsorted(e, 0.5))
    ax.stairs(c[:k - 1], e[:k], fill=True, color="#9ecae1", lw=0)
    ax.stairs(c[k - 1:], e[k - 1:], fill=True, color=DEEP, lw=0)
    ax.stairs(c, e, color=BLUE, lw=0.7)
    ax.set_xscale("log")
    ax.axvline(H["median"], color=GREY, ls="--", lw=0.9)
    ax.axvline(H["mean"], color=BLUE, ls="-", lw=1.2)
    ymax = c.max() * 1.3; ax.set_ylim(0, ymax); ax.set_xlim(1e-6, 1.25)
    ax.text(H["median"] / 1.15, 0.985 * ymax, f"median\n{H['median']:.3f}", color=GREY, ha="right", va="top", fontsize=fs)
    ax.text(H["mean"] * 1.15, 0.985 * ymax, r"mean $\bar P$" f"\n{H['mean']:.3f}", color=BLUE, ha="left", va="top", fontsize=fs)
    ax.text(1.4e-6, 0.985 * ymax, r"dark bars: $\pi_0>1/2$," f"\n{100*H['frac_big']:.0f}% of observations,\n"
            f"{100*H['share_big']:.0f}% of " r"$\bar P$", color=DEEP, ha="left", va="top", fontsize=fs)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1])
    ax.set_xlabel(r"posterior weight on the true shift, $\pi_0$")
    ax.set_ylabel("fraction of observations")
    ax.set_title("Most observations align only weakly", loc="left")
    _letter(ax, "b", letter)

    # (c) which observations carry P
    ax = fig.add_subplot(gs[1, 1])
    v0 = np.array(LT["1.0"]["v0"])
    ax.plot(v0, norm.pdf(v0), color=GREY, ls="--", lw=0.9)
    ax.text(-2.85, 0.47, "all observations,\n" r"$V_0\sim N(0,1)$", color=GREY, ha="left", va="center", fontsize=fs)
    pk = {}
    for a in ("0.5", "1.0", "1.5"):
        y = np.array(LT[a]["contrib"]); ax.plot(v0, y, color=RAMP[a], lw=1.5)
        pk[a] = (v0[int(np.argmax(y))], y.max())
    ax.text(pk["1.5"][0] - 0.1, pk["1.5"][1] + 0.015, r"$\alpha=1.5$", color=RAMP["1.5"], ha="right", va="bottom", fontsize=fs)
    ax.text(pk["1.0"][0] + 0.1, pk["1.0"][1] + 0.015, r"$\alpha=1$", color=RAMP["1.0"], ha="left", va="bottom", fontsize=fs)
    ax.text(pk["0.5"][0] + 0.45, pk["0.5"][1], r"$\alpha=0.5$", color=RAMP["0.5"], ha="left", va="bottom", fontsize=fs)
    ax.set_xlim(-3, 5.2); ax.set_ylim(0, 0.76)
    ax.set_xlabel(r"noise $V_0$ of the true score")
    ax.set_ylabel(r"share of $\bar P$ (density)")
    ax.set_title(r"$\bar P$ is carried by lucky observations", loc="left")
    _letter(ax, "c", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def fig_cost(D, fname="explain_cost.png", letter=None):
    P, Sm = D["price"], D["samples"]
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    dg = np.array(P["d"]); top = 1e5
    for a in ("0.5", "1.0", "1.5", "2.0", "3.0"):
        y = np.array(P["curves"][a]); ax.loglog(dg, y, color=RAMP[a], lw=1.5)
        if y[-1] < top:
            f = {"2.0": 1.25, "3.0": 0.8}.get(a, 1.0)
            ax.text(dg[-1] * 1.6, y[-1] * f, r"$\alpha=$" f"{float(a):g}", color=RAMP[a], va="center", ha="left", fontsize=fs)
        else:
            i = int(np.argmax(y > 2e4))
            ax.text(dg[i] / 2.2, y[i], r"$\alpha=$" f"{float(a):g}", color=RAMP[a], va="center", ha="right", fontsize=fs)
    ax.set_xlim(10, 1e14); ax.set_ylim(0.6, top)
    ax.set_xticks([1e2, 1e4, 1e6, 1e8, 1e10, 1e12])
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel(r"price of unknown shifts, $1/\bar P$")
    ax.set_title(r"Below $\alpha=2$ the price grows as a power of $d$", loc="left")
    _letter(ax, "a", letter)

    ax = axs[1]
    al = np.array(Sm["alpha"]); nk = np.array(Sm["n_known"])
    ax.semilogy(al, nk, color=GREY, lw=1.3)
    ax.semilogy(al, nk / np.array(Sm["p"]), color=BLUE, lw=1.6)
    ax.semilogy(al, Sm["lb"], color=BLUE, lw=1.0, ls="--")
    ax.semilogy([m["alpha"] for m in Sm["marks"]], [m["n_cr"] for m in Sm["marks"]], "o", mfc="white", mec=BLUE, mew=1.1, ms=4.5)
    ax.axvline(2, color=GREY, ls=":", lw=0.8)
    ax.text(2.08, 1.2e3, r"threshold $\alpha=2$", color=GREY, ha="left", va="bottom", fontsize=fs)
    hand = [Line2D([], [], color=BLUE, lw=1.6, label=r"conjecture $n_{\rm known}/\bar P$"),
            Line2D([], [], color=BLUE, ls="none", marker="o", mfc="white", mec=BLUE, mew=1.1, ms=4.5,
                   label="from Fisher matrix"),
            Line2D([], [], color=BLUE, lw=1.0, ls="--", label="proved lower bound"),
            Line2D([], [], color=GREY, lw=1.3, label="known shifts")]
    ax.legend(handles=hand, loc="upper right", frameon=False, fontsize=fs, handlelength=1.8, borderaxespad=0.1)
    ax.set_xlim(0, 6.3); ax.set_ylim(1e3, 3e7)
    ax.set_xlabel(r"$\alpha=\|\theta\|^2/(\sigma^2\log d)$")
    ax.set_ylabel("observations for 10% error")
    ax.set_title(f"d = {Sm['d']}: how many observations", loc="left")
    _letter(ax, "b", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6,
                                "ytick.labelsize": 6, "legend.fontsize": 7, "axes.spines.top": False,
                                "axes.spines.right": False})
    D = json.load(open("explain_data.json"))
    fig_alignment(D); fig_cost(D)
    print("explain_alignment.png, explain_cost.png")
