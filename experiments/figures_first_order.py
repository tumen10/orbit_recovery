# -*- coding: utf-8 -*-
# EN: Figures 1-2 of main.tex (window and price); reads first_order_simple.json.
"""
Рисунки к главам 4--6 записки (тема 1.12):
  fig_window.png --- как окно «видит» орбиту с прямой через theta и чему равно его среднее вдоль прямой;
  fig_price.png  --- разность членов степени k и цена различения theta и theta' в числе наблюдений.
Нужны first_order_simple_checks.py (рядом) и first_order_simple.json (его вывод).

    python figures_first_order.py
"""
import json, math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import first_order_simple_checks as ck

C_TH, C_REF = "#1f4e79", "#d95f02"                                # сигнал и его отражение
C_WIN, C_WIN1, C_BIS, C_LR = "#1b9e77", "#7fc9b4", "#7570b3", "#222222"
GREY = "#7f7f7f"
N_PT = 200_000                                                    # наблюдений на точку Монте-Карло


def _letter(ax, s, fn):
    if fn is not None:
        fn(ax, s)
    else:
        ax.text(-0.08, 1.04, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
                fontsize=matplotlib.rcParams.get("font.size", 8) + 1)


def fig_window(fname="fig_window.png", letter=None, seed=11):
    th, thr = ck.THETA, ck.reflect(ck.THETA)
    nth = float(np.linalg.norm(th)); u = th / nth
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig, axs = plt.subplots(2, 1, figsize=(6.3, 3.9), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.0, 1.45], hspace=0.30))
    # (a) точки орбит: положение вдоль прямой и расстояние до неё
    ax = axs[0]
    ax.axhline(0, color=GREY, lw=1.4, zorder=1)
    for t_, c, mk, ms, mfc, lab in ((th, C_TH, "o", 5.5, C_TH, r"orbit of $\theta$"),
                                    (thr, C_REF, "s", 7.5, "none", r"orbit of $\theta'$")):
        P_ = ck.orbit(t_) @ u
        Rr = np.sqrt(np.maximum(nth**2 - P_**2, 0))
        for pp, rr in zip(P_, Rr):
            ax.plot([pp, pp], [0, rr], color=c, lw=0.6, ls=":", zorder=1)
        ax.plot(P_, Rr, mk, color=c, ms=ms, mfc=mfc, mew=1.1, ls="none", zorder=3, label=lab)
    p2 = float(ck.orbit(th)[1] @ u); r2 = math.sqrt(nth**2 - p2**2)
    ax.text(p2 + 0.13, r2 - 0.05, r"$\times2$", color=C_TH, fontsize=fs, ha="left", va="top")
    ax.annotate(r"$\theta$ itself lies on the line", xy=(nth, 0.0), xytext=(4.3, 1.15), color=C_TH, fontsize=fs,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=C_TH, lw=0.6))
    ax.text(-2.55, 0.2, "line of window centres", color=GREY, fontsize=fs, ha="left", va="bottom")
    ax.set_ylim(-0.35, 3.9); ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("distance\nfrom the line")
    ax.set_title(r"Orbit points seen from the line through $\theta$", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=fs, handletextpad=0.3, borderaxespad=0.1)
    _letter(ax, "a", letter)
    # (b) среднее окна вдоль прямой
    ax = axs[1]
    tt = np.linspace(-2.6, 7.6, 400)
    for t_, c, ls in ((th, C_TH, "-"), (thr, C_REF, "--")):
        ax.plot(tt, [ck.psi(t_, t * u, ck.S, ck.SIG) for t in tt], color=c, lw=1.6, ls=ls, zorder=2)
    rng = np.random.default_rng(seed); tp = np.arange(-2, 8)
    for t_, c, mk in ((th, C_TH, "o"), (thr, C_REF, "s")):
        mc = np.array([ck.mc_window(t_, t * u, ck.S, ck.SIG, N_PT, rng) for t in tp])
        ax.errorbar(tp, mc[:, 0], yerr=2 * mc[:, 1], fmt=mk, ms=3.2, mfc="white", mec=c, mew=0.9,
                    ecolor=c, elinewidth=0.8, capsize=0, zorder=3)
    ax.text(1.55, 0.066, r"signal $\theta$", color=C_TH, fontsize=fs, ha="right", va="center")
    ax.text(4.3, 0.058, r"reflection $\theta'$", color=C_REF, fontsize=fs, ha="left", va="bottom")
    ax.set_xlim(-2.7, 7.7); ax.set_ylim(0, 0.08); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel(r"position of the window centre along the line, $t$")
    ax.set_ylabel("window mean")
    ax.set_title(r"Window mean along the line ($\sigma=s=1$): lines = formula, points = simulation", loc="left")
    _letter(ax, "b", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def fig_price(R, fname="fig_price.png", letter=None):
    fs = matplotlib.rcParams.get("legend.fontsize", 7)
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw=dict(wspace=0.42, width_ratios=[0.8, 1.2]))
    # (a) различие членов степени k
    ax = axs[0]
    ps = np.array(R["powsums"]); k = np.arange(1, ps.shape[1] + 1)
    diff = 100 * (ps[1] - ps[0]) / ps[0]; diff[np.abs(diff) < 1e-9] = 0.0
    ax.axhline(0, color=GREY, lw=0.8)
    ax.vlines(k, 0, diff, color=C_REF, lw=1.6); ax.plot(k, diff, "o", color=C_REF, ms=4.5, zorder=3)
    for kk, v in zip(k, diff):
        if v == 0:
            ax.text(kk, 2.2, "0", color=C_REF, fontsize=fs, ha="center", va="bottom")
        else:
            ax.text(kk, v - 1.3, f"{v:.0f}%", color=C_REF, fontsize=fs, ha="center", va="top")
    ax.set_xticks(k); ax.set_xlim(0.4, k[-1] + 0.6); ax.set_ylim(min(diff) * 1.22, 9); ax.set_yticks([0, -10, -20, -30])
    ax.set_xlabel(r"degree $k$ of the term")
    ax.set_ylabel(r"$\theta'$ vs $\theta$, % difference")
    ax.set_title("Degrees 1 and 2 coincide", loc="left")
    _letter(ax, "a", letter)
    # (b) цена в числе наблюдений
    ax = axs[1]
    C = R["cost"]; KL = R["kl"]; sg = np.array(C["sigma"])
    bnd = np.array(KL["bound_s6"])
    ax.fill_between(sg, 0.05, bnd, color="#d9d9d9", lw=0, zorder=0)
    ax.text(0.62, 0.30, "impossible for any test function", color="#5a5a5a", fontsize=fs, ha="left", va="center")
    series = (("loc", C_WIN1, 1.2, "--", "o", 2.6, "one window"),
              ("sym", C_WIN, 1.8, "-", "o", 3.2, "orbit-averaged window"),
              ("bisp", C_BIS, 1.2, "none", "s", 3.4, "one bispectrum entry"))
    for key, c, lw, ls, mk, ms, lab in series:
        y = np.array(C[key]) / sg**6
        ax.loglog(sg, y, color=c, lw=lw, ls=ls, marker=mk, ms=ms, mfc=("white" if key == "bisp" else c), label=lab, zorder=3)
        if key != "bisp":
            ax.text(sg[-1] * 1.22, y[-1], f"{y[-1]:.2g}", color=c, fontsize=fs, ha="left", va="center")
    ylr = np.array(KL["nlr_s6"])
    ax.loglog(sg, ylr, color=C_LR, lw=1.0, ls=(0, (4, 2)), label="likelihood ratio", zorder=2)
    ax.text(sg[-1] * 1.22, ylr[-1], f"{ylr[-1]:.2g}", color=C_LR, fontsize=fs, ha="left", va="center")
    ax.set_xlim(0.4, 210); ax.set_ylim(0.2, 6000)
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64"])
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlabel(r"noise level $\sigma$")
    ax.set_ylabel(r"observations needed, $n^*/\sigma^6$")
    ax.set_title(r"All level off: the price is $\sigma^6$", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=fs, handlelength=1.6, borderaxespad=0.1)
    _letter(ax, "b", letter)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                                "xtick.labelsize": 6, "ytick.labelsize": 6,
                                "axes.spines.top": False, "axes.spines.right": False})
    R = json.load(open("first_order_simple.json"))
    fig_window(); fig_price(R)
    print("fig_window.png fig_price.png")
