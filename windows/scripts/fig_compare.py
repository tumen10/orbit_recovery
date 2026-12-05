"""Рисунок сравнения методов: results/fig_compare.png. Нужен results/compare_summary.json (scripts/summary_compare.py).
Столбцы --- группы C_3, C_4, C_6 (θ = (1; 0,4)); n = 2000, sigma = 1..4; 40 повторов на точку.
Строки: (a) ошибка угла MSE/(уровень «ничего не знаем»), (b) ошибка радиуса относительно границы Крамера--Рао,
(c) медиана времени одного запуска."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from plotstyle import setup, comma_axes, comma_log, letter, WIN, EMC, CRBC, SIZES, plt

INVC = "#2a8f4f"
R = os.path.join(os.path.dirname(__file__), "..", "results")
S = json.load(open(os.path.join(R, "compare_summary.json")))["multi"]
setup()
fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.6), sharex=True)
sty = {"win2": ("окна, 2 шага (наш метод)", WIN, "o", "-"), "em": ("EM (эталон)", EMC, "s", ":"), "inv": ("инварианты", INVC, "^", "--")}
for j, M in enumerate((3, 4, 6)):
    cells = sorted([c for c in S if c["M"] == M and c["n"] == 2000], key=lambda c: c["sigma"])
    sg = np.array([c["sigma"] for c in cells])
    off = {"win2": -0.06, "em": 0.0, "inv": 0.06}
    # (a) угол
    ax = axs[0, j]
    for m, (nm, col, mk, ls) in sty.items():
        y = np.array([c[m]["mse_phi_rel"] for c in cells]); ci = np.array([c[m]["mse_phi_rel_ci"] for c in cells])
        ax.errorbar(sg + off[m], y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col, marker=mk, ms=3.5, lw=1.0, ls=ls, capsize=1.5, elinewidth=0.6, label=nm)
    ax.plot(sg, [c["crb_phi_rel"] for c in cells], color=CRBC, lw=0.9, ls="-.", label="граница Крамера–Рао")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_yscale("log"); ax.set_ylim(3e-3, 4)
    ax.set_title(f"C$_{M}$: угол φ (n = 2000)", loc="left")
    if j == 0:
        ax.set_ylabel("MSE угла / уровень\n«ничего не знаем»")
        ax.text(1.02, 1.08, "нет информации", fontsize=SIZES[2], color="0.3")
    comma_log(ax, "y")
    # (b) радиус
    ax = axs[1, j]
    for m, (nm, col, mk, ls) in sty.items():
        y = np.array([c[m]["nmse_r"] / c["crb_var_r"] for c in cells]); ci = np.array([c[m]["nmse_r_ci"] for c in cells]) / np.array([[c["crb_var_r"]] for c in cells])
        ax.errorbar(sg + off[m], y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col, marker=mk, ms=3.5, lw=1.0, ls=ls, capsize=1.5, elinewidth=0.6)
    ax.axhline(1, color=CRBC, lw=0.9, ls="-.")
    ax.set_ylim(0.4, 3.6); ax.set_title(f"C$_{M}$: радиус r (n = 2000)", loc="left")
    if j == 0:
        ax.set_ylabel("n·MSE радиуса /\nграница Крамера–Рао")
    comma_axes(ax, x=False)
    # (c) время
    ax = axs[2, j]
    for m, (nm, col, mk, ls) in sty.items():
        ax.plot(sg + off[m], [c[m]["time"] for c in cells], color=col, marker=mk, ms=3.5, lw=1.0, ls=ls)
    ax.set_yscale("log"); ax.set_ylim(2e-5, 300); ax.set_title(f"C$_{M}$: время одного запуска", loc="left")
    ax.set_xlabel("уровень шума σ"); ax.set_xticks([1, 2, 3, 4])
    if j == 0:
        ax.set_ylabel("медиана времени, с")
    comma_log(ax, "y")
axs[0, 2].legend(loc="lower left", fontsize=SIZES[2], handlelength=1.8, borderaxespad=0.2)
axs[0, 2].text(0.97, 0.3, "граница Крамера–Рао\nвыше шкалы", transform=axs[0, 2].transAxes, ha="right", fontsize=SIZES[2], color="0.35")
for i, L in enumerate("abc"):
    letter(axs[i, 0], L, dx=-0.3)
fig.tight_layout(h_pad=1.0, w_pad=0.8)
fig.savefig(os.path.join(R, "fig_compare.png"), dpi=300)
print("ok")
