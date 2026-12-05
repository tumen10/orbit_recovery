# -*- coding: utf-8 -*-
# EN: Figure for localized_moments.tex: regions on the orbit and what a shift of the centre changes.
"""Схема к разделу «Области вокруг точек орбиты»: что меняется от смещения центра.
Чисто иллюстративный рисунок: никаких вычислений из данных, только геометрия группы Z_4."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

C_ORB, C_WIN, C_OFF, C_EQ = "#1f6fb4", "#1b6e5a", "#b35806", "#777777"


def make_figure(letter):
    ang = np.array([0.0, 0.5, 1.0, 1.5]) * np.pi + 0.35
    th = np.stack([np.cos(ang), np.sin(ang)], 1)          # орбита: 4 точки на окружности
    u = np.array([0.72, 0.42])                            # смещение u
    rot = lambda k: np.array([[np.cos(k*np.pi/2), -np.sin(k*np.pi/2)],
                              [np.sin(k*np.pi/2),  np.cos(k*np.pi/2)]])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for ax, shift in zip(axs, [False, True]):
        ax.set_aspect("equal"); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.45, 2.15)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.add_patch(Circle((0, 0), 1.0, fill=False, ls=(0, (3, 4)), lw=0.8, ec=C_EQ, zorder=1))
        for k in range(4):
            c = th[k] + (rot(k) @ u if shift else 0.0)
            ax.add_patch(Circle(c, 0.56, fill=True, fc=C_WIN, alpha=0.13, ec=C_WIN, lw=1.1, zorder=2))
            if shift:
                ax.add_patch(FancyArrowPatch(th[k], c, arrowstyle="-|>", mutation_scale=7,
                                             lw=0.9, color=C_OFF, zorder=4,
                                             shrinkA=2.5, shrinkB=3))
            ax.plot(*th[k], "o", ms=5.5, color=C_ORB, zorder=5)
        ax.text(0, -2.3, "orbit of the template", color=C_EQ, ha="center", va="bottom")
        ax.plot([], [], "o", ms=5.5, color=C_ORB, label="orbit point $G_m\\theta_0$")
    a, b = axs
    a.set_title("Centres on the orbit: one value, $M$ times")
    a.text(0, 0, "all $M$ window means\nare equal", ha="center", va="center", color=C_WIN)
    b.set_title("Centres offset by $\\delta u$: $M$ different values")
    mid = th[3] + 0.5 * (rot(3) @ u)
    b.annotate("offset $\\delta u$", xy=tuple(mid), xytext=(1.75, -1.72),
               color=C_OFF, ha="center", va="top",
               arrowprops=dict(arrowstyle="-", lw=0.7, color=C_OFF, shrinkA=1, shrinkB=3))
    b.text(-0.45, 0.1, "equivalent to $M$\nregions around\none point, with\noffsets $G_m^{-1}u$",
           ha="center", va="center", color=C_WIN)
    for ax, L in zip(axs, "ab"):
        letter(ax, L)
    fig.tight_layout()
    return fig
