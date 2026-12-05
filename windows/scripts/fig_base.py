"""Рисунок базового примера (C_4 в R^2): results/fig_base_method.png. Нужен results/base_example.{json,npz}."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from plotstyle import setup, comma_axes, letter, num, WIN, TRUE, HCOL, SIZES, plt
from matplotlib.patches import Circle, Wedge
import orbit_windows as ow

R = os.path.join(os.path.dirname(__file__), "..", "results")
J = json.load(open(os.path.join(R, "base_example.json")))
D = np.load(os.path.join(R, "base_example.npz"), allow_pickle=True)
G = ow.rotations_2d(4)
theta = np.array(J["setup"]["theta"])
orb = G.apply(theta)
xh = np.array(J["result"]["x_hat"])
orb_h = G.apply(xh)
s = float(D["s"])
setup()
fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.6))

# (a) данные, орбита и одно окно
ax = axs[0, 0]
Y, h = D["Y"], D["h"]
for k in range(4):
    m = h == k
    ax.scatter(Y[m, 0], Y[m, 1], s=3, color=HCOL[k], alpha=0.45, lw=0, label=f"скрытый поворот h = {k}")
ax.scatter(orb[:, 0], orb[:, 1], marker="D", s=30, color=TRUE, zorder=5)
b1 = Y[0]
ax.add_patch(Circle(b1, s, fill=False, ec="k", lw=1.0))
ax.add_patch(Circle(b1, 2 * s, fill=False, ec="k", lw=0.7, ls="--"))
ax.plot(*b1, "k+", ms=7, mew=1.2)
ax.annotate("окно с центром Y₁\nрадиусы s и 2s", b1 + np.array([2 * s * 0.75, -2 * s * 0.95]), xytext=(0.25, -2.55),
            fontsize=SIZES[1], arrowprops=dict(arrowstyle="-", lw=0.6))
ax.set_aspect("equal"); ax.set_xlim(-2.7, 2.7); ax.set_ylim(-2.9, 3.6)
ax.set_xlabel("y₁"); ax.set_ylabel("y₂")
ax.set_title("Наблюдения: n = 2000, σ = 0,5")
from matplotlib.lines import Line2D
hs = [Line2D([], [], ls="", marker="o", ms=3.5, color=HCOL[k], alpha=0.8) for k in range(4)] + [Line2D([], [], ls="", marker="D", ms=4.5, color=TRUE)]
ax.legend(hs, [f"скрытый поворот h = {k}" for k in range(4)] + ["орбита [θ]"], loc="upper left", ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0, fontsize=SIZES[2])
comma_axes(ax); letter(ax, "a")

# (b) Z_j против psi_j(theta)
ax = axs[0, 1]
Z, p = D["Z"], D["psi_th"]
ax.scatter(p, Z, s=3, color=WIN, alpha=0.5, lw=0)
lim = [0, max(Z.max(), p.max()) * 1.05]
ax.plot(lim, lim, color="k", lw=0.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("модельное среднее ψⱼ(θ)"); ax.set_ylabel("выборочное среднее Zⱼ")
ax.set_title("Все 2000 окон: Zⱼ рассеяны вокруг ψⱼ(θ)")
ins = ax.inset_axes([0.08, 0.56, 0.40, 0.32])
zz = D["zsc"]
ins.hist(zz, bins=40, density=True, color=WIN, alpha=0.6)
u = np.linspace(-4, 4, 200)
ins.plot(u, np.exp(-u * u / 2) / np.sqrt(2 * np.pi), "k", lw=0.8)
ins.set_xlim(-4, 4); ins.set_yticks([]); ins.tick_params(labelsize=SIZES[2] - 1)
ins.set_title("(Zⱼ − ψⱼ(θ)) / ст. ошибка", fontsize=SIZES[2])
ins.spines["left"].set_visible(False)
comma_axes(ax); letter(ax, "b")

# (c) ландшафт критерия и траектории LM
ax = axs[1, 0]
gr, Qg = D["grid"], D["Qg"]
cf = ax.contourf(gr, gr, np.log10(Qg), levels=30, cmap="viridis")
cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("log₁₀ Q(x)"); cb.ax.tick_params(labelsize=SIZES[2])
cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
for ang in (0, np.pi / 2):
    ax.plot([0, 1.9 * np.cos(ang)], [0, 1.9 * np.sin(ang)], color="w", lw=0.6, ls=":")
for P in D["paths"]:
    P = np.asarray(P, float)
    ax.plot(P[:, 0], P[:, 1], color="w", lw=0.8)
    ax.plot(P[0, 0], P[0, 1], "o", ms=3, mfc="none", mec="w", mew=0.8)
ax.scatter(orb[:, 0], orb[:, 1], marker="D", s=22, color="k", ec="w", lw=0.6, zorder=5)
ax.set_aspect("equal"); ax.set_xlim(gr[0], gr[-1]); ax.set_ylim(gr[0], gr[-1])
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
ax.set_title("Критерий Q: четыре равных минимума; 10 стартов\nиз сектора [0, π/2) приходят в точки той же орбиты")
comma_axes(ax); letter(ax, "c")

# (d) оценка орбиты
ax = axs[1, 1]
r_h, ph_h = J["result"]["coords"]; r0, ph0 = J["result"]["coords_true"]
ax.add_patch(Wedge((0, 0), 1.6, 0, 90, color="#f0e4c8", alpha=0.8, lw=0))
ax.text(1.05, 1.15, "фундаментальная\nобласть\n0 ≤ φ < π/2", fontsize=SIZES[2], ha="center", color="#7a5a10")
ax.scatter(orb[:, 0], orb[:, 1], marker="D", s=34, color=TRUE, label="истинная орбита [θ]", zorder=4)
ax.scatter(orb_h[:, 0], orb_h[:, 1], marker="x", s=40, color=WIN, lw=1.5, label="оценка [x̂]", zorder=5)
ax.plot([0, xh[0]], [0, xh[1]], color=WIN, lw=0.8)
ax.text(0.45, -0.42, f"r̂ = {num(r_h)}\nφ̂ = {num(ph_h)}", fontsize=SIZES[1], color=WIN)
ax.set_aspect("equal"); ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7)
ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
ax.set_title(f"Орбита хранится как (r, φ mod π/2);\nd_G = {num(J['result']['d_G'], 4)}")
ax.legend(loc="lower left", handletextpad=0.2)
comma_axes(ax); letter(ax, "d")

fig.tight_layout(h_pad=1.6, w_pad=1.2)
fig.savefig(os.path.join(R, "fig_base_method.png"), dpi=300)
print("ok")
