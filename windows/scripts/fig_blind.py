"""Рисунок «где окна нужны»: results/fig_blind.png и сводка results/blind_summary.json.
Нужен results/blind_runs.jsonl (scripts/blind_pair.py).
(a) сигналы x и x' (Z_8, частоты 0, +-1, +-3), у которых совпадают среднее, спектр мощности и биспектр;
(b)-(d) RMS d_G([x_hat], [x]) против n при sigma = 0,5; 1; 1,5 для окон (два шага), EM и подгонки к инвариантам степени <= 3;
горизонталь --- расстояние между орбитами x и x'. Интервалы --- 95% бутстреп по повторам."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from plotstyle import setup, comma_axes, comma_log, letter, WIN, EMC, SIZES, plt

INVC = "#2a8f4f"
D = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(D, "..", "results")
sys.path.insert(0, D)
import blind_pair as bp
import orbit_windows as ow

rows = [json.loads(l) for l in open(os.path.join(R, "blind_runs.jsonl")) if l.strip()]
rng = np.random.default_rng(0)


def boot_rms(v, B=4000):
    v = np.asarray(v) ** 2
    idx = rng.integers(0, len(v), (B, len(v)))
    m = np.sqrt(v[idx].mean(1))
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


G = bp.G
dxx = ow.Orbit(G, bp.X_BLIND).distance(bp.X_PARTNER)
inv_x, inv_p = ow.invariants_of_signal(bp.X_BLIND), ow.invariants_of_signal(bp.X_PARTNER)
Xf, Xpf = np.fft.fft(bp.X_BLIND), np.fft.fft(bp.X_PARTNER)
summ = dict(params=bp.PAR, x=bp.X_BLIND.tolist(), x_partner=bp.X_PARTNER.tolist(), x_generic=bp.X_GENERIC.tolist(),
            d_orbits=dxx, norm_x=float(np.linalg.norm(bp.X_BLIND)),
            inv_diff=dict(mean=abs(inv_x[0] - inv_p[0]), power=float(np.abs(inv_x[1] - inv_p[1]).max()),
                          bispectrum=float(np.abs(inv_x[2] - inv_p[2]).max())),
            deg4=[[float(z.real), float(z.imag)] for z in (Xf[1] ** 3 * np.conj(Xf[3]), Xpf[1] ** 3 * np.conj(Xpf[3]))],
            cells=[])
for sig in ("blind", "generic"):
    for sg in sorted({r["sigma"] for r in rows if r["sig"] == sig}):
        for n in sorted({r["n"] for r in rows if r["sig"] == sig and r["sigma"] == sg}):
            rs = [r for r in rows if r["sig"] == sig and r["sigma"] == sg and r["n"] == n]
            c = dict(sig=sig, sigma=sg, n=n, reps=len(rs))
            for m in ("win", "em", "inv"):
                v = [r[m]["d_G"] for r in rs]
                c[m] = dict(rms=float(np.sqrt(np.mean(np.square(v)))), ci=boot_rms(v), median=float(np.median(v)),
                            time=float(np.median([r[m]["time"] for r in rs])))
                if sig == "blind":
                    c[m]["closer_to_partner"] = float(np.mean([r[m]["d_G_partner"] < r[m]["d_G"] for r in rs]))
            c["win"]["first_rms"] = float(np.sqrt(np.mean([r["win"]["first_dG"] ** 2 for r in rs])))
            c["win"]["not_converged"] = int(sum(r["win"]["status"] != "linear_converged" for r in rs))
            c["em"]["at_cap"] = int(sum(r["em"]["at_cap"] for r in rs))
            summ["cells"].append(c)
json.dump(summ, open(os.path.join(R, "blind_summary.json"), "w"), ensure_ascii=False, indent=1)

setup()
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.35), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))
ax = axs[0]
m_ = np.arange(8)
ax.plot(m_, bp.X_BLIND, "o-", color="k", ms=3.2, lw=1.0, label="x")
ax.plot(m_, bp.X_PARTNER, "s--", color="#9a6b00", ms=3.0, lw=1.0, label="x′ (β + π)")
ax.axhline(0, color="0.7", lw=0.5)
ax.set_xticks(m_); ax.set_xlabel("координата m"); ax.set_title("Два сигнала в R⁸", loc="left")
ax.set_ylim(-1.3, 3.3)
ax.legend(frameon=False, fontsize=SIZES[1], loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8,
          borderaxespad=0.2)
ax.text(0.03, 0.85, "совпадают среднее,\nспектр мощности, биспектр", transform=ax.transAxes, va="top",
        fontsize=SIZES[2], color="0.25")
comma_axes(ax, x=False)
letter(ax, "a")
sty = {"win": ("окна, 2 шага", WIN, "o", "-"), "em": ("EM (эталон)", EMC, "s", ":"), "inv": ("инварианты ≤ 3", INVC, "^", "--")}
for k_, sg in enumerate((0.5, 1.0, 1.5)):
    ax = axs[k_ + 1]
    cs = sorted([c for c in summ["cells"] if c["sig"] == "blind" and c["sigma"] == sg], key=lambda c: c["n"])
    n = np.array([c["n"] for c in cs], float)
    off = {"win": 0.94, "em": 1.0, "inv": 1.06}
    for m, (nm, col, mk, ls) in sty.items():
        y = np.array([c[m]["rms"] for c in cs]); ci = np.array([c[m]["ci"] for c in cs])
        ax.errorbar(n * off[m], y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col, marker=mk, ms=3.2, lw=1.0, ls=ls,
                    capsize=1.5, elinewidth=0.6, label=nm)
    ax.axhline(dxx, color="0.35", lw=0.7, ls="-.")
    nn = np.array([800, 20000]); y0 = cs[0]["em"]["rms"] * np.sqrt(cs[0]["n"])
    ax.plot(nn, 0.55 * y0 / np.sqrt(nn), color="0.55", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(5e-3, 4)
    ax.set_xticks([1000, 4000, 16000]); ax.set_xticklabels(["1000", "4000", "16000"])
    ax.minorticks_off()
    ax.set_xlabel("число наблюдений n")
    ax.set_title(f"σ = {str(sg).replace('.', ',')}", loc="left")
    comma_log(ax, "y")
    if k_ == 0:
        ax.set_ylabel("RMS d_G([x̂], [x])")
        ax.text(1000, dxx * 1.15, "d_G([x], [x′])", fontsize=SIZES[2], color="0.3")
    if k_ == 2:
        ax.legend(frameon=False, fontsize=SIZES[1], loc="lower left", handlelength=2.0)
    letter(ax, "bcd"[k_])
fig.tight_layout(w_pad=0.8)
fig.savefig(os.path.join(R, "fig_blind.png"), dpi=300)
print("fig_blind.png; d_orbits = %.4f" % dxx)
