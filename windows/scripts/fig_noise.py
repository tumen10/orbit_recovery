"""Сводка повторов и рисунок большого шума: results/exp_summary.json, results/fig_noise.png.
Нужны results/exp_runs.jsonl и results/crb.json (scripts/experiments.py)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from plotstyle import setup, comma_axes, comma_log, letter, WIN, EMC, CRBC, SIZES, plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
rows = [json.loads(l) for l in open(os.path.join(R, "exp_runs.jsonl")) if l.strip()]
crb = {c["sigma"]: c for c in json.load(open(os.path.join(R, "crb.json")))}
# второй шаг (scripts/experiments3.py) на тех же выборках: поле win2
_P3 = os.path.join(R, "exp3_runs.jsonl")
if os.path.exists(_P3):
    _w2 = {}
    for l in open(_P3):
        if l.strip():
            o = json.loads(l)
            if o["src"] == "exp1":
                _w2[o["key"]] = o["win2"]
    for r in rows:
        if r["key"] in _w2:
            r["win2"] = _w2[r["key"]]
_EFF = os.path.join(R, "quadrature_check.json")       # Omega точным интегрированием (scripts/quadrature_check.py)
OMEGA = {e["sigma"]: e["relative"] for e in json.load(open(_EFF))["sigma_grid"]} if os.path.exists(_EFF) else {}
WIN1 = "#8fb3dd"
PHI_CAP = np.pi ** 2 / 48          # дисперсия угла, равномерного на [-pi/4, pi/4): «ничего не знаем»


def boot_ci(v, B=2000, seed=0):
    v = np.asarray(v); rng = np.random.default_rng(seed)
    bs = np.mean(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


S = []
for kind in ("grid", "width"):
    keys = sorted({(r["sigma"], r["n"], r["width"]) for r in rows if r["kind"] == kind}, key=lambda k: (k[0], k[1], k[2] or 0))
    for sg, n, w in keys:
        rr = [r for r in rows if r["kind"] == kind and r["sigma"] == sg and r["n"] == n and r["width"] == w]
        ent = dict(kind=kind, sigma=sg, n=n, width=w, reps=len(rr), crb_var_r=crb[sg]["var_r"], crb_var_phi=crb[sg]["var_phi"])
        for m in ("win", "win2", "em"):
            sub = [r[m] for r in rr if m in r]
            if not sub:
                continue
            dr2 = np.array([x["dr"] ** 2 for x in sub]); dp2 = np.array([x["dphi"] ** 2 for x in sub])
            dg = np.array([x["d_G"] for x in sub])
            ent[m] = dict(reps=len(sub), nmse_r=float(n * dr2.mean()), nmse_r_ci=[n * v for v in boot_ci(dr2)],
                          nmse_phi=float(n * dp2.mean()), nmse_phi_ci=[n * v for v in boot_ci(dp2)],
                          mse_phi=float(dp2.mean()), rms_dG=float(np.sqrt((dg ** 2).mean())),
                          median_dG=float(np.median(dg)), time_median=float(np.median([x["time"] for x in sub])),
                          bias_r=float(np.mean([x["dr"] for x in sub])))
            if m in ("win", "win2"):
                ent[m]["statuses"] = {s_: sum(x["status"] == s_ for x in sub) for s_ in sorted({x["status"] for x in sub})}
            if m == "win2":
                fin = [x for x in sub if np.isfinite(x["se_r"]) and np.isfinite(x["se_phi"])]
                ent[m]["n_degenerate"] = len(sub) - len(fin)
                cr = np.array([abs(x["dr"]) <= 1.96 * x["se_r"] for x in fin]); cp = np.array([abs(x["dphi"]) <= 1.96 * x["se_phi"] for x in fin])
                ent[m].update(cover_r=float(cr.mean()), cover_phi=float(cp.mean()), kappa_median=float(np.median([x["kappa"] for x in sub])),
                              time_se_median=float(np.median([x["time_se"] for x in sub])))
                if kind == "grid" and sg in OMEGA:
                    ent[m].update(ratio_omega_r=ent[m]["nmse_r"] / OMEGA[sg]["omega_r"], ratio_omega_phi=ent[m]["nmse_phi"] / OMEGA[sg]["omega_phi"])
        if "win" in ent and "em" in ent:
            paired = [(r["win"]["d_G"], r["em"]["d_G"]) for r in rr if "em" in r]
            ent["paired_reps"] = len(paired)
            ent["ratio_rms_dG_win_em_paired"] = float(np.sqrt(np.mean([a * a for a, _ in paired]) / np.mean([b * b for _, b in paired])))
        if "win2" in ent and "em" in ent:
            paired = [(r["win2"]["d_G"], r["em"]["d_G"]) for r in rr if "em" in r and "win2" in r]
            ent["ratio_rms_dG_win2_em_paired"] = float(np.sqrt(np.mean([a * a for a, _ in paired]) / np.mean([b * b for _, b in paired])))
        S.append(ent)
json.dump(dict(summary=S, phi_cap=PHI_CAP, n_rows=len(rows)), open(os.path.join(R, "exp_summary.json"), "w"), indent=1)

setup()
fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.2))
G = [e for e in S if e["kind"] == "grid"]
sigs = sorted({e["sigma"] for e in G})
mk = {2000: "o", 8000: "s", 32000: "^", 500: "v"}

# (a) радиус: n * MSE(r) против sigma, n = 8000, + CRB
ax = axs[0, 0]
for m, col, lab, fmt in (("win", WIN1, "окна, W = I (первый шаг)", "o--"), ("win2", WIN, "окна, 2 шага (наш метод)", "o-"), ("em", EMC, "EM (эталон)", "s:")):
    e8 = [e for e in G if e["n"] == 8000 and m in e]
    x = [e["sigma"] for e in e8]; y = [e[m]["nmse_r"] for e in e8]
    lo = [e[m]["nmse_r_ci"][0] for e in e8]; hi = [e[m]["nmse_r_ci"][1] for e in e8]
    ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt=fmt, ms=3.2, color=col, lw=1, capsize=2, label=lab)
ax.plot(sigs, [crb[s]["var_r"] for s in sigs], color=CRBC, ls="--", lw=1, label="граница Крамера–Рао")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("уровень шума σ"); ax.set_ylabel("n · E(r̂ − r)²")
ax.set_title("Радиус r = ‖θ‖ (n = 8000)")
ax.set_xticks(sigs); comma_log(ax)
ax.legend(loc="upper left"); letter(ax, "a")

# (b) угол: n * MSE(phi) против sigma, по n; горизонталь --- «угол не определён»
ax = axs[0, 1]
for n in (2000, 8000, 32000):
    for m, col in (("win2", WIN), ("em", EMC)):
        e_ = [e for e in G if e["n"] == n and m in e]
        ax.plot([e["sigma"] for e in e_], [e[m]["mse_phi"] for e in e_], marker=mk[n], ms=3.5, color=col, lw=0.9,
                ls="-" if m == "win2" else ":", label=f"{'окна, 2 шага' if m == 'win2' else 'EM'}, n = {n}")
for n in (2000, 8000, 32000):
    ax.plot(sigs, [crb[s]["var_phi"] / n for s in sigs], color=CRBC, ls="--", lw=0.7)
ax.axhline(PHI_CAP, color="k", lw=0.8)
ax.text(0.52, PHI_CAP * 1.35, "угол равномерен на [−π/4, π/4): π²/48", fontsize=SIZES[2])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(sigs); comma_log(ax)
ax.set_ylim(1e-5, 2)
ax.set_xlabel("уровень шума σ"); ax.set_ylabel("E(φ̂ − φ)²")
ax.set_title("Угол φ: пунктир — граница Крамера–Рао / n")
ax.legend(loc="lower right", fontsize=SIZES[2] - 0.5, ncol=2, handlelength=1.6, columnspacing=0.8)
letter(ax, "b")

# (c) d_G против n
ax = axs[1, 0]
cols = plt.cm.viridis(np.linspace(0, 0.9, len(sigs)))
for c, sg in zip(cols, sigs):
    e_ = sorted([e for e in G if e["sigma"] == sg], key=lambda e: e["n"])
    ax.plot([e["n"] for e in e_], [e["win2"]["rms_dG"] for e in e_], "o-", ms=3, color=c, lw=1, label=f"σ = {sg:g}".replace(".", ","))
    ee = [e for e in e_ if "em" in e]
    ax.plot([e["n"] for e in ee], [e["em"]["rms_dG"] for e in ee], "x:", ms=3.5, color=c, lw=0.8)
nn = np.array([500, 32000]); ax.plot(nn, 0.02 * (nn / 8000) ** -0.5, color="k", lw=0.7)
ax.text(1400, 0.058, "∝ n$^{-1/2}$", fontsize=SIZES[2])
ax.set_xscale("log"); ax.set_yscale("log"); comma_log(ax)
ax.set_xlabel("число наблюдений n"); ax.set_ylabel("RMS d_G([x̂], [θ])")
ax.set_title("Ошибка орбиты: окна, 2 шага (—o), EM (··×)")
ax.legend(loc="lower left", fontsize=SIZES[2], ncol=2, columnspacing=0.8)
letter(ax, "c")

# (d) ширина окна при sigma = 2, n = 8000
ax = axs[1, 1]
W = sorted([e for e in S if e["kind"] == "width"], key=lambda e: e["width"])
if W:
    x = [e["width"] for e in W]
    ax.plot(x, [e["win"]["nmse_r"] / e["crb_var_r"] for e in W], "o--", ms=2.5, lw=0.8, color=WIN1, label="радиус, W = I")
    ax.plot(x, [e["win"]["mse_phi"] / PHI_CAP for e in W], "s--", ms=2.5, lw=0.8, color="#c9b27a", label="угол, W = I")
    ax.plot(x, [e["win2"]["nmse_r"] / e["crb_var_r"] for e in W], "o-", ms=3.5, color=WIN, label="радиус: n·MSE / граница, 2 шага")
    ax.plot(x, [e["win2"]["mse_phi"] / PHI_CAP for e in W], "s-", ms=3.5, color="#7a5a10", label="угол: MSE / (π²/48), 2 шага")
    ax.axvline(0.76, color="0.5", lw=0.7, ls=":")
    ax.text(0.79, 0.42, "правило\nH₂(u) = 1", transform=ax.get_xaxis_transform(), fontsize=SIZES[2], color="0.35")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xscale("log"); ax.set_xticks(x); comma_log(ax, "x"); comma_axes(ax, x=False)
    ax.set_xlabel("ширина окна s/σ"); ax.set_ylabel("отношение")
    ax.legend(loc="upper center")
ax.set_title("Выбор ширины при σ = 2, n = 8000")
letter(ax, "d")
fig.tight_layout(h_pad=1.5, w_pad=1.2)
fig.savefig(os.path.join(R, "fig_noise.png"), dpi=300)
print("rows:", len(rows), "| cells:", len(S))
