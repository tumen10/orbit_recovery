"""Сводка сравнения трёх методов: results/compare_summary.json, results/compare_table.csv, results/fig_compare.png.

Часть 1: базовая сетка C_4 (results/exp_runs.jsonl). К уже посчитанным окнам и EM добавляются инварианты
        на ТЕХ ЖЕ выборках (выборка восстанавливается по сохранённому зерну), так что сравнение парное.
Часть 2: сетка по группам C_3, C_4, C_6 и sigma до 4 (results/exp2_runs.jsonl, scripts/experiments2.py).
Метрики для каждой ячейки (группа, sigma, n, метод):
  nmse_r   = n * mean (r_hat - r)^2        (сравнивать с n * Var_CRB(r))
  mse_phi  = mean (phi_hat - phi)^2, угол приведён к [-pi/M, pi/M); делится на cap_M = pi^2/(3 M^2) --- уровень «ничего не знаем»
  rms_dG   = sqrt(mean d_G^2)              (d_G --- расстояние между орбитами, формула (2) версии 5)
  time     = медиана времени одного запуска, с (машина была загружена 7 процессами на 8 ядрах)
  ci       = 95%-интервалы бутстрепа (2000 перевыборок) для nmse_r и mse_phi / cap
Для EM указана доля запусков, остановленных по лимиту итераций (15000 на три старта).
Запуск: PYTHONPATH=. python scripts/summary_compare.py"""
import os, sys, json, csv
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import orbit_windows as ow

R = os.path.join(os.path.dirname(__file__), "..", "results")
THETA = np.array([1.0, 0.4])
CAP = lambda M: np.pi ** 2 / (3 * M * M)
rng_b = np.random.default_rng(0)


def boot(v, B=2000):
    v = np.asarray(v)
    bs = np.mean(v[rng_b.integers(0, len(v), (B, len(v)))], axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def agg(rows, m, M, n):
    v = [r[m] for r in rows if m in r]
    if not v:
        return None
    dr2 = np.array([a["dr"] ** 2 for a in v]); dp2 = np.array([a["dphi"] ** 2 for a in v])
    out = dict(reps=len(v), nmse_r=float(n * dr2.mean()), nmse_r_ci=[c * n for c in boot(dr2)],
               bias_r=float(np.mean([a["dr"] for a in v])), mse_phi_rel=float(dp2.mean() / CAP(M)),
               mse_phi_rel_ci=[c / CAP(M) for c in boot(dp2)], rms_dG=float(np.sqrt(np.mean([a["d_G"] ** 2 for a in v]))),
               time=float(np.median([a["time"] for a in v])))
    if m == "win2":
        fin = [a for a in v if np.isfinite(a["se_r"]) and np.isfinite(a["se_phi"])]
        out["n_degenerate"] = len(v) - len(fin)
        out["cover_r"] = float(np.mean([abs(a["dr"]) <= 1.96 * a["se_r"] for a in fin]))
        out["cover_phi"] = float(np.mean([abs(a["dphi"]) <= 1.96 * a["se_phi"] for a in fin]))
        out["kappa_median"] = float(np.median([a["kappa"] for a in v]))
    if m == "em":
        out["share_at_cap"] = float(np.mean([r["em"]["iters"] >= 15000 for r in rows if "em" in r]))
    return out


out = dict(c4_grid=[], multi=[])
# второй шаг метода окон (scripts/experiments3.py) на тех же выборках
W2 = {}
_p3 = os.path.join(R, "exp3_runs.jsonl")
if os.path.exists(_p3):
    for l in open(_p3):
        if l.strip():
            o = json.loads(l); W2[(o["src"], o["key"])] = o["win2"]
METHODS = ("win", "win2", "em", "inv")
# ---- часть 1: C_4, инварианты на тех же выборках
G4 = ow.rotations_2d(4)
r0, p0 = ow.Orbit(G4, THETA).coords()
crb1 = {c["sigma"]: c for c in json.load(open(os.path.join(R, "crb.json")))}
rows = [json.loads(l) for l in open(os.path.join(R, "exp_runs.jsonl")) if l.strip()]
rows = [r for r in rows if r["kind"] == "grid"]
for r in rows:
    if ("exp1", r["key"]) in W2:
        r["win2"] = W2[("exp1", r["key"])]
import time
for r in rows:
    Y = ow.simulate(THETA, G4, r["sigma"], r["n"], rng=r["seed"])
    t0 = time.perf_counter(); x = ow.invariants_rot2d(Y, 4, r["sigma"]); dt = time.perf_counter() - t0
    o = ow.Orbit(G4, x); rr, pp = o.coords()
    r["inv"] = dict(d_G=o.distance(THETA), dr=rr - r0, dphi=float(ow.wrap(pp - p0, np.pi / 2)), time=dt)
for (sg, n) in sorted({(r["sigma"], r["n"]) for r in rows}):
    rs = [r for r in rows if r["sigma"] == sg and r["n"] == n]
    c = crb1[sg]
    cell = dict(M=4, sigma=sg, n=n, crb_var_r=c["var_r"], crb_phi_rel=c["var_phi"] / n / CAP(4))
    for m in METHODS:
        cell[m] = agg(rs, m, 4, n)
    pr = [r for r in rs if "em" in r and "win2" in r]
    cell["paired_rms_dG"] = {m: float(np.sqrt(np.mean([r[m]["d_G"] ** 2 for r in pr]))) for m in METHODS} if pr else None
    out["c4_grid"].append(cell)
# ---- часть 2: несколько групп
p2 = os.path.join(R, "exp2_runs.jsonl")
if os.path.exists(p2):
    rows2 = [json.loads(l) for l in open(p2) if l.strip()]
    for r in rows2:
        if ("exp2", r["key"]) in W2:
            r["win2"] = W2[("exp2", r["key"])]
    crb2 = {(c["M"], c["sigma"]): c for c in json.load(open(os.path.join(R, "crb2.json")))}
    for (M, sg, n) in sorted({(r["M"], r["sigma"], r["n"]) for r in rows2}):
        rs = [r for r in rows2 if (r["M"], r["sigma"], r["n"]) == (M, sg, n)]
        c = crb2[(M, sg)]
        cell = dict(M=M, sigma=sg, n=n, crb_var_r=c["var_r"], crb_phi_rel=c["var_phi"] / n / CAP(M))
        for m in METHODS:
            cell[m] = agg(rs, m, M, n)
        pr = [r for r in rs if "em" in r and "win2" in r]
        if pr:
            cell["paired_rms_dG"] = {m: float(np.sqrt(np.mean([r[m]["d_G"] ** 2 for r in pr]))) for m in METHODS}
        cell["kappa_median"] = float(np.median([r["win"]["kappa"] for r in rs]))
        out["multi"].append(cell)
# ---- объединённые оценки по ячейкам без сигнала по углу и по зонам kappa_phi (сетка по группам)
if out["multi"]:
    kap = {(c["M"], c["sigma"], c["n"]): c["kappa_median"] for c in out["multi"]}
    out["pooled"] = {}
    for thr in (0.03, 0.1):
        d = {"cells": int(sum(k < thr for k in kap.values()))}
        for m in METHODS:
            v = np.array([r[m]["dphi"] ** 2 / CAP(r["M"]) for r in rows2 if m in r and kap[(r["M"], r["sigma"], r["n"])] < thr])
            if not len(v):
                continue
            d[m] = dict(n=int(len(v)), mean=float(v.mean()), ci=boot(v, 4000))
        out["pooled"][f"kappa_lt_{thr}"] = d
    zones = {}
    for nm, lo, hi in (("high", 0.4, 1e9), ("mid", 0.1, 0.4), ("low", 0.0, 0.1)):
        cs = [c for c in out["multi"] if lo <= c["kappa_median"] < hi]
        zones[nm] = dict(cells=len(cs), kappa=[min(c["kappa_median"] for c in cs), max(c["kappa_median"] for c in cs)],
                         **{m: [min(c[m]["mse_phi_rel"] for c in cs if c.get(m)), max(c[m]["mse_phi_rel"] for c in cs if c.get(m))] for m in METHODS if any(c.get(m) for c in cs)})
    out["kappa_zones"] = zones
json.dump(out, open(os.path.join(R, "compare_summary.json"), "w"), indent=1)

with open(os.path.join(R, "compare_table.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["группа", "sigma", "n", "метод", "повторов", "n*MSE(r)", "n*Var_CRB(r)", "MSE(phi)/cap", "CRB(phi)/n/cap",
                "RMS d_G", "медиана времени, с", "доля остановок EM по лимиту"])
    for part in ("c4_grid", "multi"):
        for c in out[part]:
            if part == "multi" and c["M"] == 4 and False:
                continue
            for m, nm in (("win", "окна, W=I"), ("win2", "окна, 2 шага"), ("em", "EM"), ("inv", "инварианты")):
                a = c.get(m)
                if a:
                    w.writerow([f"C{c['M']}", c["sigma"], c["n"], nm, a["reps"], f"{a['nmse_r']:.4g}", f"{c['crb_var_r']:.4g}",
                                f"{a['mse_phi_rel']:.4g}", f"{c['crb_phi_rel']:.4g}", f"{a['rms_dG']:.4g}", f"{a['time']:.3g}",
                                f"{a.get('share_at_cap', ''):.2f}" if m == "em" else ""])
print("cells:", len(out["c4_grid"]), len(out["multi"]))
