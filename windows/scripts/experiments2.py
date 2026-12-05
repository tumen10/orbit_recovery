"""Сравнение трёх методов на разных группах при умеренном и большом шуме.
Группы C_M в R^2, M in {3, 4, 6}, theta = (1; 0,4) (r = 1,077; угол 0,3805 лежит в фундаментальной области при любом M).
Методы: окна (процедура A: центры --- все точки, W = I, ширина по правилу H_2), EM (3 старта),
        инварианты степени 2 и M (baselines.invariants_rot2d).
Сетка: sigma in {1; 2; 3; 4} x n in {2000; 8000}; повторов 40 (n = 2000) и 30 (n = 8000).
EM при n = 8000 --- только при sigma <= 2 (при больших sigma один его запуск длится минуты).
Граница Крамера--Рао --- информация Фишера по 10^6 Монте-Карло-точкам для каждой пары (M, sigma).
Результаты дописываются построчно в results/exp2_runs.jsonl (перезапуск пропускает готовое); границы --- в results/crb2.json.
Запуск: PYTHONPATH=. python scripts/experiments2.py [число процессов]"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
import orbit_windows as ow

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
RUNS = os.path.join(OUT, "exp2_runs.jsonl")
THETA = np.array([1.0, 0.4])
MS = [3, 4, 6]
SIGMAS = [1.0, 2.0, 3.0, 4.0]
NS = [2000, 8000]
GR = {M: ow.rotations_2d(M) for M in MS}


def tasks():
    T = []
    for mi, M in enumerate(MS):
        for si, sg in enumerate(SIGMAS):
            for n in NS:
                reps = 40 if n == 2000 else 30
                for k in range(reps):
                    T.append(dict(M=M, sigma=sg, n=n, rep=k, seed=200_000_000 + 10_000_000 * mi + 1_000_000 * si + 10 * n + k))
    return T


def key(t):
    return f"{t['M']}|{t['sigma']}|{t['n']}|{t['rep']}"


def metrics(M, x):
    G = GR[M]
    o = ow.Orbit(G, x)
    r, p = o.coords()
    r0, p0 = ow.Orbit(G, THETA).coords()
    return dict(d_G=o.distance(THETA), dr=r - r0, dphi=float(ow.wrap(p - p0, 2 * np.pi / M)), r=r, phi=p)


def run(t):
    M, sg, n = t["M"], t["sigma"], t["n"]
    G = GR[M]
    Y = ow.simulate(THETA, G, sg, n, rng=t["seed"])
    out = dict(t, key=key(t))
    t0 = time.perf_counter()
    res = ow.recover_orbit_finite(Y, G, sg)
    out["win"] = dict(metrics(M, res.x_hat), time=time.perf_counter() - t0, status=res.status, kappa=ow.angle_signal(res, sg))
    t0 = time.perf_counter()
    x = ow.invariants_rot2d(Y, M, sg)
    out["inv"] = dict(metrics(M, x), time=time.perf_counter() - t0)
    if n == 2000 or sg <= 2.0:
        t0 = time.perf_counter()
        e = ow.em_multistart(Y, G, sg, K=3)
        out["em"] = dict(metrics(M, e["x"]), time=time.perf_counter() - t0, iters=e["iters"])
    return out


def crb():
    rows = []
    r0, p0 = ow.Orbit(GR[4], THETA).coords()
    Jp = np.array([[np.cos(p0), np.sin(p0)], [-np.sin(p0) / r0, np.cos(p0) / r0]])
    for M in MS:
        for sg in SIGMAS:
            I = ow.fisher_information(THETA, GR[M], sg, n_mc=1_000_000, rng=7)
            Cp = Jp @ np.linalg.inv(I) @ Jp.T
            rows.append(dict(M=M, sigma=sg, var_r=float(Cp[0, 0]), var_phi=float(Cp[1, 1])))
    json.dump(rows, open(os.path.join(OUT, "crb2.json"), "w"), indent=1)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    done = set()
    if os.path.exists(RUNS):
        done = {json.loads(l)["key"] for l in open(RUNS) if l.strip()}
    cost = lambda t: (t["n"] / 2000) * t["sigma"] ** 2 * t["M"]          # грубая оценка стоимости EM, чтобы длинные шли первыми
    todo = sorted([t for t in tasks() if key(t) not in done], key=lambda t: -cost(t))
    print(f"задач: {len(todo)} (готово {len(done)})", flush=True)
    if not os.path.exists(os.path.join(OUT, "crb2.json")):
        crb(); print("CRB готова", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool, open(RUNS, "a") as f:
        for i, r in enumerate(pool.imap_unordered(run, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)} за {time.time() - t0:.0f} с", flush=True)
    print(f"готово за {time.time() - t0:.0f} с", flush=True)
