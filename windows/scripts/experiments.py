"""Повторные выборки: базовый случай и большой шум. C_4 в R^2, theta = (1; 0,4).
Для каждой выборки: метод окон (центры --- все точки, W = I, s по правилу H_2) и EM (3 старта).
Сетка: sigma in {0,5; 0,75; 1; 1,5; 2; 3} x n in {2000; 8000; 32000} (+ n = 500 при sigma = 0,5),
повторы 200 (n <= 2000 при sigma = 0,5), 100 (n <= 8000), 20 (n = 32000);
EM при n = 32000 --- только на первых 10 повторах (при sigma = 3 один запуск EM длится ~4 мин).
Отдельно --- ширина окна при sigma = 2, n = 8000: s/sigma in {0,3; 0,5; 0,76; 1; 1,5; 2,5}, 60 повторов.
Граница Крамера--Рао --- информация Фишера по 10^6 Монте-Карло-точкам для каждого sigma.
Результаты дописываются построчно в results/exp_runs.jsonl (перезапуск пропускает готовые задачи).
Запуск: PYTHONPATH=. python scripts/experiments.py [число процессов]"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
import orbit_windows as ow

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
RUNS = os.path.join(OUT, "exp_runs.jsonl")
THETA = np.array([1.0, 0.4])
G = ow.rotations_2d(4)
SIGMAS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
NS = [2000, 8000, 32000]
WIDTHS = [0.3, 0.5, 0.76, 1.0, 1.5, 2.5]


def tasks():
    T = []
    for si, sg in enumerate(SIGMAS):
        for n in ([500] if sg == 0.5 else []) + NS:
            reps = 200 if (sg == 0.5 and n <= 2000) else (100 if n <= 8000 else 20)
            for k in range(reps):
                T.append(dict(kind="grid", sigma=sg, n=n, rep=k, seed=1_000_000 * (si + 1) + 10 * n + k, width=None))
    for wi, w in enumerate(WIDTHS):
        for k in range(60):
            T.append(dict(kind="width", sigma=2.0, n=8000, rep=k, seed=90_000_000 + 1000 * wi + k, width=w))
    return T


def key(t):
    return f"{t['kind']}|{t['sigma']}|{t['n']}|{t['width']}|{t['rep']}"


def metrics(x):
    o = ow.Orbit(G, x)
    r, p = o.coords()
    r0, p0 = ow.Orbit(G, THETA).coords()
    return dict(d_G=o.distance(THETA), dr=r - r0, dphi=float(ow.wrap(p - p0, np.pi / 2)), r=r, phi=p)


def run(t):
    Y = ow.simulate(THETA, G, t["sigma"], t["n"], rng=t["seed"])
    s = None if t["width"] is None else t["width"] * t["sigma"]
    t0 = time.perf_counter()
    res = ow.recover_orbit_finite(Y, G, t["sigma"], s=s)
    tw = time.perf_counter() - t0
    out = dict(t, key=key(t), win=dict(metrics(res.x_hat), time=tw, status=res.status, Q=res.Q, s=res.s))
    if t["kind"] == "grid" and (t["n"] <= 8000 or t["rep"] < 10):
        t0 = time.perf_counter()
        e = ow.em_multistart(Y, G, t["sigma"], K=3)
        out["em"] = dict(metrics(e["x"]), time=time.perf_counter() - t0, iters=e["iters"])
    return out


def crb():
    rows = []
    r0, p0 = ow.Orbit(G, THETA).coords()
    Jp = np.array([[np.cos(p0), np.sin(p0)], [-np.sin(p0) / r0, np.cos(p0) / r0]])   # d(r, phi)/dx
    for sg in SIGMAS:
        I = ow.fisher_information(THETA, G, sg, n_mc=1_000_000, rng=7)
        C = np.linalg.inv(I)
        Cp = Jp @ C @ Jp.T
        rows.append(dict(sigma=sg, I=I.tolist(), tr_inv=float(np.trace(C)), var_r=float(Cp[0, 0]), var_phi=float(Cp[1, 1])))
    json.dump(rows, open(os.path.join(OUT, "crb.json"), "w"), indent=1)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    done = set()
    if os.path.exists(RUNS):
        done = {json.loads(l)["key"] for l in open(RUNS) if l.strip()}
    todo = [t for t in tasks() if key(t) not in done]
    todo.sort(key=lambda t: -t["n"])                     # длинные задачи первыми
    print(f"задач: {len(todo)} (готово {len(done)})", flush=True)
    if not os.path.exists(os.path.join(OUT, "crb.json")):
        crb()
        print("CRB готова", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool, open(RUNS, "a") as f:
        for i, r in enumerate(pool.imap_unordered(run, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)} за {time.time() - t0:.0f} с", flush=True)
    print(f"готово за {time.time() - t0:.0f} с", flush=True)
