"""Двухшаговый метод окон (вес 1/psi_j(x_1)^2) и стандартные ошибки на тех же выборках, что в
experiments.py (C_4: сетка sigma x n и выбор ширины) и experiments2.py (C_3, C_4, C_6).
Выборки восстанавливаются по сохранённым зёрнам; первый шаг обязан совпасть с сохранённой оценкой W = I.
Запуск из корня пакета: PYTHONPATH=. python scripts/experiments3.py [число процессов]
Результаты дописываются в results/exp3_runs.jsonl (перезапуск пропускает готовые строки).
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import orbit_windows as ow

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
RUNS = os.path.join(RES, "exp3_runs.jsonl")
THETA = np.array([1.0, 0.4])


def tasks():
    T = []
    for l in open(os.path.join(RES, "exp_runs.jsonl")):
        if l.strip():
            r = json.loads(l)
            T.append(dict(src="exp1", key=r["key"], M=4, sigma=r["sigma"], n=r["n"], seed=r["seed"],
                          width=r["width"], kind=r["kind"], w1_dG=r["win"]["d_G"]))
    for l in open(os.path.join(RES, "exp2_runs.jsonl")):
        if l.strip():
            r = json.loads(l)
            T.append(dict(src="exp2", key=r["key"], M=r["M"], sigma=r["sigma"], n=r["n"], seed=r["seed"],
                          width=None, kind="multi", w1_dG=r["win"]["d_G"]))
    return T


def metrics(M, x):
    G = ow.rotations_2d(M)
    o = ow.Orbit(G, x); r, p = o.coords(); r0, p0 = ow.Orbit(G, THETA).coords()
    return dict(d_G=o.distance(THETA), dr=r - r0, dphi=float(ow.wrap(p - p0, 2 * np.pi / M)), r=r, phi=p)


def run_one(t):
    G = ow.rotations_2d(t["M"])
    Y = ow.simulate(THETA, G, t["sigma"], t["n"], rng=t["seed"])
    s = None if t["width"] is None else t["width"] * t["sigma"]
    t0 = time.perf_counter()
    res = ow.recover_orbit_finite(Y, G, t["sigma"], s=s)
    tw = time.perf_counter() - t0
    first_dG = res.first["orbit"].distance(THETA)
    t1 = time.perf_counter()
    se = ow.standard_errors(res, Y)
    out = dict(t, key3=t["src"] + "|" + t["key"], first_dG=first_dG, first_match=bool(abs(first_dG - t["w1_dG"]) < 1e-8),
               win2=dict(metrics(t["M"], res.x_hat), time=tw, status=res.status, first_status=res.first["status"],
                         se_r=se["se_r"], se_phi=se["se_phi"], time_se=time.perf_counter() - t1,
                         kappa=ow.angle_signal(res, t["sigma"])))
    return out


def cost(t):
    return t["n"] ** 2 * t["M"]


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    done = set()
    if os.path.exists(RUNS):
        done = {json.loads(l)["key3"] for l in open(RUNS) if l.strip()}
    todo = sorted([t for t in tasks() if t["src"] + "|" + t["key"] not in done], key=lambda t: -cost(t))
    print(f"осталось {len(todo)} запусков", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool, open(RUNS, "a") as f:
        for i, out in enumerate(pool.imap_unordered(run_one, todo, chunksize=1)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n"); f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)
    print(f"{len(todo)}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)
    print("готово", flush=True)
