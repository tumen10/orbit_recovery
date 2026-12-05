"""Где окна нужны: пара сигналов для циклических сдвигов Z_8, неразличимая инвариантами степени <= 3.

x[m]  = c0 + a cos(2 pi m/8 + alpha) + b cos(6 pi m/8 + beta),     x'[m] --- то же с beta + pi.
Спектр x сосредоточен на частотах {0, +-1, +-3}: ни одна тройка частот из носителя (кроме содержащих 0 или пару k, -k)
не даёт в сумме 0 по модулю 8, поэтому биспектр сводится к среднему и спектру мощности, и у x и x' совпадают
среднее, спектр мощности и биспектр. Орбиты различает инвариант степени 4: X(1)^3 conj X(3) меняет знак.
На каждой выборке (данные из x) запускаются: окна (процедура A, два шага), EM (эталон, 3 старта), подгонка сигнала к
инвариантам степени <= 3 (10 стартов). Контроль --- генерический сигнал той же нормы.
Запуск из корня пакета: PYTHONPATH=. python scripts/blind_pair.py [число процессов]
Результаты дописываются в results/blind_runs.jsonl (перезапуск пропускает готовые строки).
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import orbit_windows as ow

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
RUNS = os.path.join(RES, "blind_runs.jsonl")
d = 8
m_ = np.arange(d)
PAR = dict(c0=0.4, a=1.0, b=0.7, alpha=0.3, beta=1.0)


def signal(beta_shift=0.0):
    p = PAR
    return p["c0"] + p["a"] * np.cos(2 * np.pi * m_ / d + p["alpha"]) + p["b"] * np.cos(6 * np.pi * m_ / d + p["beta"] + beta_shift)


X_BLIND, X_PARTNER = signal(), signal(np.pi)
_g = np.random.default_rng(5).standard_normal(d)
X_GENERIC = _g * np.linalg.norm(X_BLIND) / np.linalg.norm(_g)
SIGNALS = dict(blind=X_BLIND, generic=X_GENERIC)
G = ow.cyclic_shifts(d)


def tasks():
    T = []
    for sg in (0.5, 1.0, 1.5):
        for n, reps in ((1000, 30), (4000, 30), (16000, 20)):
            for rep in range(reps):
                T.append(dict(sig="blind", sigma=sg, n=n, rep=rep, seed=int(1_000_000 * sg) + 1000 * (n // 1000) + rep))
    for sg in (0.5, 1.0):
        for rep in range(20):
            T.append(dict(sig="generic", sigma=sg, n=4000, rep=rep, seed=7_000_000 + int(1000 * sg) + rep))
    for t in T:
        t["key"] = f"{t['sig']}|{t['sigma']}|{t['n']}|{t['rep']}"
    return T


def run_one(t):
    x = SIGNALS[t["sig"]]
    Y = ow.simulate(x, G, t["sigma"], t["n"], rng=t["seed"])
    out = dict(t)
    dist = lambda z: dict(d_G=ow.Orbit(G, z).distance(x), d_G_partner=ow.Orbit(G, z).distance(X_PARTNER) if t["sig"] == "blind" else None)
    t0 = time.perf_counter(); res = ow.recover_orbit_finite(Y, G, t["sigma"], rng=t["seed"] % 997)
    out["win"] = dict(dist(res.x_hat), time=time.perf_counter() - t0, status=res.status, first_dG=res.first["orbit"].distance(x),
                      first_status=res.first["status"])
    t0 = time.perf_counter(); e = ow.em_multistart(Y, G, t["sigma"], K=3, rng=t["seed"] % 991)
    out["em"] = dict(dist(e["x"]), time=time.perf_counter() - t0, iters=int(e["iters"]),
                     at_cap=int(sum(r_["iters"] >= 5000 for r_ in e["runs"])))
    t0 = time.perf_counter(); f = ow.invariants_shift_fit(Y, t["sigma"], K=10, rng=t["seed"] % 983)
    out["inv"] = dict(dist(f["x"]), time=time.perf_counter() - t0, cost=f["cost"])
    return out


def cost(t):
    return t["n"] * (1 + t["sigma"])


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    done = set()
    if os.path.exists(RUNS):
        done = {json.loads(l)["key"] for l in open(RUNS) if l.strip()}
    todo = sorted([t for t in tasks() if t["key"] not in done], key=lambda t: -cost(t))
    print(f"осталось {len(todo)} запусков", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool, open(RUNS, "a") as f:
        for i, out in enumerate(pool.imap_unordered(run_one, todo, chunksize=1)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n"); f.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)
    print(f"{len(todo)}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)
    print("готово", flush=True)
