"""Пробное сравнение весов второго шага на выборках раздела о большом шуме (C_4, n = 2000, первые 40 зёрен).
Веса: W = I (первый шаг); диагональный 1/Var(phi(Y; b_j)); усечённое обращение полной матрицы V = Cov(phi(Y; b_j), phi(Y; b_k))
(четыре порога спектра, в таблицу идёт лучший задним числом); вес 1/psi_j(x_1)^2 (шаг A8).
Запуск из корня пакета: PYTHONPATH=. python scripts/weights_pilot.py [число процессов]  (около 5 минут на 4 ядрах)
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.special import logsumexp
import orbit_windows as ow
from orbit_windows.fit import Criterion, levenberg_marquardt

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
THETA = np.array([1.0, 0.4]); G = ow.rotations_2d(4)
ALPHAS = (1e-3, 1e-5, 1e-7, 1e-9)


def psi_points(points, x, s_w, sigma, mats):
    d = points.shape[-1]; tau2 = sigma ** 2 + s_w ** 2
    d2 = ((points[..., None, :] - mats @ x) ** 2).sum(-1)
    return (s_w ** 2 / tau2) ** (d / 2) * np.exp(logsumexp(-d2 / (2 * tau2), axis=-1) - np.log(len(mats)))


def V_matrix(B, x, s, sigma, mats, chunk=400):
    """Cov(phi(Y; b_a), phi(Y; b_b)) = exp(-|b_a-b_b|^2/(4 s^2)) psi((b_a+b_b)/2; s/sqrt2) - psi_a psi_b."""
    m = len(B); K = np.empty((m, m)); ps = psi_points(B, x, s, sigma, mats)
    for a in range(0, m, chunk):
        b = min(m, a + chunk)
        mid = (B[a:b, None, :] + B[None, :, :]) / 2
        e = np.exp(-((B[a:b, None, :] - B[None, :, :]) ** 2).sum(-1) / (4 * s * s))
        K[a:b] = e * psi_points(mid, x, s / np.sqrt(2), sigma, mats) - ps[a:b, None] * ps[None, :]
    return (K + K.T) / 2


class ProjCrit:
    def __init__(self, model, Z, P):
        self.model, self.Z, self.P = model, Z, P
    def residual_jac(self, x):
        lp, g = self.model.logpsi_grad(x); p = np.exp(lp)
        return self.P @ (self.Z - p), -self.P @ (p[:, None] * g)
    def value(self, x):
        r, _ = self.residual_jac(x); return float(r @ r)
    def scale(self):
        return 1.0


def met(x):
    o = ow.Orbit(G, x); r, p = o.coords(); r0, p0 = ow.Orbit(G, THETA).coords()
    return dict(d_G=o.distance(THETA), dr=r - r0, dphi=float(ow.wrap(p - p0, np.pi / 2)))


def one(task):
    sg, seed = task
    Y = ow.simulate(THETA, G, sg, 2000, rng=seed)
    res = ow.recover_orbit_finite(Y, G, sg)
    x1 = res.first["x"]; mdl = res.model
    out = dict(sigma=sg, seed=seed, I=met(x1), rel=met(res.x_hat))
    lp1, _ = mdl.logpsi_grad(x1)
    msq = ow.SumModel(G.mats, np.full(4, .25), res.B, res.s / np.sqrt(2), sg)
    var = np.maximum(msq.psi(x1) - np.exp(2 * lp1), 1e-300)
    o = levenberg_marquardt(Criterion(mdl, res.logZ, logc=-0.5 * np.log(var)), x1, res.R_max)
    out["invvar"] = met(o["x"])
    K = V_matrix(res.B, x1, res.s, sg, G.mats)
    lam, U = np.linalg.eigh(K); lam, U = lam[::-1], U[:, ::-1]
    for al in ALPHAS:
        k = int(np.sum(lam > al * lam[0]))
        P = (U[:, :k] / np.sqrt(lam[:k])).T
        o = levenberg_marquardt(ProjCrit(mdl, np.exp(res.logZ), P), x1, res.R_max)
        out[f"vinv_{al:g}"] = dict(met(o["x"]), k=k)
    return out


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    R = [json.loads(l) for l in open(os.path.join(RES, "exp_runs.jsonl")) if l.strip()]
    tasks = []
    for sg in (0.75, 1.0, 1.5):
        rows = [r for r in R if r["kind"] == "grid" and r["sigma"] == sg and r["n"] == 2000][:40]
        tasks += [(sg, r["seed"]) for r in rows]
    with Pool(nproc) as pool:
        runs = pool.map(one, tasks, chunksize=1)
    summ = []
    for sg in (0.75, 1.0, 1.5):
        rr = [r for r in runs if r["sigma"] == sg]
        row = dict(sigma=sg, reps=len(rr))
        for k in ["I", "invvar", "rel"] + [f"vinv_{a:g}" for a in ALPHAS]:
            row[k] = dict(rms_dG=float(np.sqrt(np.mean([r[k]["d_G"] ** 2 for r in rr]))),
                          nmse_r=float(2000 * np.mean([r[k]["dr"] ** 2 for r in rr])),
                          mse_phi=float(np.mean([r[k]["dphi"] ** 2 for r in rr])))
        best = min((f"vinv_{a:g}" for a in ALPHAS), key=lambda k: row[k]["rms_dG"])
        row["vinv_best"] = dict(row[best], threshold=best)
        summ.append(row)
    json.dump(dict(summary=summ, runs=runs), open(os.path.join(RES, "weights_pilot.json"), "w"), ensure_ascii=False, indent=1)
    for row in summ:
        print(row["sigma"], {k: round(row[k]["rms_dG"], 4) for k in ("I", "invvar", "vinv_best", "rel")})
