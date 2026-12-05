"""Базовый пример: C_4 (повороты на 90 градусов) в R^2, theta = (1; 0,4), sigma = 0,5, n = 2000, seed = 0.
Все числа для раздела «Пример» документа --- results/base_example.json; массивы для рисунка --- results/base_example.npz.
Запуск: PYTHONPATH=. python scripts/base_example.py"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import orbit_windows as ow

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
G = ow.rotations_2d(4)
theta, sigma, n, seed = np.array([1.0, 0.4]), 0.5, 2000, 0

Y, h = ow.simulate(theta, G, sigma, n, rng=seed, return_latent=True)
res = ow.recover_orbit_finite(Y, G, sigma, record=True)
mdl, crit, s = res.model, res.crit1, res.s          # crit --- критерий первого шага (W = I)
Z = np.exp(res.logZ)
psi_th = mdl.psi(theta)
mdl_sq = ow.SumModel(G.mats, np.full(4, .25), Y, s / np.sqrt(2), sigma)          # phi^2 = окно ширины s/sqrt 2
V = mdl_sq.psi(theta) - psi_th ** 2
se = np.sqrt(V / (n - 1))
zsc = (Z - psi_th) / se

# расчёт одного модельного среднего (окно 1 при x = theta)
P, D, F = mdl.terms(theta, 0)
# строка якобиана окна 1 в стартовой точке лучшего запуска
x0 = res.starts[res.best]
lp, g = mdl.logpsi_grad(x0)
diff = mdl.GTB[:, 0, :] - x0
e = np.log(.25) - (diff ** 2).sum(1) / (2 * mdl.tau2[0])
p = np.exp(e - np.logaddexp.reduce(e))
J_row = np.exp(lp[0]) * g[0]
fd = np.array([(mdl.psi(x0 + 1e-6 * u)[0] - mdl.psi(x0 - 1e-6 * u)[0]) / 2e-6 for u in np.eye(2)])
# первый шаг LM из лучшего старта в числах
r0, H0 = crit.residual_jac(x0)
A0, q0 = H0.T @ H0, H0.T @ r0
D0 = np.diag(np.maximum(np.diag(A0), 1e-12 * np.diag(A0).max()))
lam0 = 1e-3
d0 = np.linalg.solve(A0 + lam0 * D0, -q0)
pred0 = float(d0 @ (lam0 * D0 @ d0 - q0))
r1, _ = crit.residual_jac(x0 + d0)
kap0 = (r0 @ r0 - r1 @ r1) / pred0
sc = crit.scale()

hist = res.runs[res.best]["history"]
orb, orb_true = res.orbit, ow.Orbit(G, theta)
out = dict(
    setup=dict(group="C4 в R^2", theta=theta.tolist(), sigma=sigma, n=n, seed=seed, rng="numpy PCG64",
               protocol="h = rng.integers(0, 4, n); xi = rng.standard_normal((n, 2)); Y_i = R(pi h_i / 2) theta + sigma xi_i",
               numpy=np.__version__),
    first_obs=[dict(i=i + 1, h=int(h[i]), Y=Y[i].tolist()) for i in range(5)],
    width=dict(s=s, s_over_sigma=s / sigma, tau2=float(mdl.tau2[0]), A=float(np.exp(mdl.logA[0]))),
    J=int(res.J), r_hat=res.r_hat, R_max=res.R_max,
    windows=[dict(j=j + 1, b=Y[j].tolist(), Z=float(Z[j]), psi_theta=float(psi_th[j]), se=float(se[j]),
                  z=float(zsc[j]), psi_hat=float(mdl.psi(res.x_hat)[j])) for j in range(8)],
    z_summary=dict(mean=float(zsc.mean()), sd=float(zsc.std()), frac_abs_gt2=float(np.mean(np.abs(zsc) > 2)),
                   max_abs=float(np.abs(zsc).max())),
    window1_terms=dict(points=P.tolist(), sqdist=D.tolist(), F=F.tolist(), psi=float(F.mean())),
    jacobian_row1=dict(x0=x0.tolist(), p=p.tolist(), GTb_minus_x=diff.tolist(), psi=float(np.exp(lp[0])),
                       row=J_row.tolist(), fd=fd.tolist()),
    lm_first_step=dict(A=(A0 * sc).tolist(), q=(q0 * sc).tolist(), D=np.diag(D0 * sc).tolist(), lam=lam0,
                       delta=d0.tolist(), pred=pred0 * sc, Q0=float(r0 @ r0) * sc, Q1=float(r1 @ r1) * sc,
                       kappa=float(kap0)),
    starts=[dict(k=k + 1, x0=res.starts[k].tolist(), x_end=res.runs[k]["x"].tolist(), Q=res.runs[k]["Q"],
                 steps=res.runs[k]["steps"], status=res.runs[k]["status"],
                 coords=list(ow.Orbit(G, res.runs[k]["x"]).coords())) for k in range(len(res.starts))],
    best=int(res.best) + 1,
    history=[dict(step=hh["step"], x=hh["x"].tolist(), Q=hh["Q"], lam=hh["lam"], dnorm=hh["dnorm"], kappa=hh["kappa"])
             for hh in hist],
    result1=dict(x_hat=res.first["orbit"].canonical().tolist(), coords=list(res.first["orbit"].coords()),
                 d_G=res.first["orbit"].distance(theta), Q_hat=res.first["Q"], Q_theta=crit.value(theta),
                 status=res.first["status"]),
    result=dict(x_hat=res.x_hat.tolist(), coords=list(orb.coords()), coords_true=list(orb_true.coords()),
                d_G=orb.distance(theta), Q_hat=res.Q, Q_theta=res.crit.value(theta), steps2=res.run2["steps"],
                orbit_points=orb.points()[0].tolist(), status=res.status, time_s=res.time),
)
_se = ow.standard_errors(res, Y)
out["se"] = dict(se_r=_se["se_r"], se_phi=_se["se_phi"])
_om = ow.asymptotic_cov(theta, G, sigma, s, "relative", m=12000)["Omega_polar"]
out["se_theory"] = dict(se_r=float(np.sqrt(_om[0, 0] / n)), se_phi=float(np.sqrt(_om[1, 1] / n)))
# масштаб стандартизованных отклонений по 40 независимым выборкам (seed 500..539)
m2 = []
for k in range(40):
    Yk = ow.simulate(theta, G, sigma, n, rng=500 + k)
    Zk = np.exp(ow.log_Z_all_points(Yk, s))
    pk = ow.SumModel(G.mats, np.full(4, .25), Yk, s, sigma).psi(theta)
    Vk = ow.SumModel(G.mats, np.full(4, .25), Yk, s / np.sqrt(2), sigma).psi(theta) - pk ** 2
    m2.append(float(np.mean((Zk - pk) ** 2 / (Vk / (n - 1)))))
out["z_replicates"] = dict(reps=40, seeds="500..539", mean_z2=float(np.mean(m2)), se=float(np.std(m2) / np.sqrt(40)))
import time as _t
t0 = _t.perf_counter(); ow.log_Z_all_points(Y, s); out["time_Z_n2000"] = _t.perf_counter() - t0
ends = np.array([r_["x"] for r_ in res.runs]); co = np.array([ow.Orbit(G, e).coords() for e in ends])
qs = np.array([r_["Q"] for r_ in res.runs])
out["starts_spread"] = dict(coords_max_diff=float(np.max(co.max(0) - co.min(0))), Q_rel_spread=float((qs.max() - qs.min()) / qs.min()))
json.dump(out, open(os.path.join(OUT, "base_example.json"), "w"), ensure_ascii=False, indent=1)

# ландшафт критерия на сетке и траектории всех стартов
gr = np.linspace(-1.9, 1.9, 241)
Qg = np.array([[crit.value(np.array([a, b])) for a in gr] for b in gr])
paths = np.array([np.array([hh["x"] for hh in r_["history"]]) for r_ in res.runs], dtype=object)
np.savez(os.path.join(OUT, "base_example.npz"), Y=Y, h=h, Z=Z, psi_th=psi_th, se=se, zsc=zsc, grid=gr, Qg=Qg,
         paths=paths, starts=res.starts, x_hat=res.x_hat, s=s, allow_pickle=True)
print(json.dumps(out["result"], ensure_ascii=False), out["z_summary"], "steps:", len(hist) - 1)
