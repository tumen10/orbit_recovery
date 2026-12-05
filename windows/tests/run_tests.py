"""Проверки пакета orbit_windows. Запуск: PYTHONPATH=. python tests/run_tests.py  (~1 мин, 1 поток).
Результат пишется в results/tests.json."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import orbit_windows as ow
from scipy.special import logsumexp

OUT = []


def check(name, value, ok, tol_text):
    OUT.append(dict(name=name, value=value, ok=bool(ok), tolerance=tol_text))
    print(("PASS " if ok else "FAIL ") + f"{name}: {value}  [{tol_text}]")


t0 = time.time()
C4 = ow.rotations_2d(4)
th = np.array([1.0, 0.4]); sg = 0.5; s = 0.45

# 1. группа: проверка замкнутости
try:
    ow.FiniteGroup([np.eye(2), ow.rot(np.pi / 2)])
    check("незамкнутый список отвергается", "не отвергнут", False, "ValueError")
except ValueError:
    check("незамкнутый список отвергается", "ValueError", True, "ValueError")

# 2. среднее окна против моделирования
rng = np.random.default_rng(10)
B = rng.normal(scale=1.0, size=(6, 2))
mdl = ow.SumModel(C4.mats, np.full(4, .25), B, s, sg)
Ymc = ow.simulate(th, C4, sg, 400_000, rng=11)
phi = np.exp(-((Ymc[:, None, :] - B[None]) ** 2).sum(-1) / (2 * s * s))
z = (phi.mean(0) - mdl.psi(th)) / (phi.std(0) / np.sqrt(len(Ymc)))
check("psi (7) против Монте-Карло, n=4e5, max|z|", round(float(np.abs(z).max()), 2), np.abs(z).max() < 4, "< 4")

# 3. ряд Якоби--Ангера = точная сумма
x = np.array([0.7, -1.1])
for M in (3, 4, 6):
    G = ow.rotations_2d(M)
    m = ow.SumModel(G.mats, np.full(M, 1 / M), B, s, sg)
    ser = np.array([ow.psi_rot2d_series(x, b, s, sg, M) for b in B])
    err = float(np.max(np.abs(ser / m.psi(x) - 1)))
    check(f"ряд по I_kM = сумма (7), C{M}, отн. ошибка", f"{err:.1e}", err < 1e-12, "< 1e-12")

# 4. точная формула SO(2) против трапеций
A1 = ow.SO2Action([1])
ex = ow.ExactSO2Model(B, s, sg)
mats, w = A1.nodes(128)
qm = ow.SumModel(mats, w, B, s, sg)
err = float(np.max(np.abs(qm.psi(x) / ex.psi(x) - 1)))
check("формула (10) = трапеции N=128, отн. ошибка", f"{err:.1e}", err < 1e-12, "< 1e-12")

# 5. якобиан против центральных разностей
def fd(model, x, h=1e-6):
    return np.stack([(model.psi(x + h * e) - model.psi(x - h * e)) / (2 * h) for e in np.eye(len(x))], 1)
for nm, md, xx in [("C4", mdl, x), ("SO(2) точная", ex, x), ("SO(2) трапеции", qm, x),
                   ("D4", ow.SumModel(ow.dihedral_2d(4).mats, np.full(8, 1 / 8), B, s, sg), x),
                   ("сдвиги Z4", ow.SumModel(ow.cyclic_shifts(4).mats, np.full(4, .25),
                                             rng.normal(size=(5, 4)), 1.0, sg), np.array([3., 1., 0., 0.]))]:
    Jx = md.psi_jac(xx)[1]
    e = float(np.max(np.abs(Jx - fd(md, xx))) / np.max(np.abs(Jx)))
    check(f"якобиан = разности, {nm}", f"{e:.1e}", e < 1e-7, "< 1e-7")

# 6. инвариантность psi(g x) = psi(x)
e = max(float(np.max(np.abs(mdl.psi(g @ x) - mdl.psi(x)))) for g in C4.mats)
check("psi(g x) = psi(x), C4", f"{e:.1e}", e < 1e-15, "< 1e-15")

# 7. Z для центров во всех точках = прямой двойной цикл
Ys = ow.simulate(th, C4, sg, 300, rng=3)
logZ = ow.log_Z_all_points(Ys, s, block=64)
brute = np.array([np.mean([np.exp(-np.sum((Ys[i] - Ys[j]) ** 2) / (2 * s * s)) for i in range(300) if i != j]) for j in range(300)])
e = float(np.max(np.abs(np.exp(logZ) / brute - 1)))
check("Z_j (без своей точки) = прямой цикл", f"{e:.1e}", e < 1e-12, "< 1e-12")

# 8. несмещённость Z_j без своей точки и смещение со своей
nrep, n = 3000, 40
dev_loo, dev_self = [], []
for k in range(nrep):
    Yk = ow.simulate(th, C4, sg, n, rng=1000 + k)
    pk = ow.SumModel(C4.mats, np.full(4, .25), Yk, s, sg).psi(th)
    zl = np.exp(ow.log_Z_all_points(Yk, s))
    dev_loo.append(np.mean(zl - pk))
    dev_self.append(np.mean((zl * (n - 1) + 1) / n - pk))
dl, ds = np.array(dev_loo), np.array(dev_self)
zl_ = dl.mean() / (dl.std() / np.sqrt(nrep)); zs_ = ds.mean() / (ds.std() / np.sqrt(nrep))
check("E[Z_j - psi(theta; Y_j)] = 0 без своей точки, z", round(float(zl_), 2), abs(zl_) < 4, "|z| < 4")
check("со своей точкой смещение заметно, z", round(float(zs_), 1), abs(zs_) > 10, "|z| > 10")

# 9. кодирование орбиты
D4 = ow.dihedral_2d(4)
pts, wts = ow.Orbit(D4, [1.0, 0.0]).points()
check("D4, x на оси отражения: 4 точки с весом 1/4", f"{len(pts)} точек, веса {sorted(set(np.round(wts, 6)))}",
      len(pts) == 4 and np.allclose(wts, .25), "4 и 0,25")
pts, wts = ow.Orbit(D4, [1.0, 0.3]).points()
check("D4, общая точка: 8 точек", len(pts), len(pts) == 8, "8")
ok = all(np.allclose(ow.Orbit(C4, g @ th).canonical(), ow.Orbit(C4, th).canonical()) for g in C4.mats)
check("канонический представитель одинаков на орбите, C4", ok, ok, "True")
ok = all(np.allclose(ow.Orbit(D4, g @ np.array([.7, .2])).canonical(), ow.Orbit(D4, [.7, .2]).canonical()) for g in D4.mats)
check("канонический представитель одинаков на орбите, D4", ok, ok, "True")
r_, p_ = ow.Orbit(C4, th).coords()
check("координаты орбиты theta: (r, phi), phi in [0, pi/2)", (round(r_, 6), round(p_, 6)),
      0 <= p_ < np.pi / 2 and abs(r_ - np.hypot(1, .4)) < 1e-12, "r = ||theta||")
y = np.array([-0.3, 1.2])
e = abs(ow.Orbit(C4, y).distance(th) - np.min(np.linalg.norm(y - C4.apply(th), axis=1)))
check("d_G по формуле через (r, phi) = перебор, C4", f"{e:.1e}", e < 1e-12, "< 1e-12")
A2 = ow.SO2Action([1, 2]); a = np.array([1., .3, .6, -.5]); bb = A2.rho(1.234) @ a + np.array([.01, 0, 0, .02])
grid = min(np.linalg.norm(bb - A2.rho(t) @ a) for t in np.linspace(0, 2 * np.pi, 200001))
e = abs(ow.Orbit(A2, bb).distance(a) - grid)
check("d_G для SO(2), частоты (1,2) = мелкая сетка", f"{e:.1e}", e < 1e-6, "< 1e-6")
ok = np.allclose(ow.Orbit(A2, A2.rho(2.0) @ a).canonical(), ow.Orbit(A2, a).canonical())
check("канонический представитель SO(2) (1,2)", ok, ok, "True")

# 10. процедура A: монотонность LM и Q(x_hat) <= Q(theta)
Y = ow.simulate(th, C4, sg, 2000, rng=0)
res = ow.recover_orbit_finite(Y, C4, sg, record=True)
Qs = [h["Q"] for h in res.runs[res.best]["history"]]
check("Q не возрастает по принятым шагам", np.all(np.diff(Qs) <= 0), np.all(np.diff(Qs) <= 0), "True")
qt = res.crit.value(th)
check("Q(x_hat) <= Q(theta)", f"{res.Q:.4e} <= {qt:.4e}", res.Q <= qt * (1 + 1e-12), "True")

# 11. состоятельность: ошибка убывает с n
errs = {}
for n in (500, 4000):
    errs[n] = float(np.sqrt(np.mean([ow.recover_orbit_finite(ow.simulate(th, C4, sg, n, rng=50 + k), C4, sg).orbit.distance(th) ** 2
                                      for k in range(30)])))
ratio = errs[500] / errs[4000]
check("RMS d_G при n=500 / n=4000 (теория sqrt 8 = 2,83)", round(ratio, 2), 1.8 < ratio < 4.5, "1,8--4,5")

# 12. EM: правдоподобие не убывает
mats = C4.mats; xk = np.array([0.5, 0.9]); lls = []
for _ in range(30):
    out = ow.em(Y, C4, sg, xk, max_iter=1)
    lls.append(out["loglik"]); xk = out["x"]
check("EM: правдоподобие не убывает", bool(np.all(np.diff(lls) >= -1e-9)), np.all(np.diff(lls) >= -1e-9), "True")

# 13. правило выбора N
t_max = 6.0
N = ow.choose_N(A2, t_max, tol=1e-8)
bq = np.array([[1.5, .2, 1.0, -.4]]); xx = np.array([1.2, 0.0, 0.8, 0.5])
ref = ow.SumModel(*A2.nodes(2048), bq, 0.4, 0.3).psi(xx)
got = ow.SumModel(*A2.nodes(N), bq, 0.4, 0.3).psi(xx)
tt = np.linalg.norm(xx[2:]) * np.linalg.norm(bq[0, 2:]) / (0.3 ** 2 + 0.4 ** 2)
check(f"choose_N: N={N}, отн. ошибка при t={tt:.1f} <= t_max", f"{abs(got[0] / ref[0] - 1):.1e}",
      abs(got[0] / ref[0] - 1) < 1e-8, "< 1e-8")

# 14. правило ширины
vals = [round(ow.width_rule(d, 1.0), 2) for d in (2, 4, 32)]
check("s/sigma по правилу H_d(u)=1 при d = 2, 4, 32", vals, vals == [0.76, 1.11, 2.37], "0,76; 1,11; 2,37")

# 15. процедура B
Y2 = ow.simulate(th, A1, sg, 4000, rng=1)
r2 = ow.recover_orbit_so2(Y2, A1, sg)
check("процедура B, SO(2) на R^2: |r_hat - ||theta|||", round(r2.orbit.distance(th), 4), r2.orbit.distance(th) < 0.05, "< 0,05")

# 16. диагностика угла: сильный сигнал при sigma = 0,5, слабый при sigma = 3
k_lo = ow.angle_signal(res, sg)
Y3 = ow.simulate(th, C4, 3.0, 2000, rng=5); r3 = ow.recover_orbit_finite(Y3, C4, 3.0)
k_hi = ow.angle_signal(r3, 3.0)
check("angle_signal: sigma=0,5 и sigma=3 при n=2000", (round(k_lo, 2), round(k_hi, 4)), k_lo > 0.2 and k_hi < 0.03, "> 0,2 и < 0,03")

# 17. инварианты: несмещённость |w|^2 - 2 sigma^2 и w^M (утверждение об инвариантах)
for M_ in (3, 6):
    GM = ow.rotations_2d(M_); Yi = ow.simulate(th, GM, 2.0, 300_000, rng=21 + M_)
    w_ = Yi[:, 0] + 1j * Yi[:, 1]; z_ = th[0] + 1j * th[1]
    z2 = (np.mean(np.abs(w_) ** 2) - 8.0 - abs(z_) ** 2) / (np.std(np.abs(w_) ** 2) / np.sqrt(len(w_)))
    zM = abs(np.mean(w_ ** M_) - z_ ** M_) / (np.std(w_ ** M_) / np.sqrt(len(w_)))
    check(f"инварианты несмещены, C_{M_}, sigma=2: z(|w|^2), |z|(w^M)", (round(float(z2), 2), round(float(zM), 2)), abs(z2) < 4 and zM < 4.5, "< 4 ст. ошибок")
# радиус при C_6, sigma=2, n=3e5: sd ~ sqrt(CRB_r/n) = 0.0077; угол при этом не определяется (граница ~ sigma^12), поэтому проверяется только радиус
xi = ow.invariants_rot2d(Yi, 6, 2.0); dr_ = abs(np.linalg.norm(xi) - np.linalg.norm(th))
check("invariants_rot2d, C_6, sigma=2, n=3e5: |r_hat - r| (угол не определяется)", round(float(dr_), 4), dr_ < 4 * 0.0077, "< 4 sd = 0.031")
# C_3, sigma=1, n=3e5: угол определяется, d_G ~ 0.0049
G3_ = ow.rotations_2d(3); Y3_ = ow.simulate(th, G3_, 1.0, 300_000, rng=31)
d3_ = ow.Orbit(G3_, ow.invariants_rot2d(Y3_, 3, 1.0)).distance(th)
check("invariants_rot2d, C_3, sigma=1, n=3e5: d_G", round(float(d3_), 4), d3_ < 4 * 0.0049, "< 4 sd = 0.020")

# 18. второй шаг: weight="identity" даёт прежнюю оценку; Q_2 убывает; якобиан взвешенного критерия
r_id = ow.recover_orbit_finite(Y, C4, sg, weight="identity")
e = abs(r_id.orbit.distance(th) - res.first["orbit"].distance(th))
check("weight='identity' = первый шаг двухшаговой процедуры: |разность d_G|", f"{e:.1e}", e < 1e-12, "< 1e-12")
q1, q2 = res.crit.value(res.first["x"]), res.crit.value(res.run2["x"])
check("второй шаг: Q_2(x_hat) <= Q_2(x_1)", f"{q2:.4e} <= {q1:.4e}", q2 <= q1 * (1 + 1e-12), "True")
xq = np.array([0.7, 0.9]); r_, H_ = res.crit.residual_jac(xq)
fd = np.column_stack([(res.crit.residual_jac(xq + 1e-6 * u)[0] - res.crit.residual_jac(xq - 1e-6 * u)[0]) / 2e-6 for u in np.eye(2)])
e = float(np.max(np.abs(fd - H_)) / np.max(np.abs(H_)))
check("якобиан взвешенного критерия против разностей (отн.)", f"{e:.1e}", e < 1e-6, "< 1e-6")

# 19. стандартные ошибки по данным против асимптотики при известном theta
se_ = ow.standard_errors(res, Y)
om_ = ow.asymptotic_cov(th, C4, sg, res.s, "relative", m=8000)["Omega_polar"]
rr_ = se_["se_r"] / np.sqrt(om_[0, 0] / len(Y)); rp_ = se_["se_phi"] / np.sqrt(om_[1, 1] / len(Y))
check("se(r), se(phi) по данным / асимптотика, C_4, sigma=0,5, n=2000", (round(float(rr_), 3), round(float(rp_), 3)),
      0.8 < rr_ < 1.25 and 0.8 < rp_ < 1.25, "[0,8; 1,25]")

# 20. U-статистика: E phi(Y; v) = psi(theta; v) при фиксированном центре (основа утверждения об асимптотике)
vv = np.array([[0.3, -0.8], [1.5, 0.2]]); Ybig = ow.simulate(th, C4, sg, 400_000, rng=77)
for k_, v_ in enumerate(vv):
    ph = np.exp(-((Ybig - v_) ** 2).sum(1) / (2 * res.s ** 2))
    psi_v = ow.SumModel(C4.mats, np.full(4, .25), v_[None, :], res.s, sg).psi(th)[0]
    z_ = (ph.mean() - psi_v) / (ph.std() / np.sqrt(len(ph)))
    check(f"E phi(Y; v) = psi(theta; v), центр {k_ + 1}: z", round(float(z_), 2), abs(z_) < 4, "< 4")

# 21. процедура B (точная формула): второй шаг выполнен, стандартная ошибка радиуса
se_b = ow.standard_errors(r2, Y2)["se_r"]
okb = (r2.run2 is not None) and 0 < se_b < 0.1
check("процедура B: второй шаг выполнен, se(r) по данным", round(float(se_b), 4), okb, "(0; 0,1)")

# 22. Omega точным интегрированием против Монте-Карло (ширина A2) и предел узких окон (утверждение о пределе)
s22 = float(ow.width_rule(2, 1.0))
Ag = ow.asymptotic_cov_grid(th, 4, 1.0, s22, "relative"); Am = ow.asymptotic_cov(th, C4, 1.0, s22, "relative", m=12000, rng=3)
rel22 = np.abs(np.diag(Ag["Omega_polar"]) / np.diag(Am["Omega_polar"]) - 1)
check("Omega: сетка против Монте-Карло, C_4, sigma=1, A2 (отн. разница r, phi)", tuple(round(float(v), 3) for v in rel22), bool(np.all(rel22 < 0.06)), "< 0,06")
An = ow.asymptotic_cov_grid(th, 4, 1.0, 0.1, "relative")
eff22 = np.diag(An["crb_polar"]) / np.diag(An["Omega_polar"])
check("предел узких окон: эффективность второго шага при s/sigma = 0,1", tuple(round(float(v), 4) for v in eff22), bool(np.all(eff22 > 0.99)), "> 0,99")
Ai = ow.asymptotic_cov_grid(th, 4, 1.0, 0.1, "identity")
effi = np.diag(Ai["crb_polar"]) / np.diag(Ai["Omega_polar"])
check("W = I при s/sigma = 0,1 неэффективен (угол)", round(float(effi[1]), 3), bool(effi[1] < 0.5), "< 0,5")

# 23. сдвиги Z_8: несмещённость инвариантов степени <= 3 и пара, неразличимая ими
Z8 = ow.cyclic_shifts(8); xg8 = np.random.default_rng(5).standard_normal(8)
Y8 = ow.simulate(xg8, Z8, 1.0, 300_000, rng=13)
mu8, P8, B8 = ow.invariants_shift(Y8, 1.0); m0, P0, B0 = ow.invariants_of_signal(xg8)
F8 = np.fft.fft(Y8, axis=1)
zP = float(np.max(np.abs(P8 - P0) / ((np.abs(F8) ** 2).std(0) / np.sqrt(len(Y8)))))
kk = np.arange(8); K3 = (kk[:, None] + kk[None, :]) % 8
T8 = F8[:, :, None] * F8[:, None, :] * np.conj(F8[:, K3])
zB = float(np.max(np.abs(B8 - B0) / (np.sqrt(T8.real.var(0) + T8.imag.var(0)) / np.sqrt(len(Y8)))))
check("инварианты сдвигов несмещены: max z (спектр, биспектр), sigma=1, n=3e5", (round(zP, 2), round(zB, 2)), zP < 4.5 and zB < 4.5, "< 4,5")
mm = np.arange(8)
xb = 0.4 + np.cos(2 * np.pi * mm / 8 + 0.3) + 0.7 * np.cos(6 * np.pi * mm / 8 + 1.0)
xb2 = 0.4 + np.cos(2 * np.pi * mm / 8 + 0.3) + 0.7 * np.cos(6 * np.pi * mm / 8 + 1.0 + np.pi)
ia, ib = ow.invariants_of_signal(xb), ow.invariants_of_signal(xb2)
dinv = max(abs(ia[0] - ib[0]), float(np.abs(ia[1] - ib[1]).max()), float(np.abs(ia[2] - ib[2]).max()))
dorb = ow.Orbit(Z8, xb).distance(xb2)
check("пара x, x': инварианты степени <= 3 совпадают, орбиты различны", (f"{dinv:.1e}", round(dorb, 4)), dinv < 1e-10 and dorb > 1, "< 1e-10 и > 1")
Yb = ow.simulate(xb, Z8, 0.5, 4000, rng=17)
rb_ = ow.recover_orbit_finite(Yb, Z8, 0.5)
dw, dwp = ow.Orbit(Z8, rb_.x_hat).distance(xb), ow.Orbit(Z8, rb_.x_hat).distance(xb2)
check("окна различают пару: d_G до x и до x' (sigma=0,5, n=4000)", (round(dw, 4), round(dwp, 4)), dw < 0.1 and dwp > 1, "< 0,1 и > 1")

json.dump(dict(checks=OUT, n_pass=sum(c["ok"] for c in OUT), n=len(OUT), seconds=round(time.time() - t0, 1),
               numpy=np.__version__), open(os.path.join(os.path.dirname(__file__), "..", "results", "tests.json"), "w"),
          ensure_ascii=False, indent=1, default=str)
print(f"\n{sum(c['ok'] for c in OUT)}/{len(OUT)} пройдено за {time.time() - t0:.1f} с")
