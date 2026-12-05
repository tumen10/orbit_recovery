# -*- coding: utf-8 -*-
# EN: Checks [19]-[25], section "Localization along the orbit" (continues localized_first_order_proof_checks.py); uses orbitrec.highdim. Up to ~30 min in total.
"""
Численные проверки к разделу «Локализация вдоль орбиты» записки localized_first_order_proof.tex.

Модель: Y = G_k theta + sigma xi,  G_k --- циклический сдвиг на k,  k ~ U(Z_d),  xi ~ N(0, I_d).
Статистика первого порядка, локализованная вдоль орбиты шаблона x:
    omega_x(y) = sum_k pi_k(y) G_k^T y,   pi_k(y) = K((y - G_k x)/s) / sum_l K((y - G_l x)/s) = softmax_k(<G_k x, y>/s^2).

Нумерация продолжает localized_first_order_proof_checks.py:
  [19] тождества: score = (omega_theta - theta)/sigma^2; omega = отношение статистик (1.7) по орбите центров
  [20] фазовый переход границы Крамера-Рао по alpha = d/(sigma^2 log d), d = 16..256
  [21] доказанная граница: n*_CR <= n*_known/(1 - delta), delta = 4 kappa (1 + ||theta||^2/sigma^2)
  [22] сравнение методов: CR, степень <= 3 (полный базис, оптимальный вес), шаровые окна, фиксированный шаблон
  [23] шаровые окна: цена в зависимости от числа статистик J
  [24] сами оценки на данных: известные сдвиги / степень <= 3 / EM / один шаг Фишера
  [25] EM из случайного старта (без пилота третьей степени)

Запуск: python orbit_localization_checks.py   (numpy, scipy; нужен hd_core.py рядом)
        [19], [21] --- секунды; [20] ~2 мин; [22] ~3 мин; [23] ~2 мин; [24] ~5 мин; [25] ~20 мин.
        Флаги RUN_* ниже отключают медленные проверки. Числа совпадают с запиской при тех же зёрнах.
"""
import os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from orbitrec import highdim as hd
from orbitrec.fisher import gaussian_signal, sigma_of

# ============================== ЧТО МЕНЯТЬ ==============================
RUN_PT, RUN_METHODS, RUN_BALLJ, RUN_DEMO, RUN_EMRAND = True, True, True, True, True
ALPHAS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
# ========================================================================


def signal(d):
    """test signal: Gaussian, normalised to ||theta||^2 = d"""
    return gaussian_signal(d, 1000 + d)


def check19(d=8, sg=1.3, s2=1.7, seed=0):
    rng = np.random.default_rng(seed); th = rng.standard_normal(d); x = rng.standard_normal(d)
    Y, _ = hd.sample(th, sg, 7, rng)
    E = np.exp(-np.array([[np.sum((y - np.roll(th, k))**2) for k in range(d)] for y in Y])/(2*sg**2))
    E /= E.sum(1, keepdims=True)
    s_dir = np.array([sum(E[i, k]*(np.roll(Y[i], -k) - th) for k in range(d))/sg**2 for i in range(len(Y))])
    # omega_x через статистики (1.7) GMM-статьи в центрах G_k x:  x + sum_k G_k^T Z_k / sum_k C_k
    Z = np.array([sum(np.roll(y - np.roll(x, k), -k)*np.exp(-np.sum((y - np.roll(x, k))**2)/(2*s2)) for k in range(d)) for y in Y])
    C = np.array([sum(np.exp(-np.sum((y - np.roll(x, k))**2)/(2*s2)) for k in range(d)) for y in Y])
    print(f"[19] score = (omega_theta - theta)/sigma^2: {np.abs(hd.score(th, Y, sg) - s_dir).max():.1e};"
          f"  omega_x = x + sum G_k^T Z_k / sum C_k: {np.abs(hd.omega(x, Y, s2)[0] - (x + Z/C[:, None])).max():.1e}")


def check20(dims=(16, 32, 64, 128, 256), N={256: 300_000}):
    for d in dims:
        th = signal(d); row = []
        for a in ALPHAS:
            sg = sigma_of(d, a)
            I = hd.fisher(th, sg, N.get(d, 500_000), np.random.default_rng(int(100*a) + d))[0]
            row.append(hd.nstar_from_cov(np.linalg.inv(I), th)/hd.nstar_known(th, sg))
        print(f"[20] d={d:3d}: n*_CR/n*_known по alpha {ALPHAS}: " + " ".join(f"{v:.3f}" for v in row))


def delta_bound(th, sg):
    ac = hd.xcorr(th, th[None, :])[0]; dist2 = 2*(ac[0] - ac[1:])
    kappa = np.exp(-dist2/(8*sg**2)).sum()
    return 4*kappa*(1 + th @ th/sg**2), ac[1:].max()/ac[0]


def check21(dims=(16, 32, 64, 128, 256), alphas=(4, 8, 12, 16, 24, 32)):
    for d in dims:
        th = signal(d); out = []
        for a in alphas:
            dl, rho = delta_bound(th, sigma_of(d, a)); out.append(f"a={a}: " + (f"{1/(1 - dl):.4f}" if dl < 1 else "—"))
        print(f"[21] d={d:3d} (rho={rho:.3f}, порог 4/(1-rho)={4/(1 - rho):.2f}): n*_CR/n*_known <= " + "  ".join(out))


def unit_dir(d, seed):
    v = np.random.default_rng(seed).standard_normal(d); return v/np.linalg.norm(v)


def check22_one(d, a, N_cr=400_000, N_poly=600_000, poly_seeds=(1, 2), J_mult=(4, 16), s_mult=(1.0, 1.5, 2.5, 4.0), r_tpl=(0.1, 0.3)):
    th = signal(d); sg = sigma_of(d, a); k = hd.nstar_known(th, sg)
    cr = hd.nstar_from_cov(np.linalg.inv(hd.fisher(th, sg, N_cr, np.random.default_rng(7 + d))[0]), th)/k
    B = hd.poly_basis(d)
    poly = [hd.nstar_from_cov(np.linalg.inv(hd.poly_info(th, sg, N_poly, np.random.default_rng(s_), B)[0]), th)/k for s_ in poly_seeds]
    ball = {}
    for jm in J_mult:
        X = hd.sample(th, sg, jm*d, np.random.default_rng(31))[0]
        for sm in s_mult:
            ball[(jm, sm)] = hd.nstar_from_cov(np.linalg.inv(hd.ball_info(th, sg, X, sm*sg)[0]), th)/k
    tpl = {}
    for r in (0.0,) + tuple(r_tpl):
        x = th + r*np.linalg.norm(th)*unit_dir(d, 5)
        tpl[r] = hd.nstar_from_cov(hd.fixed_template(th, x, sg, N_cr, np.random.default_rng(11 + d))[0], th)/k
    bb = min(ball, key=ball.get)
    print(f"[22] d={d} alpha={a}: CR {cr:.3f} | степень<=3 " + ", ".join(f"{v:.3f}" for v in poly)
          + f" | шаровые окна (лучшее, J={bb[0]}d, s={bb[1]}sigma) {ball[bb]:.3g} | шаблон r=0/0.1/0.3: "
          + "/".join(f"{tpl[r]:.3f}" for r in tpl))


def check22():
    for d in (16, 32, 64):
        for a in (1.0, 4.0):
            check22_one(d, a, N_poly=(400_000 if d == 64 else 600_000), poly_seeds=((1,) if d == 64 else (1, 2)))
    for a in (0.25, 0.5, 2.0, 8.0, 16.0):
        check22_one(32, a, poly_seeds=(1,), J_mult=(16,))


def check23(cases=((32, 4.0), (16, 4.0)), Js=(128, 256, 512, 1024, 2048, 4096)):
    for d, a in cases:
        th = signal(d); sg = sigma_of(d, a); k = hd.nstar_known(th, sg)
        X = hd.sample(th, sg, max(Js), np.random.default_rng(31))[0]
        vals = [hd.nstar_from_cov(np.linalg.inv(hd.ball_info(th, sg, X[:J], 2.5*sg)[0]), th)/k for J in Js]
        print(f"[23] d={d} alpha={a}: шаровые окна, n*/n*_known по J: " + "  ".join(f"{J}: {v:.3g}" for J, v in zip(Js, vals)))


# ---------------------------------------------------------------- оценки на данных
def dG(a, b):
    return np.sqrt(max(a @ a + b @ b - 2*hd.xcorr(a, b[None, :])[0].max(), 0.0))


def whitener(S, rtol=1e-12):
    w, V = np.linalg.eigh(S); k = w > rtol*w.max(); return (V[:, k]/np.sqrt(w[k])).T


def poly_cov(th, sg, basis, N, rng, chunk=10_000):
    p = len(hd.poly_mean(th, sg, basis)); s1 = np.zeros(p); s2 = np.zeros((p, p)); left = N
    while left > 0:
        m = min(chunk, left); left -= m; F = hd.poly_feat(hd.sample(th, sg, m, rng)[0], basis); s1 += F.sum(0); s2 += F.T @ F
    return s2/N - np.outer(s1/N, s1/N)


def fit_poly3(Fbar, sg, basis, Lw, d, scale, rng, starts=10, h=1e-2):
    f = lambda t: Lw @ (hd.poly_mean(t, sg, basis) - Fbar)
    def jac(t):
        g = lambda u: hd.poly_mean(u, sg, basis)
        return Lw @ np.stack([(-g(t + 2*h*e) + 8*g(t + h*e) - 8*g(t - h*e) + g(t - 2*h*e))/(12*h) for e in np.eye(d)], 1)
    best = None
    for _ in range(starts):
        r = least_squares(f, rng.standard_normal(d)*scale/np.sqrt(d), jac=jac, method='lm', xtol=1e-12, ftol=1e-12, max_nfev=3000)
        if best is None or r.cost < best.cost: best = r
    return best.x


def one_step(x, Y, sg, rng, N_sim=200_000):
    """один шаг Фишера: x + I(x)^-1 * mean s_x(Y_i);  I(x) --- моделированием в точке x, без данных"""
    I = hd.fisher(x, sg, N_sim, rng)[0]
    return x + np.linalg.solve(I, hd.score(x, Y, sg).mean(0))


def check24(cases=((32, 4.0, (1000, 3000, 10_000, 30_000, 100_000), 8, 10), (32, 1.0, (3000, 10_000, 30_000, 100_000), 8, 10),
                   (64, 4.0, (3000, 10_000, 30_000, 100_000), 6, 6))):
    for d, a, ns, reps, starts in cases:
        th = signal(d); sg = sigma_of(d, a); B = hd.poly_basis(d); nrm = np.linalg.norm(th)
        Lw = whitener(poly_cov(th, sg, B, 400_000, np.random.default_rng(3)))
        rng = np.random.default_rng(2026 + d)
        for n in ns:
            E = {k: [] for k in ("oracle", "poly3", "em1", "em20", "step1", "step2")}
            for _ in range(reps):
                Y, kk = hd.sample(th, sg, n, rng)
                Yal = Y[np.arange(n)[:, None], (np.arange(d)[None, :] + kk[:, None]) % d]
                E["oracle"].append(np.linalg.norm(Yal.mean(0) - th)/nrm)
                Fbar = np.zeros(len(hd.poly_mean(th, sg, B)))
                for i0 in range(0, n, 10_000): Fbar += hd.poly_feat(Y[i0:i0 + 10_000], B).sum(0)
                x = fit_poly3(Fbar/n, sg, B, Lw, d, nrm, rng, starts=starts); E["poly3"].append(dG(x, th)/nrm)
                z = x.copy()
                for it in range(20):
                    z = hd.omega(z, Y, sg**2)[0].mean(0)
                    if it == 0: E["em1"].append(dG(z, th)/nrm)
                E["em20"].append(dG(z, th)/nrm)
                s1 = one_step(x, Y, sg, rng); E["step1"].append(dG(s1, th)/nrm)
                s2 = one_step(s1, Y, sg, rng); E["step2"].append(dG(s2, th)/nrm)
            print(f"[24] d={d} alpha={a} n={n}: RMSE " + "  ".join(f"{k} {np.sqrt(np.mean(np.square(v))):.4f}" for k, v in E.items()))


def loglik(z, Y, sg):
    C = hd.xcorr(z, Y)/sg**2; m = C.max(1)
    return float(np.sum(m + np.log(np.exp(C - m[:, None]).sum(1))) - len(Y)*(z @ z)/(2*sg**2))


def em(z, Y, sg, iters, tol=1e-10):
    for it in range(iters):
        zn = hd.omega(z, Y, sg**2)[0].mean(0)
        if np.linalg.norm(zn - z) < tol*np.linalg.norm(z): return zn, it + 1
        z = zn
    return z, iters


def check25(cases=((32, 4.0, (10_000, 100_000), 300), (32, 1.0, (10_000, 100_000), 1500)), reps=10, starts=5):
    for d, a, ns, iters in cases:
        th = signal(d); sg = sigma_of(d, a); nrm = np.linalg.norm(th); rng = np.random.default_rng(77 + d)
        for n in ns:
            best, allv, its = [], [], []
            for _ in range(reps):
                Y, _ = hd.sample(th, sg, n, rng); runs = []
                for _s in range(starts):
                    z, it = em(rng.standard_normal(d), Y, sg, iters); runs.append((loglik(z, Y, sg), z)); its.append(it)
                    allv.append(dG(z, th)/nrm)
                best.append(dG(max(runs, key=lambda r: r[0])[1], th)/nrm)
            print(f"[25] d={d} alpha={a} n={n}: RMSE (лучший из {starts} по правдоподобию) {np.sqrt(np.mean(np.square(best))):.4f};"
                  f"  доля стартов с ошибкой < 0.1: {np.mean(np.array(allv) < 0.1):.2f};  медиана итераций {int(np.median(its))}")


if __name__ == "__main__":
    t0 = time.time()
    check19(); check21()
    if RUN_PT: check20()
    if RUN_METHODS: check22()
    if RUN_BALLJ: check23()
    if RUN_DEMO: check24()
    if RUN_EMRAND: check25()
    print(f"готово за {time.time() - t0:.0f} с")
