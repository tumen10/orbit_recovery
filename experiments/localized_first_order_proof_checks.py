# -*- coding: utf-8 -*-
# EN: Numerical checks [1]-[18] for localized_first_order_proof.tex (continued by orbit_localization_checks.py).
"""
Численные проверки к записке localized_first_order_proof.tex.

Модель темы 1.12:  Y = G theta + sigma xi,  G ~ Uniform(Z_L) (циклические сдвиги), xi ~ N(0, I).
Тест-функции (GMM, §1.2):  K((y-x)/s)  и  (y-x) K((y-x)/s),  K(u) = exp(-||u||^2/2).

Нумерация совпадает с утверждениями записки:
  [1] лемма 1:        Psi = s^2 grad_x psi
  [2] лемма 2:        якобиан глобальных линейных тест-функций имеет ранг 1
  [3] теорема 2:      M+1 центров на луче восстанавливают мультимножество проекций орбиты (точно)
  [4] теорема 3:      J = d скалярных центров дают невырожденный якобиан
  [5] предложение 1:  локализованное среднее = взвешенное среднее точек орбиты; скорости s^-2, s^-4
  [6] пример к теореме 1: пара с одинаковыми инвариантами степени <= 3, разные орбиты
  [7] лемма 5:        при x = sigma*zeta, s = alpha*sigma статистики зависят только от theta/sigma
  [8] леммы 6-7:      градуированный якобиан: блоки V0, Va, Vp ~ 1, t, t^2; ранг предельной матрицы
  [9] теорема 7:      точная асимптотическая дисперсия, наклон n*(sigma) -> 6
  [10] теоремы 5-6:   сама оценка по данным: ошибка ~ n^(-1/2) и совпадает с предсказанием
  [11] лемма 10, замечание: dim P_3 по Бёрнсайду; центры на одной сфере теряют ранг
  [12] лемма 11:      глобальная константа kappa(t) = min ||dF|| / (t^3 d_G) не вырождается при t -> 0
  [13] следствие 3:   сигнал cos(2 pi x/8) с d* = 8: n*(sigma) ~ sigma^16 (80-значная арифметика)
  [14] теорема 9:     kappa(t) не вырождается и при J = d+1 = 9, J = 2d+1 = 17 центрах
  [15] теорема 10:    оптимальный вес: n*_opt(J) -> граница Крамера-Рао; сравнение с полиномиальной GMM
                      (полный базис инвариантов степени <= 3, точная ковариация квадратурой Гаусса-Эрмита)
  [16] предл. 4, теорема 11: сигнал theta_0 + eta v около cos: n*_3/CR ~ eta^-4, n*_loc/CR ограничено
  [17] раздел 13(в):  гладкие сигналы с гауссовым спектром ширины b
  [18] раздел 13(г):  сами оценки на данных: полиномиальная не сходится, локализованная сходится

Запуск: python localized_first_order_proof_checks.py   (numpy, scipy, mpmath)
        [1]-[9], [11], [13] около двух секунд; [10] около 15 секунд; [12], [14] около двух минут;
        [15] около 40 секунд; [16], [17] около двух минут; [18] около двух минут
        (RUN_ESTIMATOR, RUN_KAPPA, RUN_EFFICIENCY, RUN_STRICT, RUN_DEMO = False их отключают)
"""
import numpy as np
import mpmath as mp

from orbitrec.group import orbit, reflect
from orbitrec.windows import Psi as _Psi
from orbitrec.windows import psi as _psi

# ============================== ЧТО МЕНЯТЬ ==============================
L = 8            # размерность сигнала = порядок группы Z_L
SEED = 7         # зерно случайного сигнала
SIGMA = 1.0      # уровень шума
S = 1.5          # ширина окна
DIGITS = 60      # точность арифметики в проверке [3]
ALPHA = 2.36     # ширина окна в единицах sigma для [7]-[10]
RUN_ESTIMATOR = True
RUN_KAPPA = True
RUN_EFFICIENCY = True
RUN_STRICT = True
RUN_DEMO = True
# ========================================================================


def psi(x, theta, sigma=SIGMA, s=S):
    """E K((Y-x)/s): Lemma 1.1, averaged over the orbit (argument order of this script; see orbitrec.windows.psi)."""
    return _psi(theta, x, s, sigma)


def Psi(x, theta, sigma=SIGMA, s=S):
    """E (Y-x) K((Y-x)/s) (argument order of this script; see orbitrec.windows.Psi)."""
    return _Psi(theta, x, s, sigma)


def check1(theta, rng, h=1e-6):
    x = rng.standard_normal(len(theta))
    g = np.array([(psi(x + h*e, theta) - psi(x - h*e, theta))/(2*h) for e in np.eye(len(theta))])
    r = np.linalg.norm(Psi(x, theta) - S**2*g)/np.linalg.norm(Psi(x, theta))
    print(f"[1] ||Psi - s^2 grad psi|| / ||Psi|| = {r:.1e}")


def check2(theta, rng, q=40):
    d = len(theta); P = np.ones((d, d))/d
    Jac = rng.standard_normal((q, d)) @ P
    print(f"[2] {q} глобальных линейных тест-функций: ранг якобиана {np.linalg.matrix_rank(Jac, tol=1e-10)}")


def check3(theta, u, delta="0.4"):
    """Теорема 6: psi в x = 0 и x = t*delta*u, t = 1..M  ->  {<G_k theta, u>} через тождества Ньютона."""
    mp.mp.dps = DIGITS
    d = len(theta); th = [mp.mpf(float(v)) for v in theta]; uu = [mp.mpf(float(v)) for v in u]
    O = [th[-g:] + th[:-g] if g else th[:] for g in range(d)]
    T2 = mp.mpf(SIGMA)**2 + mp.mpf(S)**2; A0 = (1 + mp.mpf(SIGMA)**2/mp.mpf(S)**2)**(-mp.mpf(d)/2)
    dl = mp.mpf(delta)
    f = lambda xv: A0*mp.fsum(mp.e**(-mp.fsum((a - b)**2 for a, b in zip(m, xv))/(2*T2)) for m in O)/d
    c0 = f([mp.mpf(0)]*d)/A0
    P = [d*f([t*dl*v for v in uu])/A0*mp.e**(mp.fsum((t*dl*v)**2 for v in uu)/(2*T2))/c0
         for t in range(1, d + 1)]
    e = [mp.mpf(1)]
    for k in range(1, d + 1):
        e.append(mp.fsum((-1)**(i - 1)*e[k - i]*P[i - 1] for i in range(1, k + 1))/k)
    z = mp.polyroots([(-1)**k*e[k] for k in range(d + 1)], maxsteps=500, extraprec=600)
    rec = sorted(mp.re(mp.log(zz))*T2/dl for zz in z)
    tru = sorted(mp.fsum(a*b for a, b in zip(m, uu)) for m in O)
    return max(abs(a - b) for a, b in zip(rec, tru)), tru


def check4(theta, rng, h=1e-6):
    d = len(theta)
    X = [2.0*rng.standard_normal(d)/np.sqrt(d) + 0.8*theta/np.linalg.norm(theta) for _ in range(d)]
    Jac = np.array([[(psi(x, theta + h*e) - psi(x, theta - h*e))/(2*h) for e in np.eye(d)] for x in X])
    sv = np.linalg.svd(Jac, compute_uv=False)
    print(f"[4] J = d = {d} скалярных центров: ранг {np.linalg.matrix_rank(Jac, tol=1e-12*sv[0])},"
          f" сингулярные числа {sv[0]:.2e} ... {sv[-1]:.2e}")


def m1(x, theta, s):
    return x + Psi(x, theta, s=s)/psi(x, theta, s=s)


def check5(theta, rng):
    d = len(theta); thr = reflect(theta); P = np.ones((d, d))/d
    x = 1.2*theta/np.linalg.norm(theta) + 0.3*rng.standard_normal(d)
    O = orbit(theta); t2 = SIGMA**2 + S**2
    w = np.exp(O @ x/t2); w /= w.sum()
    err = np.linalg.norm(m1(x, theta, S) - ((SIGMA**2/t2)*x + (S**2/t2)*(w @ O)))
    print(f"[5] формула (взвешенное среднее орбиты): отличие {err:.1e}")
    ss = np.array([10., 30., 100., 300., 1000.])
    dref = [np.linalg.norm(m1(x, theta, v) - m1(x, thr, v)) for v in ss]
    dmean = [np.linalg.norm(m1(x, theta, v) - ((SIGMA**2/(SIGMA**2 + v**2))*x
                                              + (v**2/(SIGMA**2 + v**2))*(P @ theta))) for v in ss]
    print(f"    наклон по s: разделение отражений {np.polyfit(np.log(ss), np.log(dref), 1)[0]:.2f}"
          f" (предсказание -4),  отклонение от глобального среднего"
          f" {np.polyfit(np.log(ss), np.log(dmean), 1)[0]:.2f} (предсказание -2)")


def check6(d=8, phase=0.3):
    xg = np.arange(d)
    a, b = np.cos(2*np.pi*xg/d), np.cos(2*np.pi*xg/d + phase)
    A, B = np.fft.fft(a), np.fft.fft(b)
    tr = [(m, n, p) for m in range(d) for n in range(d) for p in range(d) if (m + n + p) % d == 0]
    dB = max(abs(A[m]*A[n]*A[p] - B[m]*B[n]*B[p]) for m, n, p in tr)
    dist = min(np.linalg.norm(np.roll(a, g) - b) for g in range(d))
    x1 = 2.0*a/np.linalg.norm(a) + 0.5*np.eye(d)[0]
    print(f"[6] cos с фазами 0 и {phase}: расстояние орбит {dist:.3f};"
          f" инварианты степени <= 3 расходятся на {max(dB, np.max(abs(abs(A)**2 - abs(B)**2))):.1e};"
          f" |d psi| = {abs(psi(x1, a, 1.0, 1.0) - psi(x1, b, 1.0, 1.0)):.2e}")


# ---------------- скорость по шуму и сама оценка (проверки 7-10) ----------------
def F_all(theta, X, s, sg):
    d = len(theta); t2 = sg**2 + s**2; O = orbit(theta)
    return (1 + sg**2/s**2)**(-d/2)*np.exp(-((O[None] - X[:, None])**2).sum(2)/(2*t2)).mean(1)


def DF_all(theta, X, s, sg):
    """аналитический якобиан: A/(M tau^2) sum_k e_jk (G_k^T x_j - theta)"""
    d = len(theta); t2 = sg**2 + s**2; O = orbit(theta)
    E = np.exp(-((O[None] - X[:, None])**2).sum(2)/(2*t2))
    GtX = np.stack([np.stack([np.roll(x, -k) for k in range(d)]) for x in X])
    return (1 + sg**2/s**2)**(-d/2)/(d*t2)*np.einsum('jk,jkd->jd', E, GtX - theta[None, None, :])


def Sigma_all(theta, X, s, sg):
    """точная ковариация: E K_i K_j = exp(-||x_i-x_j||^2/4s^2) psi((x_i+x_j)/2; s/sqrt2)"""
    Fs = F_all(theta, X, s, sg); E2 = np.empty((len(X), len(X)))
    for i in range(len(X)):
        E2[i] = np.exp(-((X[i] - X)**2).sum(1)/(4*s**2))*F_all(theta, (X[i] + X)/2, s/np.sqrt(2), sg)
    return E2 - np.outer(Fs, Fs)


def centers(d, rng, J=None, radius=3.0):
    J = J or 2*d + 1
    U = rng.standard_normal((J, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    return radius*np.sqrt(d)*U


def blocks(theta):
    """ортонормированные базисы V0 (среднее), Va (амплитуды), Vp (фазы) в точке theta/||theta||"""
    d = len(theta); T = np.fft.fft(theta/np.linalg.norm(theta))
    def rv(c):
        v = np.real(np.fft.ifft(c)); return v/np.linalg.norm(v)
    Va, Vp = [], []
    for k in range(1, d//2 + 1):
        c = np.zeros(d, complex); c[k] = T[k]; c[-k] = np.conj(T[k]); Va.append(rv(c))
    for k in range(1, (d + 1)//2):
        c = np.zeros(d, complex); c[k] = 1j*T[k]; c[-k] = np.conj(1j*T[k]); Vp.append(rv(c))
    return np.ones((d, 1))/np.sqrt(d), np.stack(Va, 1), np.stack(Vp, 1)


def check7(theta, Z):
    for sg in (0.7, 3.0, 40.0):
        a = F_all(theta, sg*Z, ALPHA*sg, sg); b = F_all(theta/sg, Z, ALPHA, 1.0)
        print(f"[7] sigma={sg:5.1f}: max|psi - psi(theta/sigma)| = {np.max(np.abs(a - b)):.1e}")


def check8(theta, Z, ts=(0.03, 0.01, 3e-3, 1e-3)):
    th1 = theta/np.linalg.norm(theta); B0, Ba, Bp = blocks(theta)
    out = {"V0": [], "Va": [], "Vp": [], "весь": []}
    for t in ts:
        D = DF_all(t*th1, Z, ALPHA, 1.0)
        for k_, Bk in (("V0", B0), ("Va", Ba), ("Vp", Bp)):
            out[k_].append(np.linalg.svd(D @ Bk, compute_uv=False).min())
        out["весь"].append(np.linalg.svd(D, compute_uv=False).min())
    print("[8] наклоны sigma_min по t: " + ", ".join(
        f"{k_} {np.polyfit(np.log(ts), np.log(v), 1)[0]:.2f}" for k_, v in out.items()) + "  (теория 0, 1, 2, 2)")
    tt = 1e-4; D = DF_all(tt*th1, Z, ALPHA, 1.0)
    L0 = np.hstack([D @ B0, D @ Ba/tt, D @ Bp/tt**2]); sv = np.linalg.svd(L0, compute_uv=False)
    d = len(theta); h = 1e-6
    def bisp(v):
        V = np.fft.fft(v); return np.array([V[k]*V[l]*np.conj(V[(k + l) % d]) for k in range(d) for l in range(d)])
    Db = np.stack([(bisp(th1 + h*v) - bisp(th1 - h*v))/(2*h) for v in Bp.T], 1); Db = np.vstack([Db.real, Db.imag])
    print(f"    ранг предельной матрицы L0: {np.linalg.matrix_rank(L0, tol=1e-9*sv[0])} из {d};"
          f" ранг дифференциала бисспектра на Vp: {np.linalg.matrix_rank(Db, tol=1e-8*np.abs(Db).max())} из {Bp.shape[1]}")


def nstar_exact(theta, sg, Z, eps=0.3):
    eta = theta/sg; D = DF_all(eta, Z, ALPHA, 1.0); S = Sigma_all(eta, Z, ALPHA, 1.0)
    G = np.linalg.inv(D.T @ D)
    return sg**2*np.trace(G @ D.T @ S @ D @ G)/(eps**2*(theta @ theta))


def check9(theta, Z, sigmas=(2, 4, 8, 16, 32, 64, 128)):
    ns = np.array([nstar_exact(theta, sg, Z) for sg in sigmas])
    loc = np.diff(np.log(ns))/np.diff(np.log(sigmas))
    print("[9] локальные наклоны n*(sigma): " + " ".join(f"{v:.2f}" for v in loc)
          + f";  n*/sigma^6 -> {ns[-1]/sigmas[-1]**6:.3e}")


def check10(theta, Z, sg=1.0, ns=(10**3, 10**4, 10**5, 10**6), reps=8, starts=12, seed=2026):
    from scipy.optimize import least_squares
    d = len(theta); X, s = sg*Z, ALPHA*sg; rng = np.random.default_rng(seed)
    dG = lambda a, b: min(np.linalg.norm(np.roll(a, g) - b) for g in range(d))
    def stats(n, chunk=100_000):
        acc = np.zeros(len(X)); left = n
        while left > 0:
            m = min(chunk, left); left -= m
            Y = orbit(theta)[rng.integers(0, d, m)] + sg*rng.standard_normal((m, d))
            acc += np.exp(-((Y[:, None, :] - X[None])**2).sum(2)/(2*s**2)).sum(0)
        return acc/n
    def fit(Zn):
        best = None
        for _ in range(starts):
            t0 = rng.standard_normal(d)*np.linalg.norm(theta)/np.sqrt(d)
            r = least_squares(lambda t: F_all(t, X, s, sg) - Zn, t0, jac=lambda t: DF_all(t, X, s, sg),
                              x_scale='jac', ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=2000)
            if best is None or r.cost < best.cost: best = r
        return best.x
    nst = nstar_exact(theta, sg, Z); rows = []
    print(f"[10] оценка по данным (sigma={sg}, d={d}, J={len(Z)}, {reps} повторов, {starts} стартов):")
    for n in ns:
        e = np.array([dG(fit(stats(n)), theta)/np.linalg.norm(theta) for _ in range(reps)])
        rows.append((n, np.sqrt(np.mean(e**2))))
        print(f"     n={n:8d}   отн. RMSE {rows[-1][1]:.4f}   предсказание теоремы 6: {0.3*np.sqrt(nst/n):.4f}")
    print(f"     наклон по n: {np.polyfit(np.log(ns), np.log([r[1] for r in rows]), 1)[0]:.2f} (теория -0.5)")


# ---------------- неасимптотика и общий случай (проверки 11-13) ----------------
def centers_rr(d, rng, J, radius=3.0, lo=0.4, hi=1.3):
    """центры со случайными радиусами (общее положение для леммы 10)"""
    U = rng.standard_normal((J, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    return radius*np.sqrt(d)*rng.uniform(lo, hi, J)[:, None]*U


def dimW(L, p):
    """лемма Бёрнсайда: dim W_p = число орбит Z_L на мультимножествах размера p"""
    from math import gcd, comb
    tot = 0
    for g in range(L):
        o = L//gcd(g, L)
        if p % o == 0:
            tot += comb(L//o + p//o - 1, p//o)
    return tot//L


def invariant_basis(d, p, rng, m=400):
    O = lambda z: orbit(z)
    def Mp(z):
        Oz = O(z)
        if p == 1: return Oz.mean(0)
        if p == 2: return np.einsum('ki,kj->ij', Oz, Oz)/len(Oz)
        return np.einsum('ki,kj,kl->ijl', Oz, Oz, Oz)/len(Oz)
    S = np.stack([Mp(rng.standard_normal(d)).ravel() for _ in range(m)])
    _, sv, Vt = np.linalg.svd(S, full_matrices=False)
    return Vt[:np.sum(sv > 1e-9*sv[0])]


def check11(d, rng):
    B = {p: invariant_basis(d, p, rng) for p in (1, 2, 3)}
    print(f"[11] dim W_1..3: численно {[len(B[p]) for p in (1, 2, 3)]}, Бёрнсайд {[dimW(d, p) for p in (1, 2, 3)]};"
          f"  dim P_3 при L = 8, 16, 32, 64: {[1 + sum(dimW(Lx, p) for p in (1, 2, 3)) for Lx in (8, 16, 32, 64)]}")
    m = 1 + sum(len(B[p]) for p in (1, 2, 3))
    def Pm(Z):
        return np.array([np.concatenate([[1.0], B[1] @ z, B[2] @ np.outer(z, z).ravel(),
                                         B[3] @ np.einsum('i,j,k->ijk', z, z, z).ravel()]) for z in Z])
    for tag, Z in (("одна сфера", centers(d, rng, J=m)), ("случайные радиусы", centers_rr(d, rng, m))):
        M_ = Pm(Z); sv = np.linalg.svd(M_/np.abs(M_).max(0), compute_uv=False)
        print(f"     {m} центров, {tag}: ранг {np.sum(sv > 1e-11*sv[0])} из {m}")


def check12(theta, Z, rng, ts=(0.25, 0.1, 0.05, 0.025), rho=2.0, starts=40, use_best=True, tag="[12]"):
    from scipy.optimize import minimize
    d = len(theta); th1 = theta/np.linalg.norm(theta)
    dG = lambda a, b: min(np.linalg.norm(np.roll(a, g) - b) for g in range(d))
    ratio = lambda w, t: np.linalg.norm(F_all(t*w, Z, ALPHA, 1.0) - F_all(t*th1, Z, ALPHA, 1.0))/(t**3*dG(w, th1))
    def search(t, seeds, extra):
        best = (np.inf, None)
        for w0 in list(seeds) + [rng.standard_normal(d)*rng.uniform(0.2, 1.0) for _ in range(extra)]:
            f = lambda w: np.log(ratio(w, t)) + 1e3*max(np.linalg.norm(w) - rho, 0)**2
            r = minimize(f, w0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
            if ratio(r.x, t) < best[0]: best = (ratio(r.x, t), r.x)
        return best
    # поиск минимума даёт ВЕРХНЮЮ оценку kappa; W_BEST --- лучший минимизатор, найденный при t = 0.25
    # в более длинном поиске (добавлен как стартовая точка, чтобы результат воспроизводился)
    W_BEST = np.array([-0.2885327218, -0.4264739674, -0.2712159690, 0.5924768197,
                       0.2476992989, -0.0245535211, 0.1770677099, -0.4651119408])
    W, out = ([reflect(th1), W_BEST] if use_best else [reflect(th1)]), []
    for i, t in enumerate(ts):
        v, w = search(t, W, starts if i == 0 else 15); W = [w] + W; out.append(v)
    print(f"{tag} J = {len(Z)}: kappa(t) при t = " + ", ".join(f"{t}" for t in ts) + ": " + ", ".join(f"{v:.3e}" for v in out))


def check13(Z, sigmas=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0), dps=80, eps=0.3):
    mp.mp.dps = dps
    d = Z.shape[1]; theta = np.cos(2*np.pi*np.arange(d)/d)
    s = mp.mpf(ALPHA); t2 = 1 + s**2; A1 = (1 + 1/s**2)**(-mp.mpf(d)/2)
    Zm = [[mp.mpf(float(v)) for v in z] for z in Z]; J = len(Zm)
    def nst(sg):
        eta = [mp.mpf(float(v))/mp.mpf(sg) for v in theta]
        O = [eta[-g:] + eta[:-g] if g else eta[:] for g in range(d)]
        def Fv(x, ss):
            tt = 1 + ss**2
            return (1 + 1/ss**2)**(-mp.mpf(d)/2)*mp.fsum(
                mp.e**(-mp.fsum((m_[i] - x[i])**2 for i in range(d))/(2*tt)) for m_ in O)/d
        Dm = mp.matrix(J, d)
        for j, x in enumerate(Zm):
            for k in range(d):
                e = mp.e**(-mp.fsum((O[k][i] - x[i])**2 for i in range(d))/(2*t2)); gx = x[k:] + x[:k]
                for i in range(d):
                    Dm[j, i] += A1/(d*t2)*e*(gx[i] - eta[i])
        Fs = [Fv(x, s) for x in Zm]; Sm = mp.matrix(J, J)
        for i in range(J):
            for j in range(i, J):
                mid = [(Zm[i][q] + Zm[j][q])/2 for q in range(d)]
                v = mp.e**(-mp.fsum((Zm[i][q] - Zm[j][q])**2 for q in range(d))/(4*s**2))*Fv(mid, s/mp.sqrt(2)) - Fs[i]*Fs[j]
                Sm[i, j] = v; Sm[j, i] = v
        G = (Dm.T*Dm)**-1; C = G*Dm.T*Sm*Dm*G
        return mp.mpf(sg)**2*mp.fsum(C[i, i] for i in range(d))/(mp.mpf(eps)**2*mp.fsum(mp.mpf(float(v))**2 for v in theta))
    ns = [nst(sg) for sg in sigmas]
    sl = [float(mp.log(ns[i + 1]/ns[i])/mp.log(sigmas[i + 1]/sigmas[i])) for i in range(len(ns) - 1)]
    print("[13] cos(2 pi x/8), d* = 8: локальные наклоны n*(sigma) " + " ".join(f"{v:.2f}" for v in sl) + "  (теория 2 d* = 16)")


# ---------------- эффективность (проверка 15) ----------------
def fisher_mc(theta, sg, N, seed, chunk=500_000):
    """I(theta) = E[S S^T], S = sum_k w_k G_k^T (y - G_k theta)/sigma^2 --- точный score смеси"""
    rng = np.random.default_rng(seed); O = orbit(theta); d = len(theta); acc = np.zeros((d, d)); left = N
    while left > 0:
        m = min(chunk, left); left -= m
        Y = O[rng.integers(0, d, m)] + sg*rng.standard_normal((m, d))
        lg = Y @ O.T/sg**2; lg -= lg.max(1, keepdims=True); w = np.exp(lg); w /= w.sum(1, keepdims=True)
        GtY = np.stack([np.roll(Y, -k, axis=1) for k in range(d)], 1)
        S = (np.einsum('mk,mkd->md', w, GtY) - theta)/sg**2
        acc += S.T @ S
    return acc/N


def nstar_opt(theta, sg, Z, a=None, eps=0.3):
    """n* для оптимального веса Sigma^-1: tr (D^T Sigma^-1 D)^-1"""
    a = ALPHA if a is None else a; eta = theta/sg
    D = DF_all(eta, Z, a, 1.0); w, V = np.linalg.eigh(Sigma_all(eta, Z, a, 1.0))
    return sg**2*np.trace(np.linalg.inv(D.T @ ((V/w) @ V.T) @ D))/(eps**2*(theta @ theta))


def poly_gmm(theta, sg, N, seed, chunk=500_000, h=1e-6, eps=0.3):
    """оптимально взвешенная GMM на среднем, спектре мощности и бисспектре (ковариация по Монте-Карло)"""
    d = len(theta); pr = [(k, l) for k in range(1, d) for l in range(k, d) if k + l < d]
    def feat(Y):
        F = np.fft.fft(Y, axis=1); cols = [Y.mean(1)] + [np.abs(F[:, k])**2 for k in range(1, d//2 + 1)]
        for k, l in pr:
            b = F[:, k]*F[:, l]*np.conj(F[:, k + l]); cols += [b.real, b.imag]
        return np.stack(cols, 1)
    def pop(t):
        T = np.fft.fft(t); v = [t.mean()] + [abs(T[k])**2 for k in range(1, d//2 + 1)]
        for k, l in pr:
            b = T[k]*T[l]*np.conj(T[k + l]); v += [b.real, b.imag]
        return np.array(v)
    rng = np.random.default_rng(seed); O = orbit(theta); acc = s1 = None; left = N
    while left > 0:
        m = min(chunk, left); left -= m
        G = feat(O[rng.integers(0, d, m)] + sg*rng.standard_normal((m, d)))
        acc = G.T @ G if acc is None else acc + G.T @ G; s1 = G.sum(0) if s1 is None else s1 + G.sum(0)
    S = acc/N - np.outer(s1/N, s1/N)
    Jm = np.stack([(pop(theta + h*e) - pop(theta - h*e))/(2*h) for e in np.eye(d)], 1)
    return np.trace(np.linalg.inv(Jm.T @ np.linalg.solve(S, Jm)))/(eps**2*(theta @ theta)), Jm.shape[0]


def check15(theta, sg=16.0):
    d = len(theta)
    Z = np.vstack([centers_rr(d, np.random.default_rng(2027), 60), centers_rr(d, np.random.default_rng(2028), 180),
                   centers_rr(d, np.random.default_rng(2029), 720)])            # вложенные наборы
    ncr = np.trace(np.linalg.inv(fisher_mc(theta, sg, 20_000_000, seed=int(sg))))/(0.3**2*(theta @ theta))
    print(f"[15] sigma = {sg}: граница Крамера-Рао n*_CR/sigma^6 = {ncr/sg**6:.2f}")
    print("     оптимальный вес, n*_opt/n*_CR: " + "  ".join(
        f"J={J}: {nstar_opt(theta, sg, Z[:J])/ncr:.2f}" for J in (18, 30, 60, 120, 240, 480, 960)))
    npol, nf = poly_exact(theta, sg)
    print(f"     полиномиальная GMM (полный базис, {nf} признак, точная ковариация): n*/n*_CR = {npol/ncr:.3f}")


# ---------------- строгое преимущество (проверки 16-18) ----------------
import itertools
from numpy.polynomial.hermite_e import hermegauss


def canon_multisets(d, deg):
    """мультимножества частот размера deg с суммой 0 mod d, по одному из пары (k) ~ (-k)"""
    out, seen = [], set()
    for ks in itertools.combinations_with_replacement(range(d), deg):
        if sum(ks) % d: continue
        a = tuple(sorted(ks)); c = tuple(sorted((-k) % d for k in ks)); key = min(a, c)
        if key not in seen:
            seen.add(key); out.append((key, a == c))
    return out


def inv_feat(Y):
    """полный неизбыточный базис инвариантов степени 1..3 (Re/Im мономов Фурье); для d = 8 это 21 признак"""
    d = Y.shape[1]; F = np.fft.fft(Y, axis=1); cols = []
    for q in (1, 2, 3):
        for ks, sc in canon_multisets(d, q):
            pr = np.prod([F[:, k] for k in ks], axis=0); cols.append(pr.real)
            if not sc: cols.append(pr.imag)
    return np.stack(cols, 1)


def inv_mean(theta, sg):
    """точное E[inv_feat]: поправки на шум только за пары частот (k, -k)"""
    d = len(theta); T = np.fft.fft(theta); nv = sg**2*d; out = []
    for q in (1, 2, 3):
        for ks, sc in canon_multisets(d, q):
            val = np.prod([T[k] for k in ks])
            if q == 2 and (ks[0] + ks[1]) % d == 0: val = val + nv
            if q == 3:
                a, b, c = ks
                for i, j, k in ((a, b, c), (a, c, b), (b, c, a)):
                    if (i + j) % d == 0: val = val + nv*T[k]
            out.append(val.real)
            if not sc: out.append(val.imag)
    return np.array(out)


_GH = {}
def gh_moments(theta, sg, feat=inv_feat):
    """точные среднее и ковариация признаков степени <= 3: тензорная квадратура Гаусса-Эрмита,
    4 узла на координату (точна для степени <= 7 по каждой переменной; произведения имеют степень <= 6)"""
    d = len(theta)
    if d not in _GH:
        x, w = hermegauss(4); w = w/np.sqrt(2*np.pi)
        _GH[d] = (np.stack(np.meshgrid(*[x]*d, indexing='ij'), -1).reshape(-1, d),
                  np.prod(np.stack(np.meshgrid(*[w]*d, indexing='ij'), -1).reshape(-1, d), 1))
    G, W = _GH[d]; O = orbit(theta); m1 = 0; m2 = 0
    for k in range(d):
        Fk = feat(O[k] + sg*G); m1 = m1 + (W @ Fk)/d; m2 = m2 + (Fk.T*W) @ Fk/d
    return m1, m2 - np.outer(m1, m1)


def poly_exact(theta, sg, eps=0.3, h=1e-2):
    """n* эффективной GMM на полном базисе степени <= 3, без Монте-Карло;
    пятиточечная производная точна для многочленов степени <= 4, то есть здесь точна"""
    d = len(theta); _, S = gh_moments(theta, sg); f = lambda t: inv_mean(t, sg)
    Jm = np.stack([(-f(theta + 2*h*e) + 8*f(theta + h*e) - 8*f(theta - h*e) + f(theta - 2*h*e))/(12*h)
                   for e in np.eye(d)], 1)
    w, V = np.linalg.eigh(S); keep = w > 1e-12*w.max()
    info = Jm.T @ ((V[:, keep]/w[keep]) @ V[:, keep].T) @ Jm
    return np.trace(np.linalg.inv(info))/(eps**2*(theta @ theta)), int(keep.sum())


def centers_pilot(theta, sg, J, rng):
    """центры = точки независимой пилотной выборки, в единицах sigma"""
    d = len(theta)
    return (orbit(theta)[rng.integers(0, d, J)] + sg*rng.standard_normal((J, d)))/sg


def theta_eta(theta_ref, eta):
    d = len(theta_ref); v = np.random.default_rng(404).standard_normal(d)
    v *= np.linalg.norm(theta_ref)/np.linalg.norm(v)
    return 1.4*np.cos(2*np.pi*np.arange(d)/d + 0.4) + eta*v


def smooth_signal(theta_ref, b, seed=8):
    d = len(theta_ref); rng = np.random.default_rng(seed); T = np.zeros(d, complex)
    for k in range(1, d//2 + 1):
        ph = rng.uniform(0, 2*np.pi) if k < d//2 else 0.0
        T[k] = np.exp(-k**2/(2*b**2))*np.exp(1j*ph); T[-k] = np.conj(T[k])
    T[d//2] = T[d//2].real; v = np.real(np.fft.ifft(T))
    return v*np.linalg.norm(theta_ref)/np.linalg.norm(v)


def ratios(theta, sg, seed_cr, J=960):
    ncr = np.trace(np.linalg.inv(fisher_mc(theta, sg, 10_000_000, seed=seed_cr)))/(0.3**2*(theta @ theta))
    Zp = centers_pilot(theta, sg, J, np.random.default_rng(31))
    return poly_exact(theta, sg)[0]/ncr, nstar_opt(theta, sg, Zp, a=1.0)/ncr, ncr


def check16(theta_ref, etas=(0.1, 0.01, 0.001), sg=1.0):
    rows = []
    for eta in etas:
        r3, rl, ncr = ratios(theta_eta(theta_ref, eta), sg, seed_cr=5); rows.append((eta, r3, rl))
        print(f"[16] eta={eta:6.3f}: n*_CR={ncr:7.2f}   n*_3/CR={r3:9.3g}   n*_loc/CR={rl:6.3f}")
    e = np.array([r[0] for r in rows]); p = np.array([r[1] for r in rows])
    print(f"     наклон n*_3 по eta: {np.polyfit(np.log(e), np.log(p), 1)[0]:.2f} (теория <= -4)")


def check17(theta_ref, bs=(2.0, 1.0, 0.7), sg=1.0):
    for b in bs:
        r3, rl, _ = ratios(smooth_signal(theta_ref, b), sg, seed_cr=77)
        print(f"[17] ширина спектра b={b:3.1f}: n*_3/CR={r3:9.3g}   n*_loc/CR={rl:6.3f}")


def check18(theta_ref, eta=0.0, sg=1.0, ns=(10_000, 100_000), reps=10, J=240, a=1.0, seed=2026):
    from scipy.optimize import least_squares
    th = theta_eta(theta_ref, eta); d = len(th); rng = np.random.default_rng(seed)
    Zp = centers_pilot(th, sg, J, np.random.default_rng(31)); X, s = sg*Zp, a*sg
    def whit(S):
        w, V = np.linalg.eigh(S); k = w > 1e-12*w.max(); return (V[:, k]/np.sqrt(w[k])).T
    Ll = whit(Sigma_all(th, X, s, sg)); Lp = whit(gh_moments(th, sg)[1])
    O = orbit(th); nrm = np.linalg.norm(th)
    dG = lambda u, v: min(np.linalg.norm(np.roll(u, g) - v) for g in range(d))
    def fit(res, jac=None, starts=20):
        best = None
        for _ in range(starts):
            r = least_squares(res, rng.standard_normal(d)*nrm/np.sqrt(d), jac=jac if jac else '2-point',
                              method='lm', xtol=1e-14, ftol=1e-14, max_nfev=4000)
            if best is None or r.cost < best.cost: best = r
        return best.x
    for n in ns:
        ep, el = [], []
        for _ in range(reps):
            ap = 0; al = 0; left = n
            while left > 0:
                m = min(50_000, left); left -= m
                Y = O[rng.integers(0, d, m)] + sg*rng.standard_normal((m, d))
                ap = ap + inv_feat(Y).sum(0); al = al + np.exp(-((Y[:, None, :] - X[None])**2).sum(2)/(2*s**2)).sum(0)
            mp_, ml = ap/n, al/n
            ep.append(dG(fit(lambda t: Lp @ (inv_mean(t, sg) - mp_)), th)/nrm)
            el.append(dG(fit(lambda t: Ll @ (F_all(t, X, s, sg) - ml), lambda t: Ll @ DF_all(t, X, s, sg)), th)/nrm)
        print(f"[18] eta={eta}, n={n:7d}: RMSE степень <= 3: {np.sqrt(np.mean(np.square(ep))):.3f}"
              f"   локализованная: {np.sqrt(np.mean(np.square(el))):.3f}")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    th = rng.standard_normal(L)
    check1(th, rng)
    check2(th, rng)
    u = rng.standard_normal(L); u /= np.linalg.norm(u)
    e1, t1 = check3(th, u); e2, t2 = check3(reflect(th), u)
    print(f"[3] {L + 1} центров: ошибка восстановления {mp.nstr(e1, 2)} (сигнал), {mp.nstr(e2, 2)} (отражение);"
          f" мультимножества различаются на {mp.nstr(max(abs(a - b) for a, b in zip(t1, t2)), 4)}")
    check4(th, rng)
    check5(th, rng)
    check6()
    rng2 = np.random.default_rng(SEED)
    th2 = rng2.standard_normal(L); Zc = centers(L, rng2)
    check7(th2, Zc)
    check8(th2, Zc)
    check9(th2, Zc)
    if RUN_ESTIMATOR:
        check10(th2, Zc)
    check11(L, np.random.default_rng(3))
    Zr = centers_rr(L, np.random.default_rng(11), 30)     # 30 центров со случайными радиусами
    if RUN_KAPPA:
        check12(th2, Zr, np.random.default_rng(12))
    check13(Zr)
    if RUN_KAPPA:
        for J in (9, 17):
            check12(th2, centers_rr(L, np.random.default_rng(100 + J), J), np.random.default_rng(12),
                    use_best=False, tag="[14]")
    if RUN_EFFICIENCY:
        check15(th2)
    if RUN_STRICT:
        check16(th2)
        check17(th2)
    if RUN_DEMO:
        check18(th2)
