# -*- coding: utf-8 -*-
# EN: Localized linear test functions in orbit recovery: seven checks (cf. spokoiny_localized_note.tex).
"""
Локализованные линейные тест-функции в задаче восстановления орбиты.

Постановка (тема 1.12):  Y_i = G_i theta + sigma xi_i,  G_i ~ Uniform(G),  xi_i ~ N(0, I_d),
                         G = Z_L (циклические сдвиги) — известная подгруппа O(d), d = L.
Соответствие с GMM:      это изотропная смесь из M = |G| компонент с центрами m_k = G_k theta,
                         равными весами 1/M и общей известной дисперсией sigma^2.
Тест-функции (GMM, §1.2): omega_j(x) = (x - x_j) K((x - x_j)/s_j),  K(x) = exp(-||x||^2/2).
Лемма 1.1:               psi = E K((Y-x)/s),  Psi = E (Y-x) K((Y-x)/s)  — в замкнутом виде.

Что проверяется:
  1) лемма 1.1 в этой постановке — против симуляции;
  2) глобальные линейные тест-функции: ранг якобиана = dim V^G = 1, штраф не добавляет информации;
  3) локализованные тест-функции разделяют пару «сигнал / отражение», глобальные линейные — нет;
  4) точное разложение psi по инвариантам степени p; первый разделяющий член — p = 3;
  5) правила размещения окна: n* ~ sigma^6 только если центр И ширина растут вместе с sigma;
  6) оптимум (радиус центра, ширина окна), самоподобный по sigma;
  7) сэндвич-формула GMoM: локализованные против спектра+бисспектра — тот же наклон, константа хуже.

Запуск:      python spokoiny_localized_checks.py
Зависимости: numpy, scipy.
"""
import numpy as np
from math import factorial
from scipy.optimize import minimize

from orbitrec.group import dist_orbit as orbit_distance
from orbitrec.group import orbit, reflect, sample

# ============================== ЧТО МЕНЯТЬ ==============================
L        = 16          # длина сигнала = размер группы Z_L = размерность d
SEED     = 7           # зерно: другой случайный сигнал (выводы не меняются, числа меняются)
SIGMAS   = (1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.2, 16.0)   # сетка шума для проверки 5
EPS      = 0.3         # требуемая относительная точность (входит в n*)
C_STAR   = 2.98        # радиус центра в единицах sigma*sqrt(d)   (оптимум из проверки 6)
ALPHA    = 2.36        # ширина окна в единицах sigma             (оптимум из проверки 6)
L_SAND   = 8           # размерность для проверки 7 (полная процедура считается в d = L_SAND)
QUICK    = True        # True: быстрый прогон (~1 мин). False: больше выборок в Монте-Карло
# ========================================================================

N_MC   = 400_000 if QUICK else 4_000_000     # объём выборки для сверок и ковариаций
CHUNK  = 100_000


# ------------------------------------------------------------ группа и орбита


def signal(d, seed):
    t = np.random.default_rng(seed).standard_normal(d)
    return t/np.linalg.norm(t)


# ------------------------------------------------- лемма 1.1 и её следствия
def psi_mix(x, s, theta, sigma):
    """E K((Y-x)/s) = среднее по орбите от (1+sg^2/s^2)^{-d/2} exp(-||m-x||^2/(2(sg^2+s^2)))."""
    d = len(theta); O = orbit(theta); D = O - x
    return np.mean((1 + sigma**2/s**2)**(-d/2)*np.exp(-np.sum(D*D, 1)/(2*(sigma**2 + s**2))))


def Psi_mix(x, s, theta, sigma):
    """E (Y-x) K((Y-x)/s): вектор в R^d, формула (1.4) усреднённая по орбите."""
    d = len(theta); O = orbit(theta); D = O - x
    e = (1 + sigma**2/s**2)**(-d/2)*np.exp(-np.sum(D*D, 1)/(2*(sigma**2 + s**2)))
    return (e[:, None]*D/(sigma**2/s**2 + 1)).mean(0)


def var_kernel(x, s, theta, sigma):
    """Var K((Y-x)/s) точно: K^2(u/s) = K(u/(s/sqrt2)), поэтому E K^2 = psi(x, s/sqrt2)."""
    return psi_mix(x, s/np.sqrt(2), theta, sigma) - psi_mix(x, s, theta, sigma)**2


def inv_p(theta, x, p):
    """<M_p(theta), x^{otimes p}> = (1/M) sum_k <G_k theta, x>^p — инвариант степени p."""
    return np.mean((orbit(theta) @ x)**p)


def psi_series(x, s, theta, sigma, pmax):
    """Разложение psi в ряд по инвариантам: prefactor * sum_p <M_p, x^p>/(p! tau^{2p})."""
    d = len(theta); tau2 = sigma**2 + s**2
    pref = (1 + sigma**2/s**2)**(-d/2)*np.exp(-(theta @ theta + x @ x)/(2*tau2))
    return pref*sum(inv_p(theta, x, p)/(factorial(p)*tau2**p) for p in range(pmax + 1))


def nstar(x, s, sigma, a, b=None):
    """n, при котором |psi(a)-psi(b)| равно одной ст. ошибке разности двух средних."""
    b = reflect(a) if b is None else b
    D = psi_mix(x, s, a, sigma) - psi_mix(x, s, b, sigma)
    V = 0.5*(var_kernel(x, s, a, sigma) + var_kernel(x, s, b, sigma))
    return abs(D), 2*V/D**2


# --------------------------------------------------------------- наблюдения


def phi_full(theta, X, s, sigma):
    """Популяционный вектор (psi_j, Psi_j) по всем центрам: длина J*(1+d)."""
    O = orbit(theta); d = len(theta); tau2 = sigma**2 + s**2
    D = O[None, :, :] - X[:, None, :]
    e = (1 + sigma**2/s**2)**(-d/2)*np.exp(-np.sum(D*D, 2)/(2*tau2))
    Psi = np.einsum('jm,jmd->jd', e/(1 + sigma**2/s**2), D)/O.shape[0]
    return np.concatenate([e.mean(1), Psi.ravel()])


def sample_stats(theta, sigma, n, X, s, rng):
    """Эмпирические (C_j, Z_j) из (1.7) и их выборочная ковариация."""
    d = len(theta); J = len(X); K = J*(1 + d)
    acc, acc2, left = np.zeros(K), np.zeros((K, K)), n
    while left > 0:
        m = min(CHUNK, left); left -= m
        Y = sample(theta, sigma, m, rng)
        D = Y[:, None, :] - X[None, :, :]
        w = np.exp(-np.sum(D*D, 2)/(2*s**2))
        F = np.concatenate([w, (D*w[:, :, None]).reshape(m, -1)], 1)
        acc += F.sum(0); acc2 += F.T @ F
    mean = acc/n
    return mean, acc2/n - np.outer(mean, mean)


# ------------------------------------------------------------- проверки 1-7
def check1(theta, sigma=1.0):
    print(f"\n[1] лемма 1.1 против симуляции (d={len(theta)}, sigma={sigma}, n={N_MC:,})")
    rng = np.random.default_rng(1)
    for s, x in [(1.0, np.zeros(len(theta))), (1.5, theta), (2.0, 0.5*np.roll(theta, 3))]:
        Y = None; acc = np.zeros(len(theta)); acc2 = np.zeros(len(theta)); c = 0.0; left = N_MC
        while left > 0:
            m = min(CHUNK, left); left -= m
            Y = sample(theta, sigma, m, rng); D = Y - x
            w = np.exp(-np.sum(D*D, 1)/(2*s**2)); V = D*w[:, None]
            acc += V.sum(0); acc2 += (V*V).sum(0); c += w.sum()
        se = np.sqrt(np.maximum(acc2/N_MC - (acc/N_MC)**2, 0)/N_MC)
        z = np.abs(acc/N_MC - Psi_mix(x, s, theta, sigma))/np.where(se > 0, se, 1)
        print(f"    s={s:4.1f}  psi: аналитика {psi_mix(x, s, theta, sigma):.5e}  выборка {c/N_MC:.5e}"
              f"   Psi: медиана расхождения {np.median(z):.2f} ст.ош.")


def check2(theta, delta=0.35, lam=0.1, seed=2):
    """Глобальные линейные тест-функции и штраф pen(theta) из темы 1.12."""
    d = len(theta); rng = np.random.default_rng(seed)
    P = np.ones((d, d))/d                                   # проектор на инварианты
    th0 = theta + delta*rng.standard_normal(d)
    pen = sum(np.linalg.norm(np.roll(theta, g) - np.roll(th0, g))**2 for g in range(d))
    W = rng.standard_normal((40, d))/np.sqrt(d)
    A = 0.5*P.T @ W.T @ W @ P + lam*d*np.eye(d)
    print(f"\n[2] глобальные линейные тест-функции")
    print(f"    pen(theta) = {pen:.6f}  против  M*||theta-theta0||^2 = {d*np.linalg.norm(theta-th0)**2:.6f}"
          f"   -> штраф чисто локализующий")
    print(f"    ранг якобиана d phi/d theta = {np.linalg.matrix_rank(W @ P, tol=1e-10)}"
          f"   (dim V^G = {np.linalg.matrix_rank(P, tol=1e-10)})")
    ev = np.linalg.eigvalsh(A)
    print(f"    спектр гессиана: max {ev[-1]:.3f}, остальные {ev[0]:.3f}  (lambda*M = {lam*d:.3f})")
    for n in (10**3, 10**5, 10**7):
        Z = W @ sample(theta, 1.0, n, rng).mean(0)
        th_hat = np.linalg.solve(A, 0.5*P.T @ W.T @ Z + lam*d*th0)
        print(f"    n={n:10,}  ||(I-P)(theta_hat-theta0)|| = {np.linalg.norm((np.eye(d)-P)@(th_hat-th0)):.2e}"
              f"   d_G(theta_hat,theta*) = {orbit_distance(th_hat, theta):.4f}"
              f"   (старт {orbit_distance(th0, theta):.4f})")


def check3(theta, sigma=1.0, s=1.5, J=40, seed=3):
    rng = np.random.default_rng(seed); d = len(theta); thr = reflect(theta)
    cs = [rng.standard_normal(d)/np.sqrt(d) for _ in range(J)]
    f = lambda t: np.concatenate([[psi_mix(x, s, t, sigma) for x in cs]] + [Psi_mix(x, s, t, sigma) for x in cs])
    a, b, c = f(theta), f(thr), f(np.roll(theta, 5))
    P = np.ones((d, d))/d; W = rng.standard_normal((J, d))/np.sqrt(d)
    print(f"\n[3] разделение пары «сигнал / отражение» (J={J}, s={s}, sigma={sigma})")
    print(f"    локализованные:      ||phi(th)-phi(refl)|| = {np.linalg.norm(a-b):.3e}"
          f"   (инвариантность: ||phi(th)-phi(R5 th)|| = {np.linalg.norm(a-c):.1e})")
    print(f"    глобальные линейные: ||phi(th)-phi(refl)|| = {np.linalg.norm(W@P@theta - W@P@thr):.3e}")
    print(f"    d_G(th, refl) = {orbit_distance(theta, thr):.4f},"
          f" спектры совпадают: {np.allclose(abs(np.fft.fft(theta)), abs(np.fft.fft(thr)))}")


def check4(theta, sigma=1.0, s=1.5, seed=4):
    rng = np.random.default_rng(seed); d = len(theta)
    x = 1.3*np.roll(theta, 2) + 0.4*rng.standard_normal(d); thr = reflect(theta)
    print(f"\n[4] разложение psi по инвариантам (x произвольный, s={s}, sigma={sigma})")
    print(f"    замкнутая форма {psi_mix(x, s, theta, sigma):.10e}")
    for pmax in (2, 4, 6, 10):
        print(f"       ряд до p={pmax:2d}: {psi_series(x, s, theta, sigma, pmax):.10e}")
    print("    |<Delta M_p, x^p>| для пары «сигнал / отражение»:")
    for p in range(5):
        print(f"       p={p}: {abs(inv_p(theta, x, p) - inv_p(thr, x, p)):.3e}")


def check5(theta, sigmas=SIGMAS):
    d = len(theta); u = theta/np.linalg.norm(theta)
    rng = np.random.default_rng(5); x_fix = 1.3*np.roll(theta, 2) + 0.4*rng.standard_normal(d)
    rules = {"A: x и s фиксированы":            lambda sg: (x_fix, 1.5),
             "B: только s ~ sigma":             lambda sg: (x_fix, sg),
             "C: x ~ sigma, s ~ sigma":         lambda sg: (sg*u, sg),
             "D: x ~ sigma*sqrt(d), s ~ sigma": lambda sg: (C_STAR*sg*np.sqrt(d)*u, ALPHA*sg)}
    print(f"\n[5] правила размещения окна: наклон n*(sigma) по последним 5 точкам")
    sg = np.array(sigmas); out = {}
    for name, rule in rules.items():
        N = np.array([nstar(*rule(s), s, theta)[1] for s in sg]); out[name] = N
        print(f"    {name:34s} наклон {np.polyfit(np.log(sg[-5:]), np.log(N[-5:]), 1)[0]:6.2f}"
              f"   n* при sigma=4: {N[list(sg).index(4.0)]:.3e}")
    T = np.fft.fft(theta); Tr = np.fft.fft(reflect(theta)); bestn = None
    for k in range(1, d//2+1):
        for l in range(k, d//2+1):
            if k+l >= d: continue
            dB = abs(T[k]*T[l]*np.conj(T[(k+l) % d]) - Tr[k]*Tr[l]*np.conj(Tr[(k+l) % d]))
            if dB > 1e-12:
                n4 = 2*(4.0**2*d)**3/dB**2
                if bestn is None or n4 < bestn[0]: bestn = (n4, k, l, dB)
    print(f"    для сравнения: лучшая ячейка бисспектра (k,l)=({bestn[1]},{bestn[2]}),"
          f" n* при sigma=4: {bestn[0]:.3e}")
    return out, bestn


def check6(theta, sigmas=(4.0, 16.0)):
    d = len(theta); u = theta/np.linalg.norm(theta)
    print(f"\n[6] оптимальное окно: x = c*sigma*sqrt(d)*u,  s = alpha*sigma")
    for sg in sigmas:
        f = lambda lp: np.log(nstar(np.exp(lp[0])*sg*np.sqrt(d)*u, np.exp(lp[1])*sg, sg, theta)[1])
        r = minimize(f, np.log([1.5, 1.5]), method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6))
        print(f"    sigma={sg:5.1f}:  c* = {np.exp(r.x[0]):.3f}   alpha* = {np.exp(r.x[1]):.3f}"
              f"   n* = {np.exp(r.fun):.4e}")


def tilt(theta, angle_deg, rng):
    """Единичный вектор, отклонённый от theta на заданный угол в случайном направлении."""
    w = rng.standard_normal(len(theta)); w -= (w @ theta)*theta/(theta @ theta)
    w /= np.linalg.norm(w); a = np.deg2rad(angle_deg)
    u = np.cos(a)*theta/np.linalg.norm(theta) + np.sin(a)*w
    return u/np.linalg.norm(u)


def check7(d=L_SAND, seed=11, sigmas=(1.0, 1.4, 2.0, 2.8, 4.0), eps=EPS, misalign_deg=0.0):
    """Сэндвич-формула для GMoM: Cov = (J'J)^-1 J' Sigma J (J'J)^-1 / n.

    misalign_deg — промах направления центров относительно истинного сигнала.
    При 0 это оракульное размещение (верхняя граница качества локализованной схемы).
    """
    rng = np.random.default_rng(seed + 1000)
    th = signal(d, seed)
    th0 = tilt(th, misalign_deg, rng)
    pairs = [(k, l) for k in range(1, d) for l in range(k, d) if k+l < d]

    def phi_poly(t):
        T = np.fft.fft(t); v = [abs(T[k])**2 for k in range(d//2+1)]
        for k, l in pairs:
            b = T[k]*T[l]*np.conj(T[(k+l) % d]); v += [b.real, b.imag]
        return np.array(v)

    def stats_poly(sigma, n, rg):
        K = d//2+1 + 2*len(pairs); acc, acc2, left = np.zeros(K), np.zeros((K, K)), n
        while left > 0:
            m = min(CHUNK, left); left -= m
            F = np.fft.fft(sample(th, sigma, m, rg), axis=1)
            cols = [np.abs(F[:, k])**2 - sigma**2*d for k in range(d//2+1)]
            for k, l in pairs:
                b = F[:, k]*F[:, l]*np.conj(F[:, (k+l) % d]); cols += [b.real, b.imag]
            A = np.stack(cols, 1); acc += A.sum(0); acc2 += A.T @ A
        mean = acc/n
        return mean, acc2/n - np.outer(mean, mean)

    def sandwich(Jm, S):
        G = np.linalg.pinv(Jm.T @ Jm)
        return np.trace(G @ Jm.T @ S @ Jm @ G)

    def jac(f, t, h=1e-6):
        return np.stack([(f(t + np.eye(len(t))[i]*h) - f(t - np.eye(len(t))[i]*h))/(2*h)
                         for i in range(len(t))], 1)

    print(f"\n[7] полная процедура, сэндвич-формула (d={d}, цель eps={eps},"
          f" промах направления центров {misalign_deg:.0f} градусов)")
    print("     sigma    n* локализованные    n* спектр+бисспектр    отношение   cond(J)")
    nl_all, np_all = [], []
    for sg in sigmas:
        u = th0/np.linalg.norm(th0)
        X = C_STAR*sg*np.sqrt(d)*orbit(u); s = ALPHA*sg
        _, S = sample_stats(th, sg, N_MC, X, s, np.random.default_rng(int(sg*7)))
        Jm = jac(lambda t: phi_full(t, X, s, sg), th)
        nl = sandwich(Jm, S)/eps**2
        _, Sp = stats_poly(sg, N_MC, np.random.default_rng(int(sg*13)))
        npo = sandwich(jac(phi_poly, th), Sp)/eps**2
        sv = np.linalg.svd(Jm, compute_uv=False)
        nl_all.append(nl); np_all.append(npo)
        print(f"    {sg:6.1f}   {nl:16.4e}   {npo:20.4e}   {nl/npo:9.1f}   {sv[0]/sv[-1]:8.0f}")
    lg = np.log(sigmas[-4:])
    print(f"    наклоны: локализованные {np.polyfit(lg, np.log(nl_all[-4:]), 1)[0]:.2f},"
          f"  полиномиальные {np.polyfit(lg, np.log(np_all[-4:]), 1)[0]:.2f}   (предсказание 6)")


def check8(d=L_SAND, seed=11, sigma=2.0, eps=EPS, angles=(0, 10, 20, 30, 45, 90), reps=5, h=1e-6):
    """Насколько точно нужно знать, куда ставить центры: n* против промаха направления."""
    th = signal(d, seed); rng = np.random.default_rng(2024)
    pairs = [(k, l) for k in range(1, d) for l in range(k, d) if k+l < d]

    def n_loc(u, sd):
        X = C_STAR*sigma*np.sqrt(d)*orbit(u); s = ALPHA*sigma
        _, S = sample_stats(th, sigma, N_MC, X, s, np.random.default_rng(sd))
        Jm = np.stack([(phi_full(th + np.eye(d)[i]*h, X, s, sigma)
                        - phi_full(th - np.eye(d)[i]*h, X, s, sigma))/(2*h) for i in range(d)], 1)
        G = np.linalg.pinv(Jm.T @ Jm)
        return np.trace(G @ Jm.T @ S @ Jm @ G)/eps**2

    print(f"\n[8] чувствительность к размещению центров (d={d}, sigma={sigma}, медиана по {reps} возмущениям)")
    print("     промах      n* (медиана)      разброс min-max")
    for ang in angles:
        v = [n_loc(tilt(th, ang, rng), 1000 + 10*ang + i) for i in range(reps)]
        print(f"     {ang:4d}°     {np.median(v):12.4e}      {min(v):.2e} - {max(v):.2e}")


# ------------------------------- механизм: бисспектр окна (проверки 9-11)
def triples(d):
    return [(m, n, pp) for m in range(d) for n in range(d) for pp in range(d) if (m + n + pp) % d == 0]


def imbisp(v, tr=None):
    """вектор Im(v_m v_n v_p) по тройкам m+n+p=0 (mod d) — мнимая часть бисспектра."""
    V = np.fft.fft(v); tr = tr or triples(len(v))
    return np.array([np.imag(V[m]*V[n]*V[pp]) for m, n, pp in tr])


def check9(theta, sigma=4.0):
    """Тождество: Delta<M_3, x^3> = (2/d^3) sum_{m+n+p=0} Im(bisp theta) Im(bisp x)."""
    d = len(theta); tr = triples(d); thr = reflect(theta); rng = np.random.default_rng(9)
    b = imbisp(theta, tr)
    print(f"\n[9] локализованная статистика читает бисспектр окна (d={d})")
    for tag, x in [("x ~ сигнал", 1.3*np.roll(theta, 2) + 0.4*rng.standard_normal(d)),
                   ("x случайный", rng.standard_normal(d))]:
        direct = inv_p(theta, x, 3) - inv_p(thr, x, 3)
        viabisp = 2/d**3*(imbisp(x, tr) @ b)
        print(f"    {tag:12s} прямо {direct:14.7e}   через бисспектры {viabisp:14.7e}"
              f"   разность {abs(direct-viabisp):.1e}")
    u = theta/np.linalg.norm(theta)
    print("    сверка полной разности с ведущим членом:")
    for sg in (2.0, 4.0, 8.0, 16.0):
        s = ALPHA*sg; x = C_STAR*sg*np.sqrt(d)*u; t2 = sg**2 + s**2
        pref = (1 + sg**2/s**2)**(-d/2)*np.exp(-(theta @ theta + x @ x)/(2*t2))
        pred = pref*2/d**3*(imbisp(x, tr) @ b)/(6*t2**3)
        ex = psi_mix(x, s, theta, sg) - psi_mix(x, s, thr, sg)
        print(f"      sigma={sg:5.1f}  точно {ex:12.4e}  ведущий член {pred:12.4e}  отношение {ex/pred:6.3f}")


def check10(theta, sigma=4.0, angles=(0, 10, 20, 30, 45, 60, 90), reps=6):
    """Сдвиг центра не даёт информации; цена промаха = бисспектральное перекрытие."""
    d = len(theta); tr = triples(d); b = imbisp(theta, tr)
    s = ALPHA*sigma; u = theta/np.linalg.norm(theta); x0 = C_STAR*sigma*np.sqrt(d)*u
    print(f"\n[10] инвариантность к сдвигу центра и закон промаха (d={d}, sigma={sigma})")
    print(f"     max_k |psi(G_k x) - psi(x)|      = "
          f"{max(abs(psi_mix(np.roll(x0, k), s, theta, sigma) - psi_mix(x0, s, theta, sigma)) for k in range(d)):.1e}")
    print(f"     max_k ||Psi(G_k x) - G_k Psi(x)|| = "
          f"{max(np.linalg.norm(Psi_mix(np.roll(x0, k), s, theta, sigma) - np.roll(Psi_mix(x0, s, theta, sigma), k)) for k in range(d)):.1e}")
    rng = np.random.default_rng(10)
    print("      угол   перекрытие   предсказание   измерено")
    w0 = imbisp(x0, tr)
    for ang in angles:
        pr, ms, cs = [], [], []
        for _ in range(reps):
            xp = C_STAR*sigma*np.sqrt(d)*tilt(theta, ang, rng)
            wp = imbisp(xp, tr)
            cs.append((wp @ b)**2/((wp @ wp)*(b @ b)))
            pr.append(((w0 @ b)/(wp @ b))**2)
            ms.append(nstar(xp, s, sigma, theta)[1]/nstar(x0, s, sigma, theta)[1])
        print(f"     {ang:4d}°     {np.median(cs):8.3f}     {np.median(pr):10.2f}   {np.median(ms):10.2f}")


def check11(d=16, shifts=(1, 2, 4, 8), radii=(1.8, 2.5, 3.4), eps=EPS, nmc=100_000,
            chunk=5_000, h=1e-6, alpha=None):
    """Закон покрытия: n* ~ 1/J по числу сдвигов окна (сэндвич-формула, проекция на якобиан)."""
    # нормировка как в записке: элементы ~ N(0,1), то есть ||theta||^2 ~ d,
    # и sigma = sqrt(d/log d) — режим фиксированной трудности (alpha_RBO = 1)
    th = np.random.default_rng(100 + d).standard_normal(d)
    sigma = float(np.sqrt(d/np.log(d)))
    al = alpha or {8: 1.38, 16: 1.94, 32: 2.54, 64: 3.48}.get(d, ALPHA)
    u = th/np.linalg.norm(th); O = orbit(u); out = []
    print(f"\n[11] закон покрытия (d={d}, sigma={sigma:.2f}, {len(radii)} радиуса, alpha={al})")
    for ns in list(shifts) + [d]:
        sh = [int(round(i*d/ns)) % d for i in range(ns)]
        X = np.vstack([c*sigma*np.sqrt(d)*O[sh] for c in radii]); s = al*sigma
        Jm = np.stack([(phi_full(th + np.eye(d)[i]*h, X, s, sigma)
                        - phi_full(th - np.eye(d)[i]*h, X, s, sigma))/(2*h) for i in range(d)], 1)
        rng = np.random.default_rng(d); acc, acc2, left = np.zeros(d), np.zeros((d, d)), nmc
        while left > 0:
            m = min(chunk, left); left -= m
            Y = sample(th, sigma, m, rng); D = Y[:, None, :] - X[None, :, :]
            w = np.exp(-np.sum(D*D, 2)/(2*s**2))
            g = np.concatenate([w, (D*w[:, :, None]).reshape(m, -1)], 1) @ Jm
            acc += g.sum(0); acc2 += g.T @ g
        S = acc2/nmc - np.outer(acc/nmc, acc/nmc); G = np.linalg.pinv(Jm.T @ Jm)
        n = np.trace(G @ S @ G)/(eps**2*(th @ th)); out.append((ns, n))
        print(f"     сдвигов {ns:3d}   n* = {n:.4e}")
    print(f"     наклон по числу сдвигов: "
          f"{np.polyfit(np.log([o[0] for o in out]), np.log([o[1] for o in out]), 1)[0]:.2f}  (предсказание -1)")


if __name__ == "__main__":
    th = signal(L, SEED)
    print(f"сигнал: d = {L}, ||theta|| = {np.linalg.norm(th):.3f}, зерно {SEED}")
    check1(th)
    check2(th)
    check3(th)
    check4(th)
    check5(th)
    check6(th)
    check7(misalign_deg=0.0)     # оракульное размещение центров
    check7(misalign_deg=30.0)    # реалистичный промах
    check8()
    check9(th)
    check10(th)
    check11(16)
