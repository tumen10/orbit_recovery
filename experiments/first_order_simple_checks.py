# -*- coding: utf-8 -*-
# EN: Numerical checks for the note "First order instead of third" (topic 1.12); writes first_order_simple.json (about 2 min).
"""
Проверки к записке «Первый порядок вместо третьего» (тема 1.12, Orbit recovery).

Модель: Y = G theta + sigma xi,  G --- случайный циклический сдвиг в R^d,  xi ~ N(0, I).
Пример: d = 4, theta = (3, 1, 0, 0), его отражение theta' = (3, 0, 0, 1).
Окно (GMM-статья, лемма 1.1):  psi_theta(x) = E K((Y - x)/s),  K(u) = exp(-|u|^2/2).

    python first_order_simple_checks.py          # все числа записки, около минуты
Пишет first_order_simple.json (числа для записки и рисунка).
"""
import json, math, time
import numpy as np
import mpmath as mp
from scipy.optimize import minimize

from orbitrec.group import dist_orbit, orbit, reflect, sample
from orbitrec.numerics import logsumexp
from orbitrec.windows import Psi, psi, psi_many


def _lse(Z):
    """row-wise log-sum-exp (shape (n,))"""
    return logsumexp(Z, axis=1)

# ============================== ЧТО МЕНЯТЬ ==============================
THETA = np.array([3.0, 1.0, 0.0, 0.0])
SIG, S = 1.0, 1.0           # шум и ширина окна в примере
N_MC = 1_000_000            # наблюдений в проверке Монте-Карло
DELTA = 0.25                # шаг решётки центров в теореме 2
SEED = 2026
# ========================================================================
d = len(THETA); M = d


def mc_window(th, x, s, sg, n, rng, chunk=250_000):
    """эмпирическое среднее K((Y-x)/s) и его стандартная ошибка"""
    s1 = s2 = 0.0; left = n
    while left:
        m = min(chunk, left); left -= m
        k = np.exp(-np.sum((sample(th, sg, m, rng) - x) ** 2, 1) / (2 * s**2))
        s1 += k.sum(); s2 += (k * k).sum()
    mean = s1 / n
    return mean, math.sqrt((s2 / n - mean**2) / n)


def multi_indices(dd, kmax):
    out = [()]
    for _ in range(dd):
        out = [a + (j,) for a in out for j in range(kmax + 1)]
    return [a for a in out if sum(a) <= kmax]


def reconstruct(th, sg, s, delta, dps=None):
    """Теорема 2: орбита из значений окна в центрах x_alpha = delta tau^2 alpha, |alpha| <= M.
       dps=None --- обычная арифметика (float), иначе mpmath с dps знаками."""
    F = (lambda v: mp.mpf(v)) if dps else float
    exp, log = (mp.exp, mp.log) if dps else (math.exp, math.log)
    ctx = mp.workdps(dps) if dps else None
    if ctx: ctx.__enter__()
    try:
        dd = len(th); MM = dd; t2 = F(sg) ** 2 + F(s) ** 2
        O = [[F(v) for v in np.roll(th, m)] for m in range(dd)]
        A0 = (1 + F(sg) ** 2 / F(s) ** 2) ** (-F(dd) / 2)

        def psi_(x):  # значение окна по формуле леммы 1.1 (это и есть «данные» теоремы)
            return A0 * sum(exp(-sum((a - b) ** 2 for a, b in zip(m_, x)) / (2 * t2)) for m_ in O) / dd

        al = multi_indices(dd, MM)
        p0 = psi_([F(0)] * dd)
        S_ = {}
        for a in al:
            x = [F(delta) * t2 * ai for ai in a]
            S_[a] = MM * psi_(x) * exp(sum(v * v for v in x) / (2 * t2)) / p0      # = sum_m w_m^alpha
        lam = [F(1), F(math.pi) / 3, F(math.e) / 5, F(math.sqrt(2)) / 7]          # «общее» lambda
        fact = math.factorial

        def p_and_grad(k):
            val = F(0); gr = [F(0)] * dd
            for a in al:
                if sum(a) != k: continue
                c = F(fact(k)) / math.prod(fact(ai) for ai in a) * S_[a]
                mono = math.prod(lam[i] ** a[i] for i in range(dd)) if dps else math.prod(lam[i] ** a[i] for i in range(dd))
                val += c * mono
                for i in range(dd):
                    if a[i]:
                        gr[i] += c * a[i] * mono / lam[i]
            return val, gr

        P = [p_and_grad(k) for k in range(1, MM + 1)]
        e = [F(1)]; ge = [[F(0)] * dd]                                    # тождества Ньютона и их градиенты
        for k in range(1, MM + 1):
            v = sum((-1) ** (i - 1) * e[k - i] * P[i - 1][0] for i in range(1, k + 1)) / k
            g_ = [sum((-1) ** (i - 1) * (ge[k - i][j] * P[i - 1][0] + e[k - i] * P[i - 1][1][j])
                      for i in range(1, k + 1)) / k for j in range(dd)]
            e.append(v); ge.append(g_)
        coeffs = [(-1) ** k * e[k] for k in range(MM + 1)]                # P(z) = sum_k (-1)^k e_k z^{M-k}
        roots = (mp.polyroots(coeffs, maxsteps=400, extraprec=400) if dps
                 else np.roots([float(c) for c in coeffs]))
        rec = []
        for z in roots:
            z = mp.re(z) if dps else float(np.real(z))
            Pz = sum(coeffs[k] * (MM - k) * z ** (MM - k - 1) for k in range(MM))
            w = [-sum((-1) ** k * ge[k][j] * z ** (MM - k) for k in range(MM + 1)) / Pz for j in range(dd)]
            rec.append([float(log(wj) / F(delta)) for wj in w])
        return np.array(rec), orbit(th), len(al)
    finally:
        if ctx: ctx.__exit__(None, None, None)


def match_err(rec, tru):
    """наибольшая ошибка при наилучшем сопоставлении восстановленных точек с точками орбиты"""
    from itertools import permutations
    return min(np.abs(rec[list(pm)] - tru).max() for pm in permutations(range(len(tru))))


def nstar_sym(th, thr, sg, z, a):
    """то же для окна, усреднённого по орбите центра: f(y) = (1/M) sum_m K((y - G_m x)/s)
       (то же среднее, что у одного окна, но меньше дисперсия)"""
    x = sg * np.asarray(z); s = sg * math.exp(a); X = orbit(x)
    out = []
    for t_ in (th, thr):
        m1 = psi(t_, x, s, sg)
        E2 = np.mean([math.exp(-np.sum((X[j] - X[k]) ** 2) / (4 * s**2)) * psi(t_, (X[j] + X[k]) / 2, s / math.sqrt(2), sg)
                      for j in range(len(X)) for k in range(len(X))])
        out.append((m1, E2 - m1**2))
    return (math.sqrt(out[0][1]) + math.sqrt(out[1][1])) ** 2 / (out[0][0] - out[1][0]) ** 2


def nstar_window(th, thr, sg, z, a):
    """n* = (sd + sd')^2 / (разность средних)^2 для окна с центром x = sigma z и шириной s = sigma e^a"""
    x = sg * np.asarray(z); s = sg * math.exp(a)
    m1, m2 = psi(th, x, s, sg), psi(thr, x, s, sg)
    v1 = psi(th, x, s / math.sqrt(2), sg) - m1**2; v2 = psi(thr, x, s / math.sqrt(2), sg) - m2**2
    return (math.sqrt(v1) + math.sqrt(v2)) ** 2 / (m1 - m2) ** 2


def best_window(th, thr, sg, starts, fn=None):
    fn = fn or nstar_window
    best = None
    for z0, a0 in starts:
        f = lambda p: math.log(fn(th, thr, sg, p[:-1], p[-1])) if np.all(np.isfinite(p)) else 1e9
        r = minimize(f, np.r_[z0, a0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=8000))
        if best is None or r.fun < best.fun: best = r
    return math.exp(best.fun), best.x


def estimate_demo(th, sg, s, ns, reps, J, nstart, rng):
    """оценка по функционалу темы 1.12 с окнами: min_theta (1/4)|Z - psi_theta(x_j)|^2;
       центры --- J независимых пробных наблюдений, одни и те же наборы центров для всех n"""
    from scipy.optimize import least_squares
    thr = reflect(th)
    CS = [sample(th, sg, J, rng) for _ in range(reps)]
    out = {}
    for n in ns:
        rel, ok = [], []
        for C in CS:
            Z = np.zeros(J); left = n
            while left:
                m = min(200_000, left); left -= m
                Z += np.exp(-np.sum((sample(th, sg, m, rng)[:, None, :] - C[None]) ** 2, 2) / (2 * s**2)).sum(0)
            Z /= n
            res = lambda t_: (Z - psi_many(t_, C, s, sg)) / Z.mean()
            best = min((least_squares(res, rng.normal(0, 2, len(th)), method="lm", xtol=1e-14, ftol=1e-14)
                        for _ in range(nstart)), key=lambda q: q.cost)
            e1, e2 = dist_orbit(best.x, th), dist_orbit(best.x, thr)
            rel.append(e1 / np.linalg.norm(th)); ok.append(bool(e1 < e2))
        out[str(n)] = dict(median_rel=float(np.median(rel)), q90=float(np.quantile(rel, 0.9)), correct=float(np.mean(ok)))
    return out


def newton_e(pw):
    """тождества Ньютона: e_0..e_M по степенным суммам p_1..p_M"""
    e = [1.0]
    for k in range(1, len(pw) + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * pw[i - 1] for i in range(1, k + 1)) / k)
    return e


def llr_stats(th, thr, sg, ngh=24):
    """l(y) = log p_theta(y) - log p_theta'(y).  Квадратура Гаусса--Эрмита по шуму (l инвариантна к сдвигам y,
       поэтому под P_theta достаточно Y = theta + sigma xi).  Возвращает KL(P||Q), KL(Q||P), chi2(P||Q), chi2(Q||P)
       и n* для тест-функции l."""
    x, w = np.polynomial.hermite.hermgauss(ngh); x = np.sqrt(2) * x; w = w / np.sqrt(np.pi); dd = len(th)
    G = np.stack(np.meshgrid(*([x] * dd), indexing="ij"), -1).reshape(-1, dd)
    Wt = np.prod(np.stack(np.meshgrid(*([w] * dd), indexing="ij"), -1).reshape(-1, dd), 1)
    Oa, Ob = orbit(th), orbit(thr); st = {}
    for nm, base, sgn in (("P", th, 1.0), ("Q", thr, -1.0)):
        Y = base + sg * G
        l = _lse(Y @ Oa.T / sg**2) - _lse(Y @ Ob.T / sg**2)
        m1 = Wt @ l
        st[nm] = (m1, Wt @ (l * l) - m1**2, Wt @ np.expm1(sgn * l))
    nst = (np.sqrt(st["P"][1]) + np.sqrt(st["Q"][1])) ** 2 / (st["P"][0] - st["Q"][0]) ** 2
    return dict(kl_pq=st["P"][0], kl_qp=-st["Q"][0], chi2_pq=st["P"][2], chi2_qp=st["Q"][2], nstar_lr=nst)


def window_limit(th, thr, zeta, beta, averaged=False, k=3):
    """предел n*/sigma^{2k} при sigma -> inf для окна с центром x = sigma*zeta и шириной s = beta*sigma,
       если T_j(theta) = T_j(theta') при j < k (предложение о цене):
       4 (k!)^2 V0 (1+beta^2)^{2k} / (C0^2 <T_k(theta)-T_k(theta'), zeta^{(x)k}>^2)"""
    zeta = np.asarray(zeta, float); dd = len(zeta)
    C0 = (1 + beta**-2) ** (-dd / 2) * math.exp(-zeta @ zeta / (2 * (1 + beta**2)))
    if averaged:
        Zs = orbit(zeta)
        E2 = np.mean([math.exp(-np.sum((a - b) ** 2) / (4 * beta**2)) * (1 + 2 * beta**-2) ** (-dd / 2)
                      * math.exp(-np.sum(((a + b) / 2) ** 2) / (2 + beta**2)) for a in Zs for b in Zs])
    else:
        E2 = (1 + 2 * beta**-2) ** (-dd / 2) * math.exp(-zeta @ zeta / (2 + beta**2))
    V0 = E2 - C0**2
    dT = np.mean((orbit(th) @ zeta) ** k) - np.mean((orbit(thr) @ zeta) ** k)
    return 4 * math.factorial(k) ** 2 * V0 * (1 + beta**2) ** (2 * k) / (C0**2 * dT**2)


def bisp_var(th, sg):
    """Var Im(Yhat_1^2 conj Yhat_2) при d = 4 (точная формула для гауссова шума)"""
    T = np.fft.fft(th); mu, nu = T[1], T[2].real
    return (nu**2 + 4 * sg**2) * ((mu**2).imag ** 2 + 8 * sg**2 * abs(mu) ** 2 + 16 * sg**4) - nu**2 * (mu**2).imag ** 2


if __name__ == "__main__":
    t0 = time.time(); R = {}
    th, thr = THETA, reflect(THETA)
    T1, T2 = np.fft.fft(th), np.fft.fft(thr)
    O = orbit(th)
    R["orbit"] = O.tolist()
    R["in_orbit"] = bool(any(np.allclose(thr, o) for o in O))
    R["mean"] = [float(th.mean()), float(thr.mean())]
    R["power"] = [np.round(np.abs(T1) ** 2, 10).tolist(), np.round(np.abs(T2) ** 2, 10).tolist()]
    b1, b2 = T1[1] ** 2 * np.conj(T1[2]), T2[1] ** 2 * np.conj(T2[2])
    R["bisp"] = [[b1.real, b1.imag], [b2.real, b2.imag]]
    print(f"[1] орбита theta: {O.tolist()};  theta' в орбите: {R['in_orbit']}")
    print(f"    среднее {R['mean']};  спектр мощности {R['power'][0]} и {R['power'][1]};  B(1,1) = {b1:.0f} и {b2:.0f}")

    P = np.mean([np.roll(np.eye(d), m, axis=0) for m in range(d)], axis=0)
    R["Ptheta"] = [(P @ th).tolist(), (P @ thr).tolist()]
    print(f"[2] P theta = {R['Ptheta'][0]},  P theta' = {R['Ptheta'][1]}  (линейные тест-функции видят только это)")

    x = th.copy(); rng = np.random.default_rng(SEED)
    ex = [psi(th, x, S, SIG), psi(thr, x, S, SIG)]
    mc = [mc_window(th, x, S, SIG, N_MC, rng), mc_window(thr, x, S, SIG, N_MC, rng)]
    R["window_at_theta"] = dict(exact=ex, mc=[list(m) for m in mc], n=N_MC)
    print(f"[3] окно в центре x = theta (sigma = s = 1):  формула {ex[0]:.5f} и {ex[1]:.5f};"
          f"  Монте-Карло ({N_MC} набл.) {mc[0][0]:.5f} ± {mc[0][1]:.5f} и {mc[1][0]:.5f} ± {mc[1][1]:.5f}")
    h = 1e-6; Pa = Psi(th, x, S, SIG); gr = np.array([(psi(th, x + h * e, S, SIG) - psi(th, x - h * e, S, SIG)) / (2 * h) for e in np.eye(d)])
    R["grad_identity_err"] = float(np.abs(Pa - S**2 * gr).max())
    print(f"    E (Y-x)K = s^2 grad psi: максимальное расхождение {R['grad_identity_err']:.1e}")

    u = th / np.linalg.norm(th)
    a1, a2 = O @ u, orbit(thr) @ u
    R["proj"] = [sorted((a1 * np.linalg.norm(th)).round(10).tolist()), sorted((a2 * np.linalg.norm(th)).round(10).tolist())]
    R["powsums"] = [[float(np.mean(a1**k)) for k in range(1, 6)], [float(np.mean(a2**k)) for k in range(1, 6)]]
    R["powsums_int"] = [[float(np.sum((a1 * np.linalg.norm(th)) ** k).round(6)) for k in range(1, 5)],
                        [float(np.sum((a2 * np.linalg.norm(th)) ** k).round(6)) for k in range(1, 5)]]
    print(f"[4] <G_m theta, theta> = {R['proj'][0]},  <G_m theta', theta> = {R['proj'][1]}")
    print(f"    степенные суммы k=1..4: {R['powsums_int'][0]} и {R['powsums_int'][1]}")
    R["fourier"] = [[[float(v.real), float(v.imag)] for v in T1], [[float(v.real), float(v.imag)] for v in T2]]
    R["newton"] = [newton_e(R["powsums_int"][0]), newton_e(R["powsums_int"][1])]
    R["newton_roots"] = [sorted(np.round(np.roots([(-1) ** k * e for k, e in enumerate(E_)]).real, 8).tolist()) for E_ in R["newton"]]
    print(f"    Фурье: {np.round(T1, 6).tolist()} и {np.round(T2, 6).tolist()}")
    print(f"    Ньютон: e = {R['newton'][0]} -> корни {R['newton_roots'][0]};  e' = {R['newton'][1]} -> корни {R['newton_roots'][1]}")

    rec, tru, J = reconstruct(th, SIG, S, DELTA, dps=60)
    recr, trur, _ = reconstruct(thr, SIG, S, DELTA, dps=60)
    recf, _, _ = reconstruct(th, SIG, S, DELTA, dps=None)
    R["recon"] = dict(J=J, err_mp=float(match_err(rec, tru)), err_mp_refl=float(match_err(recr, trur)),
                      err_float=float(match_err(recf, tru)), rec=rec.round(12).tolist(), rec_refl=recr.round(12).tolist())
    print(f"[5] теорема 2: {J} центров; ошибка восстановления орбиты: 60 знаков {R['recon']['err_mp']:.1e} "
          f"(отражение {R['recon']['err_mp_refl']:.1e}); обычная арифметика {R['recon']['err_float']:.1e}")

    # [6] цена: n* для лучшего окна и для одной ячейки биспектра
    SGS = [0.5, 1, 2, 4, 8, 16, 32, 64]
    starts0 = [(np.r_[c * u], a) for c in (0.5, 1.0, 2.0) for a in (0.0, 0.7)] + \
              [(np.random.default_rng(k).standard_normal(d), 0.3) for k in range(4)]
    loc, sym, bis, Z, Zs = [], [], [], [], []
    prev = prevs = None
    for sg in SGS:
        st = starts0 + ([(prev[:-1], prev[-1])] if prev is not None else [])
        v, p = best_window(th, thr, sg, st); prev = p
        loc.append(v); Z.append(p.tolist())
        st = starts0 + [(p[:-1], p[-1])] + ([(prevs[:-1], prevs[-1])] if prevs is not None else [])
        v, p = best_window(th, thr, sg, st, fn=nstar_sym); prevs = p
        sym.append(v); Zs.append(p.tolist())
        bis.append(4 * bisp_var(th, sg) / abs(b1.imag - b2.imag) ** 2)
    sl = lambda y: float(np.polyfit(np.log(SGS[-3:]), np.log(y[-3:]), 1)[0])
    R["cost"] = dict(sigma=SGS, loc=loc, sym=sym, bisp=bis, params=Z, params_sym=Zs, slope_loc=sl(loc), slope_sym=sl(sym),
                     slope_bisp=sl(bis), loc_over_s6=loc[-1] / SGS[-1] ** 6, sym_over_s6=sym[-1] / SGS[-1] ** 6,
                     bisp_over_s6=bis[-1] / SGS[-1] ** 6)
    print("[6] sigma:          " + " ".join(f"{v:9.1f}" for v in SGS))
    print("    n* окно:        " + " ".join(f"{v:9.3g}" for v in loc))
    print("    n* окно по орб.:" + " ".join(f"{v:9.3g}" for v in sym))
    print("    n* биспектр:    " + " ".join(f"{v:9.3g}" for v in bis))
    print(f"    окно по орбите: наклон {R['cost']['slope_sym']:.3f}, n*/sigma^6 при sigma=64: {R['cost']['sym_over_s6']:.3f};"
          f"  центр/sigma = {np.round(Zs[-1][:-1], 3).tolist()}, ширина/sigma = {math.exp(Zs[-1][-1]):.3f}")
    print(f"    наклоны на трёх последних точках: окно {R['cost']['slope_loc']:.3f}, биспектр {R['cost']['slope_bisp']:.3f};"
          f"  n*/sigma^6 при sigma=64: окно {R['cost']['loc_over_s6']:.3f}, биспектр {R['cost']['bisp_over_s6']:.3f}")
    print(f"    лучшее окно при sigma=64: центр/sigma = {np.round(Z[-1][:-1], 3).tolist()}, ширина/sigma = {math.exp(Z[-1][-1]):.3f}")
    # проверка формулы дисперсии биспектра Монте-Карло
    rg = np.random.default_rng(5); Y = sample(th, 3.0, 2_000_000, rg); F_ = np.fft.fft(Y, axis=1)
    Tb = (F_[:, 1] ** 2 * np.conj(F_[:, 2])).imag
    R["bisp_check"] = [float(Tb.mean()), float(Tb.var()), float(bisp_var(th, 3.0))]
    print(f"    проверка (sigma=3, 2e6 набл.): среднее Im B = {Tb.mean():.2f} (ждём -12), дисперсия {Tb.var():.4g} против формулы {bisp_var(th, 3.0):.4g}")
    # [7] локальная идентифицируемость: ранг якобиана по theta
    def jac(fun, th_, h=1e-6):
        return np.stack([(fun(th_ + h * e) - fun(th_ - h * e)) / (2 * h) for e in np.eye(d)], 1)
    Xc = np.random.default_rng(7).standard_normal((d, d)) * 1.5
    J_win = jac(lambda t_: np.array([psi(t_, xc, S, SIG) for xc in Xc]), th)
    J_vec = jac(lambda t_: Psi(t_, Xc[0], S, SIG), th)
    W_lin = np.random.default_rng(8).standard_normal((20, d))
    J_lin = jac(lambda t_: W_lin @ (P @ t_), th)
    sv = lambda J_: np.linalg.svd(J_, compute_uv=False)
    rk = lambda J_: int(np.sum(sv(J_) > 1e-8 * sv(J_)[0]))
    R["jac"] = dict(win_rank=rk(J_win), win_sv=sv(J_win).tolist(), vec_rank=rk(J_vec), vec_sv=sv(J_vec).tolist(),
                    lin_rank=rk(J_lin), lin_sv=sv(J_lin).tolist())
    print(f"[7] ранг якобиана в theta: 4 окна в случайных центрах {R['jac']['win_rank']} из {d} "
          f"(сингулярные числа {np.array2string(sv(J_win), precision=2)}); вектор Psi в одном центре {R['jac']['vec_rank']}; "
          f"20 линейных тест-функций {R['jac']['lin_rank']}")
    # [8] оценка на данных: sigma = s = 2, 9 окон в случайных центрах, 40 повторов
    R["demo"] = dict(sigma=2.0, s=2.0, J=9, reps=40, nstart=8,
                     res=estimate_demo(th, 2.0, 2.0, (10**3, 10**4, 10**5, 10**6), 40, 9, 8, np.random.default_rng(7)))
    for n, v in R["demo"]["res"].items():
        print(f"[8] n = {int(n):>7d}: верная орбита в {100 * v['correct']:.1f}% повторов; относительная ошибка: "
              f"медиана {v['median_rel']:.4f}, 90%-квантиль {v['q90']:.4f}")
    # [9] пара, которую не различают никакие инварианты степени <= 3, а окна различают
    ta, tb = np.array([1.0, 0, -1, 0]), np.array([1.0, -1, -1, 1]) / math.sqrt(2)
    Fa, Fb = np.fft.fft(ta), np.fft.fft(tb)
    bsa = np.array([[Fa[k1] * Fa[k2] * np.conj(Fa[(k1 + k2) % d]) for k2 in range(d)] for k1 in range(d)])
    bsb = np.array([[Fb[k1] * Fb[k2] * np.conj(Fb[(k1 + k2) % d]) for k2 in range(d)] for k1 in range(d)])
    ua = ta / np.linalg.norm(ta)
    pa = [float(np.sum((orbit(ta) @ ua * np.linalg.norm(ta)) ** k).round(10)) for k in range(1, 6)]
    pb = [float(np.sum((orbit(tb) @ ua * np.linalg.norm(ta)) ** k).round(10)) for k in range(1, 6)]
    rng9 = np.random.default_rng(SEED + 9)
    xa = ta.copy(); wa = [psi(ta, xa, S, SIG), psi(tb, xa, S, SIG)]
    mca = [mc_window(ta, xa, S, SIG, N_MC, rng9), mc_window(tb, xa, S, SIG, N_MC, rng9)]
    R["deg4_pair"] = dict(theta_a=ta.tolist(), theta_b=tb.round(6).tolist(), in_orbit=bool(any(np.allclose(tb, o) for o in orbit(ta))),
                          mean=[float(ta.mean()), float(tb.mean())], power=[np.round(np.abs(Fa) ** 2, 10).tolist(), np.round(np.abs(Fb) ** 2, 10).tolist()],
                          bisp_maxabs_diff=float(np.abs(bsa - bsb).max()), fourth=[complex(Fa[1] ** 4).real, complex(Fb[1] ** 4).real],
                          powsums=[pa, pb], window=wa, window_mc=[list(m) for m in mca])
    print(f"[9] theta_a = {ta.tolist()}, theta_b = {np.round(tb, 4).tolist()};  в одной орбите: {R['deg4_pair']['in_orbit']}")
    print(f"    средние {R['deg4_pair']['mean']}; спектры {R['deg4_pair']['power'][0]} и {R['deg4_pair']['power'][1]};"
          f"  max|B_a - B_b| по всем (k1,k2) = {R['deg4_pair']['bisp_maxabs_diff']:.1e};  theta_hat_1^4 = {R['deg4_pair']['fourth']}")
    print(f"    степенные суммы проекций k=1..5: {pa} и {pb}")
    print(f"    окно в x = theta_a (sigma = s = 1): формула {wa[0]:.5f} и {wa[1]:.5f};  Монте-Карло {mca[0][0]:.5f} ± {mca[0][1]:.5f} и {mca[1][0]:.5f} ± {mca[1][1]:.5f}")
    # [10] различимость theta и theta' вообще: KL, chi^2, отношение правдоподобий и граница для любой тест-функции
    def T3(t_):
        O_ = orbit(t_)
        return np.einsum("mi,mj,mk->ijk", O_, O_, O_) / len(t_)
    dT3 = float(np.sum((T3(th) - T3(thr)) ** 2))
    KLr = {k: [] for k in ("kl", "kl_qp", "chi2", "chi2_qp", "nlr", "bound", "quad_relerr")}
    for sg in SGS:
        a_ = llr_stats(th, thr, sg, 24); b_ = llr_stats(th, thr, sg, 32)
        KLr["quad_relerr"].append(float(max(abs(a_[k] / b_[k] - 1) for k in ("kl_pq", "chi2_pq", "nstar_lr"))))
        bound = (b_["chi2_pq"] ** -0.5 + b_["chi2_qp"] ** -0.5) ** 2
        KLr["kl"].append(float(b_["kl_pq"] * sg**6)); KLr["kl_qp"].append(float(b_["kl_qp"] * sg**6))
        KLr["chi2"].append(float(b_["chi2_pq"] * sg**6)); KLr["chi2_qp"].append(float(b_["chi2_qp"] * sg**6))
        KLr["nlr"].append(float(b_["nstar_lr"] / sg**6)); KLr["bound"].append(float(bound / sg**6))
    C_ = R["cost"]
    for i, sg in enumerate(SGS):          # граница верна для любой тест-функции: проверяем на всех четырёх
        for key, val in (("LR", KLr["nlr"][i]), ("bisp", C_["bisp"][i] / sg**6), ("sym", C_["sym"][i] / sg**6), ("loc", C_["loc"][i] / sg**6)):
            assert KLr["bound"][i] <= val * (1 + 1e-6), (sg, key, KLr["bound"][i], val)
    zl, bl = np.array(C_["params"][-1][:-1]), math.exp(C_["params"][-1][-1])
    zs, bs = np.array(C_["params_sym"][-1][:-1]), math.exp(C_["params_sym"][-1][-1])
    lim_loc, lim_sym = window_limit(th, thr, zl, bl), window_limit(th, thr, zs, bs, averaged=True)
    from scipy.optimize import minimize as _min
    best_lim = min((_min(lambda q: math.log(window_limit(th, thr, q[:-1], math.exp(q[-1]))) if np.all(np.isfinite(q)) else 1e9,
                         np.r_[z0, a0], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000))
                    for z0, a0 in [(zl, math.log(bl)), (zs, math.log(bs))] + starts0), key=lambda q: q.fun)
    R["kl"] = dict(dT3=dT3, kl_limit=dT3 / 12, chi2_limit=dT3 / 6, nlr_limit=24 / dT3, sigma=SGS, kl_s6=KLr["kl"],
                   kl_qp_s6=KLr["kl_qp"], chi2_s6=KLr["chi2"], chi2_qp_s6=KLr["chi2_qp"], nlr_s6=KLr["nlr"],
                   bound_s6=KLr["bound"], quad_relerr_24_32=KLr["quad_relerr"],
                   bisp_limit=float(4 * 64 / (R["bisp"][0][1] - R["bisp"][1][1]) ** 2),
                   win_limit_at_opt=float(lim_loc), sym_limit_at_opt=float(lim_sym), win_limit_best=float(math.exp(best_lim.fun)),
                   win_limit_best_params=best_lim.x.tolist())
    print(f"[10] |T3(theta) - T3(theta')|^2 = {dT3:.6g};  пределы: KL*s^6 = {dT3 / 12:.6g}, chi2*s^6 = {dT3 / 6:.6g}, n*_LR/s^6 = {24 / dT3:.6g}")
    print("     sigma:          " + " ".join(f"{v:8g}" for v in SGS))
    for k_, lab_ in (("kl", "KL*s^6"), ("chi2", "chi2*s^6"), ("nlr", "n*_LR/s^6"), ("bound", "граница/s^6")):
        print(f"     {lab_:15s} " + " ".join(f"{v:8.4f}" for v in KLr[k_]))
    print(f"     квадратура 24 vs 32 узла: наибольшее относительное расхождение {max(KLr['quad_relerr']):.1e}")
    print(f"     предел для одной компоненты биспектра {R['kl']['bisp_limit']:.4f};  окно (параметры при sigma=64): предел {lim_loc:.3f};"
          f"  усреднённое окно: {lim_sym:.3f};  лучшее окно в пределе: {math.exp(best_lim.fun):.3f}")
    # [11] неравномерные известные сдвиги: первый момент и деконволюция (записка пользователя)
    pw_ = np.array([0.4, 0.3, 0.2, 0.1]); rng11 = np.random.default_rng(SEED + 11); n11 = 1_000_000
    S11 = rng11.choice(d, n11, p=pw_)
    Y11 = np.stack([np.roll(th, s_) for s_ in range(d)])[S11] + 1.0 * rng11.standard_normal((n11, d))
    Fm = np.fft.fft(Y11, axis=1).mean(0); ph = np.fft.fft(pw_); Th = np.fft.fft(th)
    th_rec = np.real(np.fft.ifft(Fm / ph))
    var_th = d * 1.0**2 + np.abs(Th) ** 2 * (1 - np.abs(ph) ** 2)
    R["nonuniform"] = dict(p=pw_.tolist(), sigma=1.0, n=n11, p_hat=[[float(v.real), float(v.imag)] for v in ph],
                           mean_err=float(np.abs(Fm - ph * Th).max()), se=float(np.sqrt(var_th.max() / n11)),
                           theta_rec=th_rec.round(4).tolist(), rec_err=float(np.abs(th_rec - th).max()))
    print(f"[11] p = {pw_.tolist()}: |p_hat| = {np.round(np.abs(ph), 4).tolist()};  max|среднее Y_hat - p_hat theta_hat| = {R['nonuniform']['mean_err']:.4f}"
          f" (станд. ошибка ~{R['nonuniform']['se']:.4f});  деконволюция: {R['nonuniform']['theta_rec']}, ошибка {R['nonuniform']['rec_err']:.4f}")
    # [12] общий порядок k: у пары [9] первым различается T_4 --- проверка закона sigma^{2k}
    def Tk_(t_, k_):
        O_ = orbit(t_)
        return np.einsum(*sum(([O_, [0, i + 1]] for i in range(k_)), []), list(range(1, k_ + 1))) / len(O_)
    dT4 = float(((Tk_(ta, 4) - Tk_(tb, 4)) ** 2).sum())
    b4opt = min((_min(lambda q: math.log(window_limit(ta, tb, q[:-1], math.exp(q[-1]), k=4))
                      if np.all(np.isfinite(q)) else 1e9,
                      np.r_[np.random.default_rng(1200 + i).standard_normal(len(ta)), 0.0], method="Nelder-Mead",
                      options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000)) for i in range(12)), key=lambda q: q.fun)
    z4, b4 = b4opt.x[:-1], math.exp(b4opt.x[-1])     # окно, оптимальное для этой пары
    lim4 = float(math.exp(b4opt.fun))
    sg4 = [16.0, 32.0, 64.0, 128.0]
    dir4 = [nstar_window(ta, tb, s_, z4, math.log(b4)) / s_**8 for s_ in sg4]
    slope4 = float(np.polyfit(np.log(sg4), np.log(np.array(dir4) * np.array(sg4) ** 8), 1)[0])
    chi4 = [(s_, llr_stats(ta, tb, s_, ngh=32)) for s_ in (4.0, 8.0, 16.0)]
    chi4r = [[s_, float(v["chi2_pq"] * s_**8), float((v["chi2_pq"] ** -0.5 + v["chi2_qp"] ** -0.5) ** 2 / s_**8)] for s_, v in chi4]
    R["deg4_price"] = dict(dT4=dT4, zeta=z4.round(6).tolist(), beta=b4, limit=lim4, sigma=sg4, direct=dir4, slope=slope4,
                           chi2=chi4r, chi2_limit=dT4 / math.factorial(4), bound_limit=4 * math.factorial(4) / dT4)
    print(f"[12] |T4(a) - T4(b)|^2 = {dT4:.6g};  предел формулы {lim4:.6g}, прямой расчёт при sigma = 128 {dir4[-1]:.6g},"
          f"  наклон {slope4:.3f} (предсказание 8)")
    print("     sigma^8 chi2: " + ", ".join(f"{s_:g}: {c_:.4f}" for s_, c_, _ in chi4r)
          + f"  -> предел {dT4 / 24:.4f};  нижняя граница n*/sigma^8 -> {4 * 24 / dT4:.4f}")
    json.dump(R, open("first_order_simple.json", "w"), indent=1)
    print(f"записано first_order_simple.json  [{time.time() - t0:.0f} c]")
