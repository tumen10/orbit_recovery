"""Стандартные ошибки оценки окнами (асимптотика U-статистики) и теоретическая ковариация.

Оценочное уравнение метода (центры b_j, веса w_j = c_j^2, a_j(x) = grad psi_j(x)):
    S(x) = (1/J) sum_j w_j a_j(x) (Z_j - psi_j(x)) = 0.
При центрах во всех наблюдениях S(theta) --- U-статистика второго порядка; её проекция Хёффдинга
    k1(y) = E_V[ w(V) a(V) (phi(y; V, s) - psi(V)) ]
(вклад «со стороны центра» равен нулю, так как E[phi(Y; v) - psi(v)] = 0 при каждом v). Отсюда
    sqrt(n) (x_hat - theta) -> N(0, Omega),  Omega = H^{-1} Cov(k1(Y)) H^{-1},  H = E[w(V) a(V) a(V)^T].
Для центров, заданных независимо от данных, формула та же с усреднением по центрам вместо E_V.

standard_errors(res, Y)        --- оценка Omega по данным (один проход O(n J d)) и стандартные ошибки;
asymptotic_cov(theta, group, sigma, s, weight) --- Omega при известном theta (Монте-Карло), для сравнения
                                  с моделированием и с границей Крамера--Рао.
"""
import numpy as np
from .groups import FiniteGroup
from .model import SumModel
from .windows import simulate


def _polar_jac(x):
    r = float(np.hypot(x[0], x[1]))
    return np.array([[x[0] / r, x[1] / r], [-x[1] / r ** 2, x[0] / r ** 2]])


def standard_errors(res, Y, block=1024):
    """Оценка ковариации x_hat по данным. Возвращает dict(cov, se, cov_polar, se_r, se_phi, H, Sigma, degenerate).
    degenerate = True, если оценка лежит в неподвижной точке группы (например, r_hat = 0) или H вырождена:
    тогда стандартные ошибки не определены (NaN).

    cov --- в координатах параметра процедуры (x для конечной группы и квадратуры; радиус r для SO(2) на R^2);
    для d = 2 и конечной группы добавлены стандартные ошибки радиуса r и угла phi (дельта-метод)."""
    Y = np.asarray(Y, float)
    n = len(Y)
    crit = res.crit
    par = res.run2["x"] if getattr(res, "run2", None) else res.first["x"]
    lp, g = crit.model.logpsi_grad(par)
    a = np.exp(lp)[:, None] * g                               # grad psi_j, (J, p)
    w = np.exp(2 * crit.logc)                                  # c_j^2
    B = np.asarray(res.B, float)
    J = len(B)
    same = (J == n) and np.array_equal(B, Y)
    v = w[:, None] * a
    H = (v.T @ a) / J
    s = np.broadcast_to(np.asarray(res.s, float), (J,))
    psi = np.exp(lp)
    k1 = np.empty((n, a.shape[1]))
    for st in range(0, n, block):
        en = min(n, st + block)
        D2 = ((Y[st:en, None, :] - B[None, :, :]) ** 2).sum(-1)
        Phi = np.exp(-D2 / (2 * s[None, :] ** 2)) - psi[None, :]
        if same:
            Phi[np.arange(en - st), np.arange(st, en)] = 0.0
        k1[st:en] = Phi @ v / (J - 1 if same else J)
    Sigma = np.cov(k1.T, ddof=1).reshape(a.shape[1], a.shape[1])
    p = a.shape[1]
    degenerate = (not np.all(np.isfinite(H))) or np.linalg.cond(H) > 1e12 or float(np.linalg.norm(par)) < 1e-12
    if degenerate:
        # оценка в неподвижной точке группы (например, r_hat = 0): градиенты psi вырождены, нормальное
        # приближение не действует, стандартные ошибки не определены
        nanm = np.full((p, p), np.nan)
        out = dict(cov=nanm, se=np.full(p, np.nan), H=H, Sigma=Sigma, degenerate=True)
        if isinstance(res.orbit.group, FiniteGroup) and res.orbit.group.d == 2:
            out.update(cov_polar=nanm, se_r=float("nan"), se_phi=float("nan"))
        elif p == 1:
            out.update(se_r=float("nan"))
        return out
    Hi = np.linalg.inv(H)
    cov = Hi @ Sigma @ Hi / n
    out = dict(cov=cov, se=np.sqrt(np.diag(cov)), H=H, Sigma=Sigma, degenerate=False)
    grp = res.orbit.group
    if isinstance(grp, FiniteGroup) and grp.d == 2:
        Jp = _polar_jac(par)
        cp = Jp @ cov @ Jp.T
        out.update(cov_polar=cp, se_r=float(np.sqrt(cp[0, 0])), se_phi=float(np.sqrt(cp[1, 1])))
    elif a.shape[1] == 1:
        out.update(se_r=float(np.sqrt(cov[0, 0])))
    return out


def asymptotic_cov(theta, group, sigma, s, weight="relative", m=6000, rng=0):
    """Omega = lim n Cov(x_hat) при известном theta, конечная группа, центры во всех точках.
    Математические ожидания по V (центр) и по Y (наблюдение) --- по двум независимым выборкам размера m.
    Возвращает dict(Omega, H, Sigma) и, для d = 2, Omega_polar (координаты r, phi)."""
    theta = np.asarray(theta, float)
    V = simulate(theta, group, sigma, m, rng=rng)
    U = simulate(theta, group, sigma, m, rng=rng + 1)
    mdl = SumModel(group.mats, np.full(group.M, 1.0 / group.M), V, s, sigma)
    lp, g = mdl.logpsi_grad(theta)
    psi = np.exp(lp)
    a = psi[:, None] * g
    w = np.ones(m) if weight == "identity" else psi ** -2.0
    v = w[:, None] * a
    H = v.T @ a / m
    k1 = np.empty((m, len(theta)))
    for st in range(0, m, 1000):
        en = min(m, st + 1000)
        D2 = ((U[st:en, None, :] - V[None, :, :]) ** 2).sum(-1)
        k1[st:en] = (np.exp(-D2 / (2 * s * s)) - psi[None, :]) @ v / m
    Sigma = np.cov(k1.T, ddof=1)
    Hi = np.linalg.inv(H)
    Om = Hi @ Sigma @ Hi
    out = dict(Omega=Om, H=H, Sigma=Sigma)
    if len(theta) == 2:
        Jp = _polar_jac(theta)
        out["Omega_polar"] = Jp @ Om @ Jp.T
    return out



def asymptotic_cov_grid(theta, M, sigma, s, weight="relative", pts_per_s=6.0, half=9.0):
    """Omega и граница Крамера--Рао для C_M на плоскости точным интегрированием на сетке (без Монте-Карло).

    Интегралы по p_theta --- правило прямоугольников на равномерной сетке с шагом min(s, sigma)/pts_per_s в квадрате
    |v_i| <= ||theta|| + half*sigma; k(y) = (G_s * (p w a))(y) - E[w a psi] --- свёртка через БПФ.
    Для гладких гауссовых интегралов правило сходится экспоненциально (удвоение плотности сетки меняет результат
    на ~1e-10). Возвращает dict(Omega, Omega_polar, H, Sigma, I, crb_polar)."""
    from scipy.signal import fftconvolve
    from scipy.special import logsumexp
    theta = np.asarray(theta, float)
    mats = [np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]]) for b in 2 * np.pi * np.arange(M) / M]
    P = np.array([g @ theta for g in mats])
    h = min(s, sigma) / pts_per_s
    L = np.linalg.norm(theta) + half * sigma
    x = np.arange(-L, L + h / 2, h)
    X, Y = np.meshgrid(x, x, indexing="ij")

    def logmix_score(var):
        E = -((X[..., None] - P[:, 0]) ** 2 + (Y[..., None] - P[:, 1]) ** 2) / (2 * var)
        lse = logsumexp(E, axis=-1)
        pi = np.exp(E - lse[..., None])
        G = np.zeros(X.shape + (2,))
        for k, g in enumerate(mats):
            u0, u1 = X - P[k, 0], Y - P[k, 1]
            G[..., 0] += pi[..., k] * (g[0, 0] * u0 + g[1, 0] * u1) / var
            G[..., 1] += pi[..., k] * (g[0, 1] * u0 + g[1, 1] * u1) / var
        return lse - np.log(M), G

    tau2 = sigma ** 2 + s ** 2
    lp, lam0 = logmix_score(sigma ** 2)
    p = np.exp(lp) / (2 * np.pi * sigma ** 2)
    lq, lam = logmix_score(tau2)
    logpsi = lq + np.log(s ** 2 / tau2)
    psi = np.exp(logpsi)
    dA = h * h
    I = np.einsum("ij,ija,ijb->ab", p, lam0, lam0) * dA
    if weight == "identity":
        wa = psi[..., None] * lam
        H = np.einsum("ij,ija,ijb->ab", p * psi ** 2, lam, lam) * dA
    elif weight == "relative":
        wa = lam * np.exp(-logpsi)[..., None]
        H = np.einsum("ij,ija,ijb->ab", p, lam, lam) * dA
    else:
        raise ValueError("weight: 'relative' или 'identity'")
    r = int(np.ceil(8 * s / h))
    u = np.arange(-r, r + 1) * h
    K = np.exp(-(u[:, None] ** 2 + u[None, :] ** 2) / (2 * s * s))
    f = p[..., None] * wa
    c = (f * psi[..., None]).sum((0, 1)) * dA
    k = np.stack([fftconvolve(f[..., a], K, mode="same") * dA for a in range(2)], -1) - c
    mk = (p[..., None] * k).sum((0, 1)) * dA
    Sigma = np.einsum("ij,ija,ijb->ab", p, k, k) * dA - np.outer(mk, mk)
    Hi = np.linalg.inv(H)
    Om = Hi @ Sigma @ Hi
    Jp = _polar_jac(theta)
    return dict(Omega=Om, Omega_polar=Jp @ Om @ Jp.T, H=H, Sigma=Sigma, I=I, crb_polar=Jp @ np.linalg.inv(I) @ Jp.T,
                mean_k=float(np.linalg.norm(mk)), grid=len(x))
