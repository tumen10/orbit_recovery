"""Ориентиры для сравнения: EM (максимум правдоподобия) и граница Крамера--Рао.

Плотность наблюдения в модели (1) для конечной группы:
    p(y; x) = (1/M) sum_h N(y; g_h x, sigma^2 I).
EM: E-шаг --- апостериорные веса w_ih ∝ exp(-||Y_i - g_h x||^2/(2 sigma^2));
    M-шаг --- x = (1/n) sum_i sum_h w_ih g_h^T Y_i.
Информация Фишера одного наблюдения I(x) = E[s s^T], s = grad_x log p(Y; x) = sum_h w_h g_h^T (Y - g_h x)/sigma^2,
считается методом Монте-Карло. Для выровненной оценки E||x_al - theta||^2 >= tr I(theta)^{-1} / n (асимптотически).
"""
import numpy as np
from scipy.special import logsumexp
from .windows import initial_radius


def _post(Y, mats, x, sigma):
    P = mats @ x                                                        # (M, d)
    E = -((Y[:, None, :] - P[None]) ** 2).sum(-1) / (2 * sigma ** 2)    # (n, M)
    return np.exp(E - logsumexp(E, axis=1, keepdims=True)), E


def em(Y, group, sigma, x0, tol=1e-10, max_iter=5000):
    mats = group.mats
    x = np.asarray(x0, float).copy()
    ll_old = -np.inf
    for it in range(1, max_iter + 1):
        W, E = _post(Y, mats, x, sigma)
        ll = float(np.sum(logsumexp(E, axis=1)))
        x_new = np.einsum("nh,hba,nb->a", W, mats, Y) / len(Y)         # sum_h w g_h^T Y
        if np.linalg.norm(x_new - x) <= tol * (np.linalg.norm(x) + tol) or abs(ll - ll_old) <= 1e-12 * abs(ll):
            x = x_new
            break
        x, ll_old = x_new, ll
    return dict(x=x, loglik=ll, iters=it)


def em_multistart(Y, group, sigma, K=3, rng=0):
    r = initial_radius(Y, sigma)
    d = Y.shape[1]
    if group.kind == "rot2d":
        ang = (np.arange(K) + 0.5) * (2 * np.pi / group.M_rot) / K
        starts = r * np.c_[np.cos(ang), np.sin(ang)]
    else:
        v = np.random.default_rng(rng).standard_normal((K, d))
        starts = r * v / np.linalg.norm(v, axis=1, keepdims=True)
    runs = [em(Y, group, sigma, x0) for x0 in starts]
    best = int(np.argmax([r_["loglik"] for r_ in runs]))
    return dict(x=runs[best]["x"], runs=runs, iters=sum(r_["iters"] for r_ in runs))


def fisher_information(theta, group, sigma, n_mc=400_000, rng=0, chunk=100_000):
    rng = np.random.default_rng(rng)
    theta = np.asarray(theta, float)
    d = theta.size
    I = np.zeros((d, d))
    done = 0
    while done < n_mc:
        m = min(chunk, n_mc - done)
        h = rng.integers(0, group.M, size=m)
        Y = np.einsum("nab,b->na", group.mats[h], theta) + sigma * rng.standard_normal((m, d))
        W, _ = _post(Y, group.mats, theta, sigma)
        P = group.mats @ theta
        S = np.einsum("nh,hba,nhb->na", W, group.mats, Y[:, None, :] - P[None]) / sigma ** 2
        I += S.T @ S
        done += m
    return I / n_mc


def invariants_rot2d(Y, M, sigma):
    """Метод моментов по инвариантам для C_M в R^2 (классический конкурент, как в работах по восстановлению орбиты).

    w = Y_1 + i Y_2, z = theta_1 + i theta_2. Орбита C_M определяется парой инвариантов |z|^2 (степень 2) и z^M (степень M).
    Для w = e^{i beta} z + sigma eps, eps = xi_1 + i xi_2 (круговой гауссов шум), E eps^k = 0 при k >= 1, поэтому
        E |w|^2 = |z|^2 + 2 sigma^2,        E w^M = z^M      (обе оценки несмещённые).
    Оценка: r_hat^2 = max(mean|w|^2 - 2 sigma^2, 0,01 sigma^2) (тот же нижний порог, что в initial_radius),
            phi_hat = arg(mean w^M) / M по модулю 2 pi / M. Один проход по данным, O(n).
    Дисперсия фазы определяется E|w|^{2M}/n ~ sigma^{2M}/n: это та же степень шума, что у границы Крамера--Рао."""
    Y = np.asarray(Y, float)
    w = Y[:, 0] + 1j * Y[:, 1]
    r2 = max(float(np.mean(np.abs(w) ** 2)) - 2 * sigma ** 2, 0.01 * sigma ** 2)
    phi = float(np.angle(np.mean(w ** M))) / M
    r = np.sqrt(r2)
    return np.array([r * np.cos(phi), r * np.sin(phi)])



# ---------------------------------------------------------------------------------------------
# Циклические сдвиги Z_d: метод моментов по инвариантам степени <= 3 (среднее, спектр мощности,
# биспектр), как в работах по multi-reference alignment.
# ---------------------------------------------------------------------------------------------
def invariants_shift(Y, sigma):
    """Несмещённые оценки инвариантов степени <= 3 для группы циклических сдвигов Z_d.

    Ŷ(k) = sum_m Y[m] e^{-2 pi i k m / d} (ненормированное ДПФ). Для шума E[Ê(k) conj Ê(k')] = d sigma^2 [k = k'],
    E[Ê(k) Ê(k')] = d sigma^2 [k + k' = 0 mod d], нечётные моменты шума равны нулю. Поэтому
        mu_hat = mean_i mean_m Y_i[m],
        P_hat(k) = mean_i |Ŷ_i(k)|^2 - d sigma^2,
        B_hat(k1, k2) = mean_i Ŷ_i(k1) Ŷ_i(k2) conj Ŷ_i(k1 + k2) - d sigma^2 X0_hat ([k1 = 0] + [k2 = 0] + [k1 + k2 = 0]),
    X0_hat = mean_i Ŷ_i(0), --- несмещённые оценки mean(x), |X(k)|^2 и X(k1) X(k2) conj X(k1 + k2)
    при любом распределении сдвигов. Возвращает (mu_hat, P_hat (d,), B_hat (d, d))."""
    Y = np.asarray(Y, float)
    n, d = Y.shape
    F = np.fft.fft(Y, axis=1)
    mu = float(Y.mean())
    P = (np.abs(F) ** 2).mean(0) - d * sigma ** 2
    k = np.arange(d)
    K3 = (k[:, None] + k[None, :]) % d
    B = np.zeros((d, d), complex)
    for st in range(0, n, 4096):
        Fb = F[st:st + 4096]
        B += np.einsum("ia,ib,iab->ab", Fb, Fb, np.conj(Fb[:, K3]))
    B /= n
    X0 = F[:, 0].real.mean()
    B -= d * sigma ** 2 * X0 * ((k[:, None] == 0).astype(float) + (k[None, :] == 0) + (K3 == 0))
    return mu, P, B


def invariants_of_signal(x):
    """Те же инварианты для сигнала x: (mean(x), |X(k)|^2, X(k1) X(k2) conj X(k1 + k2))."""
    x = np.asarray(x, float)
    d = len(x)
    X = np.fft.fft(x)
    k = np.arange(d)
    K3 = (k[:, None] + k[None, :]) % d
    return float(x.mean()), np.abs(X) ** 2, X[:, None] * X[None, :] * np.conj(X[K3])


def invariants_shift_fit(Y, sigma, K=10, rng=0):
    """Оценка сигнала подгонкой к инвариантам степени <= 3 (невыпуклая задача, K случайных стартов).

    Невязки нормированы: среднее --- на r_hat / sqrt(d), спектр --- на r_hat^2, биспектр --- на r_hat^3, где
    r_hat^2 = max(mean ||Y||^2 - d sigma^2, 0,01 d sigma^2) --- оценка ||x||^2. Возвращает dict(x, cost, runs)."""
    from scipy.optimize import least_squares
    Y = np.asarray(Y, float)
    n, d = Y.shape
    mu, P, B = invariants_shift(Y, sigma)
    r2 = max(float((Y ** 2).sum(1).mean()) - d * sigma ** 2, 0.01 * d * sigma ** 2)
    r = np.sqrt(r2)

    def resid(x):
        m_, P_, B_ = invariants_of_signal(x)
        return np.concatenate([[(m_ - mu) * np.sqrt(d) / r], (P_ - P) / r2,
                               (B_ - B).real.ravel() / r ** 3, (B_ - B).imag.ravel() / r ** 3])

    v = np.random.default_rng(rng).standard_normal((K, d))
    starts = r * v / np.linalg.norm(v, axis=1, keepdims=True)
    runs = [least_squares(resid, x0, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=2000) for x0 in starts]
    best = int(np.argmin([q.cost for q in runs]))
    return dict(x=runs[best].x, cost=float(runs[best].cost), runs=[dict(x=q.x, cost=float(q.cost)) for q in runs])
