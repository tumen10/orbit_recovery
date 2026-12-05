"""Данные, окна и выборочные средние Z_j.

Протокол генерации данных (модель (1)):
    rng = numpy.random.default_rng(seed)             # PCG64
    h   = rng.integers(0, M, size=n)                 # скрытые номера элементов группы, равномерно
    xi  = rng.standard_normal(size=(n, d))           # шум, именно в этом порядке
    Y_i = g_{h_i} theta + sigma xi_i
Для SO(2): alpha = rng.uniform(0, 2 pi, n) вместо h.

Окна: phi(y; b, s) = exp(-||y - b||^2 / (2 s^2))  (формула (3)).

Центры --- все наблюдения: b_j = Y_j, j = 1..n. Среднее j-го окна считается по ОСТАЛЬНЫМ наблюдениям:
    Z_j = (1/(n-1)) sum_{i != j} phi(Y_i; Y_j, s).
Тогда условно на Y_j слагаемые независимы от центра и E[Z_j | Y_j] = psi(theta; Y_j, s) точно.
Если включить i = j, слагаемое phi(Y_j; Y_j, s) = 1 даёт смещение (1 - psi_j)/n.
"""
import numpy as np
from scipy.special import logsumexp


def simulate(theta, group, sigma, n, rng=0, return_latent=False):
    rng = np.random.default_rng(rng)
    theta = np.asarray(theta, float)
    d = theta.size
    if hasattr(group, "mats"):
        h = rng.integers(0, group.M, size=n)
        xi = rng.standard_normal(size=(n, d))
        Y = np.einsum("nab,b->na", group.mats[h], theta) + sigma * xi
    else:
        h = rng.uniform(0, 2 * np.pi, size=n)
        xi = rng.standard_normal(size=(n, d))
        Y = np.array([group.rho(a) @ theta for a in h]) + sigma * xi
    return (Y, h) if return_latent else Y


def H_d(u, d):
    """H_d(u) = (d/2) log(1 + 1/(u^2 + 2u)) + d / ((1+u)(2+u))  (§5.1, шаг 2)."""
    return d / 2 * np.log1p(1.0 / (u * u + 2 * u)) + d / ((1 + u) * (2 + u))


def width_rule(d, sigma):
    """Общая ширина s = sigma sqrt(u), где H_d(u) = 1 (деление пополам)."""
    lo, hi = 1e-8, 1e8
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if H_d(mid, d) > 1:
            lo = mid
        else:
            hi = mid
    return sigma * np.sqrt(np.sqrt(lo * hi))


def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def log_Z_all_points(Y, s, block=1024):
    """log Z_j для центров b_j = Y_j со средним по i != j. Стоимость O(n^2 d), память O(block * n)."""
    Y = np.asarray(Y, float)
    n = len(Y)
    if n < 2:
        raise ValueError("нужно n >= 2")
    out = np.empty(n)
    for a in range(0, n, block):
        b = min(n, a + block)
        E = -_sqdist(Y[a:b], Y) / (2 * s * s)
        E[np.arange(b - a), np.arange(a, b)] = -np.inf        # исключаем своё наблюдение
        out[a:b] = logsumexp(E, axis=1) - np.log(n - 1)
    return out


def log_Z_external(Y, B, s, block=1024):
    """log Z_j для центров B, заданных независимо от Y: среднее по всем наблюдениям (формула (4))."""
    Y, B = np.asarray(Y, float), np.asarray(B, float)
    s = np.broadcast_to(np.asarray(s, float), (len(B),))
    out = np.empty(len(B))
    for a in range(0, len(B), block):
        b = min(len(B), a + block)
        E = -_sqdist(B[a:b], Y) / (2 * s[a:b, None] ** 2)
        out[a:b] = logsumexp(E, axis=1) - np.log(len(Y))
    return out


def initial_radius(Y, sigma):
    """r_hat^2 = max{ mean ||Y_i||^2 - d sigma^2, 0.01 sigma^2 }  (формула (14))."""
    Y = np.asarray(Y, float)
    return float(np.sqrt(max(np.mean((Y * Y).sum(1)) - Y.shape[1] * sigma ** 2, 0.01 * sigma ** 2)))
