"""Группы, действующие на R^d ортогональными матрицами.

Конечная группа задаётся списком своих различных матриц (FiniteGroup).
Непрерывная группа SO(2) задаётся действием rho(alpha) = diag(I_{d0}, R(k_1 alpha), ..., R(k_L alpha))
(SO2Action); для d = 2, k_1 = 1 это обычные повороты плоскости.
Обозначения совпадают с документом: G, g_h, M = |G|, rho(alpha), R(beta).
"""
import numpy as np


def rot(beta):
    """Матрица поворота плоскости R(beta)."""
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[c, -s], [s, c]])


class FiniteGroup:
    """Конечная группа ортогональных матриц g_0, ..., g_{M-1}.

    При создании проверяются ортогональность, попарная различность и замкнутость
    относительно умножения, так что mats действительно задаёт группу, а равномерная
    мера на списке --- нормированную меру Хаара mu({g_h}) = 1/M.
    Все четыре проверки используют один допуск tol (максимум модуля разности элементов).
    """

    def __init__(self, mats, name="", tol=1e-9):
        G = np.array(mats, dtype=float)
        if G.ndim != 3 or G.shape[1] != G.shape[2] or not G.size or not np.isfinite(G).all():
            raise ValueError("mats: массив формы (M, d, d)")
        M, d, _ = G.shape
        I = np.eye(d)
        for g in G:
            if np.max(np.abs(g.T @ g - I)) > tol:
                raise ValueError("матрица не ортогональна")
        flat = G.reshape(M, -1)
        dist = np.max(np.abs(flat[:, None, :] - flat[None, :, :]), axis=2)
        if np.any(dist[~np.eye(M, dtype=bool)] < tol):
            raise ValueError("в списке есть совпадающие матрицы")
        ident = np.where(np.max(np.abs(flat - I.ravel()), axis=1) < tol)[0]
        if len(ident) != 1:
            raise ValueError("в списке нет единичной матрицы")
        for a in range(M):
            prod = (G[a] @ G).reshape(M, -1)
            dd = np.max(np.abs(prod[:, None, :] - flat[None, :, :]), axis=2)
            if np.any(dd.min(axis=1) > tol):
                raise ValueError("список не замкнут относительно умножения")
        self.mats, self.M, self.d = G, M, d
        self.name = name
        self.identity = int(ident[0])

    def apply(self, x):
        """Все точки g_h x, h = 0..M-1, массив (M, d)."""
        return self.mats @ np.asarray(x, float)

    def __repr__(self):
        return f"FiniteGroup({self.name or 'finite'}, M={self.M}, d={self.d})"


def cyclic_shifts(d):
    """Группа, порождённая правым циклическим сдвигом S(x_1..x_d) = (x_d, x_1, ..., x_{d-1})."""
    S = np.roll(np.eye(d), 1, axis=0)
    return FiniteGroup([np.linalg.matrix_power(S, h) for h in range(d)], name=f"Z{d} (сдвиги)")


class SO2Action:
    """Действие окружности rho(alpha) = diag(I_{d0}, R(k_1 alpha), ..., R(k_L alpha)), d = d0 + 2L.

    Мера Хаара --- равномерный угол alpha на [0, 2 pi).
    exact = True только для d = 2, k = (1,): тогда среднее окна даётся формулой (10) с I_0.
    """

    def __init__(self, freqs, d0=0):
        freqs = list(freqs)
        if not freqs:
            raise ValueError("нужна хотя бы одна частота k_l")
        if any(isinstance(k, bool) or not float(k).is_integer() or k <= 0 for k in freqs):
            raise ValueError("частоты k_l --- положительные целые")
        if isinstance(d0, bool) or not float(d0).is_integer() or d0 < 0:
            raise ValueError("d0 --- неотрицательное целое")
        self.freqs = [int(k) for k in freqs]
        self.d0, self.L = int(d0), len(self.freqs)
        self.d = self.d0 + 2 * self.L
        self.exact = (self.d == 2 and self.freqs == [1])

    def rho(self, alpha):
        g = np.eye(self.d)
        for l, k in enumerate(self.freqs):
            i = self.d0 + 2 * l
            g[i:i + 2, i:i + 2] = rot(k * alpha)
        return g

    def nodes(self, N):
        """Узлы правила трапеций alpha_l = 2 pi l / N и веса 1/N (формула (9))."""
        return np.array([self.rho(2 * np.pi * l / N) for l in range(N)]), np.full(N, 1.0 / N)

    def __repr__(self):
        return f"SO2Action(freqs={self.freqs}, d0={self.d0}, d={self.d})"
