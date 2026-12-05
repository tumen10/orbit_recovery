"""Представитель, преобразованные точки и расстояние по орбите (§ 1)."""

import numpy as np

from .groups import FiniteGroup, SO2Action


class Orbit:
    """Орбита [x] встроенной группы, заданная одним представителем x (§ 1, § 5.4).

    Представитель не канонизируется: Orbit(G, x) и Orbit(G, g x) задают одну орбиту,
    distance между ними равно нулю.
    """

    def __init__(self, group, x):
        self.group = group
        self.x = np.asarray(x, float)

    def points(self):
        """Вернуть g x для каждого элемента конечной группы."""
        if not isinstance(self.group, FiniteGroup):
            raise TypeError("для непрерывной группы используйте sample_points")
        return self.group.apply(self.x)

    def sample_points(self, N=360):
        """Точки непрерывной орбиты на равномерной сетке углов."""
        if not isinstance(self.group, SO2Action):
            raise TypeError("для конечной группы используйте points")
        mats, _ = self.group.nodes(N)
        return mats @ self.x

    def distance(self, other, n_grid=720):
        y = other.x if isinstance(other, Orbit) else np.asarray(other, float)
        g = self.group
        if isinstance(g, FiniteGroup):
            return float(np.min(np.linalg.norm(self.x[None, :] - g.apply(y), axis=1)))
        if isinstance(g, SO2Action):
            if g.exact:
                return float(abs(np.linalg.norm(self.x) - np.linalg.norm(y)))
            # сетка по углу и уточнение методом Брента вокруг лучшего узла.
            # Сетка не реже 16 узлов на период старшей гармоники exp(i k_max alpha);
            # минимизируется квадрат расстояния: он гладкий и в точке нулевого расстояния.
            from scipy.optimize import minimize_scalar

            def sqdist_at(angle):
                v = self.x - g.rho(angle) @ y
                return float(v @ v)

            n_grid = max(int(n_grid), 16 * max(g.freqs))
            grid = 2 * np.pi * np.arange(n_grid) / n_grid
            a0 = grid[int(np.argmin([sqdist_at(a) for a in grid]))]
            h = 2 * np.pi / n_grid
            # переменная --- сдвиг t от узла a0: допуск Брента ~ sqrt(eps)|t| не зависит от величины угла
            res = minimize_scalar(lambda t: sqdist_at(a0 + t), bounds=(-h, h), method="bounded", options={"xatol": 1e-14})
            return float(np.sqrt(max(min(res.fun, sqdist_at(a0)), 0.0)))
        raise TypeError(type(g))
