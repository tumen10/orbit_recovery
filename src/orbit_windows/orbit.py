"""Представитель, преобразованные точки и расстояние по орбите (§ 1)."""

import numpy as np

from .groups import FiniteGroup, SO2Action


class Orbit:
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
            # сетка по углу и уточнение золотым сечением вокруг лучшего узла
            from scipy.optimize import minimize_scalar

            def distance_at(angle):
                return np.linalg.norm(self.x - g.rho(angle) @ y)

            grid = 2 * np.pi * np.arange(n_grid) / n_grid
            a0 = grid[int(np.argmin([distance_at(a) for a in grid]))]
            h = 2 * np.pi / n_grid
            res = minimize_scalar(distance_at, bounds=(a0 - h, a0 + h), method="bounded", options={"xatol": 1e-12})
            return float(min(res.fun, distance_at(a0)))
        raise TypeError(type(g))
