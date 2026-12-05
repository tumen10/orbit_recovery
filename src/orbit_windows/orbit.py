"""Кодирование орбиты.

Орбита [x] = {g x : g in G} --- то, что определяется данными; сам вектор x --- лишь один
из представителей. Поэтому результат хранится как объект Orbit, который знает:

* points()     --- различные точки орбиты и их веса. Это закон nu_x случайной точки G x
                 (при нетривиальном стабилизаторе точка встречается несколько раз и получает
                 суммарный вес k/M, как в документе после формулы (7));
* canonical()  --- канонический представитель: один и тот же вектор для всех x из [x];
* coords()     --- координаты орбиты. Для C_M в R^2 это (r, phi), r = ||x||,
                 phi in [0, 2 pi / M) --- угол канонического представителя;
* distance()   --- расстояние между орбитами d_G (формула (2)).

Для C_M в R^2 (z = x_1 + i x_2 = r e^{i phi}) орбита однозначно задаётся парой (r, phi mod 2 pi / M),
или, что то же, инвариантами |z|^2 и z^M. Расстояние между орбитами
    d_G^2 = r^2 + r'^2 - 2 r r' cos(Delta),   Delta = расстояние между phi и phi' по модулю 2 pi / M.
"""
import numpy as np
from .groups import FiniteGroup, SO2Action


def wrap(a, period):
    """Приведение угла к [-period/2, period/2)."""
    return (np.asarray(a) + period / 2) % period - period / 2


class Orbit:
    def __init__(self, group, x):
        self.group = group
        self.x = np.asarray(x, float).copy()

    # ---------- закон nu_x ----------
    def points(self, tol=1e-9):
        """Различные точки орбиты и веса (сумма весов 1). Только для конечной группы."""
        if not isinstance(self.group, FiniteGroup):
            raise TypeError("для непрерывной группы орбита бесконечна; используйте sample_points")
        P = self.group.apply(self.x)
        pts, w = [], []
        for p in P:
            for k, q in enumerate(pts):
                if np.linalg.norm(p - q) < tol * (1 + np.linalg.norm(p)):
                    w[k] += 1
                    break
            else:
                pts.append(p)
                w.append(1)
        return np.array(pts), np.array(w, float) / self.group.M

    def stabilizer_order(self):
        _, w = self.points()
        return int(round(w[0] * self.group.M))

    def sample_points(self, N=360):
        """Точки rho(2 pi l / N) x непрерывной орбиты (для рисунков)."""
        return np.array([self.group.rho(2 * np.pi * l / N) @ self.x for l in range(N)])

    # ---------- канонический представитель и координаты ----------
    def canonical(self):
        g = self.group
        if isinstance(g, FiniteGroup) and g.kind == "rot2d":
            r, phi = self.coords()
            return r * np.array([np.cos(phi), np.sin(phi)])
        if isinstance(g, FiniteGroup):
            # общий случай: лексикографический максимум среди точек орбиты (с округлением)
            P = g.apply(self.x)
            keys = [tuple(np.round(p, 9)) for p in P]
            return P[int(max(range(len(P)), key=lambda i: keys[i]))]
        if isinstance(g, SO2Action):
            if g.exact:
                return np.array([np.linalg.norm(self.x), 0.0])
            # поворачиваем так, чтобы первый ненулевой блок имел угол 0;
            # при частоте k_1 > 1 таких поворотов k_1 --- выбираем лексикографический максимум
            for l, k in enumerate(g.freqs):
                i = g.d0 + 2 * l
                blk = self.x[i:i + 2]
                if np.linalg.norm(blk) > 1e-12:
                    a0 = -np.arctan2(blk[1], blk[0]) / k
                    cands = [g.rho(a0 + 2 * np.pi * m / k) @ self.x for m in range(k)]
                    keys = [tuple(np.round(c, 9)) for c in cands]
                    return cands[int(max(range(k), key=lambda m: keys[m]))]
            return self.x.copy()
        raise TypeError(type(g))

    def coords(self):
        """Для C_M в R^2: (r, phi), phi in [0, 2 pi/M). Для SO(2) на R^2: (r,)."""
        g = self.group
        if isinstance(g, FiniteGroup) and g.kind == "rot2d":
            r = float(np.linalg.norm(self.x))
            phi = float(np.arctan2(self.x[1], self.x[0]) % (2 * np.pi / g.M_rot)) if r > 0 else 0.0
            return r, phi
        if isinstance(g, SO2Action) and g.exact:
            return (float(np.linalg.norm(self.x)),)
        raise NotImplementedError("координаты орбиты заданы для C_M и SO(2) на плоскости")

    # ---------- расстояние между орбитами ----------
    def distance(self, other, n_grid=720):
        y = other.x if isinstance(other, Orbit) else np.asarray(other, float)
        g = self.group
        if isinstance(g, FiniteGroup) and g.kind == "rot2d":
            r1, p1 = self.coords()
            r2, p2 = Orbit(g, y).coords()
            dlt = wrap(p1 - p2, 2 * np.pi / g.M_rot)
            return float(np.sqrt(max(r1 * r1 + r2 * r2 - 2 * r1 * r2 * np.cos(dlt), 0.0)))
        if isinstance(g, FiniteGroup):
            return float(np.min(np.linalg.norm(self.x[None, :] - g.apply(y), axis=1)))
        if isinstance(g, SO2Action):
            if g.exact:
                return float(abs(np.linalg.norm(self.x) - np.linalg.norm(y)))
            # сетка по углу и уточнение золотым сечением вокруг лучшего узла
            from scipy.optimize import minimize_scalar
            f = lambda a: np.linalg.norm(self.x - g.rho(a) @ y)
            grid = 2 * np.pi * np.arange(n_grid) / n_grid
            a0 = grid[int(np.argmin([f(a) for a in grid]))]
            h = 2 * np.pi / n_grid
            res = minimize_scalar(f, bounds=(a0 - h, a0 + h), method="bounded", options={"xatol": 1e-12})
            return float(min(res.fun, f(a0)))
        raise TypeError(type(g))

    def __repr__(self):
        try:
            c = self.coords()
            return f"Orbit({self.group!r}, coords={tuple(round(v, 6) for v in c)})"
        except NotImplementedError:
            return f"Orbit({self.group!r}, canonical={np.round(self.canonical(), 6)})"
