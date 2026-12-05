"""Одношаговая подгонка по гауссовым окнам для ортогональных действий."""

from types import SimpleNamespace

import numpy as np

from .fit import Criterion, select_best, solve_damped_least_squares
from .groups import FiniteGroup, SO2Action
from .model import ExactSO2Model, SumModel
from .orbit import Orbit
from .windows import initial_radius, log_Z_external, width_rule


def _is_int(v):
    """Целое число, но не bool (bool в Python --- подкласс int)."""
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def recover(Y, group, sigma, *, centers=None, J=None, s=None, K=10, rng=0, N=64, W=None, record=False):
    """Подгонка с фиксированным W (по умолчанию I) для FiniteGroup, SO2Action или пары (узлы, веса).

    Y — массив (n, d). Внешние центры (J, d) задаются независимо от Y.
    Иначе J строк отбираются без возвращения. s — число или массив из J ширин.
    Для своей квадратуры задайте ортогональные узлы (N, d, d) и положительные
    веса с суммой 1. Для такого входа поле orbit равно None.
    """
    Y = np.asarray(Y, float)
    if Y.ndim != 2 or not Y.size or not np.isfinite(Y).all():
        raise ValueError("expected finite nonempty Y of shape (n,d)")
    n, d = Y.shape
    if not np.isfinite(sigma) or sigma <= 0 or not _is_int(K) or K < 1:
        raise ValueError("require sigma > 0 and integer K >= 1")
    gen = np.random.default_rng(rng)
    keep = np.ones(n, dtype=bool)
    if centers is None:
        if J is None:
            J = max(min(max(12, 4*d), 64), 2*d+1)
        if not _is_int(J) or not 0 < J < n:
            raise ValueError("choose 0 < J < n or supply independent centers")
        idx = gen.choice(n, J, replace=False)
        B = Y[idx]
        keep[idx] = False
    else:
        B = np.asarray(centers, float)
        if J is not None or B.ndim != 2 or B.shape[1] != d or not len(B) or not np.isfinite(B).all():
            raise ValueError("supply finite centers (J,d) without J")
    widths = np.broadcast_to(width_rule(d, sigma) if s is None else np.asarray(s, float), (len(B),))
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("widths must be finite and positive")
    data = Y[keep]
    logZ = log_Z_external(data, B, widths)
    radius = initial_radius(data, sigma)
    known = isinstance(group, (FiniteGroup, SO2Action))
    if not known and not (isinstance(group, (tuple, list)) and len(group) == 2):
        raise ValueError("group: FiniteGroup, SO2Action или пара (узлы, веса)")
    if known and group.d != d:
        raise ValueError("group dimension mismatch")
    if isinstance(group, FiniteGroup):
        model = SumModel(group.mats, np.full(group.M, 1/group.M), B, widths, sigma)
    elif isinstance(group, SO2Action) and group.exact:
        model = ExactSO2Model(B, widths, sigma)
    else:
        if known:
            if not _is_int(N) or N < 1:
                raise ValueError("N must be a positive integer")
            nodes, w = group.nodes(N)
        else:
            nodes, w = (np.asarray(a, float) for a in group)
            if (w.ndim != 1 or nodes.shape != (len(w), d, d) or not np.all(w > 0)
                    or not np.isclose(w.sum(), 1, rtol=1e-10, atol=1e-12)
                    or not np.allclose(nodes.swapaxes(1, 2) @ nodes, np.eye(d), atol=1e-9, rtol=1e-9)):
                raise ValueError("expected orthogonal nodes and positive normalized weights")
        model = SumModel(nodes, w, B, widths, sigma)
    crit = Criterion(model, logZ, W=W)
    v = gen.standard_normal((K, d))
    starts = radius * v / np.linalg.norm(v, axis=1, keepdims=True)
    if isinstance(model, ExactSO2Model):
        # psi по формуле (10) зависит только от ||x||, а все старты (14) лежат на окружности радиуса r_hat:
        # они равноправны, поэтому достаточно одного запуска.
        starts = starts[:1]
    bound = 10 * (radius + np.linalg.norm(B, axis=1).max() + np.sqrt(model.tau2.max()))
    runs = [solve_damped_least_squares(crit, start, bound, record=record) for start in starts]
    best = select_best(runs)
    run = runs[best]
    x = run["x"]
    return SimpleNamespace(x_hat=x, orbit=Orbit(group, x) if known else None, Q=run["Q"], Q_rel=run["Q_rel"],
                  status=run["status"], runs=runs, best=best, starts=starts,
                  model=model, B=B, logZ=logZ, J=len(B), s=float(widths[0]) if np.ptp(widths)==0 else widths,
                  fit_indices=np.flatnonzero(keep), crit=crit, r_hat=radius, R_max=bound)
