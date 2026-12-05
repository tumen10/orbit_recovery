"""Две законченные процедуры «вход -> выход».

Процедура A (конечная группа)      recover_orbit_finite(Y, group, sigma, ...)
Процедура B (окружность SO(2))     recover_orbit_so2(Y, action, sigma, ...)

Общие шаги:
  1. Центры: по умолчанию все наблюдения, b_j = Y_j (J = n); Z_j --- среднее по i != j.
     Можно передать внешние центры B (заданные независимо от Y) --- тогда Z_j по всем наблюдениям.
  2. Ширина: общая s по правилу H_d(u) = 1, s = sigma sqrt(u), если не задана.
  3. Модель: A --- точная сумма по M элементам (7); B --- формула (10) для поворотов плоскости,
     иначе правило трапеций (9) с числом узлов N по правилу choose_N.
  4. Старты на сфере радиуса r_hat (14). Для C_M в R^2 и для SO(2) используется кодирование
     орбиты: углы стартов --- в фундаментальной области [0, 2 pi/M) (для SO(2) угол не нужен вовсе).
  5. LM из каждого старта; ответ --- точка с наименьшим Q.
  6. Выход: Orbit (канонический представитель, координаты, точки орбиты), Q, статус, все запуски.
"""
import time
import numpy as np
from math import gcd
from scipy.special import ive

from .groups import FiniteGroup, SO2Action
from .orbit import Orbit
from .windows import width_rule, log_Z_all_points, log_Z_external, initial_radius
from .model import SumModel, ExactSO2Model
from .fit import Criterion, levenberg_marquardt


class Result:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return f"Result({self.orbit!r}, Q={self.Q:.6g}, status={self.status}, J={self.J}, s={self.s})"


def _centers_and_Z(Y, centers, s):
    if isinstance(centers, str) and centers == "all":
        return np.asarray(Y, float), log_Z_all_points(Y, s)
    B = np.asarray(centers, float)
    return B, log_Z_external(Y, B, s)


def _run_starts(crit, starts, R_max, record):
    runs = [levenberg_marquardt(crit, x0, R_max, record=record) for x0 in starts]
    best = int(np.argmin([r["Q"] for r in runs]))
    return runs, best


def _second_stage(model, logZ, x1, R_max, weight, record=False):
    """Второй шаг: вес c_j = 1/psi_j(x_1). Возвращает (x, Q, status, crit, run)."""
    if weight == "identity":
        crit = Criterion(model, logZ)
        return x1, crit.value(x1), "first_stage_only", crit, None
    if weight != "relative":
        raise ValueError("weight: 'relative' или 'identity'")
    lp1, _ = model.logpsi_grad(x1)
    crit = Criterion(model, logZ, logc=-lp1)
    run = levenberg_marquardt(crit, x1, R_max, record=record)
    return run["x"], run["Q"], run["status"], crit, run


def recover_orbit_finite(Y, group, sigma, s=None, centers="all", K=10, rng=0, record=False, weight="relative"):
    """Процедура A. Вход: Y (n x d), group --- FiniteGroup, sigma > 0.
    weight: "relative" (по умолчанию) --- два шага: W = I, затем вес c_j^2 = 1/psi_j(x_1)^2 из оценки первого шага;
            "identity" --- только первый шаг (W = I).
    Выход: Result с полями orbit, x_hat (канонический представитель), Q, status, runs, best, starts,
    logZ, model, crit, s, J, r_hat, R_max, time, weight, first (результат первого шага: x, orbit, Q, status)."""
    t0 = time.perf_counter()
    Y = np.asarray(Y, float)
    n, d = Y.shape
    if not isinstance(group, FiniteGroup) or group.d != d:
        raise ValueError("group должна быть FiniteGroup той же размерности, что и данные")
    s = width_rule(d, sigma) if s is None else float(s)
    B, logZ = _centers_and_Z(Y, centers, s)
    model = SumModel(group.mats, np.full(group.M, 1.0 / group.M), B, s, sigma)
    crit = Criterion(model, logZ)
    r_hat = initial_radius(Y, sigma)
    if group.kind == "rot2d":
        ang = (np.arange(K) + 0.5) * (2 * np.pi / group.M_rot) / K
        starts = r_hat * np.c_[np.cos(ang), np.sin(ang)]
    else:
        v = np.random.default_rng(rng).standard_normal((K, d))
        starts = r_hat * v / np.linalg.norm(v, axis=1, keepdims=True)
    R_max = 10 * (r_hat + np.linalg.norm(B, axis=1).max() + np.sqrt(model.tau2.max()))
    runs, best = _run_starts(crit, starts, R_max, record)
    x1 = runs[best]["x"]
    first = dict(x=x1, orbit=Orbit(group, x1), Q=runs[best]["Q"], status=runs[best]["status"])
    x, Q, status, crit2, run2 = _second_stage(model, logZ, x1, R_max, weight, record)
    orb = Orbit(group, x)
    return Result(orbit=orb, x_hat=orb.canonical(), Q=Q, status=status, runs=runs, best=best, starts=starts,
                  logZ=logZ, B=B, model=model, crit=crit2, crit1=crit, s=s, J=len(B), r_hat=r_hat, R_max=R_max,
                  weight=weight, first=first, run2=run2, time=time.perf_counter() - t0)


def choose_N(action, t_max, tol=1e-8, N_min=16, N_cap=4096):
    """Число узлов трапеций для SO(2)-действия.
    Для блока R(k alpha) правило с N узлами точно интегрирует все гармоники, кроме кратных
    N' = N / gcd(k, N); относительная ошибка среднего по этому блоку ~ 2 I_{N'}(t)/I_0(t),
    t = |x_блок| |b_блок| / tau^2.  Берём наименьшее N = 2^m >= N_min, при котором оценка <= tol
    для всех блоков при t = t_max."""
    N = N_min
    while N <= N_cap:
        if all(2 * ive(N // gcd(k, N), t_max) / ive(0, t_max) <= tol for k in action.freqs):
            return N
        N *= 2
    raise ValueError("не удалось выбрать N <= N_cap; уменьшите t_max или увеличьте N_cap")


class _Radial:
    """Обёртка для SO(2) на R^2: орбита кодируется одним радиусом u (x = (u, 0))."""

    def __init__(self, model):
        self.model = model

    def logpsi_grad(self, u):
        lp, g = self.model.logpsi_grad(np.array([u[0], 0.0]))
        return lp, g[:, :1]


def recover_orbit_so2(Y, action, sigma, s=None, centers="all", K=10, rng=0, N=None, tol=1e-8,
                      record=False, weight="relative"):
    """Процедура B. Вход: Y (n x d), action --- SO2Action, sigma > 0.
    Для d = 2 (обычные повороты) орбита --- окружность, кодируется радиусом r >= 0; подгонка по r
    с точной формулой (10). Иначе --- трапеции (9) с N узлами (choose_N) и подгонка по x in R^d;
    вдоль касательной к орбите якобиан вырожден, это гасит демпфирование LM, а ответ
    приводится к каноническому представителю.
    weight --- как в процедуре A ("relative": второй шаг с весом 1/psi_j(x_1)^2).
    Выход: Result (как в процедуре A) и поле N (None для точной формулы)."""
    t0 = time.perf_counter()
    Y = np.asarray(Y, float)
    n, d = Y.shape
    if not isinstance(action, SO2Action) or action.d != d:
        raise ValueError("action должна быть SO2Action той же размерности, что и данные")
    s = width_rule(d, sigma) if s is None else float(s)
    B, logZ = _centers_and_Z(Y, centers, s)
    r_hat = initial_radius(Y, sigma)
    tau2 = sigma ** 2 + s ** 2
    if action.exact:
        model = ExactSO2Model(B, s, sigma)
        crit = Criterion(_Radial(model), logZ)
        starts = (r_hat * np.array([0.5, 1.0, 1.5]))[:, None]
        R_max = 10 * (r_hat + np.linalg.norm(B, axis=1).max() + np.sqrt(tau2))
        runs, best = _run_starts(crit, starts, R_max, record)
        u1 = runs[best]["x"]
        u, Q, status, crit2, run2 = _second_stage(_Radial(model), logZ, u1, R_max, weight, record)
        x1 = np.array([abs(u1[0]), 0.0]); x = np.array([abs(u[0]), 0.0])
        Nq = None
        mdl = model
    else:
        t_max = 2 * r_hat * np.linalg.norm(B, axis=1).max() / tau2
        Nq = choose_N(action, t_max, tol) if N is None else int(N)
        mats, w = action.nodes(Nq)
        mdl = SumModel(mats, w, B, s, sigma)
        crit = Criterion(mdl, logZ)
        v = np.random.default_rng(rng).standard_normal((K, d))
        starts = r_hat * v / np.linalg.norm(v, axis=1, keepdims=True)
        R_max = 10 * (r_hat + np.linalg.norm(B, axis=1).max() + np.sqrt(tau2))
        runs, best = _run_starts(crit, starts, R_max, record)
        x1 = runs[best]["x"]
        x, Q, status, crit2, run2 = _second_stage(mdl, logZ, x1, R_max, weight, record)
    first = dict(x=x1, orbit=Orbit(action, x1), Q=runs[best]["Q"], status=runs[best]["status"])
    orb = Orbit(action, x)
    return Result(orbit=orb, x_hat=orb.canonical(), Q=Q, status=status, runs=runs, best=best, starts=starts,
                  logZ=logZ, B=B, model=mdl, crit=crit2, crit1=crit, s=s, J=len(B), r_hat=r_hat, R_max=R_max,
                  N=Nq, weight=weight, first=first, run2=run2, time=time.perf_counter() - t0)


def angle_signal(res, sigma):
    """Диагностика различимости угла для C_M в R^2 (эвристика, раздел о большом шуме):
    kappa_phi = sqrt(n) * median_j 2 I_M(t_j) / I_0(t_j),  t_j = r_hat ||b_j|| / tau^2.
    Это относительная амплитуда угловой гармоники средних окон в единицах их выборочной погрешности.
    Правило по моделированию на C_3, C_4, C_6 (эвристика): kappa_phi >= 0,4 --- угол определяется;
    0,1 <= kappa_phi < 0,4 --- переходная зона; kappa_phi < 0,1 --- считать угол неопределённым."""
    g = res.orbit.group
    if not (isinstance(g, FiniteGroup) and g.kind == "rot2d"):
        raise NotImplementedError("только для C_M на плоскости")
    r_hat = res.orbit.coords()[0]
    tau2 = sigma ** 2 + res.s ** 2
    t = r_hat * np.linalg.norm(res.B, axis=1) / tau2
    amp = 2 * ive(g.M_rot, t) / ive(0, t)
    n = len(res.logZ)
    return float(np.sqrt(n) * np.median(amp))
