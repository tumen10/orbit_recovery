"""Регрессионные тесты по разбору кода stage_1: один тест на каждый пункт разбора (номера как в разборе).

Каждый тест на исходной версии stage_1 падал; после исправлений проходит.
"""
import io
import sys
import tokenize
import warnings
from pathlib import Path

import numpy as np
import pytest

from orbit_windows import FiniteGroup, Orbit, SO2Action, cyclic_shifts, recover, simulate
from orbit_windows.fit import Criterion, select_best, solve_damped_least_squares
from orbit_windows.windows import _sqdist

SRC = Path(__file__).resolve().parents[1] / "src" / "orbit_windows"


# 1. f-строка с вложенными двойными кавычками --- SyntaxError на Python < 3.12
def test_01_no_same_quotes_inside_fstrings():
    """Ни в одной f-строке нет вложенной строки с той же кавычкой (синтаксис только Python >= 3.12).

    На Python < 3.12 такой файл не импортируется вовсе; здесь проверка по токенам, чтобы ловить
    это и на новых версиях. В CI пакет дополнительно запускается на Python 3.9 и 3.11.
    """
    if sys.version_info < (3, 12):
        import orbit_windows  # noqa: F401  --- сам импорт и есть проверка
        return
    bad = []
    for path in sorted(SRC.glob("*.py")):
        stack = []
        for tok in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf8")).readline):
            if tok.type == tokenize.FSTRING_START:
                quote = tok.string.lstrip("rRbBfFuU")[0]
                if stack and quote == stack[-1]:
                    bad.append(f"{path.name}:{tok.start[0]}")
                stack.append(quote)
            elif tok.type == tokenize.FSTRING_END:
                stack.pop()
            elif tok.type == tokenize.STRING and stack:
                if tok.string.lstrip("rRbBuU")[0] == stack[-1]:
                    bad.append(f"{path.name}:{tok.start[0]}")
    assert not bad, f"вложенные кавычки того же вида в f-строках: {bad}"


def test_01_repr():
    assert repr(cyclic_shifts(3)) == "FiniteGroup(Z3 (сдвиги), M=3, d=3)"
    assert repr(FiniteGroup([np.eye(2)])) == "FiniteGroup(finite, M=1, d=2)"


# 2. e^{2 zeta} обнуляется при zeta < -372,5, и выбор лучшего старта перестаёт работать
class _Shifted:
    """Модель с log psi, сдвинутым на константу: та же задача, все средние умножены на e^{shift}."""

    def __init__(self, model, shift):
        self.model, self.shift = model, shift

    def logpsi_grad(self, x):
        lp, g = self.model.logpsi_grad(x)
        return lp + self.shift, g


def test_02_best_start_without_underflow():
    group = cyclic_shifts(4)
    Y = simulate([3., 1., 0., 0.], group, .5, 2000, rng=0)
    fit = recover(Y, group, .5, centers=Y[:9] + 1., s=1., K=5, rng=0)
    shifted = Criterion(_Shifted(fit.model, -800.), fit.logZ - 800.)          # zeta < -372,5, та же задача
    assert shifted.scale() == 0.0
    # старты останавливаются после 1, 2, 3, 4 и 200 шагов: значения критерия заведомо разные
    runs = [solve_damped_least_squares(shifted, x0, fit.R_max, max_steps=m)
            for x0, m in zip(fit.starts, (1, 2, 3, 4, 200))]
    plain = [solve_damped_least_squares(fit.crit, x0, fit.R_max, max_steps=m)
             for x0, m in zip(fit.starts, (1, 2, 3, 4, 200))]
    assert all(run["Q"] == 0.0 for run in runs)                               # Q_W обнулился у всех стартов
    np.testing.assert_allclose([r["Q_rel"] for r in runs], [r["Q_rel"] for r in plain], rtol=1e-8)
    assert select_best(runs) == int(np.argmin([r["Q"] for r in plain])) != 0


def test_02_select_best_skips_nan_and_inf():
    runs = [dict(Q_rel=np.nan), dict(Q_rel=.3), dict(Q_rel=np.inf), dict(Q_rel=.1)]
    assert select_best(runs) == 3
    with pytest.raises(ValueError):
        select_best([dict(Q_rel=np.nan), dict(Q_rel=np.inf)])


def test_02_q_rel_is_the_ratio_of_section_5_3():
    group = cyclic_shifts(2)
    Y = simulate([1.2, -.2], group, .3, 200, rng=4)
    W = np.array([[2., .3], [.3, 1.]])
    fit = recover(Y, group, .3, centers=np.eye(2), W=W)
    Z = np.exp(fit.logZ)
    np.testing.assert_allclose(fit.Q_rel, fit.Q / (Z @ W @ Z), rtol=1e-10)


# 3. Для точной формулы на окружности все K стартов (14) равноправны
def test_03_exact_circle_runs_once():
    g = SO2Action([1])
    Y = simulate([1., .5], g, .3, 1000, rng=1)
    fit = recover(Y, g, .3, rng=0)
    assert len(fit.runs) == 1
    assert fit.orbit.distance([1., .5]) < .1


# 4. Переполнение exp(log psi - zeta) в стартовой точке не должно ронять подгонку
def test_04_nonfinite_start_is_skipped():
    g = FiniteGroup([np.eye(2)], name="trivial")
    Y = simulate([40., 0.], g, .1, 200, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # и без предупреждений о переполнении
        fit = recover(Y, g, .1, centers=[[0., 40.]], s=.5, rng=0)
    statuses = [run["status"] for run in fit.runs]
    assert "nonfinite_start" in statuses
    assert fit.status != "nonfinite_start" and np.isfinite(fit.Q_rel)
    assert all(run["Q_rel"] == np.inf for run in fit.runs if run["status"] == "nonfinite_start")


# 5. Расстояние по орбите для SO2Action с высокой частотой
def test_05_distance_high_frequency():
    g = SO2Action([1, 300])
    x = np.array([1., .2, -.4, .7])
    for a in (.123456, 2.5, 5.9):
        assert Orbit(g, x).distance(g.rho(a) @ x) < 1e-6
    y = np.array([.3, -1., .2, .1])
    brute = min(np.linalg.norm(x - g.rho(a) @ y) for a in np.linspace(0, 2 * np.pi, 400001))
    assert abs(Orbit(g, x).distance(y) - brute) < 1e-6


# 6. simulate: понятная ошибка для пары (узлы, веса) и для неверной длины theta
def test_06_simulate_validation():
    with pytest.raises(ValueError, match="FiniteGroup или SO2Action"):
        simulate([1., 0.], SO2Action([1]).nodes(16), .3, 10)
    with pytest.raises(ValueError, match="длины d = 4"):
        simulate([1., 0.], cyclic_shifts(4), .3, 10)


# 7. SO2Action: d0 < 0, пустой список частот, дробные и логические частоты
@pytest.mark.parametrize("freqs, d0", [([], 0), ([1.5], 0), ([True], 0), ([1], -1), ([1], 1.5), ([0], 0)])
def test_07_so2action_validation(freqs, d0):
    with pytest.raises(ValueError):
        SO2Action(freqs, d0)


def test_07_so2action_accepts_integral_floats():
    assert SO2Action([1.0, np.int64(2)], d0=1).d == 5


# 8. Один допуск tol для всех проверок FiniteGroup
def test_08_finite_group_uses_tol_everywhere():
    R = np.diag([-1., -1. + 1e-7])                   # ортогональна лишь с точностью ~1e-7
    with pytest.raises(ValueError):
        FiniteGroup([np.eye(2), R])
    assert FiniteGroup([np.eye(2), R], tol=1e-6).M == 2


# 9. bool вместо целого и неизвестный тип группы
@pytest.mark.parametrize("kw", [dict(K=True), dict(J=True), dict(N=True, group=SO2Action([1, 2]))])
def test_09_bool_is_not_an_integer(kw):
    group = kw.pop("group", cyclic_shifts(4))
    Y = simulate(np.ones(group.d), group, .3, 50, rng=0)
    with pytest.raises(ValueError):
        recover(Y, group, .3, **kw)


def test_09_unknown_group_type():
    Y = simulate([1., 0.], cyclic_shifts(2), .3, 50, rng=0)
    with pytest.raises(ValueError, match="FiniteGroup, SO2Action или пара"):
        recover(Y, object(), .3)


# 10. Квадраты расстояний при большом общем сдвиге данных
def test_10_sqdist_large_offset():
    rng = np.random.default_rng(0)
    A = 1e6 + rng.standard_normal((5, 3)) * 1e-2
    B = 1e6 + rng.standard_normal((7, 3)) * 1e-2
    exact = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(_sqdist(A, B), exact, rtol=1e-6)


# 11. Orbit экспортирован; представитель не канонизирован, но расстояние от него не зависит
def test_11_orbit_exported_and_representative_free():
    g = cyclic_shifts(4)
    x = np.array([3., 1., 0., 0.])
    assert Orbit(g, x).distance(Orbit(g, g.mats[3] @ x)) == 0.0
