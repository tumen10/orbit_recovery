"""Четыре проверки реализации из § 5.5 документа Tumen_Orbit_recovery-6."""
import numpy as np
import pytest

from orbit_windows import FiniteGroup, SO2Action, cyclic_shifts, simulate
from orbit_windows.model import ExactSO2Model, SumModel, window_variance
from orbit_windows.windows import log_Z_external


def F(m, b, s, sigma):
    """F(m; b, s) по формуле (5)."""
    d = len(m)
    tau2 = sigma ** 2 + s ** 2
    return (s ** 2 / tau2) ** (d / 2) * np.exp(-np.sum((m - b) ** 2) / (2 * tau2))


def finite_model(group, B, s, sigma):
    return SumModel(group.mats, np.full(group.M, 1 / group.M), B, s, sigma)


# 1а. Группа из одной матрицы I_d: psi_j(x) = F(x; b_j, s_j)
def test_1_identity_group_gives_F():
    rng = np.random.default_rng(1)
    d, J, sigma = 3, 5, .7
    B, s, x = rng.standard_normal((J, d)), rng.uniform(.5, 2, J), rng.standard_normal(d)
    model = finite_model(FiniteGroup([np.eye(d)]), B, s, sigma)
    np.testing.assert_allclose(model.psi(x), [F(x, B[j], s[j], sigma) for j in range(J)], rtol=1e-13)


# 1б. Конечная группа: psi_j(g x) = psi_j(x)
@pytest.mark.parametrize("group", [cyclic_shifts(4), cyclic_shifts(5),
                                   FiniteGroup([np.eye(2), -np.eye(2), [[0, -1], [1, 0]], [[0, 1], [-1, 0]]])])
def test_1_invariance_under_the_group(group):
    rng = np.random.default_rng(2)
    B, x = rng.standard_normal((7, group.d)), rng.standard_normal(group.d)
    model = finite_model(group, B, 1., .5)
    for g in group.mats:
        np.testing.assert_allclose(model.psi(g @ x), model.psi(x), rtol=1e-12)


# 2. Столбцы якобиана против центральных разностей (при квадратуре --- те же узлы)
@pytest.mark.parametrize("kind", ["finite", "quadrature", "exact"])
def test_2_jacobian_vs_central_differences(kind):
    rng = np.random.default_rng(3)
    if kind == "finite":
        g = cyclic_shifts(4)
        model = finite_model(g, rng.standard_normal((6, 4)), .9, .5)
    elif kind == "quadrature":
        nodes, w = SO2Action([1, 2]).nodes(64)
        model = SumModel(nodes, w, rng.standard_normal((6, 4)), .9, .5)
    else:
        model = ExactSO2Model(rng.standard_normal((6, 2)), .9, .5)
    x = rng.standard_normal(model.d)
    _, jac = model.psi_jac(x)
    t = 1e-6
    for a in range(model.d):
        u = np.eye(model.d)[a]
        fd = (model.psi(x + t * u) - model.psi(x - t * u)) / (2 * t)
        np.testing.assert_allclose(jac[:, a], fd, rtol=1e-6, atol=1e-10)


# 3а. Z_j совпадает с прямой суммой по данным (формула (4))
def test_3_Z_vs_direct_sum():
    g = cyclic_shifts(4)
    Y = simulate([3., 1., 0., 0.], g, .5, 2000, rng=0)
    B, s = np.random.default_rng(4).standard_normal((5, 4)), np.array([.7, 1., 1.3, .9, 1.1])
    direct = [np.mean(np.exp(-np.sum((Y - B[j]) ** 2, 1) / (2 * s[j] ** 2))) for j in range(5)]
    np.testing.assert_allclose(np.exp(log_Z_external(Y, B, s)), direct, rtol=1e-12)


# 3б. На синтетике Z_j - psi_j(theta) --- порядка стандартной ошибки sqrt(V_jj(theta) / n_I)
def test_3_Z_minus_psi_on_the_scale_of_the_standard_error():
    g, theta, sigma, n, s = cyclic_shifts(4), np.array([3., 1., 0., 0.]), .5, 20000, 1.
    rng = np.random.default_rng(5)
    B = (g.mats[rng.integers(0, 4, 30)] @ theta) + sigma * rng.standard_normal((30, 4))
    Y = simulate(theta, g, sigma, n, rng=6)
    model = finite_model(g, B, s, sigma)
    model_sq = finite_model(g, B, s / np.sqrt(2), sigma)        # phi^2 --- окно ширины s / sqrt(2)
    z = (np.exp(log_Z_external(Y, B, s)) - model.psi(theta)) / np.sqrt(window_variance(model_sq, model, theta) / n)
    assert np.max(np.abs(z)) < 4.5
    assert .3 < np.mean(z ** 2) < 2.0                              # масштаб разброса верный, без смещения


# 4. Квадратура: результат при N и 2N; точная формула против квадратуры
def test_4_quadrature_N_vs_2N():
    rng = np.random.default_rng(7)
    B, x = 1.5 * rng.standard_normal((6, 4)), rng.standard_normal(4)
    g = SO2Action([1, 2])
    psi = [SumModel(*g.nodes(N), B, .8, .5).psi(x) for N in (64, 128)]
    np.testing.assert_allclose(psi[0], psi[1], rtol=1e-10)


def test_4_exact_formula_vs_quadrature():
    rng = np.random.default_rng(8)
    B, x = 1.5 * rng.standard_normal((6, 2)), rng.standard_normal(2)
    exact = ExactSO2Model(B, .8, .5)
    quad = SumModel(*SO2Action([1]).nodes(128), B, .8, .5)
    np.testing.assert_allclose(quad.psi(x), exact.psi(x), rtol=1e-12)
    np.testing.assert_allclose(quad.psi_jac(x)[1], exact.psi_jac(x)[1], rtol=1e-10, atol=1e-14)
