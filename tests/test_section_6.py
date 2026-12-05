"""Числа примера § 6 документа Tumen_Orbit_recovery-6 (сдвиг на одну позицию, первый этап, W = I_9).

Выборка: simulate(theta, cyclic_shifts(4), 0.5, 2000, rng=0); эту выборку и показывает § 6 (H_1 = 3, Y_1, Z_1).
Второй этап (вес W_2) в эту версию не входит, его чисел здесь нет.
"""
import numpy as np
import pytest

from orbit_windows import cyclic_shifts, recover, simulate
from orbit_windows.model import SumModel, window_variance

THETA = np.array([3., 1., 0., 0.])
SIGMA, N, S = .5, 2000, 1.
CENTERS = np.array([
    [2, 0, 0, 0], [1.2, 1.6, .1, .2], [-.2, 2.6, .6, .4],
    [.1, .7, 2.4, .5], [.3, -.2, .9, 2.7], [.9, .4, -.4, .5],
    [-.5, .7, 1.5, .2], [.8, .4, 1.1, -.4], [.1, 1.1, .7, 1.8],
])


@pytest.fixture(scope="module")
def example():
    group = cyclic_shifts(4)
    Y, H = simulate(THETA, group, SIGMA, N, rng=0, return_latent=True)
    fit = recover(Y, group, SIGMA, centers=CENTERS, s=S, rng=0)
    return group, Y, H, fit


def test_6_1_orbit_and_first_observation(example):
    group, Y, H, fit = example
    np.testing.assert_equal(group.apply(THETA), [[3, 1, 0, 0], [0, 3, 1, 0], [0, 0, 3, 1], [1, 0, 0, 3]])
    assert H[0] == 3
    np.testing.assert_allclose(Y[0], [1.041829, .448288, 1.101912, 3.365889], atol=5e-7)
    assert round(float(np.exp(-np.sum((Y[0] - CENTERS[0]) ** 2) / 2)), 6) == .001080
    assert round(float(np.exp(fit.logZ[0])), 6) == .070416


def test_6_2_one_model_mean_table_2(example):
    group, _, _, fit = example
    P, D, F = fit.model.terms(THETA, 0)
    np.testing.assert_allclose(D, [2, 14, 14, 10], atol=1e-12)
    np.testing.assert_allclose(F.round(6), [.287571, .002367, .002367, .011722])
    assert round(float(fit.model.psi(THETA)[0]), 6) == .076006
    model_sq = SumModel(group.mats, np.full(4, .25), CENTERS, S / np.sqrt(2), SIGMA)
    V11 = window_variance(model_sq, fit.model, THETA)[0]
    assert round(float(V11), 6) == .023673
    assert round(float(np.sqrt(V11 / N)), 5) == .00344


def test_6_3_one_window_is_not_enough(example):
    _, _, _, fit = example
    x_prime = np.array([3., 0., 0., 1.])
    psi_t, psi_p = fit.model.psi(THETA), fit.model.psi(x_prime)
    np.testing.assert_allclose(psi_t[0], psi_p[0], rtol=1e-14)        # первое окно их не различает
    np.testing.assert_allclose(fit.model.terms(THETA, 1)[1], [3.65, 4.25, 13.05, 10.45], atol=1e-12)
    np.testing.assert_allclose(fit.model.terms(x_prime, 1)[1], [6.45, 2.05, 10.25, 12.65], atol=1e-12)
    assert round(float(psi_t[1]), 6) == .069700 and round(float(psi_p[1]), 6) == .086260


def test_6_4_first_stage_result(example):
    group, _, _, fit = example
    aligned = min(group.apply(fit.x_hat), key=lambda p: np.linalg.norm(p - THETA))
    np.testing.assert_allclose(aligned.round(5), [3.05305, .99758, .02925, .05554])
    assert round(fit.orbit.distance(THETA), 5) == .08222
    assert round(float(fit.model.psi(fit.x_hat)[0]), 6) == .072535
