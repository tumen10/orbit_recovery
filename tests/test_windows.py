"""Closed-form window responses (Lemma 1.1) against direct Monte Carlo on the MRA model."""
import numpy as np
import pytest

from orbitrec import group, windows

TH = np.array([3.0, 1.0, 0.0, 0.0])
X = np.array([1.0, 0.5, -0.3, 0.2])
N = 400_000


@pytest.mark.parametrize("s, sigma", [(1.0, 1.0), (0.7, 0.5)])
def test_psi_and_Psi_match_monte_carlo(s, sigma):
    Y = group.sample(TH, sigma, N, np.random.default_rng(11))
    K = np.exp(-0.5 * (((Y - X) / s) ** 2).sum(1))
    se = K.std() / np.sqrt(N)
    assert abs(windows.psi(TH, X, s, sigma) - K.mean()) < 5 * se

    V = (Y - X) * K[:, None]
    se_vec = V.std(0) / np.sqrt(N)
    assert np.all(np.abs(windows.Psi(TH, X, s, sigma) - V.mean(0)) < 5 * se_vec)


def test_psi_is_invariant_under_shifting_the_signal():
    for k in range(4):
        assert windows.psi(np.roll(TH, k), X, 1.0, 1.0) == pytest.approx(windows.psi(TH, X, 1.0, 1.0), rel=1e-14)


def test_psi_many_equals_loop_over_centres():
    C = np.random.default_rng(5).standard_normal((6, 4))
    looped = np.array([windows.psi(TH, c, 0.8, 1.2) for c in C])
    np.testing.assert_allclose(windows.psi_many(TH, C, 0.8, 1.2), looped, rtol=1e-13)


def test_reflected_signal_is_separated_by_a_window_but_not_by_power_spectrum():
    """Core claim of the first-order construction: the window sees the orbit, the power spectrum does not."""
    thr = group.reflect(TH)
    np.testing.assert_allclose(np.abs(np.fft.fft(thr)), np.abs(np.fft.fft(TH)), atol=1e-12)
    x = np.array([3.0, 0.0, 0.0, 1.0])
    assert abs(windows.psi(TH, x, 1.0, 1.0) - windows.psi(thr, x, 1.0, 1.0)) > 1e-3
