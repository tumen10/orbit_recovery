import numpy as np
import pytest

from orbitrec import group


def test_orbit_rows_are_cyclic_shifts(d):
    th = np.random.default_rng(d).standard_normal(d)
    orb = group.orbit(th)
    assert orb.shape == (d, d)
    for k in range(d):
        np.testing.assert_array_equal(orb[k], np.roll(th, k))


def test_reflection_keeps_power_spectrum_but_leaves_generic_orbit():
    th = np.random.default_rng(0).standard_normal(16)
    r = group.reflect(th)
    np.testing.assert_allclose(np.abs(np.fft.fft(r)), np.abs(np.fft.fft(th)), atol=1e-12)
    assert group.dist_orbit(r, th) > 0.1          # generic signal: reflection is not a shift
    assert group.dist_orbit(th, np.roll(th, 5)) == pytest.approx(0.0, abs=1e-12)


def test_reflection_of_symmetric_signal_is_in_orbit():
    th = np.array([2.0, 1.0, 0.5, 0.3, 0.5, 1.0])    # even: th[-i] = th[i]
    np.testing.assert_array_equal(group.reflect(th), th)


def test_xcorr_matches_direct_sum(d):
    rng = np.random.default_rng(1)
    x, Y = rng.standard_normal(d), rng.standard_normal((5, d))
    direct = np.array([[np.dot(np.roll(x, k), y) for k in range(d)] for y in Y])
    np.testing.assert_allclose(group.xcorr(x, Y), direct, atol=1e-12)


def test_sample_noise_free_returns_orbit_points(d):
    th = np.random.default_rng(2).standard_normal(d)
    Y, k = group.sample(th, 0.0, 30, np.random.default_rng(3), return_shifts=True)
    np.testing.assert_array_equal(Y, group.orbit(th)[k])
    assert Y.shape == (30, d) and k.min() >= 0 and k.max() < d


def test_sample_noise_level_and_shift_uniformity():
    d, n = 8, 200_000
    th = np.zeros(d)
    Y, k = group.sample(th, 0.5, n, np.random.default_rng(4), return_shifts=True)
    assert Y.std() == pytest.approx(0.5, rel=0.01)
    counts = np.bincount(k, minlength=d) / n
    np.testing.assert_allclose(counts, 1 / d, atol=0.005)
