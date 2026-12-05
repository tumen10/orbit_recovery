"""The single ``orbitrec`` implementations must reproduce every original copy found in the paper scripts.

``legacy_reference.py`` holds those copies (unchanged bodies). If one of these tests fails, numbers in the papers
that were produced with the old copy may change.
"""
import numpy as np
import pytest

import legacy_reference as old
from orbitrec import group, numerics, windows
from orbitrec.fisher import _lse as fisher_lse  # same object as numerics.logsumexp

RNG = np.random.default_rng(0)


def rand(d):
    return np.random.default_rng(100 + d).standard_normal(d)


@pytest.mark.parametrize("legacy", [old.orbit_first_order, old.orbit_hd, old.orbit_proof, old.orbit_spokoiny])
def test_orbit(d, legacy):
    th = rand(d)
    np.testing.assert_array_equal(group.orbit(th), legacy(th))
    np.testing.assert_array_equal(group.orbit(th)[3 % d], np.roll(th, 3 % d))


@pytest.mark.parametrize("legacy", [old.reflect_first_order, old.reflect_proof, old.reflect_spokoiny])
def test_reflect(d, legacy):
    th = rand(d)
    np.testing.assert_array_equal(group.reflect(th), legacy(th))


@pytest.mark.parametrize("legacy", [old.xcorr_fisher, old.xcorr_hd])
def test_xcorr(d, legacy):
    th, Y = rand(d), np.random.default_rng(1).standard_normal((9, d))
    np.testing.assert_array_equal(group.xcorr(th, Y), legacy(th, Y))


@pytest.mark.parametrize("legacy", [old.softmax_rows_fisher, old.softmax_rows_hd])
def test_softmax_rows(legacy):
    Z = 30 * np.random.default_rng(2).standard_normal((6, 11))
    np.testing.assert_array_equal(numerics.softmax_rows(Z), legacy(Z))
    np.testing.assert_allclose(numerics.softmax_rows(Z).sum(1), 1.0, rtol=0, atol=1e-14)


def test_logsumexp_matches_all_variants():
    Z = 30 * np.random.default_rng(3).standard_normal((6, 11))
    np.testing.assert_array_equal(numerics.logsumexp(Z, axis=1), old.lse_first_order(Z))
    np.testing.assert_array_equal(numerics.logsumexp(Z, axis=1), old.lse_hd(Z, 1))
    np.testing.assert_array_equal(numerics.logsumexp(Z, axis=0), old.lse_hd(Z, 0))
    np.testing.assert_array_equal(numerics.logsumexp(Z, axis=1), old.lse_fisher(Z, axis=1))
    assert numerics.logsumexp(Z) == old.lse_fisher(Z)
    assert fisher_lse is numerics.logsumexp


@pytest.mark.parametrize("legacy", [old.sample_first_order, old.sample_spokoiny])
def test_sample_matches_scripts_stream_for_stream(d, legacy):
    th = rand(d)
    a = group.sample(th, 0.7, 50, np.random.default_rng(5))
    b = legacy(th, 0.7, 50, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_sample_with_shifts_matches_highdim_variant(d):
    th = rand(d)
    Ya, ka = group.sample(th, 0.7, 50, np.random.default_rng(5), return_shifts=True)
    Yb, kb = old.sample_hd(th, 0.7, 50, np.random.default_rng(5))
    np.testing.assert_array_equal(Ya, Yb)
    np.testing.assert_array_equal(ka, kb)


def test_windows_match_first_order_script(d):
    th, x = rand(d), rand(d)[::-1].copy()
    for s, sg in [(1.0, 1.0), (0.4, 1.3), (2.5, 0.2)]:
        assert windows.psi(th, x, s, sg) == old.psi_first_order(th, x, s, sg)
        np.testing.assert_array_equal(windows.Psi(th, x, s, sg), old.Psi_first_order(th, x, s, sg))
    C = np.random.default_rng(7).standard_normal((5, d))
    np.testing.assert_array_equal(windows.psi_many(th, C, 1.0, 0.8), old.psi_many_first_order(th, C, 1.0, 0.8))


def test_windows_match_proof_script_up_to_rounding(d):
    """Same maths, different argument order and summation order: equal to rounding error."""
    th, x = rand(d), rand(d)[::-1].copy()
    for s, sg in [(1.0, 1.0), (0.4, 1.3)]:
        np.testing.assert_allclose(windows.psi(th, x, s, sg), old.psi_proof(x, th, sigma=sg, s=s), rtol=1e-13)
        np.testing.assert_allclose(
            windows.Psi(th, x, s, sg), old.Psi_proof(x, th, sigma=sg, s=s), rtol=1e-12, atol=1e-15
        )


def test_orbit_distance(d):
    a, b = rand(d), np.roll(rand(d + 0), 2 % d) + 0.1
    assert group.dist_orbit(a, b) == pytest.approx(old.dist_orbit_first_order(a, b), rel=0, abs=1e-15)
    assert group.dist_orbit(a, b) == pytest.approx(old.orbit_distance_spokoiny(a, b), rel=0, abs=1e-15)


@pytest.mark.parametrize("d", [8, 16, 64])
def test_signal_and_sigma_helpers_of_orbit_localization_checks(d):
    from orbitrec.fisher import gaussian_signal, sigma_of
    np.testing.assert_array_equal(gaussian_signal(d, 1000 + d), old.signal_orbit_localization(d))
    for a in (0.5, 1.0, 8.0):
        assert sigma_of(d, a) == old.sigma_of_orbit_localization(d, a)
