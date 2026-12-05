"""Fisher information of MRA: identities and limits stated in the papers."""
import numpy as np
import pytest

from orbitrec import fisher, highdim


@pytest.mark.parametrize("d, alpha", [(16, 1.0), (32, 0.5), (32, 2.0)])
def test_theorem1_identity_trace(d, alpha):
    """tr(sigma^2 I) = d E[pi_0] + A E[Q],  A = ||theta||^2 / sigma^2  (Monte-Carlo, 5 combined standard errors)."""
    th = fisher.gaussian_signal(d, 1000 + d)
    sg = fisher.sigma_of(d, alpha)
    out = fisher.identity_mc(th, sg, 40_000, np.random.default_rng(5))
    A = (th @ th) / sg**2
    lhs, se_l = out["tr"]
    rhs = d * out["p"][0] + A * out["Q"][0]
    se_r = np.hypot(d * out["p"][1], A * out["Q"][1])
    assert abs(lhs - rhs) < 5 * np.hypot(se_l, se_r)


def test_nishimori_identity_E_sum_pi_squared_equals_E_pi0():
    d = 32
    th = fisher.gaussian_signal(d, 1000 + d)
    out = fisher.identity_mc(th, fisher.sigma_of(d, 1.0), 40_000, np.random.default_rng(6), with_Q=False)
    (p, se_p), (p2, se_p2) = out["p"], out["p2"]
    assert abs(p - p2) < 5 * np.hypot(se_p, se_p2)


@pytest.mark.parametrize("d, alpha", [(256, 1.0), (1024, 0.5)])
def test_rem_quadrature_matches_direct_monte_carlo(d, alpha):
    p_quad = float(np.exp(fisher.rem_logp(np.log(d), alpha)[0]))
    p_mc, se = fisher.rem_p_mc(d, alpha, 200, np.random.default_rng(9))
    assert abs(p_quad - p_mc) < 5 * se


def test_small_noise_limit_sigma2_times_fisher_is_identity():
    """When shifts are identifiable the latent shift carries no ambiguity: sigma^2 I(theta) -> I_d."""
    d, sg = 8, 0.1
    th = fisher.gaussian_signal(d, 1008)
    info, half1, half2, hit, miss = highdim.fisher(th, sg, 40_000, np.random.default_rng(3), chunk=5_000)
    assert hit == 1.0 and miss < 1e-6
    np.testing.assert_allclose(sg**2 * info, np.eye(d), atol=0.05)
    np.testing.assert_allclose(half1, half2, atol=0.1 / sg**2)        # the two half-sample estimates agree


def test_highdim_fisher_is_symmetric_psd():
    d = 8
    th = fisher.gaussian_signal(d, 1008)
    info = highdim.fisher(th, 1.0, 20_000, np.random.default_rng(1), chunk=5_000)[0]
    np.testing.assert_allclose(info, info.T, atol=1e-12)
    assert np.linalg.eigvalsh(info).min() > -1e-10


def test_known_shift_sample_size_formula():
    th = fisher.gaussian_signal(16, 1016)
    assert highdim.nstar_known(th, 2.0, eps=0.3) == pytest.approx(16 * 4.0 / (0.09 * (th @ th)))
