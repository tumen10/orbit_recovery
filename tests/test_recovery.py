import numpy as np
import pytest

from orbit_windows import SO2Action, cyclic_shifts, recover, simulate


def test_shift():
    g = cyclic_shifts(4)
    x = np.array([3., 1., 0., 0.])
    np.testing.assert_equal(g.mats @ x, [np.roll(x, h) for h in range(4)])
    y = simulate(x, g, .5, 2000, rng=42)
    result = recover(y, g, .5, rng=7)
    assert result.J == 16 and len(result.fit_indices) == 1984
    assert result.orbit.distance(x) < .2
    assert result.crit.factor is None
    assert result.Q == min(r["Q"] for r in result.runs)
    assert np.isclose(result.Q, np.sum((np.exp(result.logZ) - result.model.psi(result.x_hat))**2))


def test_circle_and_nodes():
    g = SO2Action([1])
    y = simulate([1., 0.], g, .3, 400, rng=1)
    kw = dict(centers=np.eye(2), s=[.5, .6], K=3)
    a = recover(y, g, .3, **kw)
    b = recover(y, g.nodes(128), .3, **kw)
    assert b.orbit is None and len(a.fit_indices) == len(y)
    np.testing.assert_allclose(a.model.psi(a.x_hat), b.model.psi(a.x_hat), atol=1e-12)
    assert a.orbit.distance([1., 0.]) < .2
    with pytest.raises(ValueError):
        recover(y, (np.zeros((1, 2, 2)), [1]), .3)


def test_harmonics():
    g = SO2Action([1, 2])
    y = simulate([1., 0., .4, .3], g, .3, 100, rng=2)
    fit = recover(y, g, .3, K=2, N=64)
    assert len(fit.model.mats) == 64 and np.isfinite(fit.Q)


def test_fixed_weight_and_jacobian():
    group = cyclic_shifts(2)
    theta = np.array([1.2, -0.2])
    Y = simulate(theta, group, .3, 200, rng=4)
    W = np.array([[2., .3], [.3, 1.]])
    fit = recover(Y, group, .3, centers=np.eye(2), W=W)
    psi, jac = fit.model.psi_jac(theta)
    delta = 1e-5 * np.eye(2)[0]
    finite_difference = (fit.model.psi(theta + delta) - fit.model.psi(theta - delta)) / 2e-5
    np.testing.assert_allclose(jac[:, 0], finite_difference, atol=1e-9)
    np.testing.assert_allclose(fit.model.psi(group.mats[1] @ theta), psi, atol=1e-12)
    error = np.exp(fit.logZ) - fit.model.psi(fit.x_hat)
    np.testing.assert_allclose(fit.Q, error @ W @ error, atol=1e-12)
    np.testing.assert_allclose(fit.orbit.points(), group.apply(fit.x_hat))
    with pytest.raises(ValueError, match="positive definite"):
        recover(Y, group, .3, centers=np.eye(2), W=np.ones((2, 2)))
