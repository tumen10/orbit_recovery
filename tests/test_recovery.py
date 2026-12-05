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
    assert not np.any(result.crit.logc)
    assert result.Q == min(r["Q"] for r in result.runs)
    assert np.isclose(result.Q, np.mean((np.exp(result.logZ) - result.model.psi(result.x_hat))**2))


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
