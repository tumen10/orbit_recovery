"""The cyclic shift group Z_d acting on R^d, and the multi-reference alignment (MRA) observation model.

Conventions
-----------
``G_k`` is the cyclic shift by ``k``: ``(G_k theta)[i] = theta[(i - k) mod d]``, i.e. ``G_k theta = np.roll(theta, k)``.
An observation is ``Y = G_K theta + sigma * xi`` with ``K`` uniform on ``Z_d`` and ``xi ~ N(0, I_d)``.
"""
from __future__ import annotations

import numpy as np


def orbit(theta: np.ndarray) -> np.ndarray:
    """All ``d`` shifts of ``theta`` as a ``d x d`` array; row ``k`` equals ``np.roll(theta, k)``."""
    d = len(theta)
    return theta[(np.arange(d)[None, :] - np.arange(d)[:, None]) % d]


def reflect(theta: np.ndarray) -> np.ndarray:
    """Reflection ``theta[-i mod d]``: same power spectrum as ``theta``, generically a different orbit."""
    return theta[(-np.arange(len(theta))) % len(theta)]


def xcorr(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Cyclic cross-correlation by FFT.

    Returns ``c`` with ``c[r, k] = <G_k x, Y[r]> = sum_i x[i - k] * Y[r, i]`` for every row ``r`` of ``Y``.
    Cost is ``O(d log d)`` per row instead of ``O(d^2)``.
    """
    return np.real(np.fft.ifft(np.conj(np.fft.fft(x))[None, :] * np.fft.fft(Y, axis=1), axis=1))


def sample(theta: np.ndarray, sigma: float, n: int, rng: np.random.Generator, return_shifts: bool = False):
    """Draw ``n`` observations ``Y_i = G_{K_i} theta + sigma * xi_i``.

    The random stream is consumed in a fixed order (shifts first, then noise), so a given ``rng`` state
    reproduces the same data as the original paper scripts. With ``return_shifts=True`` the latent shifts
    ``K`` are returned as well: ``(Y, K)``.
    """
    d = len(theta)
    k = rng.integers(0, d, n)
    Y = theta[(np.arange(d)[None, :] - k[:, None]) % d] + sigma * rng.standard_normal((n, d))
    return (Y, k) if return_shifts else Y


def dist_orbit(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between orbits, ``d_G([a],[b]) = min_k ||a - G_k b||``."""
    return min(np.linalg.norm(a - o) for o in orbit(b))
