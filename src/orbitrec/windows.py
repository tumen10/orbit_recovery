"""Window (localized test-function) responses for the Gaussian-mixture view of orbit recovery.

For ``Y = G_K theta + sigma * xi`` the orbit points ``G_k theta`` are the centres of an isotropic Gaussian mixture.
With the Gaussian kernel ``K(u) = exp(-|u|^2 / 2)`` and window width ``s`` (centre ``x``), the expectations below are
available in closed form (Lemma 1.1 of the Gaussian-mixture moment-matching manuscript), averaged over the orbit:

    psi(x)  = E K((Y - x) / s)            (scalar)
    Psi(x)  = E (Y - x) K((Y - x) / s)    (vector)
"""
from __future__ import annotations

import numpy as np

from .group import orbit


def psi(theta: np.ndarray, x: np.ndarray, s: float, sigma: float) -> float:
    """``E K((Y - x) / s)`` for the MRA model with signal ``theta`` and noise level ``sigma``."""
    t2 = sigma**2 + s**2
    D = orbit(theta) - x
    return (1 + sigma**2 / s**2) ** (-len(theta) / 2) * np.mean(np.exp(-np.sum(D * D, 1) / (2 * t2)))


def Psi(theta: np.ndarray, x: np.ndarray, s: float, sigma: float) -> np.ndarray:
    """``E (Y - x) K((Y - x) / s)`` (a vector in ``R^d``)."""
    t2 = sigma**2 + s**2
    D = orbit(theta) - x
    w = np.exp(-np.sum(D * D, 1) / (2 * t2))
    return (1 + sigma**2 / s**2) ** (-len(theta) / 2 - 1) * (w @ D) / len(theta)


def psi_many(theta: np.ndarray, C: np.ndarray, s: float, sigma: float) -> np.ndarray:
    """:func:`psi` at several centres at once (the rows of ``C``)."""
    t2 = sigma**2 + s**2
    D = orbit(theta)[None, :, :] - C[:, None, :]
    return (1 + sigma**2 / s**2) ** (-len(theta) / 2) * np.exp(-np.sum(D * D, 2) / (2 * t2)).mean(1)
