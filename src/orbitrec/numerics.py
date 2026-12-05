"""Small numerically stable helpers shared by the library and the experiments.

These are deliberately thin NumPy implementations (not ``scipy.special``) so that results stay
bit-for-bit comparable with the numbers reported in the papers; see ``tests/test_equivalence.py``.
"""
from __future__ import annotations

import numpy as np


def softmax_rows(Z: np.ndarray) -> np.ndarray:
    """Row-wise softmax of a 2-D array, shifted by the row maximum for stability."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def logsumexp(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """``log(sum(exp(x)))`` along ``axis`` (all entries if ``axis`` is None), max-shifted.

    The reduced axis is squeezed out. Unlike :func:`scipy.special.logsumexp` this does not special-case
    infinite entries: a row made only of ``-inf`` yields ``nan``. Callers in this package never pass such rows.
    """
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)), axis=axis)
