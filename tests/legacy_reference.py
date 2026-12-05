"""Verbatim copies of the original (pre-refactor) helper functions from the paper scripts.

They are kept ONLY as an executable specification: ``test_equivalence.py`` asserts that the single
implementations in ``orbitrec`` reproduce every one of these variants. Function bodies are unmodified;
only the ``def`` line is renamed to record where each copy came from, and docstrings / Russian comments are dropped. Do not import this module from the package.
"""
import numpy as np

SIGMA, S = 1.0, 1.0      # module-level defaults referenced by the original psi/Psi of localized_first_order_proof_checks.py


# --- from first_order_simple_checks.py
def orbit_first_order(th):
    return np.stack([np.roll(th, m) for m in range(len(th))])


# --- from hd_core.py
def orbit_hd(theta):
    d = len(theta)
    return theta[(np.arange(d)[None, :] - np.arange(d)[:, None]) % d]


# --- from localized_first_order_proof_checks.py
def orbit_proof(theta):
    return np.stack([np.roll(theta, g) for g in range(len(theta))])


# --- from spokoiny_localized_checks.py
def orbit_spokoiny(theta):
    return np.stack([np.roll(theta, g) for g in range(len(theta))])


# --- from first_order_simple_checks.py
def reflect_first_order(th):
    return th[(-np.arange(len(th))) % len(th)]


# --- from localized_first_order_proof_checks.py
def reflect_proof(theta):
    return theta[(-np.arange(len(theta))) % len(theta)]


# --- from spokoiny_localized_checks.py
def reflect_spokoiny(theta):
    return theta[(-np.arange(len(theta))) % len(theta)]


# --- from fisher_mra.py
def xcorr_fisher(x, Y):
    return np.real(np.fft.ifft(np.conj(np.fft.fft(x))[None, :] * np.fft.fft(Y, axis=1), axis=1))


# --- from hd_core.py
def xcorr_hd(x, Y):
    return np.real(np.fft.ifft(np.conj(np.fft.fft(x))[None, :]*np.fft.fft(Y, axis=1), axis=1))


# --- from fisher_mra.py
def softmax_rows_fisher(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


# --- from hd_core.py
def softmax_rows_hd(Z):
    Z = Z - Z.max(1, keepdims=True); W = np.exp(Z)
    return W/W.sum(1, keepdims=True)


# --- from first_order_simple_checks.py
def lse_first_order(Z):
    m = Z.max(1, keepdims=True)
    return (m + np.log(np.exp(Z - m).sum(1, keepdims=True)))[:, 0]


# --- from fisher_mra.py
def lse_fisher(x, axis=None):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)), axis=axis)


# --- from hd_core.py
def lse_hd(Z, axis):
    m = Z.max(axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(Z - m).sum(axis))


# --- from first_order_simple_checks.py
def sample_first_order(th, sg, n, rng):
    O = orbit(th)
    return O[rng.integers(0, len(th), n)] + sg * rng.standard_normal((n, len(th)))


# --- from hd_core.py
def sample_hd(theta, sg, m, rng):
    d = len(theta); k = rng.integers(0, d, m)
    return theta[(np.arange(d)[None, :] - k[:, None]) % d] + sg*rng.standard_normal((m, d)), k


# --- from spokoiny_localized_checks.py
def sample_spokoiny(theta, sigma, n, rng):
    return orbit(theta)[rng.integers(0, len(theta), n)] + sigma*rng.standard_normal((n, len(theta)))


# --- from first_order_simple_checks.py
def psi_first_order(th, x, s, sg):
    t2 = sg**2 + s**2
    D = orbit(th) - x
    return (1 + sg**2 / s**2) ** (-len(th) / 2) * np.mean(np.exp(-np.sum(D * D, 1) / (2 * t2)))


# --- from first_order_simple_checks.py
def Psi_first_order(th, x, s, sg):
    t2 = sg**2 + s**2
    D = orbit(th) - x
    w = np.exp(-np.sum(D * D, 1) / (2 * t2))
    return (1 + sg**2 / s**2) ** (-len(th) / 2 - 1) * (w @ D) / len(th)


# --- from first_order_simple_checks.py
def psi_many_first_order(th, C, s, sg):
    t2 = sg**2 + s**2; D = orbit(th)[None, :, :] - C[:, None, :]
    return (1 + sg**2 / s**2) ** (-len(th) / 2) * np.exp(-np.sum(D * D, 2) / (2 * t2)).mean(1)


# --- from first_order_simple_checks.py
def dist_orbit_first_order(a, b):
    return min(np.linalg.norm(a - o) for o in orbit(b))


# --- from localized_first_order_proof_checks.py
def psi_proof(x, theta, sigma=SIGMA, s=S):
    d = len(theta); t2 = sigma**2 + s**2
    return (1 + sigma**2/s**2)**(-d/2)*np.mean(np.exp(-np.sum((orbit(theta) - x)**2, 1)/(2*t2)))


# --- from localized_first_order_proof_checks.py
def Psi_proof(x, theta, sigma=SIGMA, s=S):
    d = len(theta); t2 = sigma**2 + s**2; O = orbit(theta)
    e = np.exp(-np.sum((O - x)**2, 1)/(2*t2))
    return (1 + sigma**2/s**2)**(-d/2 - 1)*np.mean(e[:, None]*(O - x), 0)


# --- from spokoiny_localized_checks.py
def orbit_distance_spokoiny(a, b):
    return min(np.linalg.norm(a - np.roll(b, g)) for g in range(len(b)))


# --- from orbit_localization_checks.py
def signal_orbit_localization(d):
    th = np.random.default_rng(1000 + d).standard_normal(d)
    return th*np.sqrt(d)/np.linalg.norm(th)


# --- from orbit_localization_checks.py
def sigma_of_orbit_localization(d, a):
    return np.sqrt(d/(a*np.log(d)))


# The originals call the module-level name ``orbit``; bind it to the first-order-script variant (all variants are equal).
orbit = orbit_first_order
