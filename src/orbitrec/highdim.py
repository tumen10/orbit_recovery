"""High dimension: localization along the orbit versus ball windows and moments of degree <= 3.

Model: Y = G_k theta + sigma * xi,  G_k = cyclic shift by k (G_k theta = roll(theta, k)),  k ~ U(Z_d).
All group convolutions are done by FFT, so d = 128 and above is cheap.
"""
import itertools

import numpy as np

from . import group
from .group import orbit, xcorr
from .numerics import logsumexp as _lse
from .numerics import softmax_rows


# ------------------------------------------------------------------ model
def sample(theta, sg, m, rng):
    """``m`` observations and their latent shifts: returns ``(Y, k)`` (see :func:`orbitrec.group.sample`)."""
    return group.sample(theta, sg, m, rng, return_shifts=True)


def omega(x, Y, s2):
    """Linear statistic localized along the orbit, with template x and temperature s2:
         omega_x(y) = sum_k pi_k(y) G_k^T y,   pi_k(y) = K((y - G_k x)/s) / sum_l K((y - G_l x)/s)
                                                  = softmax_k(<G_k x, y>/s^2)   (since ||G_k x|| = ||x||).
       Returns (omega, pi)."""
    P = softmax_rows(xcorr(x, Y)/s2)
    W = np.real(np.fft.ifft(np.conj(np.fft.fft(P, axis=1))*np.fft.fft(Y, axis=1), axis=1))   # sum_k P_k Y[i+k]
    return W, P


def score(theta, Y, sg):
    """exact score of the mixture: (omega_theta(Y; s^2 = sigma^2) - theta)/sigma^2"""
    return (omega(theta, Y, sg**2)[0] - theta)/sg**2


# ------------------------------------------------------------ Fisher information
def fisher(theta, sg, N, rng, chunk=20_000):
    """I = E[s s^T] by Monte Carlo; also the fraction of observations whose posterior points to the true shift,
       and E[1 - pi_true] (mean posterior mass on wrong shifts). The two half-sample estimates are for control.
       Observations are processed in chunks that alternate between the two halves; if ``N <= chunk`` the second half
       is empty and its estimate is NaN (with a RuntimeWarning)."""
    d = len(theta); acc = [np.zeros((d, d)), np.zeros((d, d))]; cnt = [0, 0]; hit = 0.0; miss = 0.0; left = N; h = 0
    while left > 0:
        m = min(chunk, left); left -= m
        Y, k = sample(theta, sg, m, rng)
        W, P = omega(theta, Y, sg**2)
        S = (W - theta)/sg**2
        acc[h] += S.T @ S; cnt[h] += m; h = 1 - h
        hit += np.sum(P.argmax(1) == k); miss += np.sum(1 - P[np.arange(m), k])
    I = (acc[0] + acc[1])/(cnt[0] + cnt[1])
    return I, acc[0]/cnt[0], acc[1]/cnt[1], hit/N, miss/N


def nstar_from_cov(V, theta, eps=0.3):
    return np.trace(V)/(eps**2*(theta @ theta))


def nstar_known(theta, sg, eps=0.3):
    """shifts known: V = sigma^2 I_d"""
    return len(theta)*sg**2/(eps**2*(theta @ theta))


# ----------------------------------------- fixed template: GMoM on omega_x
def fixed_template(theta, x, sg, N, rng, s2=None, chunk=20_000):
    """Asymptotic covariance of the exactly identified GMoM estimator based on the statistic omega_x
       (d equations E_theta omega_x(Y) = mean omega_x(Y_i)):  V = D^-1 Cov(omega_x) D^-T,
       D = d/dtheta E_theta omega_x(Y) = E[omega_x(Y) s_theta(Y)^T]  (score identity)."""
    d = len(theta); s2 = sg**2 if s2 is None else s2
    m1 = np.zeros(d); m2 = np.zeros((d, d)); Dm = np.zeros((d, d)); left = N
    while left > 0:
        m = min(chunk, left); left -= m
        Y, _ = sample(theta, sg, m, rng)
        Wx = omega(x, Y, s2)[0]; S = score(theta, Y, sg)
        m1 += Wx.sum(0); m2 += Wx.T @ Wx; Dm += Wx.T @ S
    m1 /= N; C = m2/N - np.outer(m1, m1); Dm /= N
    Di = np.linalg.inv(Dm)
    return Di @ C @ Di.T, m1


# -------------------------------------------- moments of degree <= 3 (full basis)
def canon_multisets(d, deg):
    out, seen = [], set()
    for ks in itertools.combinations_with_replacement(range(d), deg):
        if sum(ks) % d: continue
        a = tuple(sorted(ks)); c = tuple(sorted((-k) % d for k in ks)); key = min(a, c)
        if key not in seen:
            seen.add(key); out.append((key, a == c))
    return out


def poly_basis(d):
    B = {q: canon_multisets(d, q) for q in (1, 2, 3)}
    idx = {q: np.array([k for k, _ in B[q]]) for q in B}
    sc = {q: np.array([s for _, s in B[q]]) for q in B}
    return idx, sc


def poly_feat(Y, basis):
    idx, sc = basis; F = np.fft.fft(Y, axis=1); cols = []
    for q in (1, 2, 3):
        pr = np.prod(F[:, idx[q]], axis=2)                   # m x n_q
        cols.append(pr.real); cols.append(pr.imag[:, ~sc[q]])
    return np.concatenate(cols, 1)


def poly_mean(theta, sg, basis):
    """exact E[feature]: noise corrections only for frequency pairs (a, -a); E[xi_a xi_b] = sigma^2 d [a+b=0]"""
    idx, sc = basis; d = len(theta); T = np.fft.fft(theta); nv = sg**2*d; cols = []
    for q in (1, 2, 3):
        I = idx[q]; val = np.prod(T[I], axis=1).astype(complex)
        if q == 2:
            val = val + nv*((I[:, 0] + I[:, 1]) % d == 0)
        if q == 3:
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                val = val + nv*T[I[:, c]]*((I[:, a] + I[:, b]) % d == 0)
        cols.append(val.real); cols.append(val.imag[~sc[q]])
    return np.concatenate(cols)


def poly_info(theta, sg, N, rng, basis=None, chunk=10_000, h=1e-2):
    """efficient GMM on moments of degree <= 3: I_3 = J^T S^-1 J, S = Monte-Carlo covariance of the features"""
    d = len(theta); basis = poly_basis(d) if basis is None else basis
    f = lambda t: poly_mean(t, sg, basis)
    J = np.stack([(-f(theta + 2*h*e) + 8*f(theta + h*e) - 8*f(theta - h*e) + f(theta - 2*h*e))/(12*h)
                  for e in np.eye(d)], 1)
    p = J.shape[0]; s1 = np.zeros(p); s2 = np.zeros((p, p)); left = N
    while left > 0:
        m = min(chunk, left); left -= m
        Fm = poly_feat(sample(theta, sg, m, rng)[0], basis)
        s1 += Fm.sum(0); s2 += Fm.T @ Fm
    S = s2/N - np.outer(s1/N, s1/N)
    sc_ = np.sqrt(np.diag(S)); Sn = S/np.outer(sc_, sc_); Jn = J/sc_[:, None]
    w, V = np.linalg.eigh(Sn); keep = w > 1e-12*w.max()
    return Jn.T @ ((V[:, keep]/w[keep]) @ V[:, keep].T) @ Jn, p, int(keep.sum())


# ---------------------------------------------- ball windows (Spokoiny-type statistics)


def ball_info(theta, sg, X, s, rtol=1e-12):
    """Efficient GMM on J scalar windows K((Y - x_j)/s), computed in logarithms:
       statistics are normalised by their mean, Sigma~_ij = E K_i K_j/(E K_i E K_j) - 1, D~_j = grad log E K_j."""
    d = len(theta); O = orbit(theta); M = d; t2 = sg**2 + s**2; t2b = sg**2 + s**2/2
    D2 = ((O[None, :, :] - X[:, None, :])**2).sum(2)                      # J x M
    la = -d/2*np.log1p(sg**2/s**2); lab = -d/2*np.log1p(2*sg**2/s**2)
    lg = la + _lse(-D2/(2*t2), 1) - np.log(M)                            # log E K_j
    Wt = softmax_rows(-D2/(2*t2))                                          # orbit weights
    GtX = np.stack([X[:, (np.arange(d) + k) % d] for k in range(M)], 1)   # J x M x d : G_k^T x_j = roll(x_j, -k)
    Dn = (np.einsum('jk,jkd->jd', Wt, GtX) - theta)/t2                    # grad_theta log E K_j
    J = len(X); LR = np.empty((J, J))
    for i in range(J):
        mid = (X[i][None, :] + X)/2
        Dm = ((O[None, :, :] - mid[:, None, :])**2).sum(2)
        LR[i] = -((X[i] - X)**2).sum(1)/(4*s**2) + lab + _lse(-Dm/(2*t2b), 1) - np.log(M) - lg[i] - lg
    Sn = np.exp(LR) - 1.0
    w, V = np.linalg.eigh(Sn); keep = w > rtol*w.max()
    return Dn.T @ ((V[:, keep]/w[keep]) @ V[:, keep].T) @ Dn, int(keep.sum()), w.max()/w[keep].min()
