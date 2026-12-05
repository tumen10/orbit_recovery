# -*- coding: utf-8 -*-
"""
Fisher information of multi-reference alignment (cyclic group Z_d acting on R^d by shifts).

Model:   Y = G theta + sigma * xi,  G uniform on Z_d,  xi ~ N(0, I_d).
Frame:   by invariance all expectations may be computed with G = I, Y = theta + sigma z.
Notation (paper):
    A = ||theta||^2 / sigma^2,  a = sqrt(A),  u = theta / ||theta||,  rho(h) = <G_h u, u>,
    pi_h(Y) = softmax_h(<G_h theta, Y> / sigma^2)             (posterior of the shift)
    omega(Y) = sum_h pi_h(Y) G_h^T Y,   score = (omega - theta) / sigma^2.
Identity (Theorem 1):
    tr(sigma^2 I(theta)) = d * E[pi_0] + A * E[Q],
    Q = <rho(2H)> - <<rho(H+K)>> - <<rho(2H-K)>> + 2 <<<rho(H+J-K)>>> - <rho(H)>,
    |Q| <= 6 (1 - sum_h pi_h^2),  E[sum_h pi_h^2] = E[pi_0]  (Nishimori).
Everything below is O(d log d) per observation (FFT).
"""
import numpy as np

from .group import xcorr
from .numerics import logsumexp as _lse
from .numerics import softmax_rows

# ----------------------------------------------------------------------------- basics


def posterior(theta, Y, sg):
    return softmax_rows(xcorr(theta, Y) / sg**2)


def omega_from_post(P, Y):
    """omega_i = sum_h P_h Y[i+h]  (= sum_h P_h G_h^T Y)."""
    return np.real(np.fft.ifft(np.conj(np.fft.fft(P, axis=1)) * np.fft.fft(Y, axis=1), axis=1))


def rho_of(theta):
    return xcorr(theta, theta[None, :])[0] / (theta @ theta)


def spike(d):
    """flat-spectrum representative: theta = sqrt(d) e_0 (orbit is orthogonal)."""
    th = np.zeros(d); th[0] = np.sqrt(d)
    return th


def gaussian_signal(d, seed):
    th = np.random.default_rng(seed).standard_normal(d)
    return th * np.sqrt(d) / np.linalg.norm(th)


def sigma_of(d, alpha, norm2=None):
    """sigma^2 = ||theta||^2 / (alpha log d); with ||theta||^2 = d this is d/(alpha log d)."""
    n2 = d if norm2 is None else norm2
    return np.sqrt(n2 / (alpha * np.log(d)))


# ------------------------------------------------------------------ Theorem 1 pieces
def Q_rows(P, rho):
    """Q for each row of the posterior matrix P (m x d), cyclic group."""
    m, d = P.shape
    F = np.fft.fft(P, axis=1)
    Rh = np.fft.fft(rho)                                        # rho is real and even? not assumed
    def pair(c):                                                # sum_m c(m) rho(m)
        return np.real(c) @ rho
    T5 = P @ rho
    idx2 = (2 * np.arange(d)) % d
    T1 = P @ rho[idx2]
    T2 = pair(np.fft.ifft(F * F, axis=1))                       # (pi * pi)(m)
    mu = np.zeros_like(P)
    np.add.at(mu, (slice(None), idx2), P)                       # pushforward under h -> 2h
    T3 = pair(np.fft.ifft(np.fft.fft(mu, axis=1) * np.conj(F), axis=1))   # sum_n mu_n pi_{n-m}
    T4 = pair(np.fft.ifft(F * F * np.conj(F), axis=1))          # ((pi*pi) star pi)(m)
    return T1 - T2 - T3 + 2 * T4 - T5


def identity_mc(theta, sg, N, rng, chunk=4000, with_Q=True):
    """MC estimates (mean, s.e.) of: tr(sigma^2 I), E pi_0, E sum pi^2, E Q, E[1 - sum pi^2]."""
    d = len(theta); rho = rho_of(theta)
    acc = {k: [0.0, 0.0] for k in ("tr", "p", "p2", "Q", "one_minus")}
    left = N
    while left > 0:
        m = min(chunk, left); left -= m
        Y = theta[None, :] + sg * rng.standard_normal((m, d))
        P = posterior(theta, Y, sg)
        W = omega_from_post(P, Y)
        vals = {"tr": np.sum((W - theta) ** 2, axis=1) / sg**2,
                "p": P[:, 0], "p2": np.sum(P**2, axis=1)}
        vals["one_minus"] = 1 - vals["p2"]
        if with_Q:
            vals["Q"] = Q_rows(P, rho)
        for k, v in vals.items():
            acc[k][0] += v.sum(); acc[k][1] += (v**2).sum()
    out = {}
    for k, (s1, s2) in acc.items():
        mu = s1 / N; out[k] = (mu, np.sqrt(max(s2 / N - mu**2, 0) / N))
    return out


# ------------------------------------------------------------ Fisher matrix (spectrum)
def fisher_matrix(theta, sg, N, rng, chunk=4000):
    """sigma^2 I = E[(sigma s)(sigma s)^T] by MC (frame G = I). Returns (M, M_half1, M_half2)."""
    d = len(theta); acc = [np.zeros((d, d)), np.zeros((d, d))]; cnt = [0, 0]; h = 0; left = N
    while left > 0:
        m = min(chunk, left); left -= m
        Y = theta[None, :] + sg * rng.standard_normal((m, d))
        S = (omega_from_post(posterior(theta, Y, sg), Y) - theta) / sg
        acc[h] += S.T @ S; cnt[h] += m; h = 1 - h
    return (acc[0] + acc[1]) / N, acc[0] / cnt[0], acc[1] / cnt[1]


# ------------------------------------------------ planted REM (flat spectrum): exact p


def _log_one_minus_exp_neg_exp(x):
    """log(1 - exp(-e^x)), stable for all real x."""
    out = np.empty_like(x)
    lo = x < -30
    out[lo] = x[lo] - 0.5 * np.exp(x[lo])
    xh = np.minimum(x[~lo], 700.0)
    out[~lo] = np.log(-np.expm1(-np.exp(xh)))
    return out


def _logq_logpsi(t, a, ylim=45.0, dy=0.02, chunk=1500):
    """log q(t) = log E[1 - exp(-e^{t+aV})] and log psi(t) = log E[exp(-e^{t+aV})], V ~ N(0,1).
       Substitution y = t + aV, quadrature on y in [-ylim, ylim] and exact Gaussian tails outside."""
    from scipy.special import log_ndtr
    y = np.arange(-ylim, ylim + dy / 2, dy)
    l1m = _log_one_minus_exp_neg_exp(y.copy()); lex = -np.exp(y)
    lq = np.empty_like(t); lps = np.empty_like(t)
    for s in range(0, len(t), chunk):
        t1 = t[s:s + chunk]
        lw = -0.5 * ((y[None, :] - t1[:, None]) / a)**2 - 0.5 * np.log(2 * np.pi) - np.log(a) + np.log(dy)
        mid_q = _lse(lw + l1m[None, :], axis=1); mid_p = _lse(lw + lex[None, :], axis=1)
        lo_q = t1 + a * a / 2 + log_ndtr((-ylim - t1 - a * a) / a)       # y < -ylim: 1 - e^{-e^y} ~ e^y
        hi_q = log_ndtr((t1 - ylim) / a)                                 # y > ylim : 1 - e^{-e^y} ~ 1
        lo_p = log_ndtr((-ylim - t1) / a)                                # y < -ylim: e^{-e^y} ~ 1
        lq[s:s + chunk] = np.logaddexp(np.logaddexp(mid_q, lo_q), hi_q)
        lps[s:s + chunk] = np.logaddexp(mid_p, lo_p)
    return lq, lps


def rem_logp(logd, alpha, dt=0.05, dtc=0.25, win=(40.0, 8.0), dv_max=0.02, dc_max=0.5, _return_profile=False):
    """Exact (to quadrature error) log p and log(1-p) for the planted REM with d states:
         p = E[ 1 / (1 + S e^{-c}) ],  c = A + a V0,  S = sum_{h=1}^{d-1} e^{a V_h},  V i.i.d. N(0,1),
         A = alpha log d,  a = sqrt(A).
       1/(1+x) = E_T[exp(-x T)], T ~ Exp(1)  =>  K(c) := E_S[1/(1+S e^{-c})] = int e^{t+c-e^{t+c}} Psi(t) dt,
       Psi(t) = E exp(-e^t S) = psi(t)^(d-1).  The t-integral is done on a window [-c-40, -c+8] around the kernel
       peak; the part left of the window equals e^c int_{-inf}^{-c-40} e^t Psi(t) dt up to a factor 1 + O(e^{-40})
       and is taken from a precomputed cumulative integral.  All quantities in log space: logd up to ~1e4."""
    from scipy.special import log_ndtr
    A = alpha * logd; a = np.sqrt(A)
    logdm1 = logd + np.log1p(-np.exp(-logd))
    vstar = max(np.sqrt(2 * logd), (1 - alpha / 2) / np.sqrt(alpha) * np.sqrt(logd) if alpha < 2 else 0.0)
    v_lo, v_hi = -(a + 12.0), vstar + 12.0
    dv = min(dv_max, dc_max / a)
    v = np.arange(v_lo, v_hi + dv / 2, dv); c = A + a * v
    t_min = min(-c.max() - win[0] - 5, -(logd + A / 2) - 60.0); t_max = -c.min() + win[1] + 5
    # x(t) = log(-log Psi(t)) on a coarse grid, then linear interpolation (x is smooth, curvature <= O(1/a^2))
    tc = np.arange(t_min, t_max + dtc, dtc)
    lq, lps = _logq_logpsi(tc, a)
    q = np.exp(np.minimum(lq, 0.0))
    small = lq < np.log(0.5)
    ratio = np.where(q < 1e-12, 1 + q / 2, -np.log1p(-np.minimum(q, 0.5)) / np.maximum(q, 1e-300))
    xs = np.where(small, lq + np.log(ratio), np.log(-np.minimum(lps, -1e-300)))
    xc = logdm1 + xs
    tg = np.arange(t_min, t_max, dt); x = np.interp(tg, tc, xc)
    logPsi = -np.exp(np.minimum(x, 700.0)); log1mPsi = _log_one_minus_exp_neg_exp(x.copy())
    # cumulative left integrals F(i) = int_{-inf}^{tg[i]} e^t Psi,  G(i) = int e^t (1 - Psi)  (rectangle rule)
    lF0 = tg[0]; lG0 = tg[0] + x[0] - np.log(2.0)
    lF = np.logaddexp.accumulate(np.concatenate([[lF0], tg + logPsi + np.log(dt)]))[:-1]
    lG = np.logaddexp.accumulate(np.concatenate([[lG0], tg + log1mPsi + np.log(dt)]))[:-1]
    nwin = int(np.ceil((win[0] + win[1]) / dt)) + 1
    lK = np.empty_like(c); l1mK = np.empty_like(c)
    for s in range(0, len(c), 2000):
        cc = c[s:s + 2000]
        i0 = np.searchsorted(tg, -cc - win[0])
        idx = np.minimum(i0[:, None] + np.arange(nwin)[None, :], len(tg) - 1)
        tt = tg[idx] + cc[:, None]
        lker = tt - np.exp(np.minimum(tt, 700.0)) + np.log(dt)
        lK[s:s + 2000] = np.logaddexp(_lse(lker + logPsi[idx], axis=1), cc + lF[i0])
        l1mK[s:s + 2000] = np.logaddexp(_lse(lker + log1mPsi[idx], axis=1), cc + lG[i0])
    lwv = -0.5 * v**2 - 0.5 * np.log(2 * np.pi) + np.log(dv)
    if _return_profile:
        return v, lwv, lK, l1mK
    lp = np.logaddexp(_lse(lwv + lK), log_ndtr(-v_hi))          # V0 > v_hi: K ~ 1
    l1p = np.logaddexp(_lse(lwv + l1mK), log_ndtr(v_lo))         # V0 < v_lo: 1 - K ~ 1
    return float(lp), float(l1p)


def rem_logpmap(logd, alpha, dv=0.005):
    """log P(MAP picks the planted state) = log E[ Phi(a + V0)^(d-1) ].
       Uses log(-log Phi(x)) = log Phibar(x) + log(1 + Phibar/2 + ...) for x > 0, so that (d-1) Phibar(x)
       is computed without underflow even for d ~ e^1600."""
    from scipy.special import log_ndtr
    A = alpha * logd; a = np.sqrt(A); logdm1 = logd + np.log1p(-np.exp(-logd))
    v = np.arange(-a - 12, np.sqrt(2 * logd) + 12, dv)
    x = a + v
    lbar = log_ndtr(-x)                                     # log Phibar(x)
    pos = x > 0
    lnl = np.empty_like(x)
    pb = np.exp(lbar[pos])
    ratio = np.where(pb < 1e-12, 1 + pb / 2, -np.log1p(-np.minimum(pb, 0.5)) / np.maximum(pb, 1e-300))
    lnl[pos] = lbar[pos] + np.log(ratio)                                   # log(-log(1 - Phibar))
    lnl[~pos] = np.log(-log_ndtr(x[~pos]))
    lpow = -np.exp(np.minimum(logdm1 + lnl, 700.0))
    return float(_lse(-0.5 * v**2 - 0.5 * np.log(2 * np.pi) + np.log(dv) + lpow))


def rem_profile(logd, alpha, **kw):
    """Density of the contribution to p = E[pi_0] over y = V0/sqrt(log d): returns (y, dens_p, dens_1mp),
       each integrating to 1 in y.  dens_p is the profile of the Fisher information (Theorem 1: tr(s^2 I) ~ d p)."""
    v, lwv, lK, l1mK = rem_logp(logd, alpha, _return_profile=True, **kw)
    L = logd; y = v / np.sqrt(L); dy = (v[1] - v[0]) / np.sqrt(L)
    lp = _lse(lwv + lK); l1 = _lse(lwv + l1mK)
    return y, np.exp(lwv + lK - lp) / dy, np.exp(lwv + l1mK - l1) / dy


def rem_logp_old(logd, alpha, nv=6001, nw=1201, nl=4001, vmax=None):
    """Exact (quadrature) log p and log(1-p) for the planted REM with M = d states:
         p = E[ 1 / (1 + S e^{-A - a V0}) ],  S = sum_{h=1}^{d-1} e^{a V_h},  V i.i.d. N(0,1),
         A = alpha log d, a = sqrt(A).
       Representation: 1/(1+x) = P(T > x T') with T,T' ~ Exp(1)  =>  p = E[Psi(l)],
         l = log T - A - a V0,  Psi(l) = E exp(-e^l S) = psi(e^l)^(d-1),  psi(s) = E exp(-s e^{aV}).
       All in log-space, so d may be astronomically large (logd up to ~1e3)."""
    A = alpha * logd; a = np.sqrt(A); dm1_log = np.log(np.expm1(logd)) if logd < 700 else logd
    vm = vmax or max(12.0, 1.2 * (np.sqrt(2 * logd) + a + 3))
    v = np.linspace(-vm, vm, nv); dv = v[1] - v[0]
    logphi = -0.5 * v**2 - 0.5 * np.log(2 * np.pi) + np.log(dv)
    # grid of l on which Psi is tabulated
    lmin = -a * vm - A - 60; lmax = a * vm + 60
    L = np.linspace(lmin, lmax, nl)
    # log q(l) = log E[1 - exp(-e^{l + aV})]
    logq = np.array([_lse(logphi + _log_one_minus_exp_neg_exp(l + a * v)) for l in L])
    q = np.exp(logq)
    # log x = log((d-1) * (-log(1-q))) ;  Psi = exp(-x)
    corr = np.where(q < 1e-8, q / 2, np.log(-np.log1p(-np.minimum(q, 1 - 1e-16)) / np.maximum(q, 1e-300)))
    logx = dm1_log + logq + corr
    logPsi = -np.exp(np.minimum(logx, 700))
    log1mPsi = _log_one_minus_exp_neg_exp(logx)
    # outer expectation over w = log T (Gumbel-min density e^{w - e^w}) and V0
    w = np.linspace(-60, 4, nw); dw = w[1] - w[0]
    logg = w - np.exp(w) + np.log(dw)
    ell = w[:, None] - A - a * v[None, :]
    lw = logg[:, None] + logphi[None, :]
    lp = _lse(lw + np.interp(ell, L, logPsi))
    l1mp = _lse(lw + np.interp(ell, L, log1mPsi))
    return float(lp), float(l1mp)


def rem_p_mc(d, alpha, m, rng, chunk=2**22):
    """Monte-Carlo check of rem_logp: sample S exactly, integrate V0 on a grid."""
    A = alpha * np.log(d); a = np.sqrt(A)
    v = np.linspace(-12, 12, 4001); wv = np.exp(-v**2 / 2); wv /= wv.sum()
    vals = []
    for _ in range(m):
        parts, left = [], d - 1
        while left > 0:
            k = min(chunk, left); left -= k; parts.append(a * rng.standard_normal(k))
        z = np.concatenate(parts); mx = z.max(); lS = mx + np.log(np.exp(z - mx).sum())
        vals.append(np.sum(wv / (1 + np.exp(np.clip(-A - a * v + lS, -700, 700)))))
    vals = np.array(vals)
    return vals.mean(), vals.std() / np.sqrt(m)


# ------------------------------------------------------------- predicted exponents
def f_exp(alpha):
    """p = d^{-f + o(1)} for 0 < alpha < 2."""
    alpha = np.asarray(alpha, float)
    return np.where(alpha <= 2 / 3, 1 - alpha, np.where(alpha < 2, (2 - alpha)**2 / (8 * alpha), 0.0))


def g_exp(alpha):
    """1 - p = d^{-g + o(1)} for alpha > 2."""
    alpha = np.asarray(alpha, float)
    return np.where(alpha <= 2, 0.0, np.where(alpha <= 8, (np.sqrt(alpha) - np.sqrt(2))**2 / 2, alpha / 4 - 1))


def f_map(alpha):
    """P(argmax posterior = truth) = d^{-f_MAP + o(1)} for alpha < 2 (template matching)."""
    alpha = np.asarray(alpha, float)
    return np.where(alpha < 2, (np.sqrt(2) - np.sqrt(alpha))**2 / 2, 0.0)
