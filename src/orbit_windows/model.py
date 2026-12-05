"""Модельные средние psi_j(x) и якобиан J_psi(x).

F(m; b, s) = A(s) exp(-||m - b||^2 / (2 tau(s)^2)),  tau^2 = sigma^2 + s^2,  A = (s^2/tau^2)^{d/2}   (5)
psi(x; b, s) = sum_l w_l F(g_l x; b, s)                                                         (7), (8)
grad_x log psi_j = (1/tau_j^2) sum_l p_jl(x) (g_l^T b_j - x),  p_jl = w_l F(g_l x)/sum_l' ...    §5.2
Все вычисления --- в логарифмах (log-sum-exp), так что далёкие окна не округляются до нуля.

SumModel: конечная группа (узлы = элементы группы, веса 1/M) или квадратура по непрерывной группе
(узлы rho(2 pi l/N), веса 1/N).  ExactSO2Model: повороты плоскости, формула (10) с I_0.
"""
import numpy as np
from scipy.special import logsumexp, ive


class SumModel:
    def __init__(self, mats, weights, B, s, sigma):
        self.mats = np.asarray(mats, float)
        self.logw = np.log(np.asarray(weights, float))
        self.B = np.asarray(B, float)
        J, d = self.B.shape
        self.s = np.broadcast_to(np.asarray(s, float), (J,)).copy()
        self.sigma = float(sigma)
        self.tau2 = sigma ** 2 + self.s ** 2
        self.logA = d / 2 * np.log(self.s ** 2 / self.tau2)
        # g_l^T b_j для всех l, j: строка b_j^T g_l, массив (N, J, d)
        self.GTB = np.einsum("ja,lab->ljb", self.B, self.mats)
        self.J, self.d = J, d

    def logpsi_grad(self, x):
        """log psi_j(x) и grad_x log psi_j(x): массивы (J,) и (J, d)."""
        diff = self.GTB - np.asarray(x, float)[None, None, :]            # g_l^T b_j - x
        e = self.logw[:, None] - (diff * diff).sum(-1) / (2 * self.tau2[None, :])
        L = logsumexp(e, axis=0)
        p = np.exp(e - L[None, :])
        grad = np.einsum("lj,ljd->jd", p, diff) / self.tau2[:, None]
        return self.logA + L, grad

    def psi(self, x):
        return np.exp(self.logpsi_grad(x)[0])

    def psi_jac(self, x):
        lp, g = self.logpsi_grad(x)
        p = np.exp(lp)
        return p, p[:, None] * g

    def terms(self, x, j):
        """Разложение psi_j(x) по узлам: точки g_l x, ||g_l x - b_j||^2, F(g_l x; b_j, s_j)."""
        P = self.mats @ np.asarray(x, float)
        D = ((P - self.B[j]) ** 2).sum(1)
        F = np.exp(self.logA[j] - D / (2 * self.tau2[j]))
        return P, D, F


class ExactSO2Model:
    """Повороты плоскости SO(2): psi_j(x) = A_j exp(-(r^2 + a_j^2)/(2 tau_j^2)) I_0(r a_j / tau_j^2)  (10)."""

    def __init__(self, B, s, sigma):
        self.B = np.asarray(B, float)
        J, d = self.B.shape
        if d != 2:
            raise ValueError("точная формула (10) --- только для d = 2")
        self.s = np.broadcast_to(np.asarray(s, float), (J,)).copy()
        self.sigma = float(sigma)
        self.tau2 = sigma ** 2 + self.s ** 2
        self.logA = np.log(self.s ** 2 / self.tau2)
        self.a = np.linalg.norm(self.B, axis=1)
        self.J, self.d = J, d

    def logpsi_grad(self, x):
        x = np.asarray(x, float)
        r = np.linalg.norm(x)
        t = r * self.a / self.tau2
        lp = self.logA - (r - self.a) ** 2 / (2 * self.tau2) + np.log(ive(0, t))
        if r == 0:
            return lp, np.zeros((self.J, 2))
        ratio = ive(1, t) / ive(0, t)                                   # I_1/I_0
        grad = (-x[None, :] + (ratio * self.a)[:, None] * (x / r)[None, :]) / self.tau2[:, None]
        return lp, grad

    def psi(self, x):
        return np.exp(self.logpsi_grad(x)[0])

    def psi_jac(self, x):
        lp, g = self.logpsi_grad(x)
        p = np.exp(lp)
        return p, p[:, None] * g


def psi_rot2d_series(x, b, s, sigma, M, kmax=40):
    """C_M в R^2 через ряд Якоби--Ангера (документ, утверждение о рядах):
    psi = A exp(-(r^2 + a^2)/(2 tau^2)) [ I_0(t) + 2 sum_{k>=1} I_{kM}(t) cos(kM(phi - beta)) ],
    t = r a / tau^2, (r, phi) и (a, beta) --- полярные координаты x и b."""
    x, b = np.asarray(x, float), np.asarray(b, float)
    tau2 = sigma ** 2 + s ** 2
    r, a = np.linalg.norm(x), np.linalg.norm(b)
    phi, beta = np.arctan2(x[1], x[0]), np.arctan2(b[1], b[0])
    t = r * a / tau2
    ser = ive(0, t) + 2 * sum(ive(k * M, t) * np.cos(k * M * (phi - beta)) for k in range(1, kmax + 1))
    return (s * s / tau2) * np.exp(-(r - a) ** 2 / (2 * tau2)) * ser


def window_variance(model_sq, model, x):
    """V_jj(x) = Var_x phi_j(Y) = psi(x; b_j, s_j/sqrt 2) - psi_j(x)^2 (phi^2 --- окно ширины s/sqrt 2)."""
    return model_sq.psi(x) - model.psi(x) ** 2
