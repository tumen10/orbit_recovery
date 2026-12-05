"""Критерий и метод Левенберга--Марквардта (§5.3).

Критерий с весом W = I, нормированный на число окон:
    Q(x) = (1/J) sum_j (Z_j - psi_j(x))^2,     r(x) = (Z - psi(x)) / sqrt(J),   H(x) = -J_psi(x)/sqrt(J).
Для устойчивости к очень малым средним Z и psi делятся на e^zeta, zeta = max_j log Z_j (§5.2);
Q возвращается в исходном масштабе.

Шаг LM: (A + lam D) delta = -q, A = H^T H, q = H^T r, pred = delta^T (lam D delta - q)   (16).
Правила (как в документе): lam_0 = 1e-3; D_aa = max(m_a, 1e-12 max(max_b m_b, 1e-300)), m_a ---
наибольшее A_aa на стартовой и принятых точках; шаг вне шара радиуса R_max отвергается;
при kappa = (||r||^2 - ||r_new||^2)/pred > 0 шаг принимается, lam *= max(1/3, 1 - (2 kappa - 1)^3);
при отказе lam *= nu, nu = 2, 4, 8, ... (сброс до 2 после принятого шага).

Статусы остановки:
  "linear_converged"  ||H delta_0||^2 <= 1e-12 max(||r||^2, 1e-300): линейная модель не обещает уменьшения;
  "small_step"        ||delta|| <= 1e-10 (||x_new|| + 1e-10) после принятого шага;
  "max_steps"         200 принятых шагов;
  "damping_overflow"  lam >= 1e20 без принятого шага (нет направления уменьшения в шаре).
"""
import numpy as np


class Criterion:
    """Q(x) = (1/J) sum_j c_j^2 (Z_j - psi_j(x))^2  (c_j = 1 при W = I).

    logc --- логарифмы множителей c_j (None: все c_j = 1). Второй шаг метода использует
    c_j = 1/psi_j(x_1), x_1 --- оценка первого шага (вес 1/psi^2, см. документ).
    Для устойчивости к очень малым средним всё делится на e^zeta, zeta = max_j (log Z_j + log c_j).
    """

    def __init__(self, model, logZ, logc=None):
        self.model = model
        self.logZ = np.asarray(logZ, float)
        self.J = len(self.logZ)
        self.logc = np.zeros(self.J) if logc is None else np.asarray(logc, float)
        self.zeta = float(np.max(self.logZ + self.logc))
        self.Zt = np.exp(self.logZ + self.logc - self.zeta)

    def residual_jac(self, x):
        lp, g = self.model.logpsi_grad(x)
        pt = np.exp(lp + self.logc - self.zeta)
        r = (self.Zt - pt) / np.sqrt(self.J)
        H = -(pt[:, None] * g) / np.sqrt(self.J)
        return r, H

    def value(self, x):
        r, _ = self.residual_jac(x)
        return float(r @ r) * np.exp(2 * self.zeta)

    def scale(self):
        return np.exp(2 * self.zeta)


def levenberg_marquardt(crit, x0, R_max, lam0=1e-3, max_steps=200, lam_max=1e20, record=False):
    x = np.asarray(x0, float).copy()
    r, H = crit.residual_jac(x)
    Q = float(r @ r)
    m = np.diag(H.T @ H).copy()
    lam = lam0
    hist = [dict(step=0, x=x.copy(), Q=Q * crit.scale(), lam=lam, dnorm=0.0, kappa=np.nan)] if record else None
    steps, status = 0, None
    while status is None:
        A, q = H.T @ H, H.T @ r
        d0 = np.linalg.lstsq(H, -r, rcond=None)[0]
        if float(np.sum((H @ d0) ** 2)) <= 1e-12 * max(Q, 1e-300):
            status = "linear_converged"
            break
        D = np.diag(np.maximum(m, 1e-12 * max(m.max(), 1e-300)))
        nu = 2.0
        while True:
            try:
                delta = np.linalg.solve(A + lam * D, -q)
            except np.linalg.LinAlgError:
                delta = None
            accepted = False
            if delta is not None:
                pred = float(delta @ (lam * D @ delta - q))
                xn = x + delta
                if np.linalg.norm(xn) <= R_max and pred > 0:
                    rn, Hn = crit.residual_jac(xn)
                    Qn = float(rn @ rn)
                    kappa = (Q - Qn) / pred
                    if np.isfinite(Qn) and kappa > 0:
                        accepted = True
            if accepted:
                lam *= max(1 / 3, 1 - (2 * kappa - 1) ** 3)
                break
            lam *= nu
            nu *= 2
            if lam >= lam_max:
                status = "damping_overflow"
                break
        if status is not None:
            break
        x, r, H, Q = xn, rn, Hn, Qn
        m = np.maximum(m, np.diag(H.T @ H))
        steps += 1
        if record:
            hist.append(dict(step=steps, x=x.copy(), Q=Q * crit.scale(), lam=lam,
                             dnorm=float(np.linalg.norm(delta)), kappa=float(kappa)))
        if np.linalg.norm(delta) <= 1e-10 * (np.linalg.norm(x) + 1e-10):
            status = "small_step"
        elif steps >= max_steps:
            status = "max_steps"
    return dict(x=x, Q=Q * crit.scale(), status=status, steps=steps, history=hist)
