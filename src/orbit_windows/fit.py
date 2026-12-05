"""Критерий и демпфированная подгонка по § 5.3."""

import numpy as np


class Criterion:
    """Q(x) = (Z - psi(x))^T W (Z - psi(x)). По умолчанию W = I."""

    def __init__(self, model, log_z, W=None):
        self.model = model
        self.log_z = np.asarray(log_z, float)
        self.zeta = float(np.max(self.log_z))
        self.z_scaled = np.exp(self.log_z - self.zeta)
        self.factor = None
        if W is not None:
            W = np.asarray(W, float)
            j = len(self.log_z)
            if W.shape != (j, j) or not np.isfinite(W).all() or not np.allclose(W, W.T):
                raise ValueError("W must be a finite symmetric matrix of shape (J,J)")
            try:
                self.factor = np.linalg.cholesky(W).T
            except np.linalg.LinAlgError as err:
                raise ValueError("W must be positive definite") from err

    def residual_jac(self, x):
        log_psi, grad_log_psi = self.model.logpsi_grad(x)
        with np.errstate(over="ignore", invalid="ignore"):   # переполнение ловится проверкой конечности
            psi_scaled = np.exp(log_psi - self.zeta)
            residual = self.z_scaled - psi_scaled
            jacobian = -psi_scaled[:, None] * grad_log_psi
            if self.factor is not None:
                residual = self.factor @ residual
                jacobian = self.factor @ jacobian
        return residual, jacobian

    def value(self, x):
        residual, _ = self.residual_jac(x)
        return float(residual @ residual) * self.scale()

    def scale(self):
        """e^{2 zeta}: переводит масштабированный критерий в Q_W. При zeta < -372 равен 0.0 в float64,
        поэтому старты сравниваются по масштабированному критерию, а не по Q_W."""
        return np.exp(2 * self.zeta)

    def norm2_BZ(self):
        """||B e^{-zeta} Z||^2 = e^{-2 zeta} Z^T W Z > 0: делитель относительного критерия § 5.3."""
        bz = self.z_scaled if self.factor is None else self.factor @ self.z_scaled
        return float(bz @ bz)


def solve_damped_least_squares(crit, x0, R_max, lam0=1e-3, max_steps=200, lam_max=1e20, record=False):
    x = np.asarray(x0, float).copy()
    r, H = crit.residual_jac(x)
    with np.errstate(over="ignore", invalid="ignore"):
        Q = float(r @ r)
    if not (np.isfinite(Q) and np.isfinite(H).all()):
        # например, exp(log psi - zeta) переполнился в стартовой точке: такой старт не используем
        hist = [dict(step=0, x=x.copy(), Q=np.inf, lam=lam0, dnorm=0.0, kappa=np.nan)] if record else None
        return dict(x=x, Q=np.inf, Q_scaled=np.inf, Q_rel=np.inf, status="nonfinite_start", steps=0, history=hist)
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
                    with np.errstate(over="ignore", invalid="ignore"):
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
    # Q_scaled = e^{-2 zeta} Q_W не обнуляется; Q_rel = Q_W / Z^T W Z --- отношение из § 5.3
    return dict(x=x, Q=Q * crit.scale(), Q_scaled=Q, Q_rel=Q / crit.norm2_BZ(),
                status=status, steps=steps, history=hist)


def select_best(runs):
    """Номер запуска с наименьшим Q_rel = Q_W / Z^T W Z (тот же порядок, что у Q_W, § 5.3).

    По Q_W сравнивать нельзя: при zeta < -372,5 множитель e^{2 zeta} равен 0.0 и все Q_W равны нулю.
    NaN и +inf не выбираются; если конечных значений нет --- ValueError.
    """
    rel = np.array([run["Q_rel"] for run in runs], float)
    rel[~np.isfinite(rel)] = np.inf
    if not np.isfinite(rel).any():
        raise ValueError("ни один старт не дал конечного критерия: проверьте центры и ширины окон")
    return int(np.argmin(rel))
