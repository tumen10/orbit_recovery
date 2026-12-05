"""orbit_windows --- восстановление орбиты методом локализованных моментов (гауссовы окна).

Обозначения --- как в документе «Восстановление орбиты методом локализованных моментов» (версия 5):
Y_i, theta, G, sigma, phi(y; b, s), Z_j, F(m; b, s), psi_j(x), A(s), tau(s), Q(x).
"""
from .groups import FiniteGroup, SO2Action, rotations_2d, cyclic_shifts, dihedral_2d, rot
from .orbit import Orbit, wrap
from .windows import simulate, width_rule, H_d, log_Z_all_points, log_Z_external, initial_radius
from .model import SumModel, ExactSO2Model, psi_rot2d_series
from .fit import Criterion, levenberg_marquardt
from .procedures import recover_orbit_finite, recover_orbit_so2, choose_N, Result, angle_signal
from .inference import standard_errors, asymptotic_cov, asymptotic_cov_grid
from .baselines import em, em_multistart, fisher_information, invariants_rot2d, invariants_shift, invariants_of_signal, invariants_shift_fit

__version__ = "0.2.0"
from .recovery import recover
