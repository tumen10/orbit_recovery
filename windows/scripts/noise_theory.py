"""Амплитуда угловой части модельных средних для C_4 в R^2 (раздел о большом шуме).
psi_j = A e^{-(r^2+a_j^2)/(2 tau^2)} [I_0(t_j) + 2 sum_m I_{4m}(t_j) cos(4m(phi - beta_j))],  t_j = r a_j / tau^2.
Для каждого sigma: одна выборка n = 8000 (seed 77), центры --- все точки, s по правилу H_2.
Пишет results/noise_theory.json: медиана и 90%-квантиль t_j, медиана отношения 2 I_4(t_j)/I_0(t_j),
а также оценка сверху t^4/192 (из I_nu(t) <= (t/2)^nu I_0(t)/nu!)."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.special import ive
import orbit_windows as ow

theta = np.array([1.0, 0.4]); r = np.linalg.norm(theta); G = ow.rotations_2d(4)
rows = []
for sg in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
    Y = ow.simulate(theta, G, sg, 8000, rng=77)
    s = ow.width_rule(2, sg); tau2 = sg * sg + s * s
    t = r * np.linalg.norm(Y, axis=1) / tau2
    amp = 2 * ive(4, t) / ive(0, t)
    rows.append(dict(sigma=sg, s=s, t_median=float(np.median(t)), t_q90=float(np.quantile(t, 0.9)),
                     amp_median=float(np.median(amp)), amp_q90=float(np.quantile(amp, 0.9)),
                     bound_median=float(np.median(t) ** 4 / 192)))
json.dump(rows, open(os.path.join(os.path.dirname(__file__), "..", "results", "noise_theory.json"), "w"), indent=1)
for r_ in rows:
    print({k: round(v, 6) for k, v in r_.items()})
