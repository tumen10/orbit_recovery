"""Асимптотическая эффективность метода окон: Omega (теорема об асимптотике) против границы Крамера--Рао.
C_4, C_3, C_6 на плоскости, theta = (1; 0,4), центры во всех точках, ширина по правилу H_2(u) = 1 и сетка ширин.
Математические ожидания в Omega --- Монте-Карло по m точкам; H и Sigma усредняются по R независимым
повторам, разброс по повторам даёт погрешность Монте-Карло.
Запуск из корня пакета: PYTHONPATH=. python scripts/efficiency.py  (около 5 минут на одном ядре)
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import orbit_windows as ow
from orbit_windows.inference import _polar_jac

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
THETA = np.array([1.0, 0.4])
m, R = 12000, 4


def omega(M, sigma, s, weight):
    G = ow.rotations_2d(M)
    Hs, Ss, eff_parts = [], [], []
    for k in range(R):
        A = ow.asymptotic_cov(THETA, G, sigma, s, weight, m=m, rng=1000 * k + 7)
        Hs.append(A["H"]); Ss.append(A["Sigma"])
        eff_parts.append(np.diag(A["Omega_polar"]))
    H, S = np.mean(Hs, 0), np.mean(Ss, 0)
    Hi = np.linalg.inv(H)
    Jp = _polar_jac(THETA)
    Op = Jp @ Hi @ S @ Hi @ Jp.T
    parts = np.array(eff_parts)
    return np.diag(Op), parts.std(0, ddof=1) / np.sqrt(R)


def main():
    crb = {c["sigma"]: c for c in json.load(open(os.path.join(RES, "crb.json")))}
    crb2 = {(c["M"], c["sigma"]): c for c in json.load(open(os.path.join(RES, "crb2.json")))}
    out = dict(theta=THETA.tolist(), m=m, R=R, sigma_grid=[], width_grid=[], groups=[])
    t0 = time.time()
    for sg in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        s = float(ow.width_rule(2, sg)); row = dict(sigma=sg, s=s, crb_r=crb[sg]["var_r"], crb_phi=crb[sg]["var_phi"])
        for w in ("identity", "relative"):
            om, se = omega(4, sg, s, w)
            row[w] = dict(omega_r=float(om[0]), omega_phi=float(om[1]), mc_se_r=float(se[0]), mc_se_phi=float(se[1]),
                          eff_r=float(crb[sg]["var_r"] / om[0]), eff_phi=float(crb[sg]["var_phi"] / om[1]))
        out["sigma_grid"].append(row)
        print(f"sigma {sg}: {time.time() - t0:.0f} с", flush=True)
    for sg in (1.0, 2.0):
        for u in (0.3, 0.5, 0.763, 1.0, 1.5):
            s = u * sg; row = dict(sigma=sg, s_over=u)
            for w in ("identity", "relative"):
                om, se = omega(4, sg, s, w)
                row[w] = dict(eff_r=float(crb[sg]["var_r"] / om[0]), eff_phi=float(crb[sg]["var_phi"] / om[1]),
                              rel_mc_r=float(se[0] / om[0]), rel_mc_phi=float(se[1] / om[1]))
            out["width_grid"].append(row)
    for M in (3, 6):
        for sg in (1.0, 2.0):
            c = crb2[(M, sg)]; s = float(ow.width_rule(2, sg)); row = dict(M=M, sigma=sg)
            for w in ("identity", "relative"):
                om, se = omega(M, sg, s, w)
                row[w] = dict(eff_r=float(c["var_r"] / om[0]), eff_phi=float(c["var_phi"] / om[1]),
                              rel_mc_r=float(se[0] / om[0]), rel_mc_phi=float(se[1] / om[1]))
            out["groups"].append(row)
    out["time_s"] = time.time() - t0
    json.dump(out, open(os.path.join(RES, "efficiency.json"), "w"), ensure_ascii=False, indent=1)
    print("готово", out["time_s"])


if __name__ == "__main__":
    main()
