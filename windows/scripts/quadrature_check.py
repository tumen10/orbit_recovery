"""Детерминированная проверка асимптотической теории для C_M на плоскости (без Монте-Карло).

Все интегралы по плотности наблюдения p_theta считаются на равномерной сетке; свёртка с окном
phi(y; v, s) = exp(-|y - v|^2 / (2 s^2)) --- через БПФ (scipy.signal.fftconvolve).
Считаются:
  H     = E[w(V) a(V) a(V)^T],
  k(y)  = E_V[w(V) a(V) (phi(y; V, s) - psi(theta; V, s))],   Sigma = Cov k(Y),   Omega = H^-1 Sigma H^-1,
  I     = E[grad log p_theta(Y) grad log p_theta(Y)^T]  (информация Фишера),
для w = 1 (первый шаг) и w = psi^-2 (второй шаг); всё в полярных координатах (r, phi) в точке theta.
Проверяет: (1) значения efficiency.json и crb.json (там --- Монте-Карло); (2) предел узких окон
Omega(s) -> I^-1 (утверждение о пределе узких окон).
Запуск из корня пакета: python scripts/quadrature_check.py   (около 2 минут на одном ядре)
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
THETA = np.array([1.0, 0.4])


import orbit_windows as ow


def omega_grid(M, sigma, s, theta=THETA, pts_per_s=6.0, half=9.0):
    out = dict(M=M, sigma=sigma, s=s)
    for w in ("identity", "relative"):
        A = ow.asymptotic_cov_grid(theta, M, sigma, s, w, pts_per_s=pts_per_s, half=half)
        Op, Cp = A["Omega_polar"], A["crb_polar"]
        out[w] = dict(omega_r=float(Op[0, 0]), omega_phi=float(Op[1, 1]), eff_r=float(Cp[0, 0] / Op[0, 0]),
                      eff_phi=float(Cp[1, 1] / Op[1, 1]), mean_k=A["mean_k"])
        out.update(crb_r=float(Cp[0, 0]), crb_phi=float(Cp[1, 1]), n_grid=A["grid"])
    return out


def main():
    t0 = time.time()
    E = json.load(open(os.path.join(RES, "efficiency.json")))
    crb = {c["sigma"]: c for c in json.load(open(os.path.join(RES, "crb.json")))}
    res = dict(theta=THETA.tolist(), sigma_grid=[], width_grid=[], narrow=[], groups=[])
    # (1) та же сетка sigma и ширина A2, что в efficiency.json
    for e in E["sigma_grid"]:
        q = omega_grid(4, e["sigma"], e["s"])
        q["mc"] = {w: dict(eff_r=e[w]["eff_r"], eff_phi=e[w]["eff_phi"], omega_r=e[w]["omega_r"], omega_phi=e[w]["omega_phi"],
                           mc_se_r=e[w]["mc_se_r"], mc_se_phi=e[w]["mc_se_phi"]) for w in ("identity", "relative")}
        q["crb_mc"] = dict(r=crb[e["sigma"]]["var_r"], phi=crb[e["sigma"]]["var_phi"])
        res["sigma_grid"].append(q)
        print(f"sigma {e['sigma']}: {time.time() - t0:.0f} с", flush=True)
    for e in E["width_grid"]:
        q = omega_grid(4, e["sigma"], e["s_over"] * e["sigma"])
        q["s_over"] = e["s_over"]
        q["mc"] = {w: dict(eff_r=e[w]["eff_r"], eff_phi=e[w]["eff_phi"]) for w in ("identity", "relative")}
        res["width_grid"].append(q)
    for e in E["groups"]:
        s = [x["s"] for x in E["sigma_grid"] if x["sigma"] == e["sigma"]][0]
        q = omega_grid(e["M"], e["sigma"], s)
        q["mc"] = {w: dict(eff_r=e[w]["eff_r"], eff_phi=e[w]["eff_phi"]) for w in ("identity", "relative")}
        res["groups"].append(q)
    print(f"сверка с Монте-Карло: {time.time() - t0:.0f} с", flush=True)
    # (2) предел узких окон
    for sg in (1.0, 2.0):
        for u in (1.5, 1.0, 0.763, 0.5, 0.3, 0.2, 0.1, 0.05):
            q = omega_grid(4, sg, u * sg)
            q["s_over"] = u
            res["narrow"].append(q)
            print(f"узкие окна sigma={sg}, s/sigma={u}: {time.time() - t0:.0f} с", flush=True)
    # контроль сходимости квадратуры: удвоенная плотность сетки в двух точках
    res["refine"] = []
    for sg, u in ((1.0, 0.763), (1.0, 0.05)):
        a = omega_grid(4, sg, u * sg, pts_per_s=6.0)
        b = omega_grid(4, sg, u * sg, pts_per_s=12.0)
        res["refine"].append(dict(sigma=sg, s_over=u, rel_diff=max(abs(a[w][k] / b[w][k] - 1) for w in ("identity", "relative")
                                                                        for k in ("omega_r", "omega_phi"))))
    res["time_s"] = time.time() - t0
    json.dump(res, open(os.path.join(RES, "quadrature_check.json"), "w"), ensure_ascii=False, indent=1)
    print("готово", res["time_s"])


if __name__ == "__main__":
    main()
