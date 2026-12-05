"""Собирает doc/implementation.tex из шаблонов doc/*.tex и чисел results/*.json.
Запуск из корня пакета: python doc/make_doc.py ; затем в doc/: xelatex implementation.tex (3 раза)."""
import os, re, json, math, platform, sys
import numpy as np, scipy

D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, "..", "results")
BE = json.load(open(os.path.join(RES, "base_example.json")))
TS = json.load(open(os.path.join(RES, "tests.json")))
EXS = os.path.join(RES, "exp_summary.json")
EX = json.load(open(EXS)) if os.path.exists(EXS) else None
CRB = json.load(open(os.path.join(RES, "crb.json")))


def f(v, nd=4):
    return f"{v:.{nd}f}".replace(".", "{,}")


def g(v, nd=3):
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if round(abs(m), nd - 1) >= 10:
        m /= 10; e += 1
    if -3 <= e <= 3:
        return f(v, max(nd - 1 - e, 0))
    return f"{m:.{nd - 1}f}".replace(".", "{,}") + rf"\cdot10^{{{e}}}"


def vec(v, nd=4):
    return r"(" + r";\ ".join(f(x, nd) for x in v) + ")"


V = {}
S, W, RS, L1, J1, T1 = BE["setup"], BE["width"], BE["result"], BE["lm_first_step"], BE["jacobian_row1"], BE["window1_terms"]
tests = {c["name"]: c for c in TS["checks"]}
V.update(n_pass=str(TS["n_pass"]), n_tests=str(TS["n"]), t_tests=f(TS["seconds"], 0), numpy=np.__version__,
         z_loo=f(abs(tests["E[Z_j - psi(theta; Y_j)] = 0 без своей точки, z"]["value"]), 2),
         z_self=f(abs(tests["со своей точкой смещение заметно, z"]["value"]), 0),
         t_Z2000=f(BE["time_Z_n2000"], 2),
         r_true=f(RS["coords_true"][0]), phi_true=f(RS["coords_true"][1]),
         s=f(W["s"]), s_over=f(W["s_over_sigma"], 3), tau2=f(W["tau2"]), tau=f(math.sqrt(W["tau2"])), A=f(W["A"]),
         r_hat=f(BE["r_hat"]), R_max=f(BE["R_max"], 2),
         z_mean=f(BE["z_summary"]["mean"], 3), z_sd=f(BE["z_summary"]["sd"], 2), z_frac=f(100 * BE["z_summary"]["frac_abs_gt2"], 1),
         m2=f(BE["z_replicates"]["mean_z2"], 2) + r"\pm" + f(BE["z_replicates"]["se"], 2),
         b1=vec(BE["windows"][0]["b"]), psi1=f(T1["psi"], 5),
         x0=vec(J1["x0"]), psi_x0=f(J1["psi"], 5), jrow=vec(J1["row"], 5), jfd=vec(J1["fd"], 5),
         A11=g(L1["A"][0][0]), A12=g(L1["A"][0][1]), A22=g(L1["A"][1][1]), q1=g(L1["q"][0]), q2=g(L1["q"][1]),
         D1=g(L1["D"][0]), D2=g(L1["D"][1]), delta=vec(L1["delta"]), pred=g(L1["pred"]), Q0=g(L1["Q0"]),
         Q1=g(L1["Q1"]), kappa=f(L1["kappa"], 3), best=str(BE["best"]),
         x_hat=vec(RS["x_hat"]), r_hat_fit=f(RS["coords"][0]), phi_hat=f(RS["coords"][1]), dG=f(RS["d_G"]),
         Q_hat=g(RS["Q_hat"], 4), Q_theta=g(RS["Q_theta"], 4), time=f(RS["time_s"], 2),
         x_hat1=vec(BE["result1"]["x_hat"]), r_hat1=f(BE["result1"]["coords"][0]), phi_hat1=f(BE["result1"]["coords"][1]),
         dG1=f(BE["result1"]["d_G"]), Q_hat1=g(BE["result1"]["Q_hat"], 4), Q_theta1=g(BE["result1"]["Q_theta"], 4),
         steps2=str(RS["steps2"]), se_r=f(BE["se"]["se_r"]), se_phi=f(BE["se"]["se_phi"]),
         se_r_th=f(BE["se_theory"]["se_r"]), se_phi_th=f(BE["se_theory"]["se_phi"]),
         ci_r=f(RS["coords"][0] - 1.96 * BE["se"]["se_r"], 3) + r";\ " + f(RS["coords"][0] + 1.96 * BE["se"]["se_r"], 3),
         ci_phi=f(RS["coords"][1] - 1.96 * BE["se"]["se_phi"], 3) + r";\ " + f(RS["coords"][1] + 1.96 * BE["se"]["se_phi"], 3),
         spread_c=g(BE["starts_spread"]["coords_max_diff"], 2), spread_q=g(BE["starts_spread"]["Q_rel_spread"], 2),
         env=f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
             f"{platform.system()} {platform.machine()}, ноутбук с 8 ядрами")
V["tab_obs"] = "\n".join(rf"{o['i']} & {o['h']} & ${vec(o['Y'])}$ & \\" for o in BE["first_obs"])
V["tab_windows"] = "\n".join(
    rf"{w['j']} & ${vec(w['b'], 3)}$ & {f(w['Z'], 5)} & {f(w['psi_theta'], 5)} & {f(w['se'], 5)} & ${f(w['z'], 2)}$ & {f(w['psi_hat'], 5)}\\"
    for w in BE["windows"])
V["tab_terms"] = "\n".join(rf"{h} & ${vec(p, 2)}$ & {f(d2, 4)} & {f(F, 5)}\\"
                           for h, (p, d2, F) in enumerate(zip(T1["points"], T1["sqdist"], T1["F"])))
V["tab_jac"] = "\n".join(rf"{h} & ${vec(v)}$ & {f(p, 5)}\\" for h, (v, p) in enumerate(zip(J1["GTb_minus_x"], J1["p"])))
V["tab_starts"] = "\n".join(
    rf"{s_['k']} & ${vec(s_['x0'], 3)}$ & $(\hat r,\hat\phi)={vec(s_['coords'], 4)}$ & ${g(s_['Q'], 6)}$ & {s_['steps']} & \code{{{s_['status']}}}\\"
    for s_ in BE["starts"])
V["tab_hist"] = "\n".join(
    rf"{h['step']} & ${vec(h['x'], 5)}$ & ${g(h['Q'], 5)}$ & ${g(h['lam'], 2)}$ & ${g(h['dnorm'], 2) if h['step'] else '-'}$\\"
    for h in BE["history"])

parts = ["implementation_tpl.tex", "part2_procedures.tex", "part2b_eff.tex", "part3_example.tex", "part4_noise.tex", "part4b_compare.tex", "part4c_blind.tex", "part5_end.tex"]
tex = "\n".join(open(os.path.join(D, p), encoding="utf-8").read() for p in parts if os.path.exists(os.path.join(D, p)))
if os.path.exists(os.path.join(D, "noise_values.py")):
    exec(open(os.path.join(D, "noise_values.py"), encoding="utf-8").read())      # дополняет V числами раздела о шуме
if os.path.exists(os.path.join(D, "eff_values.py")):
    exec(open(os.path.join(D, "eff_values.py"), encoding="utf-8").read())
if os.path.exists(os.path.join(D, "blind_values.py")):
    exec(open(os.path.join(D, "blind_values.py"), encoding="utf-8").read())
if os.path.exists(os.path.join(D, "compare_values.py")):
    exec(open(os.path.join(D, "compare_values.py"), encoding="utf-8").read())
missing = sorted(set(re.findall(r"<<(\w+)>>", tex)) - set(V))
if missing:
    print("НЕТ ЗНАЧЕНИЙ:", missing)
tex = re.sub(r"<<(\w+)>>", lambda m: V.get(m.group(1), r"\textbf{??" + m.group(1).replace("_", r"\_") + "}"), tex)
open(os.path.join(D, "implementation.tex"), "w", encoding="utf-8").write(tex)
import shutil, glob
for fp in glob.glob(os.path.join(RES, "fig_*.png")):
    shutil.copy(fp, D)
print("implementation.tex:", len(tex), "символов; подстановок", len(V))
