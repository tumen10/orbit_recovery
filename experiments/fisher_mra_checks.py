# -*- coding: utf-8 -*-
"""
Reproduces every number, table and figure of fisher_mra_paper.tex.
Needs fisher_mra.py and fisher_mra_figures.py in the same folder; numpy, scipy, matplotlib.

    python fisher_mra_checks.py            # full run, same seeds as the paper (~45 min on a laptop)
    python fisher_mra_checks.py --quick    # every code path with small sizes (~1-2 min), writes to ./quick/
    python fisher_mra_checks.py --output-only [--out DIR]   # tables and figures from existing JSON files

Sections (flags below switch them off):
  [1] quadrature for the planted REM vs direct Monte Carlo               (seconds)
  [2] exponent table to log d = 1600, hard alignment, extrapolation     (~4 min)   -> exponent_table.json
  [3] per-sample bound |Q| <= 8 (1 - sum pi^2)                          (seconds)
  [4] Theorem 1 on the full model, 40 configurations, d = 64..2048       (~17 min)  -> identity.json
  [5] sharp test at d = 16: identity and the intermediate Stein formula (~2.5 min)
  [6] symmetry-reduced Fisher spectra (flat, prime d) + Gaussian d = 256 (~13 min)  -> spectrum.json
  [7] information profile and REM curves                                 (seconds)  -> info_profile.json, rem_curves.json
  [8] LaTeX table rows and the three figures                             (seconds)  -> tables.json, *.png
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from orbitrec import fisher as fm

# ================================ WHAT TO CHANGE ================================
RUN = dict(quad=True, exponents=True, qbound=True, identity=True, d16=True, spectrum=True, profile=True, output=True)
QUICK = "--quick" in sys.argv
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ("quick" if QUICK else ".")
if "--output-only" in sys.argv:          # rebuild tables and figures from existing JSON files in OUT
    RUN = {k: k == "output" for k in RUN}
# ================================================================================
os.makedirs(OUT, exist_ok=True)
J = lambda name: os.path.join(OUT, name)
T0 = time.time()
def stamp(): return f"[{time.time() - T0:.0f}s]"


# ------------------------------------------------------------------ helpers (posterior averages)
def conv(a, b):
    """cyclic convolution along rows: law of H + K for H ~ a, K ~ b"""
    return np.real(np.fft.ifft(np.fft.fft(a, axis=1) * np.fft.fft(b, axis=1), axis=1))


def refl(P):
    """law of -H"""
    return np.roll(P[:, ::-1], 1, axis=1)


def push(P, c):
    """law of c*H mod d"""
    d = P.shape[1]; out = np.zeros_like(P)
    np.add.at(out, (slice(None), (c * np.arange(d)) % d), P)
    return out


def T_stein(P, rho):
    """bracket of the intermediate formula (proof of Theorem 1, before the Nishimori step)"""
    Pi = conv(P, refl(P))
    r1 = Pi @ rho; r2 = push(Pi, 2) @ rho; r3 = conv(conv(P, P), push(P, -2)) @ rho; r4 = conv(Pi, Pi) @ rho
    s1 = conv(push(P, 2), refl(P)) @ rho; s2 = P @ rho; s3 = conv(conv(P, P), refl(P)) @ rho
    return -3 * r1 + r2 - 4 * r3 + 6 * r4 + 2 * s1 + 2 * s2 - 4 * s3


def primitive_root(p):
    fac = [q for q in range(2, p) if (p - 1) % q == 0 and all(q % r for r in range(2, int(q**0.5) + 1))]
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in fac):
            return g


def signal(sig, d):
    return fm.spike(d) if sig == "spike" else fm.gaussian_signal(d, 1000 + d)


# ------------------------------------------------------------------ [1] quadrature vs Monte Carlo
if RUN["quad"]:
    for alpha in (0.2, 0.5, 1.0, 3.0, 6.0):
        for d in ((256,) if QUICK else (256, 4096)):
            lp, l1 = fm.rem_logp(np.log(d), alpha)
            mc, se = fm.rem_p_mc(d, alpha, 40 if QUICK else 400, np.random.default_rng(d + int(10 * alpha) + 1))
            print(f"[1] alpha={alpha} d={d:5d}: quadrature p={np.exp(lp):.5e} (p + (1-p) = {np.exp(lp) + np.exp(l1):.6f})"
                  f"   Monte Carlo {mc:.5e} +- {se:.1e}")
    from scipy.integrate import quad
    from scipy.stats import norm
    for d, a in ((256, 1.0), (4096, 0.5), (64, 1.5)):
        aa = np.sqrt(a * np.log(d))
        q_ = quad(lambda v: norm.pdf(v) * norm.cdf(v + aa)**(d - 1), -np.inf, np.inf, limit=400)[0]
        print(f"[1] hard alignment d={d} alpha={a}: rem_logpmap {np.exp(fm.rem_logpmap(np.log(d), a)):.5f}   scipy quad {q_:.5f}")
    print(stamp())

# ------------------------------------------------------------------ [2] exponent table
if RUN["exponents"]:
    ALPHAS = [round(x, 3) for x in list(np.arange(0.1, 1.95, 0.1)) + [2/3, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0,
                                                                     9.0, 10.0, 12.0, 14.0]]
    LOGD = [25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0]
    if QUICK:
        ALPHAS = [0.5, 1.0, 1.5, 3.0, 6.0]; LOGD = [25.0, 100.0, 200.0, 400.0]
    TAB = []
    for a in sorted(set(ALPHAS)):
        lg = [fm.rem_logp(L, a) for L in LOGD]
        eff = np.array([-(lp if a < 2 else l1) / L for (lp, l1), L in zip(lg, LOGD)])
        Ls = np.array(LOGD[-4:]); X = np.stack([np.ones(4), np.log(Ls) / Ls, 1 / Ls], 1)
        ext = float(np.linalg.lstsq(X, eff[-4:], rcond=None)[0][0])
        row = dict(alpha=a, eff=eff.tolist(), ext=ext, pred=float(fm.f_exp(a) if a < 2 else fm.g_exp(a)), effmap=None, pmap=None)
        if a < 2:
            em = np.array([-fm.rem_logpmap(L, a) / L for L in LOGD])
            row.update(effmap=em.tolist(), pmap=float(fm.f_map(a)),
                       extmap=float(np.linalg.lstsq(X, em[-4:], rcond=None)[0][0]))
        TAB.append(row)
        print(f"[2] alpha={a:6.3f} {'f' if a < 2 else 'g'}: effective " + " ".join(f"{e:.4f}" for e in eff)
              + f" | extrapolated {ext:.4f} | predicted {row['pred']:.4f}"
              + (f" | hard alignment extrap. {row['extmap']:.4f} pred. {row['pmap']:.4f}" if a < 2 else ""), flush=True)
    json.dump(dict(logd=LOGD, rows=TAB), open(J("exponent_table.json"), "w"), indent=1)
    print(stamp())

# ------------------------------------------------------------------ [3] |Q| <= 8 (1 - sum pi^2)
if RUN["qbound"]:
    for sig in ("spike", "gauss"):
        for d in (16, 64, 256):
            th = signal(sig, d); rho = fm.rho_of(th); worst = 0.0
            for alpha in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                sg = fm.sigma_of(d, alpha); rg = np.random.default_rng(3)
                P = fm.posterior(th, th[None, :] + sg * rg.standard_normal((2000 if QUICK else 20000, d)), sg)
                q = fm.Q_rows(P, rho); om = 1 - (P**2).sum(1); ok = om > 1e-12
                worst = max(worst, float(np.max(np.abs(q[ok]) / om[ok])))
            adv = 0.0
            for conc in (0.01, 0.1, 1.0, 10.0):
                P = np.random.default_rng(5).dirichlet(conc * np.ones(d), size=2000 if QUICK else 20000)
                q = fm.Q_rows(P, rho); om = 1 - (P**2).sum(1); ok = om > 1e-12
                adv = max(adv, float(np.max(np.abs(q[ok]) / om[ok])))
            print(f"[3] {sig:5s} d={d:4d}: max |Q|/(1 - sum pi^2): model posteriors {worst:.3f}, random Dirichlet posteriors {adv:.3f}  (bound 8)")
    print(stamp())

# ------------------------------------------------------------------ [4] Theorem 1 on the full model
if RUN["identity"]:
    ID = {}
    grid = ((64, 20_000),) if QUICK else ((64, 800_000), (256, 600_000), (1024, 300_000), (2048, 200_000))
    for d, N in grid:
        for sig in ("spike", "gauss"):
            th = signal(sig, d); eps = float(np.abs(fm.rho_of(th)[1:]).max())
            for alpha in (0.5, 1.0, 1.5, 3.0, 6.0):
                sg = fm.sigma_of(d, alpha); A = float(th @ th / sg**2)
                r = fm.identity_mc(th, sg, N, np.random.default_rng(d * 10 + int(alpha * 10) + (sig == "gauss")))
                lp, _ = fm.rem_logp(np.log(d), alpha)
                ID[f"{sig}_{d}_{alpha}"] = dict(sig=sig, d=d, alpha=alpha, A=A, eps=eps, N=N, rem_p=float(np.exp(lp)),
                                                **{k: [float(v[0]), float(v[1])] for k, v in r.items()})
                z = abs(r["tr"][0] - d * r["p2"][0] - A * r["Q"][0]) / r["tr"][1]
                print(f"[4] {sig:5s} d={d:5d} alpha={alpha}: tr/d={r['tr'][0]/d:.5f}  E pi0={r['p'][0]:.5f}  REM p={np.exp(lp):.5f}"
                      f"  (tr - d E sum pi^2 - A E Q)/se(tr) = {z:.2f}   A*eps={A*eps:.3f}  {stamp()}", flush=True)
    json.dump(ID, open(J("identity.json"), "w"))

# ------------------------------------------------------------------ [5] sharp test at d = 16
if RUN["d16"]:
    reps, m = (4, 20000) if QUICK else (40, 100000)
    for form, seed0 in (("identity (Q)", 1234), ("Stein form", 777)):
        for sig in ("spike", "gauss"):
            d = 16; th = signal(sig, d); rho = fm.rho_of(th)
            for alpha in (1.0, 2.0, 4.0):
                sg = fm.sigma_of(d, alpha); A = th @ th / sg**2; rg = np.random.default_rng(seed0 + int(10 * alpha))
                s1 = s2 = corr = 0.0; n = 0
                for _ in range(reps):
                    Y = th[None, :] + sg * rg.standard_normal((m, d)); P = fm.posterior(th, Y, sg)
                    W = fm.omega_from_post(P, Y)
                    c = A * (fm.Q_rows(P, rho) if form.startswith("identity") else T_stein(P, rho))
                    res = np.sum((W - th)**2, 1) / sg**2 - d * (P**2).sum(1) - c
                    s1 += res.sum(); s2 += (res**2).sum(); corr += c.sum(); n += len(res)
                mu = s1 / n; se = np.sqrt(s2 / n - mu**2) / np.sqrt(n)
                print(f"[5] {form:12s} {sig:5s} alpha={alpha}: correction {corr/n:+.4f}  residual {mu:+.5f} +- {se:.5f}  (z = {mu/se:+.2f})")
    print(stamp())

# ------------------------------------------------------------------ [6] Fisher spectra
if RUN["spectrum"]:
    SP = {}
    flat = ((61, 20_000), (127, 20_000)) if QUICK else ((61, 2_000_000), (127, 1_500_000), (257, 1_200_000), (1021, 400_000))
    for d, N in flat:
        th = fm.spike(d); g = primitive_root(d); powg = np.array([pow(g, k, d) for k in range(d - 1)])
        for alpha in (0.5, 1.0, 1.5, 3.0, 6.0):
            sg = fm.sigma_of(d, alpha)
            M, M1, M2 = fm.fisher_matrix(th, sg, N, np.random.default_rng(7 * d + int(10 * alpha)))
            res = {}
            for tag, Mx in (("all", M), ("h1", M1), ("h2", M2)):
                i = np.arange(1, d)
                gam = np.array([Mx[i, (mm * i) % d].mean() for mm in powg]); mu = np.real(np.fft.fft(gam))
                u = np.ones(d); u[0] = 0; u /= np.linalg.norm(u)
                B = np.array([[Mx[0, 0], Mx[0] @ u], [u @ Mx[:, 0], u @ Mx @ u]]); B = (B + B.T) / 2
                res[tag] = dict(mu=mu[1:].tolist(), block=np.linalg.eigvalsh(B).tolist(), trace=float(np.trace(Mx)))
            p = float(np.exp(fm.rem_logp(np.log(d), alpha)[0]))
            SP[f"spike_{d}_{alpha}"] = dict(d=d, alpha=alpha, N=N, rem_p=p, **res)
            mu = np.array(res["all"]["mu"]); ev = np.concatenate([mu, res["all"]["block"]])
            print(f"[6] flat d={d:5d} alpha={alpha}: P*CR ratio {np.sum(1/ev)/d*p:.3f}   min mu/P {mu.min()/p:.3f}   "
                  f"half-split max|dmu|/P {np.abs(np.array(res['h1']['mu']) - np.array(res['h2']['mu'])).max()/p:.3f}  {stamp()}", flush=True)
    gd, gN = (64, 20_000) if QUICK else (256, 2_000_000)
    th = fm.gaussian_signal(gd, 1000 + gd)
    for alpha in (0.5, 1.0, 1.5, 3.0, 6.0):
        sg = fm.sigma_of(gd, alpha)
        M, M1, M2 = fm.fisher_matrix(th, sg, gN, np.random.default_rng(11 * gd + int(10 * alpha)))
        ev = np.linalg.eigvalsh(M); p = float(np.exp(fm.rem_logp(np.log(gd), alpha)[0]))
        SP[f"gauss_{gd}_{alpha}"] = dict(d=gd, alpha=alpha, N=gN, rem_p=p, eig=ev.tolist(),
                                         eig_h1=np.linalg.eigvalsh(M1).tolist(), eig_h2=np.linalg.eigvalsh(M2).tolist())
        print(f"[6] Gaussian d={gd} alpha={alpha}: bulk eigenvalues / P in [{ev[0]/p:.3f}, {ev[-3]/p:.3f}]  {stamp()}", flush=True)
    json.dump(SP, open(J("spectrum.json"), "w"))

# ------------------------------------------------------------------ [7] profile and REM curves
if RUN["profile"]:
    PROF = {}
    for a in (0.4, 1.0, 1.5):
        for L in (100.0, 400.0, 1600.0):
            y, dp, _ = fm.rem_profile(L, a)
            ypk = np.sqrt(a) if a <= 2/3 else (1 - a/2) / np.sqrt(a)
            keep = np.where(dp > 1e-6 * dp.max())[0]; lo, hi = max(keep[0] - 5, 0), min(keep[-1] + 5, len(y) - 1)
            PROF[f"{a}_{L}"] = [[0.0] + y[lo:hi + 1].tolist() + [1.1], [0.0] + dp[lo:hi + 1].tolist() + [0.0]]
            print(f"[7] alpha={a} log d={L:6.0f}: profile peak {y[np.argmax(dp)]:.4f}, predicted {ypk:.4f}")
    json.dump(PROF, open(J("info_profile.json"), "w"))
    AG = np.round(np.concatenate([np.linspace(0.2, 1.9, 18), np.linspace(2.0, 7.0, 11)]), 3)
    json.dump({"alpha": AG.tolist(), **{str(d): [float(np.exp(fm.rem_logp(np.log(d), a)[0])) for a in AG]
                                        for d in (64, 256, 1024, 2048)}}, open(J("rem_curves.json"), "w"))
    print(stamp())

# ------------------------------------------------------------------ [8] tables and figures
if RUN["output"]:
    need = ["exponent_table.json", "identity.json", "spectrum.json", "info_profile.json", "rem_curves.json"]
    if all(os.path.exists(J(f)) for f in need) and not QUICK:
        ET = json.load(open(J("exponent_table.json"))); TAB, LD = ET["rows"], ET["logd"]
        ID = json.load(open(J("identity.json"))); SP = json.load(open(J("spectrum.json")))
        rows1 = []
        for a_show in (0.2, 0.5, 0.667, 1.0, 1.5, 1.9, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0):
            r = min(TAB, key=lambda x: abs(x["alpha"] - a_show)); e = r["eff"]; kind = "f" if r["alpha"] < 2 else "g"
            mp = f"{r['pmap']:.4f} & {r['extmap']:.4f}" if kind == "f" else r"\multicolumn{2}{c}{---}"
            rows1.append(f"${r['alpha']:g}$ & ${kind}$ & {r['pred']:.4f} & {e[LD.index(100.0)]:.4f} & {e[LD.index(400.0)]:.4f} & "
                         f"{e[LD.index(1600.0)]:.4f} & {r['ext']:.4f} & {mp}\\\\")
        rows2 = []
        for d in (64, 2048):
            for a in (0.5, 1.0, 1.5, 3.0, 6.0):
                s_, g_ = ID[f"spike_{d}_{a}"], ID[f"gauss_{d}_{a}"]
                rows2.append(f"{d} & {a:g} & {s_['rem_p']:.4f} & {s_['tr'][0]/d:.4f} ({s_['tr'][1]/d*1e4:.0f}) & {s_['A']*s_['Q'][0]/d:+.1e} & "
                             f"{g_['tr'][0]/d:.4f} ({g_['tr'][1]/d*1e4:.0f}) & {g_['p'][0]:.4f} & {g_['A']*g_['eps']:.2f}\\\\")
        rows3 = []
        for a in (0.5, 1.0, 1.5, 3.0):
            cells = []
            for d in (61, 127, 257, 1021):
                v = SP[f"spike_{d}_{a}"]; mu = np.array(v["all"]["mu"]); ev = np.concatenate([mu, v["all"]["block"]])
                cells.append(f"{np.sum(1/ev)/d*v['rem_p']:.3f} & {mu.min()/v['rem_p']:.3f}")
            rows3.append(f"{a:g} & " + " & ".join(cells) + "\\\\")
        json.dump(dict(rows1=rows1, rows2=rows2, rows3=rows3), open(J("tables.json"), "w"), indent=1)
        print("[8] table rows written to tables.json")
        import fisher_mra_figures as ff
        ff.minimal_style()
        TABfig = [dict(r, **({} if r["alpha"] < 2 else {"extmap": None})) for r in TAB]
        ff.fig_phase(TABfig, json.load(open(J("info_profile.json"))), ff.panel_letter, fname=J("phase_diagram.png"))
        ff.fig_identity(ID, json.load(open(J("rem_curves.json"))), ff.panel_letter, fname=J("identity_check.png"))
        ff.fig_spectrum(SP, ff.panel_letter, fname=J("fisher_spectrum.png"))
        print("[8] figures written: phase_diagram.png, identity_check.png, fisher_spectrum.png")
    else:
        print("[8] skipped (quick mode or missing inputs)")
print("done", stamp())
