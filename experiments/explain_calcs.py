# -*- coding: utf-8 -*-
# EN: All calculations of explain_fisher_mra.tex (boxes "Compute 1" ... "Compute 12"); writes explain_numbers.tex and explain_data.json (about 40 s).
"""
Все расчёты пояснительной записки explain_fisher_mra.tex (рамки «Считаем 1» ... «Считаем 12»).

    python explain_calcs.py

Строки вывода с меткой [N] --- числа рамки «Считаем N» и записывает их в
  explain_numbers.tex  --- макросы LaTeX со всеми числами и строками таблиц (записка делает \\input),
  explain_data.json    --- массивы для двух новых рисунков (explain_figures.py).
Нужны рядом: fisher_mra.py и результаты статьи identity.json, spectrum.json, exponent_table.json
(из fisher_mra_data.zip) и orbit_localization_results.json. Время: около полуминуты. Зёрна фиксированы.

Обозначения как в статье: (G_h x)_i = x_{i-h} (циклический сдвиг), Y = G_S theta + sigma xi,
A = ||theta||^2 / sigma^2, alpha = A / log d, P = E pi_0 --- вероятность выравнивания.
"""
import os, sys, json, math, time
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from orbitrec import fisher as fm

T0 = time.time()
NUM, DATA = {}, {}


def put(name, s):
    """макрос \\name с текстом s (в имени только буквы)"""
    assert name.isalpha() and name not in NUM, name
    NUM[name] = s
    return s


def fx(x, n=2):
    return f"{x:.{n}f}"


def sci(x, n=2):
    """1.8e6 -> 1.8\\cdot10^{6} (для математического режима)"""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    if round(abs(m), n - 1) >= 10:
        m /= 10
        e += 1
    ms = f"{m:.{n-1}f}"
    if e == 0:
        return ms
    return f"10^{{{e}}}" if ms == "1.0" and n == 2 else f"{ms}\\cdot10^{{{e}}}"


def integ(x):
    """14737 -> 14\\,737"""
    return f"{int(round(x)):,}".replace(",", "\\,")


def num(x, sig=3):
    """число для таблиц: обычная запись в [0.001, 10^5), иначе научная"""
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e5:
        digits = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
        return f"{x:.{digits}f}"
    return f"${sci(x, sig)}$"


def sig3(x):
    """округление до трёх значащих цифр (для чисел с погрешностью Монте-Карло около 1%)"""
    return round(x, -int(math.floor(math.log10(abs(x)))) + 2)


def vec(v, n=2):
    return "(" + ",\\ ".join(f"{x:.{n}f}" for x in v) + ")"


def cpx(z, n=0):
    im = f"{abs(z.imag):.{n}f}"
    return f"{z.real:.{n}f}{'+' if z.imag >= 0 else '-'}{'' if im == '1' else im}i"


def G(x, h):
    return np.roll(x, h)            # G_h x


def GT(y, h):
    return np.roll(y, -h)           # G_h^T y


def stamp():
    return f"[{time.time() - T0:.0f} c]"


# ======================================================================= [6] порог alpha = 2
d = 1024; L = math.log(d)
put("xThrD", integ(d)); put("xThrLogd", fx(L, 2)); put("xThrAtwo", fx(2 * L, 1))
put("xThrSqrtTwoLogd", fx(math.sqrt(2 * L), 2))
put("xThrPtwo", fx(math.exp(fm.rem_logp(L, 2.0)[0]), 2))
for Lx, nm in ((100.0, "Hundred"), (400.0, "FourHundred"), (1600.0, "SixteenHundred")):
    put(f"xThrP{nm}", fx(math.exp(fm.rem_logp(Lx, 2.0)[0]), 3))
Emax = quad(lambda x: x * (d - 1) * norm.pdf(x) * norm.cdf(x)**(d - 2), -10, 12, limit=200)[0]
put("xThrEmax", fx(Emax, 2))
for a, nm in ((0.5, "Half"), (1.0, "One"), (2.0, "Two"), (3.0, "Three")):
    s2 = d / (a * L)
    put(f"xThrSig{nm}", fx(math.sqrt(s2), 1)); put(f"xThrSigSq{nm}", fx(s2, 0))
print(f"[6] d={d}: log d={L:.3f}, 2 log d={2*L:.2f}, sqrt(2 log d)={math.sqrt(2*L):.3f}, E max of {d-1} N(0,1) = {Emax:.3f}")
print("[6] sigma при ||theta||^2=d:", {a: round(math.sqrt(d / (a * L)), 2) for a in (0.5, 1, 2, 3)})

# ======================================================================= [1] игрушка d = 4: моменты
th = np.array([3., 1., 0., 0.]); thr = np.array([3., 0., 0., 1.])
F, Fr = np.fft.fft(th), np.fft.fft(thr)
B, Br = F[1]**2 * np.conj(F[2]), Fr[1]**2 * np.conj(Fr[2])
dist = min(np.linalg.norm(G(th, h) - thr) for h in range(4))
assert np.allclose(np.abs(F), np.abs(Fr)) and abs(dist - math.sqrt(2)) < 1e-12
put("xToyPow", vec(np.abs(F)**2, 0)); put("xToyB", cpx(B)); put("xToyBr", cpx(Br))
put("xToyFone", cpx(F[1])); put("xToyFoner", cpx(Fr[1])); put("xToyFtwo", fx(F[2].real, 0))
print(f"[1] mean {th.mean()} {thr.mean()} | |F|^2 {np.round(np.abs(F)**2, 6)} {np.round(np.abs(Fr)**2, 6)} | "
      f"B(1,1) {B:.3f} vs {Br:.3f} | d_orbit(theta, theta') = {dist:.4f}")

# ======================================================================= [2] сколько наблюдений при sigma = 10
sg = 10.0; rng = np.random.default_rng(2); Ts = []
O4 = np.stack([G(th, h) for h in range(4)])
for _ in range(4):
    Y = O4[rng.integers(0, 4, 1_000_000)] + sg * rng.standard_normal((1_000_000, 4))
    FY = np.fft.fft(Y, axis=1)
    Ts.append(FY[:, 1]**2 * np.conj(FY[:, 2]))
Ts = np.concatenate(Ts)
sdim = Ts.imag.std(); se_mean = Ts.std() / math.sqrt(len(Ts))
n_bisp = sdim**2 / 6**2                         # SE(Im) <= 6, половина расстояния 12 между -12 и +12
n_known = 8 * sg**2                             # SE sigma/sqrt(n) <= ||theta - theta'|| / 4 = sqrt(2)/4
put("xBispVarF", sci((sg**2 * 4)**3, 2)); put("xBispSd", integ(sdim)); put("xBispN", sci(n_bisp, 2))
put("xBispMean", cpx(Ts.mean(), 1)); put("xBispSe", fx(se_mean, 1))
put("xKnownN", integ(n_known)); put("xBispFormula", integ((sg**2 * 4)**1.5)); put("xBispRatio", integ(round(n_bisp / n_known, -2)))
print(f"[2] sigma=10: mean T = {Ts.mean():.2f} (+- {se_mean:.2f}), sd(Im T) = {sdim:.0f}, formula sqrt((sigma^2 d)^3) = {(sg**2*4)**1.5:.0f}; "
      f"n (bispectrum) = {n_bisp:.3e}, n (known shifts) = {n_known:.0f}, ratio {n_bisp/n_known:.0f}")

# ======================================================================= [3] мягкое выравнивание и score, d = 4
xi = np.array([0.2, -0.4, 0.3, 0.1])
for sg, tag in ((1.0, "A"), (3.0, "B")):
    y = G(th, 1) + sg * xi
    s = np.array([G(th, h) @ y for h in range(4)]) / sg**2
    pi = np.exp(s - s.max()); pi /= pi.sum()
    om = sum(pi[h] * GT(y, h) for h in range(4))

    def logp(t):
        return math.log(np.mean([math.exp(-np.sum((y - G(t, h))**2) / (2 * sg**2)) for h in range(4)]))
    gfd = np.array([(logp(th + 1e-6 * e) - logp(th - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
    gid = (om - th) / sg**2
    put(f"xScY{tag}", vec(y)); put(f"xScS{tag}", vec(s)); put(f"xScPi{tag}", vec(pi, 4 if tag == "A" else 3))
    put(f"xScOm{tag}", vec(om, 3)); put(f"xScOmTh{tag}", vec(om - th, 3))
    put(f"xScGrad{tag}", vec(gid, 4)); put(f"xScFd{tag}", vec(gfd, 4))
    put(f"xScDiff{tag}", sci(np.abs(gfd - gid).max(), 1))
    if tag == "A":
        put("xScShiftA", vec(GT(y, 1)))
    print(f"[3] sigma={sg}: y={np.round(y, 3)} s={np.round(s, 3)} pi={np.round(pi, 4)} omega={np.round(om, 4)} "
          f"(omega-theta)/s^2={np.round(gid, 5)} FD={np.round(gfd, 5)} max diff {np.abs(gfd-gid).max():.1e}")

# ======================================================================= [4] E omega = theta; Нишимори; тождество при d = 4
sg = 3.0; A4 = th @ th / sg**2; rng = np.random.default_rng(4); N4 = 2_000_000
Y = th + sg * rng.standard_normal((N4, 4))
P = fm.posterior(th, Y, sg); W = fm.omega_from_post(P, Y)
mW = W.mean(0); seW = W.std(0).max() / math.sqrt(N4)
p0, p2 = P[:, 0].mean(), (P**2).sum(1).mean(); sep = P[:, 0].std() / math.sqrt(N4)
r = fm.identity_mc(th, sg, N4, np.random.default_rng(44))
tr, Qm = r["tr"], r["Q"]
put("xNiA", fx(A4, 2)); put("xNiMeanW", vec(mW, 3)); put("xNiSeW", fx(seW, 3))
put("xNiPzero", fx(p0, 4)); put("xNiPtwo", fx(p2, 4)); put("xNiSe", fx(sep, 4))
put("xIdTr", fx(tr[0], 3)); put("xIdTrSe", fx(tr[1], 3)); put("xIdDP", fx(4 * r["p"][0], 3))
put("xIdAQ", f"{A4 * Qm[0]:+.3f}"); put("xIdSum", fx(4 * r["p2"][0] + A4 * Qm[0], 3))
print(f"[4] d=4 sigma=3 A={A4:.3f}: E omega={np.round(mW, 4)} (se {seW:.4f}) | E pi0={p0:.4f} E sum pi^2={p2:.4f} (se {sep:.4f}) | "
      f"tr(s^2 I)={tr[0]:.4f}+-{tr[1]:.4f}, d*P={4*r['p'][0]:.4f}, A*EQ={A4*Qm[0]:+.4f}, d*E sum pi^2 + A*EQ={4*r['p2'][0]+A4*Qm[0]:.4f}")

# ======================================================================= [11] сами оценки на данных (d = 32, alpha = 1)
OLR = json.load(open(os.path.join(HERE, "orbit_localization_results.json")))
m32 = OLR["methods"]["d32_a1.0"]; dd = OLR["data_demo"]["d32_a1.0_n100000"]; n5 = 1e5
known_pred = m32["sigma"] / math.sqrt(n5); cr_pred = known_pred * math.sqrt(m32["cr"])
em = OLR["em_random_start"]; runs = sum(len(v["all"]) for v in em.values())
ok = int(sum(np.sum(np.array(v["all"]) < 0.1) for v in em.values()))
for k, nm in (("oracle", "Oracle"), ("poly3", "Poly"), ("em20", "Em"), ("step1", "Step")):
    put(f"xDemo{nm}", fx(dd[k], 4))
put("xDemoKnownPred", fx(known_pred, 4)); put("xDemoCrPred", fx(cr_pred, 4)); put("xDemoCr", fx(m32["cr"], 2))
put("xDemoSigma", fx(m32["sigma"], 2)); put("xEmRuns", str(runs)); put("xEmOk", str(ok))
put("xEmConfigs", str(len(em)))
put("xDemoEmOne", fx(dd["em1"], 4))
put("xDemoReps", "8")                     # число повторов в check24 файла orbit_localization_checks.py
put("xEmIter", fx(math.log(10) / math.exp(fm.rem_logp(math.log(1024), 1.0)[0]), 0))   # итераций EM на знак, d=1024, alpha=1
print(f"[11] d=32 alpha=1 n=1e5: known {dd['oracle']:.4f} (pred {known_pred:.4f}), poly3 {dd['poly3']:.4f}, EM20 {dd['em20']:.4f}, "
      f"one-step {dd['step1']:.4f}, CR pred {cr_pred:.4f} | EM random start: {ok}/{runs} runs with error < 0.1")

# ======================================================================= [7] лотерея: планted REM при d = 1024
d = 1024; L = math.log(d); DATA["lottery"] = {}; rows6 = []
for a in (0.5, 1.0, 1.5):
    A = a * L; b = math.sqrt(A)
    logEZ = math.log(d - 1) + A / 2; v0s = (logEZ - A) / b
    p = math.exp(fm.rem_logp(L, a)[0]); pmap = math.exp(fm.rem_logpmap(L, a))
    rows6.append(f"{a:g} & {A:.2f} & {logEZ:.2f} & {v0s:.2f} & {norm.sf(v0s):.3f} & {p:.3f} & {pmap:.3f} & "
                 f"{d**(-fm.f_exp(a)):.3f}\\\\")
    # условная вероятность E[pi_0 | V_0] и вклад в P (20000 реализаций суммы Z)
    rg = np.random.default_rng(600 + int(10 * a))
    Z = np.concatenate([np.exp(b * rg.standard_normal((2000, d - 1))).sum(1) for _ in range(10)])
    v0 = np.linspace(-3, 6, 361)
    c = np.mean(1.0 / (1.0 + Z[:, None] * np.exp(-A - b * v0[None, :])), axis=0)
    contrib = c * norm.pdf(v0); pint = (getattr(np, 'trapezoid', None) or np.trapz)(contrib, v0)
    DATA["lottery"][str(a)] = dict(A=A, v0=v0.tolist(), cond=c.tolist(), contrib=(contrib / pint).tolist(), p=p, pint=pint)
    if a == 1.0:
        put("xRemA", fx(A, 2)); put("xRemB", fx(b, 2)); put("xRemLogEZ", fx(logEZ, 2)); put("xRemEZ", integ(math.exp(logEZ)))
        put("xRemHalfA", fx(A / 2, 2)); put("xRemEzTerm", fx(math.exp(A / 2), 1))
        put("xRemVstar", fx(v0s, 2)); put("xRemTail", fx(norm.sf(v0s), 3)); put("xRemP", fx(p, 3)); put("xRemPrice", fx(1 / p, 1))
        put("xRemPmap", fx(pmap, 3)); put("xRemPf", fx(d**(-fm.f_exp(a)), 2)); put("xRemPint", fx(pint, 3))
        put("xRemYstar", fx((1 - a / 2) / math.sqrt(a), 2))
    print(f"[7] alpha={a}: A={A:.3f}, log EZ={logEZ:.3f}, V0*={v0s:.3f}, P(V0>V0*)={norm.sf(v0s):.4f}, P quad={p:.4f}, "
          f"P from E[pi0|V0] curve={pint:.4f}, P(MAP ok)={pmap:.4f}, d^-f={d**(-fm.f_exp(a)):.4f}  {stamp()}")
put("xTabLottery", "\n".join(rows6))

# прямое моделирование 200 000 наблюдений при alpha = 1
a = 1.0; A = a * L; b = math.sqrt(A); rg = np.random.default_rng(61)
pi0, mapok, logZ, mx = [], [], [], []
for _ in range(20):
    V = rg.standard_normal((10_000, d - 1)); V0 = rg.standard_normal(10_000)
    Zc = np.exp(b * V).sum(1); M = V.max(1)
    pi0.append(1.0 / (1.0 + Zc * np.exp(-A - b * V0))); mapok.append(V0 + b > M); logZ.append(np.log(Zc)); mx.append(M)
pi0, mapok, logZ, mx = map(np.concatenate, (pi0, mapok, logZ, mx))
big = pi0 > 0.5
put("xSimN", integ(len(pi0))); put("xSimMean", fx(pi0.mean(), 3)); put("xSimSe", fx(pi0.std() / math.sqrt(len(pi0)), 3))
put("xSimMedian", fx(np.median(pi0), 3)); put("xSimFracBig", fx(big.mean(), 3)); put("xSimShareBig", fx(pi0[big].sum() / pi0.sum(), 2))
put("xSimShareBigPct", str(int(round(100 * pi0[big].sum() / pi0.sum())))); put("xSimFracBigPct", fx(100 * big.mean(), 1))
put("xSimMap", fx(mapok.mean(), 3)); put("xSimLogZmed", fx(np.median(logZ), 2)); put("xSimMaxScore", fx(b * mx.mean(), 2))
put("xSimMaxV", fx(mx.mean(), 2))
edges = np.linspace(-6, 0, 61); cnt = np.histogram(np.log10(np.maximum(pi0, 1e-6)), bins=edges)[0]
put("xSimBelowFour", fx(100 * np.mean(pi0 < 1e-4), 1)); put("xSimBelowSix", fx(100 * np.mean(pi0 < 1e-6), 2))
one = rg.standard_normal(d - 1)
DATA["pi0_hist"] = dict(edges=edges.tolist(), counts=cnt.tolist(), mean=float(pi0.mean()), median=float(np.median(pi0)),
                        frac_big=float(big.mean()), share_big=float(pi0[big].sum() / pi0.sum()))
DATA["scores"] = dict(A=A, b=b, d=d, competitors=(b * one).tolist(), max_score=float(b * mx.mean()),
                      logZ_med=float(np.median(logZ)), p=math.exp(fm.rem_logp(L, a)[0]), pmap=math.exp(fm.rem_logpmap(L, a)))
print(f"[7] моделирование 200000 наблюдений, alpha=1: E pi0={pi0.mean():.4f}+-{pi0.std()/math.sqrt(len(pi0)):.4f}, median {np.median(pi0):.4f}, "
      f"P(pi0>1/2)={big.mean():.4f} (доля вклада {pi0[big].sum()/pi0.sum():.2f}), P(MAP ok)={mapok.mean():.4f}, "
      f"median log Z={np.median(logZ):.3f}, E max competitor score={b*mx.mean():.3f}  {stamp()}")

# ======================================================================= [8] таблица P по d и alpha; сходимость показателей
Ds = [1e2, 1e3, 1e4, 1e6, 1e9]; ALs = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
rp, rc = [], []
for a in ALs:
    ps = [math.exp(fm.rem_logp(math.log(D), a)[0]) for D in Ds]
    ex = f"$f={fm.f_exp(a):.3f}$" if a < 2 else (f"$g={fm.g_exp(a):.3f}$" if a > 2 else "$f=g=0$")
    rp.append(f"{a:g} & " + " & ".join(num(v, 3) for v in ps) + f" & {ex}\\\\")
    rc.append(f"{a:g} & " + " & ".join(num(1 / v, 3) for v in ps) + "\\\\")
    print(f"[8] alpha={a}: P = " + " ".join(f"{v:.4g}" for v in ps) + " | 1/P = " + " ".join(f"{1/v:.4g}" for v in ps))
put("xTabPbar", "\n".join(rp)); put("xTabPrice", "\n".join(rc))
p2 = [1 / math.exp(fm.rem_logp(math.log(D), 2.0)[0]) for D in Ds]
put("xPriceTwoLo", fx(min(p2), 2)); put("xPriceTwoHi", fx(max(p2), 2))
for D in (16, 100):
    mc = fm.rem_p_mc(D, 1.0, 20000, np.random.default_rng(D))
    print(f"[8] проверка квадратуры при малом d={D}, alpha=1: {math.exp(fm.rem_logp(math.log(D), 1.0)[0]):.5f} vs MC {mc[0]:.5f} +- {mc[1]:.5f}")
ET = json.load(open(os.path.join(HERE, "fisher_mra_data", "exponent_table.json"))); LD = ET["logd"]; re_ = []
for a_show in (0.5, 1.0, 1.5, 3.0, 6.0):
    rr = min(ET["rows"], key=lambda x: abs(x["alpha"] - a_show)); e = rr["eff"]
    re_.append(f"{a_show:g} & {'$f$' if a_show < 2 else '$g$'} & {e[LD.index(100.0)]:.4f} & {e[LD.index(400.0)]:.4f} & "
               f"{e[LD.index(1600.0)]:.4f} & {rr['ext']:.4f} & {rr['pred']:.4f}\\\\")
put("xTabExp", "\n".join(re_))
print(f"[8] сходимость показателей: {len(re_)} строк  {stamp()}")

# ======================================================================= [5] тождество на полной модели (d = 64 и 2048)
ID = json.load(open(os.path.join(HERE, "fisher_mra_data", "identity.json"))); r8 = []; zmax = 0.0
for k, v in ID.items():
    zmax = max(zmax, abs(v["tr"][0] - v["d"] * v["p2"][0] - v["A"] * v["Q"][0]) / v["tr"][1])
for dx in (64, 2048):
    for a in (0.5, 1.0, 1.5, 3.0, 6.0):
        s_, g_ = ID[f"spike_{dx}_{a}"], ID[f"gauss_{dx}_{a}"]
        r8.append(f"{dx} & {a:g} & {s_['rem_p']:.4f} & {s_['tr'][0]/dx:.4f} & {s_['p'][0]:.4f} & {g_['tr'][0]/dx:.4f} & "
                  f"{g_['p'][0]:.4f} & {8*g_['A']*(1-g_['p'][0])/dx:.3f}\\\\")
gap = {dx: max(abs(ID[f"{s}_{dx}_{a}"]["tr"][0] / dx - ID[f"{s}_{dx}_{a}"]["p"][0])
               for s in ("spike", "gauss") for a in (0.5, 1.0, 1.5, 3.0, 6.0)) for dx in (64, 2048)}
put("xIdGapSixtyFour", num(gap[64], 2)); put("xIdGapTwoK", num(gap[2048], 2))
print(f"[5] max |tr/d - P| over the table: d=64 {gap[64]:.2e}, d=2048 {gap[2048]:.2e}")
put("xTabIdentity", "\n".join(r8)); put("xIdZmax", fx(zmax, 1)); put("xIdConfigs", str(len(ID)))
print(f"[5] {len(ID)} конфигураций: max |tr - d E sum pi^2 - A E Q| / se = {zmax:.2f}")

# ======================================================================= [9] универсальность: гауссов сигнал
r9 = []
for dx in (64, 256, 1024, 2048):
    tg = fm.gaussian_signal(dx, 1000 + dx); assert abs(tg @ tg / dx - 1) < 1e-9
    eps = float(np.abs(fm.rho_of(tg)[1:]).max()); Ax = math.log(dx)
    rat = [ID[f"gauss_{dx}_{a}"]["p"][0] / ID[f"gauss_{dx}_{a}"]["rem_p"] for a in (0.5, 1.0, 1.5, 3.0, 6.0)]
    r9.append(f"{dx} & {eps:.3f} & {math.sqrt(2*math.log(dx)/dx):.3f} & {Ax*eps:.2f} & {math.exp(3*Ax*eps):.1f} & "
              f"{min(rat):.3f}--{max(rat):.3f}\\\\")
    print(f"[9] d={dx}: eps={eps:.4f}, sqrt(2 log d/d)={math.sqrt(2*math.log(dx)/dx):.4f}, A eps (alpha=1)={Ax*eps:.3f}, "
          f"e^(3 A eps)={math.exp(3*Ax*eps):.2f}, measured P/p_d in [{min(rat):.4f}, {max(rat):.4f}]")
put("xTabUniv", "\n".join(r9))
facs, rats = [], []
for dx in (64, 256, 1024, 2048):
    tg = fm.gaussian_signal(dx, 1000 + dx); eps = float(np.abs(fm.rho_of(tg)[1:]).max())
    facs.append(math.exp(3 * math.log(dx) * eps))
    rats += [ID[f"gauss_{dx}_{a}"]["p"][0] / ID[f"gauss_{dx}_{a}"]["rem_p"] for a in (0.5, 1.0, 1.5, 3.0, 6.0)]
put("xUnivFacLo", fx(min(facs), 1)); put("xUnivFacHi", fx(max(facs), 1)); put("xUnivDevPct", fx(100 * (1 - min(rats)), 1))

# ======================================================================= [10] сколько наблюдений: d = 1021, 10% ошибки
SP = json.load(open(os.path.join(HERE, "fisher_mra_data", "spectrum.json"))); d = 1021; L = math.log(d); eps_t = 0.1; r10 = []
for a in (0.5, 1.0, 1.5, 3.0, 6.0):
    v = SP[f"spike_{d}_{a}"]; ev = np.concatenate([v["all"]["mu"], v["all"]["block"]]); A = a * L
    p = v["rem_p"]; price = float(np.sum(1 / ev) / d); lb = 1 / (p + 8 * A / d); nk = d / (eps_t**2 * A)
    r10.append(f"{a:g} & {math.sqrt(d/A):.1f} & {integ(nk)} & {p:.3f} & " + (f"{lb:.2f}" if lb > 1 else "---")
               + f" & {price:.2f} & {1/p:.2f} & {integ(sig3(price * nk))}\\\\")
    if a == 1.0:
        put("xSampSigma", fx(math.sqrt(d / A), 1)); put("xSampKnown", integ(nk)); put("xSampP", fx(p, 3))
        put("xSampLb", fx(lb, 2)); put("xSampPrice", fx(price, 2)); put("xSampInvP", fx(1 / p, 2)); put("xSampCR", integ(sig3(price * nk)))
        put("xSampEightAd", fx(8 * A / d, 3))
    print(f"[10] d={d} alpha={a}: sigma={math.sqrt(d/A):.2f}, n_known={nk:.0f}, P={p:.4f}, lower bound {lb:.3f}, "
          f"numerical price {price:.4f}, 1/P={1/p:.4f}, n_CR={price*nk:.0f}")
put("xTabSamples", "\n".join(r10))


def r_cond(dx, a):
    """условие теоремы 5(a): r = (8A + 32 log d)(1 - P) + 14 (1 + sqrt(log d))/d, плоский спектр"""
    Lx = math.log(dx); Ax = a * Lx
    return (8 * Ax + 32 * Lx) * math.exp(fm.rem_logp(Lx, a)[1]) + 14 * (1 + math.sqrt(Lx)) / dx


r10b = []
for dx, tag in ((1021, "Thousand"), (1e6, "Million"), (1e12, "Tera")):
    lo, hi = 2.05, 12.0                                  # r(lo) > 1 > r(hi); r убывает по alpha
    assert r_cond(dx, lo) > 1 > r_cond(dx, hi)
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if r_cond(dx, mid) > 1 else (lo, mid)
    put(f"xRmin{tag}", fx(hi, 1))
    r10b.append((dx, hi))
    print(f"[10] d={dx:.3g}: theorem 5(a) applies (r<1) from alpha = {hi:.2f};  r at alpha=3: {r_cond(dx, 3.0):.1f}")
put("xRatThree", fx(r_cond(1021, 3.0), 0))
ag = np.linspace(0.3, 6.0, 40); pk = np.array([math.exp(fm.rem_logp(L, a)[0]) for a in ag])
nk = d / (eps_t**2 * ag * L)
DATA["samples"] = dict(d=d, eps=eps_t, alpha=ag.tolist(), n_known=nk.tolist(), p=pk.tolist(),
                       lb=(nk * np.maximum(1, 1 / (pk + 8 * ag * L / d))).tolist(),
                       marks=[dict(alpha=a, n_cr=float(np.sum(1 / np.concatenate([SP[f'spike_{d}_{a}']['all']['mu'],
                              SP[f'spike_{d}_{a}']['all']['block']])) / d * d / (eps_t**2 * a * L))) for a in (0.5, 1.0, 1.5, 3.0, 6.0)])
print(f"[10] кривая по alpha: {len(ag)} точек  {stamp()}")

# ======================================================================= [11] сравнение методов локально (d = 16..64)
r11 = []
for key in ("d16_a1.0", "d32_a1.0", "d64_a1.0", "d16_a4.0", "d32_a4.0", "d64_a4.0"):
    m = OLR["methods"][key]; poly = float(np.mean(m["poly"])); ball = min(v[0] for v in m["ball"].values())
    r11.append(f"{m['d']} & {m['alpha']:g} & {m['cr']:.2f} & {poly:.2f} & {poly/m['cr']:.2f} & {m['poly_p']} & "
               f"{m['tpl']['0.1']/m['cr']:.3f} & {m['tpl']['0.3']/m['cr']:.2f} & {num(ball/m['cr'], 3)}\\\\")
    print(f"[11] {key}: CR {m['cr']:.3f}, poly3 {poly:.3f} ({poly/m['cr']:.2f}x, {m['poly_p']} features), template 10%: "
          f"{m['tpl']['0.1']/m['cr']:.3f}x, 30%: {m['tpl']['0.3']/m['cr']:.3f}x, best ball windows {ball/m['cr']:.1f}x")
put("xTabMethods", "\n".join(r11))
_m = [OLR["methods"][k] for k in ("d16_a1.0", "d32_a1.0", "d64_a1.0", "d16_a4.0", "d32_a4.0", "d64_a4.0")]
_pr = [float(np.mean(m["poly"])) / m["cr"] for m in _m]
_bl = [min(v[0] for v in m["ball"].values()) / m["cr"] for m in _m]
_tp = [m["tpl"]["0.1"] / m["cr"] for m in _m]
put("xPolyRatioLo", fx(min(_pr), 1)); put("xPolyRatioHi", fx(max(_pr), 1))
put("xBallLo", fx(min(_bl), 0)); put("xBallHi", fx(max(_bl), 0)); put("xTplMaxPct", fx(100 * (max(_tp) - 1), 1))
def dimW(Lx, q):
    """число инвариантных мономов степени q для Z_L (лемма Бёрнсайда)"""
    tot = 0
    for g_ in range(Lx):
        o = Lx // math.gcd(g_, Lx)
        if q % o == 0:
            tot += math.comb(Lx // o + q // o - 1, q // o)
    return tot // Lx
assert sum(dimW(32, q) for q in (1, 2, 3)) == OLR["methods"]["d32_a1.0"]["poly_p"]
put("xPolyFeatTwoFiftySix", integ(sum(dimW(256, q) for q in (1, 2, 3))))
put("xPolyFeatThousand", integ(sum(dimW(1024, q) for q in (1, 2, 3))))

# ======================================================================= [12] спектр и гипотеза
r12 = []
for a in (0.5, 1.0, 1.5, 3.0):
    cells = []
    for dx in (61, 127, 257, 1021):
        v = SP[f"spike_{dx}_{a}"]; mu = np.array(v["all"]["mu"]); ev = np.concatenate([mu, v["all"]["block"]])
        cells.append(f"{mu.min()/v['rem_p']:.2f}--{mu.max()/v['rem_p']:.2f} & {np.sum(1/ev)/dx*v['rem_p']-1:.3f}")
    r12.append(f"{a:g} & " + " & ".join(cells) + "\\\\")
    g_ = SP[f"gauss_256_{a}"]; e_ = np.array(g_["eig"])
    print(f"[12] alpha={a}: " + " | ".join(cells).replace("--", "..") + f" | Gauss d=256 bulk {e_[0]/g_['rem_p']:.2f}..{e_[-3]/g_['rem_p']:.2f}")
    put("xGaussBulk" + {0.5: "Half", 1.0: "One", 1.5: "OneHalf", 3.0: "Three"}[a], f"{e_[0]/g_['rem_p']:.2f}--{e_[-3]/g_['rem_p']:.2f}")
put("xTabSpectrum", "\n".join(r12))

# ======================================================================= кривые цены 1/P по d (рисунок)
dg = np.logspace(np.log10(16), 12, 25); DATA["price"] = dict(d=dg.tolist(), curves={})
for a in (0.5, 1.0, 1.5, 2.0, 3.0):
    DATA["price"]["curves"][str(a)] = [1 / math.exp(fm.rem_logp(math.log(D), a)[0]) for D in dg]
print(f"[рис] кривые цены готовы  {stamp()}")

# ======================================================================= запись
with open(os.path.join(HERE, "explain_numbers.tex"), "w") as f:
    f.write("% сгенерировано explain_calcs.py --- не править вручную\n")
    for k, v in NUM.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(DATA, open(os.path.join(HERE, "explain_data.json"), "w"))
print(f"записано: {len(NUM)} макросов, explain_data.json  {stamp()}")
