# -*- coding: utf-8 -*-
# EN: Assembles paper/main.tex from tpl/*.tex, filling numbers from first_order_simple.json and highdim_numbers.json. OVERWRITES paper/main.tex.
"""
Собирает main.tex проекта Overleaf из шаблонов tpl/*.tex и подставляет в них числа из
first_order_simple.json (вывод first_order_simple_checks.py) и highdim_numbers.json (вывод figures_highdim.py).
Если рядом лежат PDF материалов и установлены pypdfium2 и Pillow, рисует нужные страницы материалов
с красными рамками в папку src/ (их вставляет последнее приложение main.tex).

Запуск из папки experiments/ репозитория:
    python make_main_tex.py              # пишет ../paper/main.tex и ../paper/src/*.png
    python make_main_tex.py --root DIR   # корень LaTeX-проекта --- DIR (по умолчанию ../paper)
"""
import argparse, glob, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------- страницы материалов
# Таблица меток, координат и подписей вынесена в src_pages.py (её же использует записка
# localized_moments.tex), чтобы метки не расходились между двумя документами.
if HERE not in sys.path:
    sys.path.insert(0, HERE)   # чтобы скрипт работал при запуске из любой папки
from src_pages import PAGES, render_sources  # noqa: E402

# --------------------------------------------------------------------- форматирование чисел
def g(x, k=3):
    """k значащих цифр, без экспоненты для чисел от 1e-4 до 1e5"""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    dec = max(k - 1 - e, 0)
    return f"{x:.{dec}f}"


def sci(x, k=1):
    """a\\cdot10^{b}; при a = 1 --- просто 10^{b}"""
    e = math.floor(math.log10(abs(x))); m = x / 10**e
    m = float(f"{m:.{k - 1}f}") if k > 1 else round(m)
    if m >= 10:
        m /= 10; e += 1
    ms = f"{m:.{k - 1}f}" if k > 1 else f"{int(m)}"
    return f"10^{{{e}}}" if ms in ("1", "1.0", "1.00") else f"{ms}\\cdot10^{{{e}}}"


def cplx(re_, im_):
    re_, im_ = round(re_, 10), round(im_, 10)
    a = f"{re_:g}" if re_ else ""
    if not im_:
        return a or "0"
    b = ("" if abs(im_) == 1 else f"{abs(im_):g}") + "i"
    return (a + ("+" if im_ > 0 else "-") + b) if a else (("-" if im_ < 0 else "") + b)


def ints(v):
    return ", ".join(f"{x:g}" for x in v)


def pm(m, se, k=5):
    return f"{m:.{k}f}\\pm{se:.{k}f}"


# --------------------------------------------------------------------- значения

def values(R, HD, srcmap):
    V = {}
    kl, c = R["kl"], R["cost"]
    sg = c["sigma"]; I1 = [i for i, s in enumerate(sg) if s >= 1]
    assert kl["sigma"] == sg
    V["FOURIER1"] = r",\ ".join(cplx(*z) for z in R["fourier"][0])
    V["FOURIER2"] = r",\ ".join(cplx(*z) for z in R["fourier"][1])
    assert R["power"][0] == R["power"][1]
    V["POWER"] = ints(R["power"][0])
    V["BISP1"] = cplx(*R["bisp"][0]); V["BISP2"] = cplx(*R["bisp"][1])
    best = kl["nlr_s6"][-1]
    V["RATIO_SYM"] = f"{c['sym_over_s6'] / best:.1f}"
    V["RATIO_WIN"] = f"{c['loc_over_s6'] / best:.0f}"
    V["RKLIN"] = str(R["jac"]["lin_rank"])
    nu = R["nonuniform"]
    V["NU_P"] = ", ".join(f"{p:g}" for p in nu["p"])
    V["NU_PHAT"] = r",\ ".join(g(math.hypot(*z), 3) if abs(math.hypot(*z) - 1) > 1e-12 else "1" for z in nu["p_hat"])
    V["NU_ERR"] = f"{nu['mean_err']:.4f}"; V["NU_SE"] = f"{nu['se']:.4f}"
    V["NU_REC"] = ", ".join(f"{x:.3f}" for x in nu["theta_rec"])
    V["PROJ1"] = ints(R["proj"][0]); V["PROJ2"] = ints(R["proj"][1])
    wt = R["window_at_theta"]
    V["WTH"] = f"{wt['exact'][0]:.5f}"; V["WTHR"] = f"{wt['exact'][1]:.5f}"
    assert wt["n"] == 10**6
    V["NMC"] = "10^6"
    V["MCTH"] = pm(*wt["mc"][0]); V["MCTHR"] = pm(*wt["mc"][1])
    V["GRADERR"] = sci(R["grad_identity_err"])
    V["PS1"] = ints(R["powsums_int"][0]); V["PS2"] = ints(R["powsums_int"][1])
    V["E1"] = ints(R["newton"][0][1:]); V["E2"] = ints(R["newton"][1][1:])
    rc = R["recon"]
    V["JREC"] = str(rc["J"]); V["RECMP"] = sci(rc["err_mp"]); V["RECFL"] = sci(rc["err_float"])
    dp = R["deg4_pair"]
    V["W4A"] = f"{dp['window'][0]:.4f}"; V["W4B"] = f"{dp['window'][1]:.4f}"
    V["MC4A"] = pm(*dp["window_mc"][0], k=4); V["MC4B"] = pm(*dp["window_mc"][1], k=4)
    dp4 = R["deg4_price"]
    V["DT4"] = f"{dp4['dT4']:g}"
    V["D4ZETA"] = "(" + ",\\,".join(f"{v:.4g}" for v in dp4["zeta"]) + ")"
    V["LIM4"] = f"{dp4['limit']:.1f}"; V["D4DIR"] = f"{dp4['direct'][-1]:.1f}"; V["D4SLOPE"] = f"{dp4['slope']:.2f}"
    V["D4BETA"] = f"{dp4['beta']:.3f}"; V["RATIO4"] = f"{dp4['limit'] / dp4['bound_limit']:.0f}"
    V["CHI4"] = f"{dp4['chi2'][-1][1]:.4f}"; V["CHI4LIM"] = f"{dp4['chi2_limit']:g}"; V["BOUND4"] = f"{dp4['bound_limit']:g}"
    V["LIMWIN"] = f"{kl['win_limit_at_opt']:.3f}"; V["PLW1F"] = f"{c['loc_over_s6']:.3f}"
    V["LIMSYM"] = f"{kl['sym_limit_at_opt']:.3f}"; V["PLWF"] = f"{c['sym_over_s6']:.3f}"
    V["LIMBEST"] = f"{kl['win_limit_best']:.3f}"
    V["QUADERR"] = sci(max(kl["quad_relerr_24_32"]))
    V["KLROW"] = " & ".join(f"{kl['kl_s6'][i]:.3f}" for i in I1)
    V["CHIROW"] = " & ".join(f"{kl['chi2_s6'][i]:.3f}" for i in I1)
    V["KLLIM"] = f"{kl['kl_limit']:g}"; V["DT3"] = f"{kl['dT3']:g}"; V["CHILIM"] = f"{kl['chi2_limit']:g}"
    V["NLRLIM"] = f"{kl['nlr_limit']:.3f}"
    rows = [("одно окно", [c["loc"][i] / sg[i] ** 6 for i in I1]),
            ("окно, усреднённое по орбите", [c["sym"][i] / sg[i] ** 6 for i in I1]),
            ("компонента биспектра", [c["bisp"][i] / sg[i] ** 6 for i in I1]),
            ("логарифм отношения правдоподобия", [kl["nlr_s6"][i] for i in I1]),
            (r"нижняя граница (лемма~\ref{lem:chi2})", [kl["bound_s6"][i] for i in I1])]
    V["PRICEROWS"] = "\n".join((r"\midrule" + "\n" if k == len(rows) - 1 else "") + lab + " & " +
                               " & ".join(g(v, 3) for v in vals) + r"\\" for k, (lab, vals) in enumerate(rows))
    V["SLOPES"] = ", ".join(f"{c[k]:.2f}" for k in ("slope_loc", "slope_sym", "slope_bisp"))
    dm = R["demo"]; ns = sorted(dm["res"], key=int); res = [dm["res"][n] for n in ns]
    assert [int(n) for n in ns] == [10**3, 10**4, 10**5, 10**6]
    V["DSIG"] = f"{dm['sigma']:g}"; assert dm["s"] == dm["sigma"]
    V["DJ"] = str(dm["J"]); V["DSTART"] = str(dm["nstart"]); V["DREPS"] = str(dm["reps"])
    V["DEMOROWS"] = "\n".join([
        r"доля повторов с верной орбитой & " + " & ".join(f"{100 * r['correct']:g}\\%" for r in res) + r"\\",
        r"медиана $d_\cG(\hat\theta,\theta)/\|\theta\|$ & " + " & ".join(g(r["median_rel"], 3) for r in res) + r"\\",
        r"$90\%$-квантиль & " + " & ".join(g(r["q90"], 3) for r in res) + r"\\"])
    xs = [math.log(int(n)) for n in ns]; ys = [math.log(r["median_rel"]) for r in res]
    mx, my = sum(xs) / 4, sum(ys) / 4
    V["DSLOPE"] = f"{sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs):.2f}"
    ex = HD["exponents"]
    V["EXPMAXERR"] = sci(max(abs(e["ext"] - e["pred"]) for e in ex), 1)
    V["EXPN"] = str(len(ex))
    pick = {e["alpha"]: e for e in ex}
    V["EXPCHECK"] = (rf"$f(1)={pick[1.0]['pred']:.5f}$ и извлечённое значение ${pick[1.0]['ext']:.5f}$, "
                     rf"$g(4)={pick[4.0]['pred']:.5f}$ и ${pick[4.0]['ext']:.5f}$")
    hr = [r for r in HD["rows"] if r["alpha"] in (0.5, 1.0, 2.0, 4.0, 8.0)]
    lines = []
    for k, r in enumerate(hr):
        if k and r["d"] != hr[k - 1]["d"]:
            lines.append(r"\midrule")
        lines.append(f"{r['d']} & {r['alpha']:g} & {g(r['ratio'], 3)} & {g(r['inv_pbar'], 3)} & {g(r['inv_pd'], 3)} & "
                     f"{g(r['lower'], 3)}" + r"\\")
    V["HDROWS"] = "\n".join(lines)
    hc = {r["d"]: r["ratio"] / r["inv_pbar"] for r in HD["rows"] if r["alpha"] == 0.5}
    V["HDCONJ"] = ", ".join(f"{hc[d]:.2f}" for d in (64, 128, 256))
    # в приложение идут только страницы, на которые ссылается этот документ: общая
    # таблица PAGES обслуживает несколько документов проекта
    tpl = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(HERE, "tpl", "*.tex")))
    used = set(re.findall(r"\\srcref\{([A-Za-z0-9]+)\}", tpl))
    missing = used - set(PAGES)
    assert not missing, f"ссылки на страницы без записи в PAGES: {sorted(missing)}"
    V["SRCPAGES"] = "\n".join(rf"\srcpage{{{lab}}}{{{srcmap.get(lab, 'src/' + lab + '.png')}}}{{{PAGES[lab][3]}}}"
                              for lab in PAGES if lab in used)
    return V


# --------------------------------------------------------------------- проверки текста
ALLOWED = set("«»—–№")


def check_tex(tex):
    left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", tex)))
    assert not left, f"не подставлены: {left}"
    bad = sorted({ch for ch in tex if ord(ch) > 127 and not ("\u0400" <= ch <= "\u04FF") and ch not in ALLOWED})
    assert not bad, f"символы, которых нет в pdfLaTeX+T2A: {bad}"
    body = re.sub(r"(?<!\\)%.*", "", tex)
    body = re.sub(r"\\(text|mbox|textup|textit|textbf|emph|operatorname|mathrm)\{[^{}]*\}", "", body)
    maths = re.findall(r"(?<!\\)\$(.+?)(?<!\\)\$", body, re.S) + re.findall(r"(?<!\\)\\\[(.+?)(?<!\\)\\\]", body, re.S)
    cyr = [m[:60] for m in maths if re.search(r"[\u0400-\u04FF]", m)]
    assert not cyr, f"кириллица в формулах без \\text: {cyr[:5]}"
    labs = re.findall(r"\\label\{([^}]+)\}", tex); refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    assert not refs - set(labs), f"ссылки без меток: {sorted(refs - set(labs))}"
    cits = {k.strip() for s in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", tex) for k in s.split(",")}
    bib = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    assert not cits - bib, f"нет в списке литературы: {sorted(cits - bib)}"
    return dict(labels=len(labs), refs=len(refs), cites=len(cits), unused_bib=sorted(bib - cits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "paper"), help="root of the LaTeX project (default: ../paper)")
    ap.add_argument("--materials", default=None, help="папка с PDF материалов (по умолчанию ROOT/materials)")
    a = ap.parse_args()
    root = os.path.abspath(a.root); mat = a.materials or os.path.join(root, "materials")
    R = json.load(open(os.path.join(HERE, "first_order_simple.json"), encoding="utf-8"))
    HD = json.load(open(os.path.join(HERE, "highdim_numbers.json"), encoding="utf-8"))
    srcmap = render_sources(mat, os.path.join(root, "src"))
    V = values(R, HD, srcmap)
    tex = "".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(HERE, "tpl", "*.tex"))))
    for k, v in V.items():
        tex = tex.replace(f"@@{k}@@", v)
    info = check_tex(tex)
    with open(os.path.join(root, "main.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"main.tex: {len(tex)} символов; {info}; страниц материалов: {len(srcmap)}")


if __name__ == "__main__":
    main()
