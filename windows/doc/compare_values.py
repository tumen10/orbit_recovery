# Числа раздела о сравнении; исполняется внутри make_doc.py (дополняет словарь V). Источник --- results/compare_summary.json.
_C = json.load(open(os.path.join(RES, "compare_summary.json")))
_M = _C["multi"]; _C4 = _C["c4_grid"]; _P = _C["pooled"]["kappa_lt_0.1"]; _Z = _C["kappa_zones"]
_cap = lambda M: math.pi ** 2 / (3 * M * M)
_nd = lambda x, nd=2: "---" if x is None else f(x, nd)
def _row(c, last=False):
    w, e, i = c["win2"], c["em"], c["inv"]
    ang = lambda a: "---" if a is None else "$" + g(a["mse_phi_rel"], 2) + "$"
    rad = lambda a: "---" if a is None else f(a["nmse_r"] / c["crb_var_r"], 2)
    rms = lambda a: "---" if a is None else f(a["rms_dG"], 3)
    return (rf"{f(c['sigma'], 0)} & {ang(w)} & {ang(e)} & {ang(i)} & ${g(c['crb_phi_rel'], 2)}$ & "
            rf"{rad(w)} & {rad(e)} & {rad(i)} & {rms(w)} & {rms(e)} & {rms(i)}\\")
def _tab(n):
    out = []
    for M in (3, 4, 6):
        cs = sorted([c for c in _M if c["M"] == M and c["n"] == n], key=lambda c: c["sigma"])
        out.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{$C_{M}$}}}}\\")
        out += [_row(c) for c in cs]
    return "\n".join(out)
V["tab_cmp2000"], V["tab_cmp8000"] = _tab(2000), _tab(8000)
_r2 = [json.loads(l) for l in open(os.path.join(RES, "exp2_runs.jsonl")) if l.strip()]
V["reps2000"] = str(max(c["win2"]["reps"] for c in _M if c["n"] == 2000)); V["reps8000"] = str(max(c["win2"]["reps"] for c in _M if c["n"] == 8000))
V["n_runs2"] = str(len(_r2))
V["tab_c4inv"] = "\n".join(
    rf"{f(c['sigma'], 2)} & ${g(c['win2']['mse_phi_rel'], 2)}$ & ${g(c['win']['mse_phi_rel'], 2)}$ & ${g(c['em']['mse_phi_rel'], 2)}$ & ${g(c['inv']['mse_phi_rel'], 2)}$ & "
    rf"{f(c['paired_rms_dG']['win2'], 3)} & {f(c['paired_rms_dG']['em'], 3)} & {f(c['paired_rms_dG']['inv'], 3)} & "
    rf"{f(c['win2']['time'], 1)} & {f(c['em']['time'], 1)} & ${g(c['inv']['time'], 2)}$\\"
    for c in sorted([c for c in _C4 if c["n"] == 8000], key=lambda c: c["sigma"]))
# зоны kappa
_zn = {"high": r"$\kappa_\phi\ge0{,}4$", "mid": r"$0{,}1\le\kappa_\phi<0{,}4$", "low": r"$\kappa_\phi<0{,}1$"}
_rg = lambda a: f"{f(a[0], 3)}--{f(a[1], 2)}"
V["tab_zones"] = "\n".join(rf"{_zn[k]} & {_Z[k]['cells']} & {_rg(_Z[k]['win2'])} & {_rg(_Z[k]['win'])} & {_rg(_Z[k]['em'])} & {_rg(_Z[k]['inv'])}\\" for k in ("high", "mid", "low"))
# ячейки, где угол определяется (kappa >= 0,1): отношения RMS d_G
_id = [c for c in _M if c["kappa_median"] >= 0.1 and c.get("paired_rms_dG")]
V["n_ident"] = str(len([c for c in _M if c["kappa_median"] >= 0.1]))
_ie = [c["paired_rms_dG"]["inv"] / c["paired_rms_dG"]["em"] for c in _id]; _we = [c["paired_rms_dG"]["win2"] / c["paired_rms_dG"]["em"] for c in _id]
_w1e = [c["paired_rms_dG"]["win"] / c["paired_rms_dG"]["em"] for c in _id]; _wi = [c["paired_rms_dG"]["win2"] / c["paired_rms_dG"]["inv"] for c in _id]
V["win1_em_lo"], V["win1_em_hi"] = f(min(_w1e), 2), f(max(_w1e), 2); V["win_inv_lo"], V["win_inv_hi"] = f(min(_wi), 2), f(max(_wi), 2)
V["n_win_better_inv"] = str(sum(x < 1 for x in _wi)); V["n_id_paired"] = str(len(_wi))
V["inv_em_lo"], V["inv_em_hi"] = f(min(_ie), 2), f(max(_ie), 2); V["win_em_lo"], V["win_em_hi"] = f(min(_we), 2), f(max(_we), 2)
_c4r = [c["win2"]["mse_phi_rel"] / c["inv"]["mse_phi_rel"] for c in _C4 if c["n"] == 8000 and c["sigma"] in (0.75, 1.0, 1.5)]
V["c4_ratio_lo"], V["c4_ratio_hi"] = f(min(_c4r), 2), f(max(_c4r), 2)
_r4 = [c["win2"]["nmse_r"] / c["inv"]["nmse_r"] for c in _M if c["sigma"] == 4.0 and c["n"] == 8000]
V["r4_lo"], V["r4_hi"] = f(min(_r4), 1), f(max(_r4), 1)
_x = [r for r in _r2 if r["M"] == 4 and r["sigma"] == 4.0 and r["n"] == 8000]
_w2m = {}
for _l in open(os.path.join(RES, "exp3_runs.jsonl")):
    if _l.strip():
        _o = json.loads(_l)
        if _o["src"] == "exp2":
            _w2m[_o["key"]] = _o["win2"]
V["med_win"] = f(np.median([abs(_w2m[r["key"]]["dr"]) for r in _x]), 3); V["med_inv"] = f(np.median([abs(r["inv"]["dr"]) for r in _x]), 3)
V["pool_cells"] = str(_P["cells"])
_ci = lambda d: f(d["mean"], 2) + r"\ [" + f(d["ci"][0], 2) + r";\," + f(d["ci"][1], 2) + "]"
V["pool_win"], V["pool_em"], V["pool_inv"] = _ci(_P["win2"]), _ci(_P["em"]), _ci(_P["inv"])
V["c6crb"] = g([c for c in _M if c["M"] == 6 and c["sigma"] == 1.0 and c["n"] == 2000][0]["crb_phi_rel"], 2)
_sl = {}
for M in (3, 4, 6):
    a = [c for c in _M if c["M"] == M and c["sigma"] == 3.0 and c["n"] == 2000][0]; b = [c for c in _M if c["M"] == M and c["sigma"] == 4.0 and c["n"] == 2000][0]
    _sl[M] = math.log(b["crb_phi_rel"] / a["crb_phi_rel"]) / math.log(4 / 3)
V["slope3"], V["slope4"], V["slope6"] = f(_sl[3], 1), f(_sl[4], 1), f(_sl[6], 1)
V["t_inv"] = g(float(np.median([c["inv"]["time"] for c in _M])), 1)
_tw = [c["win2"]["time"] for c in _M if c["n"] == 2000]; _te = [c["em"]["time"] for c in _M if c["n"] == 2000]
V["t_win_lo"], V["t_win_hi"] = f(min(_tw), 2), f(max(_tw), 2); V["t_em_lo"], V["t_em_hi"] = f(min(_te), 2), f(max(_te), 1)
_mx = max(((c["em"]["share_at_cap"], c) for c in _M if c.get("em")), key=lambda t: t[0])
V["emcap"] = f(_mx[0], 2)
_c3 = [c for c in _M if c["M"] == 3 and c["sigma"] == 2.0 and c["n"] == 8000][0]
V["c3k"], V["c3w"], V["c3e"] = f(_c3["kappa_median"], 2), f(_c3["win2"]["mse_phi_rel"], 2), f(_c3["em"]["mse_phi_rel"], 3)
V["n_em2"] = str(sum(1 for r in _r2 if "em" in r))

# зоны: отношение RMS d_G окон (2 шага) к EM отдельно для kappa >= 0,4 и 0,1 <= kappa < 0,4
_hiz = [c["paired_rms_dG"]["win2"] / c["paired_rms_dG"]["em"] for c in _M if c["kappa_median"] >= 0.4 and c.get("paired_rms_dG")]
_miz = [c["paired_rms_dG"]["win2"] / c["paired_rms_dG"]["em"] for c in _M if 0.1 <= c["kappa_median"] < 0.4 and c.get("paired_rms_dG")]
V["hi_w2em_lo"], V["hi_w2em_hi"] = f(min(_hiz), 2), f(max(_hiz), 2)
V["mid_w2em_lo"], V["mid_w2em_hi"] = f(min(_miz), 2), f(max(_miz), 2)
V["n_hi"], V["n_mid"] = str(len(_hiz)), str(len(_miz))
_c38 = [c for c in _M if c["M"] == 3 and c["sigma"] == 2.0 and c["n"] == 8000][0]
V["c3w1"] = f(_c38["win"]["mse_phi_rel"], 2); V["c3inv"] = f(_c38["inv"]["mse_phi_rel"], 3)
_sp = [c["em"]["time"] / c["win2"]["time"] for c in _M if c["n"] == 2000 and c.get("em")]
V["sp_lo"], V["sp_hi"] = f(min(_sp), 0) if min(_sp) >= 2 else f(min(_sp), 1), f(max(_sp), 0)
_dg = sum(c["win2"].get("n_degenerate", 0) for c in _M)
V["n_deg2"] = str(_dg)
V["pool_w1"] = _ci(_P["win"])

_lo = [c["crb_phi_rel"] for c in _M if c["kappa_median"] < 0.1]
V["low_crb_lo"], V["low_crb_hi"] = g(min(_lo), 2), g(max(_lo), 2)
_l1 = [c for c in _M if c["kappa_median"] < 0.1 and c["crb_phi_rel"] < 1]
V["low_crb_n1"] = "; ".join(rf"$C_{c['M']}$, $\sg={f(c['sigma'], 0)}$, $n={c['n']}$" for c in _l1) or "таких нет"
