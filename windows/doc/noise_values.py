# Числа раздела о большом шуме; исполняется внутри make_doc.py (дополняет словарь V).
_A = {r["sigma"]: r for r in json.load(open(os.path.join(RES, "noise_theory.json")))}
_S = EX["summary"]
_cap = EX["phi_cap"]
_G = [e for e in _S if e["kind"] == "grid"]
_W = sorted([e for e in _S if e["kind"] == "width"], key=lambda e: e["width"])
_r = math.hypot(1.0, 0.4)
V["cap"] = f(_cap, 4)
V["snr_lo"] = f(_r ** 2 / (2 * 0.25), 2); V["snr_hi"] = f(_r ** 2 / (2 * 9), 3)
V["tab_amp"] = "\n".join(rf"{f(a['sigma'], 2)} & {f(a['t_median'], 3)} & ${g(a['amp_median'], 2)}$ & ${g(a['amp_q90'], 2)}$ & ${g(a['bound_median'], 2)}$\\"
                         for a in _A.values())
_sg = np.array([c["sigma"] for c in CRB]); _vr = np.array([c["var_r"] for c in CRB]); _vp = np.array([c["var_phi"] for c in CRB])
_slr = np.r_[np.nan, np.diff(np.log(_vr)) / np.diff(np.log(_sg))]; _slp = np.r_[np.nan, np.diff(np.log(_vp)) / np.diff(np.log(_sg))]
V["tab_crb"] = "\n".join(rf"{f(s_, 2)} & ${g(a_, 3)}$ & ${g(b_, 3)}$ & {'---' if np.isnan(c_) else f(c_, 2)} & {'---' if np.isnan(d_) else f(d_, 2)}\\"
                         for s_, a_, b_, c_, d_ in zip(_sg, _vr, _vp, _slr, _slp))
_e8 = sorted([e for e in _G if e["n"] == 8000], key=lambda e: e["sigma"])
V["tab_sim"] = "\n".join(
    rf"{f(e['sigma'], 2)} & ${g(e['win2']['nmse_r'], 3)}$ & ${g(e['win']['nmse_r'], 3)}$ & ${g(e['em']['nmse_r'], 3)}$ & ${g(e['crb_var_r'], 3)}$ & "
    rf"${g(e['win2']['mse_phi'] / _cap, 2)}$ & ${g(e['win']['mse_phi'] / _cap, 2)}$ & ${g(e['em']['mse_phi'] / _cap, 2)}$ & ${g(e['crb_var_phi'] / e['n'] / _cap, 2)}$ & "
    rf"{f(e['win2']['time_median'], 1)} & {f(e['em']['time_median'], 1)}\\" for e in _e8)
V["bias_max"] = f(max(abs(e["win2"]["bias_r"]) for e in _G), 3)
_c15 = [e for e in _e8 if e["sigma"] == 1.5][0]
V["cap15"] = f(_c15["win2"]["mse_phi"] / _cap, 2); V["cap15em"] = f(_c15["em"]["mse_phi"] / _cap, 2)
V["n_need3"] = g([c for c in CRB if c["sigma"] == 3.0][0]["var_phi"] / 0.01, 2)
_rat = [e["ratio_rms_dG_win_em_paired"] for e in _G if e["sigma"] <= 1.5 and e["n"] <= 8000]
V["ratio_lo"] = f(min(_rat), 2); V["ratio_hi"] = f(max(_rat), 2)
_rat2 = [e["ratio_rms_dG_win2_em_paired"] for e in _G if e["sigma"] <= 1.5 and e["n"] <= 8000]
V["ratio2_lo"] = f(min(_rat2), 2); V["ratio2_hi"] = f(max(_rat2), 2)
_c3 = [e for e in _e8 if e["sigma"] == 3.0][0]
V["speed3"] = f(_c3["em"]["time_median"] / _c3["win2"]["time_median"], 0)
V["t32"] = f(np.median([e["win2"]["time_median"] for e in _G if e["n"] == 32000]), 0)
_st = {}
for e in _G:
    for k_, v_ in e["win"]["statuses"].items():
        _st.setdefault(k_, []).append((e["sigma"], e["n"], v_))
V["n_win_runs"] = str(sum(e["win"]["reps"] for e in _G))
_bad = [(k_, s_, n_, v_) for k_, L in _st.items() if k_ != "linear_converged" for s_, n_, v_ in L]
V["n_bad"] = str(sum(b[3] for b in _bad))
V["bad_list"] = "; ".join(rf"{b[3]} --- \code{{{b[0]}}} при $\sg={f(b[1], 1)}$, $n={b[2]}$" for b in _bad) or "нет"
_bad2 = [(k_, e["sigma"], e["n"], v_) for e in _G for k_, v_ in e["win2"]["statuses"].items() if k_ != "linear_converged"]
V["n_bad2"] = ("; ".join(rf"{b[3]} --- \code{{{b[0]}}} при $\sg={f(b[1], 1)}$, $n={b[2]}$" for b in _bad2)) if _bad2 else "ни одного"
V["tab_diag"] = "\n".join(
    rf"{f(e['sigma'], 2)} & {e['n']} & ${g(_A[e['sigma']]['amp_median'] * math.sqrt(e['n']), 2)}$ & {f(e['win2']['mse_phi'] / _cap, 3)} & {f(e['em']['mse_phi'] / _cap, 3)}\\"
    for e in sorted(_G, key=lambda e: (e["sigma"], e["n"])))
V["w03"] = f(_W[0]["win2"]["nmse_r"] / _W[0]["crb_var_r"], 1)
_mid = [e["win2"]["nmse_r"] / e["crb_var_r"] for e in _W if 0.7 <= e["width"] <= 1.6]
V["wmid"] = f(min(_mid), 2) + "--" + f(max(_mid), 2)
_ph = [e["win2"]["mse_phi"] / _cap for e in _W]
V["wphi_lo"] = f(min(_ph), 2); V["wphi_hi"] = f(max(_ph), 2)
V["t_exp"] = "$1{,}5$~ч на $7$ процессах"
_rr = [e["win2"]["nmse_r"] / e["crb_var_r"] for e in _e8]
V["rr_lo"] = f(min(_rr), 2); V["rr_hi"] = f(max(_rr), 2)
