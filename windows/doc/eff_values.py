# Числа раздела «Второй шаг»; исполняется внутри make_doc.py (дополняет словарь V).
# Источники: results/quadrature_check.json (scripts/quadrature_check.py, точное интегрирование), results/efficiency.json
# (scripts/efficiency.py, Монте-Карло --- только для сверки), results/exp_summary.json (scripts/fig_noise.py после
# scripts/experiments3.py), results/weights_pilot.json (scripts/weights_pilot.py).
_E = json.load(open(os.path.join(RES, "efficiency.json")))
_Q = json.load(open(os.path.join(RES, "quadrature_check.json")))
V["eff_m"] = f"{_E['m']:,}".replace(",", r"\,")
V["eff_R"] = str(_E["R"])
V["q_refine"] = g(max(r["rel_diff"] for r in _Q["refine"]), 1)
V["tab_eff"] = "\n".join(rf"{f(r['sigma'], 2)} & {f(r['identity']['eff_r'], 3)} & {f(r['relative']['eff_r'], 3)} & "
                         rf"{f(r['identity']['eff_phi'], 3)} & {f(r['relative']['eff_phi'], 3)}\\" for r in _Q["sigma_grid"])
for _k, _w, _c in (("effphi_I", "identity", "eff_phi"), ("effphi_2", "relative", "eff_phi"), ("effr_I", "identity", "eff_r"), ("effr_2", "relative", "eff_r")):
    _v = [r[_w][_c] for r in _Q["sigma_grid"]]
    V[_k + "_lo"], V[_k + "_hi"] = f(min(_v), 2), f(max(_v), 2)
V["eff_groups"] = "; ".join(rf"$C_{r['M']}$, $\sg={f(r['sigma'], 0)}$: радиус ${f(r['relative']['eff_r'], 2)}$, угол ${f(r['relative']['eff_phi'], 2)}$ "
                            rf"(при $W=I$: ${f(r['identity']['eff_r'], 2)}$ и ${f(r['identity']['eff_phi'], 2)}$)" for r in _Q["groups"])
_us = sorted({r["s_over"] for r in _Q["narrow"]}, reverse=True)
_fmt_u = lambda u: f(u, 3) if abs(u - 0.763) < 1e-9 else (f(u, 2) if u < 0.1 else (f(u, 1) if u % 1 else f(u, 0)))
V["q_head"] = " & ".join(_fmt_u(u) for u in _us)
V["q_ncol"] = str(len(_us)); V["q_ncol1"] = str(len(_us) + 1); V["q_cols"] = "c" * len(_us)
_rows = []
for _sg in sorted({r["sigma"] for r in _Q["narrow"]}):
    for _w, _wn in (("relative", "два шага"), ("identity", "$W=I$")):
        for _c, _cn in (("eff_r", "$r$"), ("eff_phi", r"$\phi$")):
            _cells = [next(r for r in _Q["narrow"] if r["sigma"] == _sg and r["s_over"] == u)[_w][_c] for u in _us]
            _rows.append(rf"$\sg={f(_sg, 0)}$, {_wn}, {_cn} & " + " & ".join(f(c_, 3) for c_ in _cells) + r"\\")
V["tab_q"] = "\n".join(_rows)
_smin = min(_us)
_lim = [r for r in _Q["narrow"] if r["s_over"] == _smin]
V["q_smin"] = _fmt_u(_smin)
V["q_lim2"] = f(min(min(r["relative"]["eff_r"], r["relative"]["eff_phi"]) for r in _lim), 4)
V["q_lim1"] = (r"по углу $" + f(max(r["identity"]["eff_phi"] for r in _lim), 2) + r"$ и меньше, по радиусу $"
               + f(max(r["identity"]["eff_r"] for r in _lim), 2) + r"$ и меньше")
_amr, _amp = set(), set()
for _sg in sorted({r["sigma"] for r in _Q["narrow"]}):
    _rs = [r for r in _Q["narrow"] if r["sigma"] == _sg]
    _amr.add(min(_rs, key=lambda r: r["relative"]["eff_r"])["s_over"]); _amp.add(min(_rs, key=lambda r: r["relative"]["eff_phi"])["s_over"])
_amf = lambda S_: " и ".join(rf"$s/\sg={_fmt_u(u)}$" for u in sorted(S_))
V["q_argmin"] = f"по радиусу --- при {_amf(_amr)}, по углу --- при {_amf(_amp)}"
_dev = [abs(r["mc"][w][c] / r[w][c] - 1) for r in _Q["sigma_grid"] for w in ("identity", "relative") for c in ("eff_r", "eff_phi")]
V["mc_dev_a2"] = str(math.ceil(100 * max(_dev)))
_bias = [1 - r["mc"][w][c] / r[w][c] for r in _Q["width_grid"] + _Q["groups"] for w in ("identity", "relative") for c in ("eff_r", "eff_phi")]
V["mc_dev_max"] = f(100 * max(_bias), 0)

_S = json.load(open(os.path.join(RES, "exp_summary.json")))["summary"]
_G = [e for e in _S if e["kind"] == "grid" and "win2" in e]
_hi = [e for e in _G if e["win2"]["kappa_median"] >= 0.4]
V["tab_cov"] = "\n".join(rf"{f(e['sigma'], 2)} & {e['n']} & {e['win2']['reps']} & {f(e['win2']['ratio_omega_r'], 2)} & "
                         rf"{f(e['win2']['ratio_omega_phi'], 2)} & {f(100 * e['win2']['cover_r'], 0)}\% & {f(100 * e['win2']['cover_phi'], 0)}\%\\"
                         for e in sorted(_hi, key=lambda e: (e["n"], e["sigma"])))
_reps = sorted({e["win2"]["reps"] for e in _hi})
V["cov_reps"] = f"{_reps[0]} до {_reps[-1]}" if len(_reps) > 1 else str(_reps[0])
V["cov_se"] = f(100 * math.sqrt(0.95 * 0.05 / max(_reps)), 0) + "--" + f(100 * math.sqrt(0.95 * 0.05 / min(_reps)), 0)
_allr = [e["win2"]["cover_r"] for e in _hi]; _allp = [e["win2"]["cover_phi"] for e in _hi]
_mid = [e for e in _G if 0.1 <= e["win2"]["kappa_median"] < 0.4]
_low = [e for e in _G if e["win2"]["kappa_median"] < 0.1]
_note = (rf"По всем ячейкам этой таблицы ({len(_hi)}) покрытие радиуса --- от ${f(100 * min(_allr), 0)}\%$ до ${f(100 * max(_allr), 0)}\%$, угла --- от "
         rf"${f(100 * min(_allp), 0)}\%$ до ${f(100 * max(_allp), 0)}\%$.")
_rows3 = [json.loads(l) for l in open(os.path.join(RES, "exp3_runs.jsonl")) if l.strip()]
def _halfw(e):
    v = [r["win2"]["se_phi"] for r in _rows3 if r["src"] == "exp1" and r["kind"] == "grid" and r["sigma"] == e["sigma"] and r["n"] == e["n"] and np.isfinite(r["win2"]["se_phi"])]
    return 1.96 * float(np.median(v))
_CM = json.load(open(os.path.join(RES, "compare_summary.json")))["multi"]
_midm = [c["win2"]["cover_phi"] for c in _CM if 0.1 <= c["kappa_median"] < 0.4]
if _mid or _midm:
    _cv = [e["win2"]["cover_phi"] for e in _mid] + _midm
    _note += (rf" В переходной зоне ($0{{,}}1\le\kappa_\phi<0{{,}}4$; ячеек здесь и в разделе~\ref{{sec:compare}}: {len(_cv)}) покрытие угла "
              rf"--- от ${f(100 * min(_cv), 0)}\%$ до ${f(100 * max(_cv), 0)}\%$: нормальное приближение для угла там ненадёжно.")
if _low:
    _hw = [_halfw(e) for e in _low]
    _note += (rf" При $\kappa_\phi<0{{,}}1$ (ячеек: {len(_low)}) медианная полуширина интервала для угла --- от ${f(min(_hw), 2)}$ до ${f(max(_hw), 1)}$ "
              rf"при полуширине сектора $\pi/4={f(math.pi / 4, 3)}$: интервал почти или полностью накрывает сектор, и высокое покрытие "
              rf"(${f(100 * min(e['win2']['cover_phi'] for e in _low), 0)}$--${f(100 * max(e['win2']['cover_phi'] for e in _low), 0)}\%$) ничего не говорит; "
              rf"покрытие радиуса там ${f(100 * min(e['win2']['cover_r'] for e in _low), 0)}$--${f(100 * max(e['win2']['cover_r'] for e in _low), 0)}\%$.")
V["cov_note"] = _note

_P = json.load(open(os.path.join(RES, "weights_pilot.json")))["summary"]
V["pil_reps"] = str(_P[0]["reps"])
V["tab_pil"] = "\n".join(rf"{f(r['sigma'], 2)} & {f(r['I']['rms_dG'], 3)} & {f(r['invvar']['rms_dG'], 3)} & {f(r['vinv_best']['rms_dG'], 3)} & "
                         rf"{f(r['rel']['rms_dG'], 3)} & {f(r['I']['nmse_r'], 2)} & {f(r['invvar']['nmse_r'], 2)} & {f(r['vinv_best']['nmse_r'], 2)} & {f(r['rel']['nmse_r'], 2)}\\" for r in _P)
_thr = lambda s_: s_.replace("vinv_", "")
V["pil_thr"] = ", ".join(rf"$\sg={f(r['sigma'], 2)}$: ${g(float(_thr(r['vinv_best']['threshold'])), 1)}$" for r in _P)
V["pil_worst"] = f(max(max(r[k]["rms_dG"] for k in r if k.startswith("vinv_") and k != "vinv_best") / r["vinv_best"]["rms_dG"] for r in _P), 2)
V["pil_relse"] = f(100 / math.sqrt(2 * _P[0]["reps"]), 0)
_gn = [100 * (1 - r["vinv_best"]["rms_dG"] / r["rel"]["rms_dG"]) for r in _P if r["sigma"] >= 1]
V["pil_gain_lo"], V["pil_gain_hi"] = f(min(_gn), 0), f(max(_gn), 0)
_rd = [r["vinv_best"]["nmse_r"] / r["rel"]["nmse_r"] for r in _P]
V["pil_rad_lo"], V["pil_rad_hi"] = f(min(_rd), 2), f(max(_rd), 2)

V["efflossmax"] = str(math.ceil(100 * (1 - min(r["relative"]["eff_phi"] for r in _Q["sigma_grid"]))))
V["t_eff"] = f(_E["time_s"] / 60, 0) + "~мин"
_lg = [l for l in open(os.path.join(RES, "exp3_log.txt"), encoding="utf-8") if "/" in l and "с" in l]
V["t_exp3"] = (f(float(_lg[-1].split()[1]) / 3600, 1) + "~ч на $7$ процессах") if _lg else "---"

_om = [e["win2"][k] for e in _hi for k in ("ratio_omega_r", "ratio_omega_phi")]
V["om_lo"], V["om_hi"] = f(min(_om), 2), f(max(_om), 2)
V["om_se"] = f(math.sqrt(2 / max(_reps)), 2) + "--" + f(math.sqrt(2 / min(_reps)), 2)

V["t_quad"] = f(_Q["time_s"] / 60, 0) + "~мин" if _Q["time_s"] >= 90 else f(_Q["time_s"], 0) + "~с"
_bl = [l for l in open(os.path.join(RES, "blind_log.txt"), encoding="utf-8") if "/" in l and "с" in l]
V["t_blind"] = (f(float(_bl[-1].split()[1]) / 60, 0) + "~мин на $7$ процессах") if _bl else "---"
