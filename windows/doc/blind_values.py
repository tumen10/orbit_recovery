# Числа раздела «Где окна нужны»; исполняется внутри make_doc.py. Источник --- results/blind_summary.json (scripts/fig_blind.py).
_B = json.load(open(os.path.join(RES, "blind_summary.json")))
_p = _B["params"]
V["blind_par"] = (rf"$c_0={f(_p['c0'], 1)}$, $a={f(_p['a'], 0)}$, $b={f(_p['b'], 1)}$, $\alpha={f(_p['alpha'], 1)}$, "
                  rf"$\beta={f(_p['beta'], 0)}$")
V["blind_invdiff"] = g(max(_B["inv_diff"].values()), 1)
_z = _B["deg4"][0]
V["blind_deg4"] = f(_z[0], 1) + ("-" if _z[1] < 0 else "+") + f(abs(_z[1]), 1) + "i"
V["blind_dxx"] = f(_B["d_orbits"], 3); V["blind_normx"] = f(_B["norm_x"], 3)
_bc = [c for c in _B["cells"] if c["sig"] == "blind"]
_cell = lambda sg, n: next(c for c in _bc if c["sigma"] == sg and c["n"] == n)
_inv = [c["inv"]["rms"] for c in _bc]
V["inv_lo"], V["inv_hi"] = f(min(_inv), 2), f(max(_inv), 2)
_ip = [100 * c["inv"]["closer_to_partner"] for c in _bc]
V["inv_part_lo"], V["inv_part_hi"] = f(min(_ip), 0), f(max(_ip), 0)
V["w1_a"], V["w1_b"] = f(_cell(1.0, 1000)["win"]["rms"], 3), f(_cell(1.0, 16000)["win"]["rms"], 3)
V["e1_a"], V["e1_b"] = f(_cell(1.0, 1000)["em"]["rms"], 3), f(_cell(1.0, 16000)["em"]["rms"], 3)
_we = [c["win"]["rms"] / c["em"]["rms"] for c in _bc]
V["we_lo"], V["we_hi"] = f(min(_we), 2), f(max(_we), 2)
_c15 = _cell(1.5, 1000)
V["w15"], V["e15"], V["w15p"] = f(_c15["win"]["rms"], 2), f(_c15["em"]["rms"], 2), f(100 * _c15["win"]["closer_to_partner"], 0)
V["w15first"], V["w15two"] = f(_cell(1.5, 4000)["win"]["first_rms"], 3), f(_cell(1.5, 4000)["win"]["rms"], 3)
_gc = sorted([c for c in _B["cells"] if c["sig"] == "generic"], key=lambda c: c["sigma"])
V["gen_line"] = "; ".join(rf"при $\sg={f(c['sigma'], 1)}$ --- ${f(c['win']['rms'], 3)}$, ${f(c['em']['rms'], 3)}$ и ${f(c['inv']['rms'], 3)}$" for c in _gc)
_sm = [c for c in _bc if c["n"] <= 4000]
V["t_small"] = (rf"окон --- ${f(min(c['win']['time'] for c in _sm), 2)}$--${f(max(c['win']['time'] for c in _sm), 2)}$~с, EM --- "
                rf"${f(min(c['em']['time'] for c in _sm), 2)}$--${f(max(c['em']['time'] for c in _sm), 2)}$~с")
V["t_big"] = "; ".join(rf"при $\sg={f(c['sigma'], 1)}$ --- ${f(c['win']['time'], 1)}$ против ${f(c['em']['time'], 1)}$~с"
                       for c in sorted([c for c in _bc if c["n"] == 16000], key=lambda c: c["sigma"]))
