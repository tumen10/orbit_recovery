# windows/ — пакет orbit_windows (метод окон)

Восстановление орбиты методом окон (локализованных моментов): реализация к документу «Восстановление орбиты методом локализованных моментов», версия 5.
Описание реализации — `doc/implementation.pdf`.

- Процедура A (конечная группа): `recover_orbit_finite(Y, group, sigma)`; процедура B (SO(2)): `recover_orbit_so2(Y, action, sigma)`.
  По умолчанию два шага: подгонка с W = I, затем одна подгонка с весом 1/ψ_j(x̂₁)² (`weight="relative"`);
  `weight="identity"` оставляет только первый шаг. Результат первого шага — `res.first`.
- Стандартные ошибки по данным: `standard_errors(res, Y)` → `se_r`, `se_phi` (для C_M на плоскости), `cov`.
  Асимптотическая ковариация при известном θ (для сравнения с границей Крамера–Рао): `asymptotic_cov_grid(theta, M, sigma, s)` —
  точное интегрирование на сетке для C_M на плоскости (вместе с информацией Фишера); `asymptotic_cov(theta, group, sigma, s)` —
  Монте-Карло для любой конечной группы (при малой угловой информации смещена, см. раздел 7 документа).
- Центры окон — все наблюдения; среднее окна считается без своей точки (несмещённо).
- Результат — объект `Orbit`: `points()`, `canonical()`, `coords()` (для C_M — (r, φ mod 2π/M)), `distance()`.
- Диагностика большого шума: `angle_signal(res, sigma)`; κ ≥ 0,4 — угол определяется, 0,1–0,4 — переходная зона,
  < 0,1 — считать угол неопределённым (эвристика по C_3, C_4, C_6).
- EM (`em`, `em_multistart`) и методы инвариантов — эталоны для сравнения, а не часть метода: `invariants_rot2d` (C_M на плоскости,
  степени 2 и M), `invariants_shift` / `invariants_shift_fit` (циклические сдвиги, среднее, спектр мощности, биспектр).
- Теория (раздел 7 документа): состоятельность и асимптотическая нормальность обоих шагов при центрах во всех наблюдениях,
  состоятельность стандартных ошибок, предел узких окон — с доказательствами; раздел 11 — пара сигналов в R^8, которую не различают
  инварианты степени ≤ 3, а окна различают.

Пакет лежит в `src/orbit_windows/` и ставится вместе с `orbitrec` (`pip install -e .` в корне репозитория).
Здесь: `tests/run_tests.py` — 48 проверок (их же запускает `pytest` из корня), `scripts/` — эксперименты и рисунки,
`results/` — сырые результаты прогонов, по которым собран документ, `doc/` — исходники и PDF документа.

Запуск (из папки `windows/` после `pip install -e ..`, `OMP_NUM_THREADS=1`; префикс `PYTHONPATH=.` тогда не нужен):

    PYTHONPATH=. python tests/run_tests.py          # 48 проверок, ~20 с
    PYTHONPATH=. python scripts/base_example.py     # базовый пример C4 в R^2
    python scripts/fig_base.py
    PYTHONPATH=. python scripts/experiments.py 7    # повторы, большой шум (~1,5 ч на 7 процессах)
    PYTHONPATH=. python scripts/experiments2.py 7   # группы C3, C4, C6, три метода
    PYTHONPATH=. python scripts/experiments3.py 7   # второй шаг и стандартные ошибки на тех же выборках
    PYTHONPATH=. python scripts/quadrature_check.py # Ω и граница Крамера–Рао точным интегрированием (~1 мин)
    PYTHONPATH=. python scripts/efficiency.py       # то же методом Монте-Карло (только для сверки)
    PYTHONPATH=. python scripts/weights_pilot.py 4  # сравнение весов второго шага
    PYTHONPATH=. python scripts/noise_theory.py
    python scripts/fig_noise.py
    PYTHONPATH=. python scripts/summary_compare.py && python scripts/fig_compare.py
    PYTHONPATH=. python scripts/blind_pair.py 7     # пара сигналов в R^8 (~3 мин на 7 процессах)
    PYTHONPATH=. python scripts/fig_blind.py
    python doc/make_doc.py && cd doc && xelatex implementation.tex   # (3 раза)
