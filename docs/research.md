[← Главная](../README.md) · [Архив реализации](../windows/README.md)

# Исследовательские материалы

В [orbitrec](../src/orbitrec) собраны ранние методы для циклических сдвигов, быстрые корреляции и вычисления информации Фишера. В [orbit_windows](../src/orbit_windows) находится текущий метод окон. Для одношагового запуска используйте [recover](recovery.md). Исторические процедуры сохраняют настройки исходных экспериментов.

## Воспроизведение

Запускайте скрипты из [experiments](../experiments) после установки зависимостей для экспериментов. Время зависит от оборудования.

| Скрипт | Задача |
|---|---|
| first_order_simple_checks.py | Проверки локализованных функций первого порядка |
| localized_first_order_proof_checks.py | Проверки 1–18 из записки |
| orbit_localization_checks.py | Проверки 19–25 вдоль орбиты |
| spokoiny_localized_checks.py, first_moment_checks.py | Линейные множители и первые моменты |
| fisher_mra_checks.py --quick | Сокращённая проверка информации Фишера |
| explain_calcs.py | Таблицы и численные данные для записки |
| make_main_tex.py | [Сборка статьи](../paper/README.md) |

## Что проверяют тесты

Тесты эквивалентности сопоставляют общие функции с сохранёнными реализациями. Для одной версии векторного среднего допускается относительное расхождение до 1e-12 из-за порядка суммирования. Отдельно проверяются формулы окон методом Монте-Карло, тождества для информации Фишера и [одношаговое восстановление](../tests/test_recovery.py).

## Ограничения ранних вычислений

- В highdim.fisher при N ≤ chunk вторая часть выборки пуста и её оценка равна NaN.
- В numerics.logsumexp строка из одних отрицательных бесконечностей даёт NaN.
- Скрипты используют разные нормировки сигнала. Перед сравнением результатов проверьте масштаб и случайное зерно.

<details><summary>Исходная инструкция на английском для воспроизведения старых расчётов</summary>

## Quick start

```python
import numpy as np
from orbitrec import dist_orbit, psi, reflect, sample

theta = np.array([3.0, 1.0, 0.0, 0.0])
theta_r = reflect(theta)                      # same power spectrum, different orbit
np.allclose(np.abs(np.fft.fft(theta)), np.abs(np.fft.fft(theta_r)))   # True
dist_orbit(theta, theta_r) > 0                                          # True

# A localized window (centre x, width s) separates them; closed form, no simulation needed:
x = np.array([3.0, 0.0, 0.0, 1.0])
psi(theta, x, s=1.0, sigma=1.0), psi(theta_r, x, s=1.0, sigma=1.0)      # (0.0475, 0.0667)

Y = sample(theta, sigma=1.0, n=1000, rng=np.random.default_rng(0))      # MRA observations
```

Conventions: `(G_k theta)[i] = theta[(i - k) mod d] = np.roll(theta, k)[i]`; `Y = G_K theta + sigma * xi`, `K ~ U(Z_d)`.

## What the tests establish

* `tests/test_equivalence.py` (51 tests) -- the helper functions (`orbit`, `reflect`, `xcorr`, `softmax_rows`, `logsumexp`, `sample`,
  `psi`, `Psi`, ...) used to be copy-pasted with small variations in six scripts/modules (`first_order_simple_checks`,
  `localized_first_order_proof_checks`, `spokoiny_localized_checks`, `orbit_localization_checks`, `hd_core`, `fisher_mra`).
  `tests/legacy_reference.py` keeps those original copies (bodies unchanged, docstrings dropped) and the tests assert that the
  single library version reproduces every one of them with exact equality, except `psi`/`Psi` against the variant in
  `localized_first_order_proof_checks.py` (different argument order and summation order), asserted to a relative tolerance of 1e-12.
* `tests/test_windows.py` -- `psi`, `Psi` against Monte Carlo on the MRA model (5 standard errors).
* `tests/test_fisher.py` -- Theorem 1 identity `tr(sigma^2 I) = d E[pi_0] + A E[Q]`, Nishimori identity, REM quadrature
  vs direct Monte Carlo, small-noise limit `sigma^2 I -> Id`.
* Four deliberate mutations (wrong exponent in `psi`, a dropped term in `Q_rows`, shifted reflection, changed random-stream order)
  were each caught by the tests.

## Reproducing the papers' numbers

Run from `experiments/` (the scripts expect their data next to them). Fixed seeds; timings below were measured
with 6 jobs in parallel and single-threaded BLAS (`OMP_NUM_THREADS=1`).

| script | role | time | writes |
|---|---|---|---|
| `first_order_simple_checks.py` | checks of the "first order instead of third" note | ~1.5-2 min | `first_order_simple.json` |
| `localized_first_order_proof_checks.py` | checks [1]-[18] of `localized_first_order_proof.tex` | ~6 min | stdout |
| `orbit_localization_checks.py` | checks [19]-[25], localization along the orbit | ~40 min (2294-2375 s measured; the script's docstring says ~30 min) | stdout |
| `spokoiny_localized_checks.py` | localized linear test functions | ~0.5 min | stdout |
| `first_moment_checks.py` | first-moment notes | ~5 s | stdout |
| `fisher_mra_checks.py [--quick]` | Fisher information paper (`--quick`: ~1 min; full run ~45 min, **not run here**) | | `*.json`, figures |
| `explain_calcs.py` | numbers of `explain_fisher_mra.tex` | ~1 min | `explain_numbers.tex`, `explain_data.json` |
| `figures_*.py`, `first_order_simple_figure.py`, `explain_figures.py`, `fig_scheme.py` | figures (`explain_figures.py` needs the output of `explain_calcs.py`; `fig_scheme.py` is a module with `make_figure(letter)`) | not timed | `*.png` |
| `make_main_tex.py` | regenerates `paper/main.tex` from `tpl/` and the JSON numbers | seconds | `../paper/main.tex` |

**Refactoring check.** Before the helper functions were moved into `orbitrec`, the scripts were run in their original form;
afterwards the refactored scripts were run with the same seeds. For the seven check scripts above (including `fisher_mra_checks.py --quick`)
the outputs are identical: all generated JSON/`.tex` files are byte-identical, and stdout is identical after masking timings,
with one exception: a line printing a ~1e-16 rounding-error diagnostic (`[5]` of `localized_first_order_proof_checks.py`) changes in its second digit
because `Psi` now sums in a different order. `orbit_localization_checks.py` was run to completion in both versions (all RUN_* flags on) and produced identical output.

Two further observations:

* Regenerating `first_order_simple.json` from scratch reproduces the stored file except for two entries of `kl/quad_relerr_24_32`
  (quadrature errors of order 1e-9; relative difference ~1e-3). The original code gives the same values on this machine, so this is
  platform-level rounding, not a result of the refactoring.
* Figure scripts that were run: `figures_highdim.py`, `figures_first_order.py`, `first_order_simple_figure.py`, `explain_figures.py`,
  `fig_scheme.make_figure`, and `fisher_mra_checks.py --output-only` (three figures from the stored JSON). The recomputed PNGs are not
  byte-identical to the stored ones (the Matplotlib / font version changes the cropped size by a few pixels); only `fig_window.png`
  was compared by eye against the stored figure, and it matches in content. `highdim_numbers.json` is reproduced byte-for-byte.

## Known quirks (inherited from the original code, not changed)

* `highdim.fisher(..., N, chunk=20000)`: if `N <= chunk` the second half-sample is empty and its returned estimate is `NaN`
  (with a `RuntimeWarning`).
* `numerics.logsumexp` does not special-case infinite entries (a row of only `-inf` gives `nan`), unlike `scipy.special.logsumexp`.
  It was kept as is so that all numbers stay bit-for-bit unchanged.
* The module docstrings and comments of the **experiment scripts** are still in Russian (each script has an English `# EN:` summary on line 2);
  the library under `src/` is in English.
* Four functions called `signal` look like duplicates but are not (different normalisations: `||theta||^2 = d`, unit norm, a DFT of a
  Gaussian signal, a spike/Gaussian switch). Only the one in `orbit_localization_checks.py` was replaced, by
  `fisher.gaussian_signal(d, 1000 + d)` (identical output, covered by a test); the other three stay in their scripts.
* Scripts rely on the script's directory being on `sys.path` (default for `python script.py`).

## Not included on purpose

Third-party PDFs (`materials/`), rendered pages of them (`src/`), the neighbouring GMM repository, private correspondence
and notes, screenshots, a 210 MB TeX distribution archive, intermediate plans. See `.gitignore`.

</details>
