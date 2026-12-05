# -*- coding: utf-8 -*-
# EN: Numerical checks for the first-moment notes (MRA / cryo-EM): five checks and an optional figure.
"""
Численные проверки к запискам о моменте первого порядка (MRA / крио-ЭМ).

Модель:  Y_i = R_{S_i} theta + sigma * Z_i,   S_i ~ p на Z_L,   Z_i ~ N(0, I_L).
В частотах: сдвиг умножает k-ю компоненту на exp(-2 pi i k S / L),
            шум в полосе имеет масштаб sigma * sqrt(L).

Что проверяется (нумерация совпадает с утверждениями в first_moment_simple.tex):
  1) равномерное p: первый момент несёт только k = 0 (всё остальное — ровно ноль);
  2) неравномерное известное p: первый момент = свёртка, n* ~ sigma^2, формула точна;
  3) неравномерное неизвестное p: явная вторая пара (p', theta') с тем же первым моментом;
  4) проекция: отображение первого момента теряет ранг, есть слепое подпространство;
  5) критерий перехода |p_hat_k| > c_w * rho_a * rho_b между линейной и кубической ветвями.

Запуск:      python first_moment_checks.py
Зависимости: numpy;  matplotlib — только если MAKE_FIGURE = True.
"""
import numpy as np

# ============================== ЧТО МЕНЯТЬ ==============================
L       = 16            # длина сигнала = размер группы сдвигов Z_L
K       = 3             # целевая частота, которую восстанавливаем
KAPPA   = 1.5           # неравномерность распределения сдвигов (фон Мизес);
                        #   KAPPA = 0  -> равномерное, KAPPA больше -> сильнее сконцентрировано
EPS     = 0.30          # требуемая относительная ошибка на theta_hat_K
SIGMAS  = (2.0, 4.0, 8.0, 16.0)   # сетка уровней шума
ANCHORS = (1, 2)        # якорные частоты для кубической ветви (слово (1,2) даёт k = 3)
C_W     = 0.655         # измеренная константа слова (1,2); см. записку о локализации
SEED    = 7             # зерно генератора; меняйте, чтобы взять другой случайный сигнал
QUICK   = True          # True: быстрый прогон (~30 c). False: полный (~5 мин, больше памяти)
MAKE_FIGURE = False     # True: сохранить рисунок first_moment_feasibility.png
# ========================================================================

NMAX  = 300_000 if QUICK else 3_000_000   # потолок на размер выборки в проверке 2
REPS  = 60      if QUICK else 200         # число повторов для оценки ошибки
N_UNI = 200_000 if QUICK else 2_000_000   # размер выборки в проверке 1
CHUNK = 100_000                            # размер блока (память); на результат не влияет


def signal(L, seed):
    """Случайный вещественный сигнал и его ДПФ."""
    return np.fft.fft(np.random.default_rng(seed).standard_normal(L))


def von_mises(L, kappa, mu=0.0):
    """Распределение сдвигов на Z_L. kappa = 0 даёт равномерное."""
    g = np.arange(L)
    w = np.exp(kappa * np.cos(2 * np.pi * (g - mu) / L))
    return w / w.sum()


def p_hat(p, k):
    """k-й коэффициент Фурье распределения: E[exp(-2 pi i k S / L)] с нашим знаком."""
    g = np.arange(len(p))
    return (p * np.exp(2j * np.pi * k * g / L)).sum()


def sample_band_mean(TH, k, p, sigma, n, rng):
    """Среднее Y_hat_k по n наблюдениям, блоками (память не растёт с n)."""
    tot, left = 0j, n
    while left > 0:
        m = min(CHUNK, left); left -= m
        S = rng.choice(L, size=m, p=p)
        z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        tot += (np.exp(-2j * np.pi * k * S / L) * TH[k] + sigma * np.sqrt(L / 2) * z).sum()
    return tot / n


# --------------------------------------------------------------- проверка 1
def check1_uniform(TH, sigma=4.0, n=N_UNI, seed=SEED + 1):
    """Утверждение 1: при равномерном p первый момент несёт только k = 0."""
    rng = np.random.default_rng(seed)
    p = von_mises(L, 0.0)                      # равномерное
    ks = [0, 1, 2, 3]
    m = [abs(sample_band_mean(TH, k, p, sigma, n, rng)) for k in ks]
    floor = sigma * np.sqrt(L / n)             # уровень, ниже которого ничего не различить
    print(f"\n[1] равномерное p, sigma={sigma}, n={n:,}")
    print("     k      |mean Y_k|     |theta_k|   ")
    for k, v in zip(ks, m):
        print(f"    {k}      {v:10.4f}    {abs(TH[k]):10.4f}")
    print(f"    шумовой пол sigma*sqrt(L/n) = {floor:.4f}"
          f"   ->  при k != 0 сигнала нет, только шум")
    return m, floor


# --------------------------------------------------------------- проверка 2
def check2_known_p(TH, k=K, kappa=KAPPA, eps=EPS, sigmas=SIGMAS, seed=SEED + 2):
    """Утверждение 2: при известном неравномерном p работает деление, n* ~ sigma^2."""
    rng = np.random.default_rng(seed)
    p = von_mises(L, kappa); ph = p_hat(p, k)
    var_shift = abs(TH[k])**2 * (1 - abs(ph)**2)      # «шум самих сдвигов»
    print(f"\n[2] известное p (фон Мизес kappa={kappa}), k={k}, |p_hat_k|={abs(ph):.4f}")
    print("     sigma      n*(точное)  n*(асимпт.)   n(взято)  eps(предсказ) eps(измерено) отношение")
    rows = []
    for s in sigmas:
        # точная формула учитывает «шум самих сдвигов»; асимптотическая — только шум измерения
        n_star = (s**2 * L + var_shift) / (eps**2 * abs(TH[k])**2 * abs(ph)**2)
        n_asym = (s**2 * L) / (eps**2 * abs(TH[k])**2 * abs(ph)**2)
        n = int(min(np.ceil(n_star), NMAX))
        eps_pred = np.sqrt((s**2 * L + var_shift) / n) / (abs(ph) * abs(TH[k]))
        est = np.array([sample_band_mean(TH, k, p, s, n, rng) / np.conj(ph) for _ in range(REPS)])
        eps_meas = np.sqrt(np.mean(abs(est - TH[k])**2)) / abs(TH[k])
        rows.append((s, n_star, n_asym, n, eps_pred, eps_meas))
        print(f"    {s:6.1f}  {n_star:11.4g}  {n_asym:11.4g}  {n:9d}  {eps_pred:12.3f}"
              f"  {eps_meas:12.3f}  {eps_meas/eps_pred:8.2f}")
    lg = np.log([r[0] for r in rows])
    sl  = np.polyfit(lg, np.log([r[1] for r in rows]), 1)[0]
    sla = np.polyfit(lg, np.log([r[2] for r in rows]), 1)[0]
    print(f"    наклон n* по sigma: {sl:.2f} (точная формула, при малом sigma её уплощает")
    print(f"    слагаемое «шум сдвигов»)  и  {sla:.2f} (асимптотическая: ровно sigma^2)")
    return rows, sl


# --------------------------------------------------------------- проверка 3
def check3_unknown_p(TH, kappa=KAPPA, kappa2=0.7, mu2=2.0):
    """Утверждение 3: при неизвестном p первый момент не различает две разные пары."""
    p, p2 = von_mises(L, kappa), von_mises(L, kappa2, mu2)
    ratio = np.array([np.conj(p_hat(p, k)) / np.conj(p_hat(p2, k)) for k in range(L)])
    TH2 = np.fft.fft(np.real(np.fft.ifft(ratio * TH)))       # второй сигнал, вещественный
    m1 = np.array([np.conj(p_hat(p,  k)) * TH[k]  for k in range(L)])
    m2 = np.array([np.conj(p_hat(p2, k)) * TH2[k] for k in range(L)])
    th, th2 = np.real(np.fft.ifft(TH)), np.real(np.fft.ifft(TH2))
    d = min(np.linalg.norm(np.roll(th2, s) - th) for s in range(L)) / np.linalg.norm(th)
    print(f"\n[3] неизвестное p: пары (p, theta) и (p', theta')")
    print(f"    max |разность первых моментов| = {np.abs(m1 - m2).max():.2e}   (то есть совпадают)")
    print(f"    расстояние между орбитами      = {d:.2f} нормы сигнала  (то есть это разные сигналы)")
    return d


# --------------------------------------------------------------- проверка 4
def check4_projection(kappa=KAPPA):
    """Утверждение 4: проекция делает отображение первого момента неинъективным."""
    p = von_mises(L, kappa)
    P = np.zeros((L // 2 + 1, L))                 # проекция склеивает i и -i
    for i in range(L // 2 + 1):
        P[i, i] += 1; P[i, (-i) % L] += 1
    T = np.array([[p[(i - j) % L] for j in range(L)] for i in range(L)])   # свёртка с p
    M = P @ T
    s = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(s > 1e-10))
    ker = np.linalg.svd(M)[2][r:]
    print(f"\n[4] проекция: отображение первого момента {M.shape}, ранг {r}, "
          f"слепое подпространство размерности {M.shape[1] - r}")
    print(f"    добавление вектора из ядра меняет первый момент на {np.abs(M @ ker[0]).max():.1e}")
    return r, M.shape


# --------------------------------------------------------------- проверка 5
def check5_crossover(TH, k=K, kappa=KAPPA, anchors=ANCHORS, c_w=C_W, sigmas=SIGMAS):
    """Критерий: линейная ветвь выгоднее кубической, пока |p_hat_k| > c_w * rho_a * rho_b."""
    a, b = anchors; ph = abs(p_hat(von_mises(L, kappa), k))
    print(f"\n[5] переход между ветвями, якоря {anchors}, c_w={c_w}, |p_hat_{k}|={ph:.4f}")
    print("     sigma      rho_a     rho_b    порог c_w*rho_a*rho_b    кто выигрывает")
    for s in sigmas:
        ra, rb = abs(TH[a]) / (s * np.sqrt(L)), abs(TH[b]) / (s * np.sqrt(L))
        thr = c_w * ra * rb
        print(f"    {s:6.1f}   {ra:8.4f}  {rb:8.4f}   {thr:18.5f}    "
              f"{'степень 1' if ph > thr else 'степень 3 (бисспектр)'}")
    s_cross = np.sqrt(c_w * abs(TH[a]) * abs(TH[b]) / (ph * L))
    print(f"    равенство при sigma = {s_cross:.2f}")
    return s_cross


def make_figure(TH, kappa=KAPPA, k=K, anchors=ANCHORS, c_w=C_W, eps=EPS,
                fname="first_moment_feasibility.png"):
    import matplotlib.pyplot as plt
    p, pu = von_mises(L, kappa), von_mises(L, 0.0)
    ks = np.arange(L // 2 + 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    ax.plot(ks, [abs(TH[i]) for i in ks], 'o', color='0.5', label=r'$|\hat\theta_k|$')
    ax.vlines(ks - .12, 0, [abs(p_hat(p, i) * TH[i]) for i in ks], color='#1f6fb4', lw=2)
    ax.plot(ks - .12, [abs(p_hat(p, i) * TH[i]) for i in ks], 'o', color='#1f6fb4',
            label='неравномерное $p$')
    ax.vlines(ks + .12, 0, [abs(p_hat(pu, i) * TH[i]) for i in ks], color='#d95f02', lw=2)
    ax.plot(ks + .12, [abs(p_hat(pu, i) * TH[i]) for i in ks], 's', color='#d95f02',
            label='равномерное $p$')
    ax.set_xlabel('частота $k$'); ax.set_ylabel(r'$|\mathbb{E}\hat Y_k|$')
    ax.set_title('что видит первый момент', loc='left'); ax.legend(frameon=False)
    ax = axs[1]
    sg = np.logspace(0, np.log10(20), 60); ph = abs(p_hat(p, k)); a, b = anchors
    n1 = (sg**2 * L + abs(TH[k])**2 * (1 - ph**2)) / (eps**2 * abs(TH[k])**2 * ph**2)
    Mw = abs(TH[k]) * abs(TH[a]) * abs(TH[b])
    n3 = (sg * np.sqrt(L))**6 / (eps**2 * c_w**2 * Mw**2)
    ax.loglog(sg, n1, color='#1f6fb4', lw=2, label=r'степень 1, $p$ известно ($\sigma^2$)')
    ax.loglog(sg, n3, color='#6a3d9a', lw=2, label=r'степень 3, бисспектр ($\sigma^6$)')
    ax.set_xlabel(r'$\sigma$'); ax.set_ylabel(r'$n^*$'); ax.legend(frameon=False)
    ax.set_title('во что обходится каждая ветвь', loc='left')
    fig.tight_layout(); fig.savefig(fname, dpi=200, bbox_inches='tight')
    print(f"\nрисунок сохранён: {fname}")


if __name__ == "__main__":
    TH = signal(L, SEED)
    print(f"сигнал: L={L}, |theta_hat_0..4| = " + " ".join(f"{abs(TH[i]):.3f}" for i in range(5)))
    check1_uniform(TH)
    check2_known_p(TH)
    check3_unknown_p(TH)
    check4_projection()
    check5_crossover(TH)
    if MAKE_FIGURE:
        make_figure(TH)
