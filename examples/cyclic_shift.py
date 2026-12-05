"""Раздел 6. Девять фиксированных окон, один этап подгонки с равными весами."""

import numpy as np

from orbit_windows import cyclic_shifts, recover, simulate

CENTERS = np.array([
    [2, 0, 0, 0], [1.2, 1.6, .1, .2], [-.2, 2.6, .6, .4],
    [.1, .7, 2.4, .5], [.3, -.2, .9, 2.7], [.9, .4, -.4, .5],
    [-.5, .7, 1.5, .2], [.8, .4, 1.1, -.4], [.1, 1.1, .7, 1.8],
])


def run_example():
    theta = np.array([3., 1., 0., 0.])
    group = cyclic_shifts(4)
    Y = simulate(theta, group, sigma=.5, n=2000, rng=0)   # выборка § 6
    fit = recover(Y, group, sigma=.5, centers=CENTERS, s=1., rng=7)
    return theta, group, fit


def main():
    theta, group, fit = run_example()
    print("Точки орбиты:\n", group.mats @ theta)
    print("Представитель:", fit.x_hat.round(5))
    print(f"Ошибка по орбите: {fit.orbit.distance(theta):.6f}")
    print("  Окно      выборка       модель       истина")
    for j, row in enumerate(zip(np.exp(fit.logZ), fit.model.psi(fit.x_hat), fit.model.psi(theta)), 1):
        print(f"{j:6d}", *(f"{v:12.6f}" for v in row))


if __name__ == "__main__":
    main()
