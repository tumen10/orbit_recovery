"""Пересчитать данные демонстрации для примера из § 6."""

import json
from pathlib import Path

import numpy as np
from cyclic_shift import run_example


def main():
    theta, group, fit = run_example()
    data = {
        "points": group.apply(theta).tolist(),
        "centers": fit.B.tolist(),
        "x": fit.x_hat.tolist(),
        "error": fit.orbit.distance(theta),
        "z": np.exp(fit.logZ).tolist(),
        "psi": fit.model.psi(fit.x_hat).tolist(),
        "truth": fit.model.psi(theta).tolist(),
    }
    page = Path(__file__).resolve().parents[1] / "demo" / "index.html"
    before, rest = page.read_text(encoding="utf8").split("/*DATA*/")
    after = rest.split("/*END*/", 1)[1]
    page.write_text(before + "/*DATA*/" + json.dumps(data) + "/*END*/" + after, encoding="utf8")


if __name__ == "__main__":
    main()
