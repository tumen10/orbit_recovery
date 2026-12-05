
import json
from pathlib import Path

import numpy as np
from cyclic_shift import CENTERS

from orbit_windows import cyclic_shifts, recover, simulate


def main():
    group = cyclic_shifts(4)
    theta = np.array([3., 1., 0., 0.])
    rows = []
    for n in (200, 2000, 10000):
        for sigma in (.25, .5, 1., 1.5):
            y = simulate(theta, group, sigma, n, rng=42)
            fit = recover(y, group, sigma, centers=CENTERS, s=1., rng=7)
            rows.append(dict(n=n, sigma=sigma, x=fit.x_hat.tolist(), error=fit.orbit.distance(theta),
                             z=np.exp(fit.logZ).tolist(), psi=fit.model.psi(fit.x_hat).tolist(),
                             truth=fit.model.psi(theta).tolist(), status=fit.status))
    path = Path(__file__).resolve().parents[1] / "demo" / "index.html"
    before, rest = path.read_text(encoding="utf8").split("/*DATA*/")
    after = rest.split("/*END*/")[1]
    data = dict(points=(group.mats @ theta).tolist(), centers=CENTERS.tolist(), rows=rows)
    path.write_text(before + "/*DATA*/" + json.dumps(data) + "/*END*/" + after, encoding="utf8")


if __name__ == "__main__":
    main()
