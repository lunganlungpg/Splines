"""Which smoother is closest to the truth? Three curves, two noise levels, 200 data sets each.

Writes results/simulation.csv. Methods whose tuning is automatic use only the data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from splinelab import PSpline, RegressionSpline, SmoothingSpline

SEED, N, N_SIM = 13173, 100, 200
CURVES = {
    "smooth": lambda x: np.sin(2 * np.pi * x),
    "growth": lambda x: 2 / (1 + np.exp(-14 * (x - 0.45))) - 1,
    "varying": lambda x: 4.2 * np.sqrt(x * (1 - x)) * np.sin(2.1 * np.pi / (x + 0.15)) / 2,
}
NOISE = {"low": 0.1, "high": 0.4}


def polynomial(degree):
    return lambda x, y, new: np.polynomial.Polynomial.fit(x, y, degree)(new)


METHODS = {
    "polynomial, degree 3": polynomial(3),
    "polynomial, degree 10": polynomial(10),
    "regression spline, 3 knots": lambda x, y, g: RegressionSpline(3).fit(x, y).predict(g),
    "regression spline, 10 knots": lambda x, y, g: RegressionSpline(10).fit(x, y).predict(g),
    "regression spline, 30 knots": lambda x, y, g: RegressionSpline(30).fit(x, y).predict(g),
    "smoothing spline, GCV": lambda x, y, g: SmoothingSpline().fit(x, y).predict(g),
    "P-spline, 30 segments, GCV": lambda x, y, g: PSpline(30, lam="gcv").fit(x, y).predict(g),
    "P-spline, 30 segments, REML": lambda x, y, g: PSpline(30, lam="reml").fit(x, y).predict(g),
}


def main():
    rng, rows = np.random.default_rng(SEED), []
    for curve, f in CURVES.items():
        for level, sd in NOISE.items():
            mse = {m: [] for m in METHODS}
            cover = []
            for _ in range(N_SIM):
                x = np.sort(rng.uniform(0, 1, N))
                y = f(x) + sd * rng.standard_normal(N)
                for m, fit in METHODS.items():
                    mse[m].append(np.mean((fit(x, y, x) - f(x)) ** 2))
                p, se = PSpline(30).fit(x, y).predict(x, se=True)
                cover.append(np.mean(np.abs(p - f(x)) <= 1.96 * se))
            for m, v in mse.items():
                v = np.sqrt(v)
                rows.append({"curve": curve, "noise": level, "method": m, "rmse": v.mean(),
                             "se": v.std(ddof=1) / np.sqrt(N_SIM),
                             "coverage": np.mean(cover) if m.endswith("REML") else np.nan})
    out = pd.DataFrame(rows)
    path = Path(__file__).resolve().parents[1] / "results/simulation.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    print(out.assign(c=out.curve + "/" + out.noise).pivot(index="method", columns="c",
                                                          values="rmse").round(3).to_string())
    print(out.dropna()[["curve", "noise", "coverage"]].to_string())


if __name__ == "__main__":
    main()
