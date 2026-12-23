"""Draw all figures: python scripts/make_figures.py [name ...]. Output: figures/*.svg, *.png."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import splinelab as sl
from splinelab.curves import circle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GREY = "#191919", "#666666", "#a3a3a3"
DIV = LinearSegmentedColormap.from_list("div", ["#a8430f", "#f47230", "#efefef", "#257de0",
                                                "#0e3d7e"])
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
    "svg.hashsalt": "splines", "figure.constrained_layout.use": True,
    "savefig.facecolor": "white"})
FIGURES = {}


def figure(func):
    FIGURES[func.__name__] = func
    return func


def points(ax, x, y, **kw):
    ax.plot(x, y, "o", **{"color": INK, "ms": 4, "mec": "white", "mew": 0.5, **kw})


def letter(axes):
    for a, ax in zip("abcdefgh", np.ravel(axes)):
        ax.set_title(f"({a}) {ax.get_title(loc='left')}", loc="left")


def growth_data():
    """Simulated canopy cover (%) of one plot, 45 dates."""
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(10, 130, 45))
    truth = 90 / (1 + np.exp(-0.09 * (x - 58))) - 0.012 * np.clip(x - 95, 0, None) ** 2
    return x, truth + 3.5 * rng.standard_normal(45)


@figure
def why_splines():
    def f(x):
        return 1 / (1 + 25 * x**2)
    x, g = np.linspace(-1, 1, 11), np.linspace(-1, 1, 400)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    axes[0].plot(g, np.polynomial.Polynomial.fit(x, f(x), 10)(g), color=ORANGE,
                 label="polynomial of degree 10")
    axes[1].plot(g, sl.natural_cubic(x, f(x), g), color=BLUE, label="natural cubic spline")
    for ax, t in zip(axes, ["One polynomial for all points", "A cubic between each two points"]):
        ax.plot(g, f(g), color=GREY, ls="--", lw=1.4, label="true curve")
        points(ax, x, f(x))
        ax.set(title=t, xlabel="x")
        ax.legend(loc="upper center")
    axes[0].set(ylabel="y", ylim=(-0.5, 2))
    letter(axes)
    return fig


@figure
def continuity():
    x, y, g = np.arange(6.0), np.array([0, 1.6, 0.9, 2.4, 2.0, 0.6]), np.linspace(0, 5, 1001)
    fig, axes = plt.subplots(3, 3, figsize=(10, 5.6), sharex=True)
    curves = [("Linear spline", sl.linear, "s0"), ("Catmull-Rom cubic", sl.catmull_rom, "s1"),
              ("Natural cubic spline", sl.natural_cubic, "s2")]
    for j, (name, f, _) in enumerate(curves):
        v = f(x, y, g)
        for i in range(3):
            d = v if i == 0 else np.diff(f(x, y, g), i) / (g[1] - g[0]) ** i
            d = np.where(np.abs(d) < 1e-6, 0.0, d)
            gx = g[: len(d)]
            seg = np.minimum((gx + 1e-9).astype(int), 4)
            for s in range(5):
                keep = seg == s
                if i:  # drop differences that straddle a knot
                    keep &= gx < s + 1 - i * (g[1] - g[0]) + 1e-9
                axes[i, j].plot(gx[keep], d[keep], color=[BLUE, ORANGE][s % 2])
            for k in x[1:-1]:
                axes[i, j].axvline(k, color=GREY, lw=0.8, ls=":")
        points(axes[0, j], x, y)
        axes[0, j].set_title(name)
        axes[2, j].set_xlabel("x (knots dotted)")
    for ax, t in zip(axes[:, 0], ["curve", "slope", "second derivative"]):
        ax.set_ylabel(t)
    letter(axes[0])
    return fig


@figure
def bspline_basis():
    fig, axes = plt.subplots(2, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    g = np.linspace(0, 6, 1201)[:-1]
    for ax, p, n in zip(axes.flat, range(4), ["constant", "linear", "quadratic", "cubic"]):
        B = sl.bspline_basis(g, sl.uniform_knots(0, 6, 6, p), p)
        for b in B.T:
            ax.plot(g, np.where(b > 0, b, np.nan), color=GREY, lw=1.1)
        k = p // 2 + 2
        ax.plot(g, np.where(B[:, k] > 0, B[:, k], np.nan), color=BLUE, lw=2.6)
        ax.fill_between(g, B[:, k], color=BLUE, alpha=0.12, lw=0)
        ax.plot(g, B.sum(1), color=ORANGE, lw=1.3, ls="--")
        ax.set_title(f"Degree {p} ({n}): each B-spline spans {p + 1} "
                     f"interval{'s' if p else ''}")
    for ax in axes[1]:
        ax.set_xlabel("x (knots at the integers); dashed: sum of all B-splines")
    letter(axes)
    return fig


@figure
def building_a_curve():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(0, 10, 50))
    y = 3 + 1.5 * np.sin(x) + 0.35 * rng.standard_normal(50)
    g = np.linspace(0, 10, 500)
    t = sl.uniform_knots(0, 10, 7)
    a = np.linalg.lstsq(sl.bspline_basis(x, t), y, rcond=None)[0]
    B = sl.bspline_basis(g, t)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    axes[0].plot(g, B, color=GREY, lw=1.3)
    axes[0].set(title="Ten cubic B-splines", xlabel="x", ylabel="y")
    for b in (B * a).T:
        axes[1].plot(g, np.where(b != 0, b, np.nan), color=GREY, lw=1.3)
    axes[1].plot(g, B @ a, color=BLUE, lw=2.6, label="sum = fitted spline")
    centre = (t[1:-3] + t[2:-2] + t[3:-1]) / 3
    axes[1].plot(centre, a, "D", color=ORANGE, ms=5, label="coefficients")
    points(axes[1], x, y, label="data")
    axes[1].set(title="Scaled by their coefficients and added", xlabel="x", xlim=(-0.3, 10.3))
    axes[1].legend(loc="lower left", ncols=3, columnspacing=1)
    axes[1].set_ylim(-0.9, 5.6)
    letter(axes)
    return fig


@figure
def interpolation():
    x = np.array([0, 1, 2, 3, 4, 5, 6, 7.5, 9.0])
    y = np.array([0, 0, 0.1, 0.2, 3.0, 3.2, 3.2, 3.3, 3.3])
    g = np.linspace(0, 9, 700)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3), sharey=True)
    for ax, (n, f) in zip(axes, [("Linear", sl.linear), ("Natural cubic", sl.natural_cubic),
                                 ("Catmull-Rom", sl.catmull_rom), ("PCHIP (monotone)", sl.pchip)]):
        v = f(x, y, g)
        ax.plot(g, v, color=BLUE)
        over = (v < y.min() - 1e-9) | (v > y.max() + 1e-9) | (np.gradient(v, g) < -0.02)
        ax.plot(g, np.where(over, v, np.nan), color=ORANGE, lw=3)
        points(ax, x, y)
        ax.set(title=n, xlabel="x")
    axes[0].set_ylabel("y")
    axes[1].annotate("orange: rises or dips\nnot in the data", (4.55, 3.42),
                     (4.4, 1.3), color=INK, fontsize=8.5,
                     arrowprops={"arrowstyle": "-", "color": MUTED})
    letter(axes)
    return fig


@figure
def knots_or_penalty():
    x, y = growth_data()
    g = np.linspace(x.min(), x.max(), 500)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    for ax, k in zip(axes[0], (1, 6, 25)):
        m = sl.RegressionSpline(k).fit(x, y)
        ax.plot(g, m.predict(g), color=ORANGE)
        ax.set_title(f"Regression spline, {k} knot{'s' if k > 1 else ''}")
        for q in m.knots[4:-4]:
            ax.plot([q, q], [-14, -10], color=MUTED, lw=1)
    for ax, lam in zip(axes[1], (1e5, None, 1e-3)):
        m = sl.PSpline(25, lam=lam or "reml").fit(x, y)
        ax.plot(g, m.predict(g), color=BLUE)
        v = f"{m.lam_:.3g}" if m.lam_ < 1e4 else r"$10^5$"
        ax.set_title(f"P-spline, $\\lambda$ = {v}{' (REML)' if lam is None else ''}, "
                     f"ED = {m.edf:.1f}")
        ax.set_xlabel("days after sowing")
    for ax in axes.flat:
        points(ax, x, y)
        ax.set_ylim(-15, 108)
    for ax in axes[:, 0]:
        ax.set_ylabel("canopy cover (%)")
    letter(axes)
    return fig


@figure
def choosing_lambda():
    x, y = growth_data()
    lam = np.logspace(-3, 6, 91)
    base = sl.PSpline(25).fit(x, y)
    gcv = np.array([base.criterion(v, "gcv") for v in lam])
    reml = np.array([base.criterion(v, "reml") for v in lam])
    edf = [base._solve(v)[2] for v in lam]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    panels = [(axes[1], gcv, ORANGE, "GCV"), (axes[2], reml, BLUE, "-2 log REML (+ const.)")]
    for ax, v, c, n in panels:
        ax.semilogx(lam, v, color=c)
        i = v.argmin()
        ax.plot(lam[i], v[i], "o", color=c, ms=8)
        ax.annotate(f"$\\lambda$ = {lam[i]:.3g}, ED = {edf[i]:.1f}",
                    (0.5 if n == "GCV" else 0.72, 0.3),
                    xycoords="axes fraction", ha="center", fontsize=8.5)
        ax.set(title=n, ylim=(v.min() - 0.05 * np.ptp(v[lam < 1e4]),
                              v.min() + 0.9 * np.ptp(v[lam < 1e4])))
    axes[0].semilogx(lam, edf, color=INK)
    axes[0].set(title="Effective dimension", ylim=(0, 30))
    for ax in axes:
        ax.set_xlabel(r"$\lambda$")
    letter(axes)
    return fig


@figure
def penalty_order():
    rng = np.random.default_rng(4)
    x = np.concatenate([np.linspace(0, 4, 25), np.linspace(6.5, 10, 20)])
    y = np.sin(0.9 * x) + 0.25 * x + 0.18 * rng.standard_normal(45)
    g = np.linspace(-1.5, 11.5, 600)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for d, c in zip((1, 2, 3), (AQUA, BLUE, ORANGE)):
        for ax, lam in zip(axes, ("reml", 1e9)):
            m = sl.PSpline(30, order=d, lam=lam, limits=(-1.5, 11.5)).fit(x, y)
            ax.plot(g, m.predict(g), color=c, label=f"order {d}")
    for ax, t in zip(axes, [r"$\lambda$ by REML: gap and ends follow the penalty",
                            r"$\lambda$ very large: polynomial of degree $d-1$"]):
        points(ax, x, y)
        ax.axvspan(4.05, 6.45, color="#f1f1f1", lw=0, zorder=0)
        ax.set(title=t, xlabel="x", ylim=(-0.8, 4.2))
        ax.legend(title="penalty", loc="upper left")
    axes[0].set_ylabel("y")
    letter(axes)
    return fig


@figure
def growth_rate():
    x, y = growth_data()
    g = np.linspace(x.min(), x.max(), 400)
    m = sl.PSpline(25, order=3).fit(x, y)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, d, n in zip(axes, (0, 1), ("canopy cover (%)", "growth rate (% per day)")):
        f, se = m.predict(g, derivative=d, se=True)
        ax.fill_between(g, f - 1.96 * se, f + 1.96 * se, color=BLUE, alpha=0.16, lw=0,
                        label="95 % pointwise band")
        ax.plot(g, f, color=BLUE, label="P-spline")
        ax.set(xlabel="days after sowing", ylabel=n)
    points(axes[0], x, y, label="simulated data")
    rate = m.predict(g, derivative=1)
    i = rate.argmax()
    axes[1].plot(g[i], rate[i], "o", color=ORANGE, ms=8)
    axes[1].annotate(f"fastest growth: day {g[i]:.0f}", (g[i], rate[i]), (12, 4),
                     textcoords="offset points", fontsize=8.5)
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[0].set_title("Fitted curve")
    axes[1].set_title("Its derivative, from the same coefficients")
    axes[0].legend(loc="lower right")
    letter(axes)
    return fig


@figure
def field_trend():
    rng = np.random.default_rng(11)
    r, c = (v.ravel().astype(float) for v in np.mgrid[0:14, 0:20])
    trend = 0.9 * np.sin(r / 5) + 1.3 * np.exp(-((r - 9) ** 2 + (c - 14) ** 2) / 22) - 0.05 * c
    trend -= trend.mean()
    y = trend + 0.45 * rng.standard_normal(len(r))
    ps = sl.TensorPSpline((8, 10)).fit(r, c, y)
    tp = sl.ThinPlateSpline().fit(np.column_stack([r, c]), y)
    maps = [("Plot yields", y), ("Tensor P-spline", ps.predict(r, c)),
            ("Thin-plate spline", tp.predict(np.column_stack([r, c]))), ("True trend", trend)]
    lim = np.abs(y).max()
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
    for ax, (n, z) in zip(axes, maps):
        im = ax.imshow(z.reshape(14, 20), cmap=DIV, vmin=-lim, vmax=lim)
        ax.set(title=n, xticks=[], yticks=[])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if n not in ("True trend",):
            ax.set_xlabel(f"RMSE = {np.sqrt(np.mean((z - trend) ** 2)):.2f}")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("yield deviation", fontsize=8)
    letter(axes)
    return fig


@figure
def shape_constraint():
    rng = np.random.default_rng(21)
    x = np.linspace(0, 200, 30)
    y = 2.5 + 3 * (1 - np.exp(-x / 55)) + 0.32 * rng.standard_normal(30)
    g = np.linspace(0, 200, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot(g, sl.PSpline(20, lam=0.3).fit(x, y).predict(g), color=ORANGE,
            label="P-spline, weak penalty")
    ax.plot(g, sl.monotone_pspline(x, y, 20, lam=0.3).predict(g), color=BLUE,
            label="same, required to increase")
    points(ax, x, y, label="simulated yields")
    ax.set(xlabel="nitrogen (kg/ha)", ylabel="yield (t/ha)")
    ax.legend(loc="lower right")
    return fig


@figure
def design_curves():
    t = np.linspace(0, 1, 400)
    P = np.array([[0, 0], [0.5, 2.2], [2, 2.6], [3, 0.4], [4.5, 0.2], [5, 2.4]])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    Q = P.copy()
    Q[1] = [0.2, 3.4]
    for ax, f, n in [(axes[0], sl.bezier, "Bezier: one point moves all"),
                     (axes[1], sl.bspline_curve, "B-spline: the change stays local")]:
        a, b = f(P, t), f(Q, t)
        ax.plot(*P.T, "o--", color=GREY, lw=1, ms=5)
        ax.plot(*Q[:3].T, ":", color=ORANGE, lw=1)
        ax.plot(*Q[1], "o", color=ORANGE, ms=7)
        ax.plot(*b.T, color=ORANGE, lw=1.6)
        ax.plot(*a.T, color=BLUE)
        ax.set_title(n)
        ax.set_ylim(-0.3, 3.7)
    ring, C = circle()
    axes[2].plot(*C.T, "o--", color=GREY, lw=1, ms=5)
    axes[2].plot(*ring.T, color=BLUE)
    axes[2].set(title="NURBS: an exact circle", aspect="equal")
    letter(axes)
    return fig


@figure
def simulation():
    t = pd.read_csv(ROOT / "results/simulation.csv")
    methods = list(t.method.unique())
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4), sharey=True)
    for j, c in enumerate(t.curve.unique()):
        for i, n in enumerate(t.noise.unique()):
            ax, d = axes[i, j], t[(t.curve == c) & (t.noise == n)].set_index("method")
            y = np.arange(len(methods))[::-1]
            col = [GREY] * 2 + [ORANGE] * 3 + [AQUA] + [BLUE] * 2
            v = d.loc[methods, "rmse"].to_numpy()
            ax.barh(y, v, color=col, height=0.62)
            for yi, vi in zip(y, v):
                ax.text(vi, yi, f" {vi:.3f}", va="center", fontsize=7.5, color=MUTED)
            ax.set_yticks(y, methods, color=INK)
            ax.set_xlim(0, v.max() * 1.2)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{c.capitalize()} curve, {n} noise")
            if i:
                ax.set_xlabel("RMSE against the true curve")
    letter(axes)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)
        print(name)
