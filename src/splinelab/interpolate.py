"""Piecewise interpolation: curves that pass through every data point."""

import numpy as np


def _points(x, y):
    """The points in order of x. The formulas below need x to increase."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError("x and y must be two equally long rows of at least two numbers")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must not have missing values; leave these points out")
    order = np.argsort(x)
    x, y = x[order], y[order]
    if (np.diff(x) == 0).any():
        raise ValueError("x values must be distinct; average replicates first")
    return x, y


def _locate(x, new):
    return np.clip(np.searchsorted(x, new, side="right") - 1, 0, len(x) - 2)


def linear(x, y, new):
    """Broken line."""
    return np.interp(new, *_points(x, y))


def hermite(x, y, slope, new):
    """Cubic pieces from the values and slopes at the points."""
    i = _locate(x, new)
    h = x[i + 1] - x[i]
    s = (new - x[i]) / h
    return ((1 + 2 * s) * (1 - s) ** 2 * y[i] + s * (1 - s) ** 2 * h * slope[i]
            + s**2 * (3 - 2 * s) * y[i + 1] + s**2 * (s - 1) * h * slope[i + 1])


def catmull_rom(x, y, new):
    """Slope at a point = slope of the line through its two neighbours. C1."""
    x, y = _points(x, y)
    return hermite(x, y, _secant_slopes(x, y), np.asarray(new, dtype=float))


def _secant_slopes(x, y):
    m = np.empty(len(x))
    m[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    m[0], m[-1] = (y[1] - y[0]) / (x[1] - x[0]), (y[-1] - y[-2]) / (x[-1] - x[-2])
    return m


def pchip(x, y, new):
    """Monotone cubic interpolation (Fritsch-Carlson type). C1, no overshoot.

    The slope is a weighted harmonic mean of the neighbouring secants, and zero
    where they change sign.
    """
    x, y = _points(x, y)
    new = np.asarray(new, dtype=float)
    if len(x) == 2:
        return y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (new - x[0])
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    same = d[:-1] * d[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    m[1:-1][same] = ((w1 + w2)[same] / (w1[same] / d[:-1][same] + w2[same] / d[1:][same]))

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        return 3 * d0 if d0 * d1 <= 0 and abs(s) > 3 * abs(d0) else s

    m[0], m[-1] = end(h[0], h[1], d[0], d[1]), end(h[-1], h[-2], d[-1], d[-2])
    return hermite(x, y, m, new)


def second_difference_matrices(x):
    """Q and R of the natural cubic spline: R gamma = Q' f, gamma = f'' at inner knots."""
    n, h = len(x), np.diff(x)
    j = np.arange(n - 2)
    Q, R = np.zeros((n, n - 2)), np.zeros((n - 2, n - 2))
    Q[j, j], Q[j + 1, j], Q[j + 2, j] = 1 / h[:-1], -1 / h[:-1] - 1 / h[1:], 1 / h[1:]
    R[j, j] = (h[:-1] + h[1:]) / 3
    R[j[:-1], j[:-1] + 1] = R[j[:-1] + 1, j[:-1]] = h[1:-1] / 6
    return Q, R


def natural_cubic(x, y, new):
    """C2 cubic interpolation with zero second derivative at both ends; linear outside."""
    x, y = _points(x, y)
    new = np.asarray(new, dtype=float)
    if len(x) == 2:
        return y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (new - x[0])
    Q, R = second_difference_matrices(x)
    g = np.concatenate([[0.0], np.linalg.solve(R, Q.T @ y), [0.0]])
    i, h = _locate(x, new), np.diff(x)
    a, b = (x[i + 1] - new) / h[i], (new - x[i]) / h[i]
    out = a * y[i] + b * y[i + 1] + ((a**3 - a) * g[i] + (b**3 - b) * g[i + 1]) * h[i] ** 2 / 6
    first = (y[1] - y[0]) / h[0] - h[0] * g[1] / 6
    last = (y[-1] - y[-2]) / h[-1] + h[-1] * g[-2] / 6
    out = np.where(new < x[0], y[0] + first * (new - x[0]), out)
    return np.where(new > x[-1], y[-1] + last * (new - x[-1]), out)
