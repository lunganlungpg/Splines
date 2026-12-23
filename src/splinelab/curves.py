"""Curves for drawing and design, steered by control points."""

import numpy as np

from .basis import bspline_basis, clamped_knots


def bezier(control, t):
    """Bezier curve by de Casteljau's algorithm: repeated linear interpolation."""
    t = np.asarray(t, dtype=float)[:, None, None]
    P = np.broadcast_to(np.asarray(control, dtype=float), (len(t), *np.shape(control)))
    while P.shape[1] > 1:
        P = (1 - t) * P[:, :-1] + t * P[:, 1:]
    return P[:, 0]


def bspline_curve(control, t, degree=3, knots=None):
    """B-spline curve on t in [0, 1]; touches the first and last control point."""
    return nurbs_curve(control, np.ones(len(control)), t, degree, knots)


def nurbs_curve(control, weights, t, degree=3, knots=None):
    """Rational B-spline curve; a larger weight pulls the curve to its control point."""
    n = len(control)
    if knots is None:
        knots = clamped_knots(np.linspace(0, 1, n - degree + 1)[1:-1], 0, 1, degree)
    B = bspline_basis(t, knots, degree) * np.asarray(weights, dtype=float)
    return B @ np.asarray(control, dtype=float) / B.sum(1, keepdims=True)


def circle(n=200):
    """Unit circle as a quadratic NURBS with nine control points (exact)."""
    s = np.sqrt(0.5)
    P = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]])
    w = np.array([1, s, 1, s, 1, s, 1, s, 1])
    knots = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]) / 4
    return nurbs_curve(P, w, np.linspace(0, 1, n), 2, knots), P
