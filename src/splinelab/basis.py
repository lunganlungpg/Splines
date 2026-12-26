"""B-spline basis functions and the matrices built from them."""

import numpy as np


def uniform_knots(lo, hi, segments, degree=3):
    """Equally spaced knots that cover [lo, hi] and extend `degree` knots beyond it."""
    h = (hi - lo) / segments
    return lo + h * np.arange(-degree, segments + degree + 1)


def clamped_knots(interior, lo, hi, degree=3):
    """Knot vector with the boundary knots repeated degree + 1 times."""
    return np.concatenate([np.full(degree + 1, lo), np.sort(interior), np.full(degree + 1, hi)])


def bspline_basis(x, knots, degree=3, derivative=0):
    """Matrix of B-splines B_j(x), one row per x and one column per basis function.

    Uses the Cox-de Boor recursion: start with indicator functions of the knot
    intervals (degree 0) and blend neighbours to raise the degree by one.
    Outside the range of the base intervals the basis is zero.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    t = np.asarray(knots, dtype=float)
    if derivative > degree:
        return np.zeros((len(x), len(t) - degree - 1))
    if derivative > 0:
        # B'_{j,p} = p { B_{j,p-1} / (t_{j+p} - t_j) - B_{j+1,p-1} / (t_{j+p+1} - t_{j+1}) }
        low = bspline_basis(x, t, degree - 1, derivative - 1)
        width = t[degree:] - t[:-degree]
        scaled = np.divide(low, width, out=np.zeros_like(low), where=width > 0)
        return degree * (scaled[:, :-1] - scaled[:, 1:])

    B = ((x[:, None] >= t[:-1]) & (x[:, None] < t[1:])).astype(float)
    last = np.flatnonzero(t[:-1] < t[1:])[-1]
    B[x == t[-1], last] = 1.0  # close the last interval on the right
    for p in range(1, degree + 1):
        left, right = t[p:-1] - t[:-p - 1], t[p + 1:] - t[1:-p]
        up = np.divide(x[:, None] - t[:-p - 1], left, out=np.zeros((len(x), len(left))),
                       where=left > 0)
        down = np.divide(t[p + 1:] - x[:, None], right, out=np.zeros((len(x), len(right))),
                         where=right > 0)
        B = up * B[:, :-1] + down * B[:, 1:]
    return B


def continued_basis(x, knots, degree=3, derivative=0):
    """As `bspline_basis`, but outside the data the curve goes on along its tangent.

    The base intervals run from knots[degree] to knots[-degree - 1]. The B-splines
    fall to zero beyond them, and a fitted curve would fall to zero with them.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    lo, hi = knots[degree], knots[-degree - 1]
    edge = np.clip(x, lo, hi)
    B = bspline_basis(edge, knots, degree, derivative)
    out = (x < lo) | (x > hi)
    if out.any():
        if derivative == 0:
            slope = bspline_basis(edge[out], knots, degree, 1)
            B[out] += (x - edge)[out, None] * slope
        elif derivative > 1:
            B[out] = 0.0
    return B


def difference_matrix(m, order=2):
    """Matrix D with D a = the differences of the given order of the vector a."""
    return np.diff(np.eye(m), order, axis=0)
