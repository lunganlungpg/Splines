"""Splines for noisy data: regression splines, smoothing splines and P-splines."""

import numpy as np
from scipy import linalg

from .basis import (
    bspline_basis,
    clamped_knots,
    continued_basis,
    difference_matrix,
    uniform_knots,
)
from .interpolate import natural_cubic, second_difference_matrices

LAMBDAS = np.logspace(-4, 8, 121)


class RegressionSpline:
    """Least squares on a B-spline basis with few knots placed at quantiles of x."""

    def __init__(self, n_knots=5, degree=3):
        self.n_knots, self.degree = n_knots, degree

    def fit(self, x, y):
        inner = np.quantile(x, np.linspace(0, 1, self.n_knots + 2)[1:-1])
        self.knots = clamped_knots(inner, x.min(), x.max(), self.degree)
        B = bspline_basis(x, self.knots, self.degree)
        self.coef, *_ = np.linalg.lstsq(B, y, rcond=None)
        self.edf = np.linalg.matrix_rank(B)
        self.sigma2 = ((y - B @ self.coef) ** 2).sum() / (len(y) - self.edf)
        self.cov = self.sigma2 * np.linalg.pinv(B.T @ B)
        return self

    def predict(self, new, derivative=0, se=False):
        """Fitted curve or its derivative. Outside the data it is a straight line."""
        B = continued_basis(new, self.knots, self.degree, derivative)
        f = B @ self.coef
        return (f, np.sqrt(np.einsum("ij,jk,ik->i", B, self.cov, B))) if se else f


class PSpline:
    """P-spline of Eilers and Marx: many equally spaced B-splines + difference penalty.

    minimise  sum w (y - B a)^2 + lam * |D a|^2,  D = differences of order `order`.

    lam : a number, 'gcv' or 'reml'.
    """

    def __init__(self, segments=20, degree=3, order=2, lam="reml", limits=None):
        self.segments, self.degree, self.order = segments, degree, order
        self.lam, self.limits = lam, limits

    def _solve(self, lam):
        S = self._BtB + lam * self._P
        # tiny ridge for basis functions without data; must not grow with lam
        ridge = 1e-9 * np.trace(self._BtB) / len(S)
        c = linalg.cho_factor(S + ridge * np.eye(len(S)))
        a = linalg.cho_solve(c, self._Bty)
        rss = self._yy - 2 * a @ self._Bty + a @ self._BtB @ a
        edf = np.trace(linalg.cho_solve(c, self._BtB))
        return a, max(rss, 0.0), edf, c

    def criterion(self, lam, kind):
        """GCV, or -2 x restricted log-likelihood up to a constant."""
        a, rss, edf, c = self._solve(lam)
        if kind == "gcv":
            return self._n * rss / (self._n - edf) ** 2
        r = self._n - self.order
        s2 = (rss + lam * a @ self._P @ a) / r
        logdet = 2 * np.log(np.diag(c[0])).sum()
        return r * np.log(s2) + logdet - len(self._P[0]) * np.log(lam) + self.order * np.log(lam)

    def fit(self, x, y, weights=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        lo, hi = self.limits or (x.min(), x.max())
        self.knots = uniform_knots(lo, hi, self.segments, self.degree)
        B = bspline_basis(x, self.knots, self.degree)
        D = difference_matrix(B.shape[1], self.order)
        self._n, self._P = int((w > 0).sum()), D.T @ D
        self._BtB, self._Bty, self._yy = B.T @ (w[:, None] * B), B.T @ (w * y), (w * y) @ y
        if isinstance(self.lam, str):
            values = [self.criterion(v, self.lam) for v in LAMBDAS]
            self.lam_ = float(LAMBDAS[int(np.argmin(values))])
        else:
            self.lam_ = float(self.lam)
        self.coef, rss, self.edf, c = self._solve(self.lam_)
        self.sigma2 = rss / (self._n - self.edf)
        self.cov = self.sigma2 * linalg.cho_solve(c, np.eye(len(self.coef)))
        return self

    def _widen(self, new):
        """Knots, coefficients and covariance for a range that covers `new`.

        Outside the data only the penalty speaks: the new coefficients continue the
        old ones with zero differences of order `order`. The result is the same as
        fitting with wider `limits`.
        """
        p, h = self.degree, self.knots[1] - self.knots[0]
        lo, hi = self.knots[p], self.knots[-p - 1]
        left = int(max(0, np.ceil((lo - np.min(new)) / h - 1e-9)))
        right = int(max(0, np.ceil((np.max(new) - hi) / h - 1e-9)))
        if left + right == 0:
            return self.knots, self.coef, self.cov
        if left + right > 10 * self.segments:
            raise ValueError(f"asked at {np.min(new):g} to {np.max(new):g}, very far outside the "
                             f"data ({lo:g} to {hi:g}); check the units of x")
        knots = self.knots[0] + h * np.arange(-left, len(self.knots) + right)
        step = -difference_matrix(self.order + 1, self.order)[0]  # last entry is -1
        a = list(self.coef)
        for _ in range(right):
            a.append(float(step[:-1] @ a[-self.order:]) if self.order else 0.0)
        a.reverse()
        for _ in range(left):
            a.append(float(step[:-1] @ a[-self.order:]) if self.order else 0.0)
        a.reverse()
        D = difference_matrix(len(a), self.order)
        S, inner = self.lam_ * D.T @ D, slice(left, left + len(self.coef))
        S[inner, inner] += self._BtB
        S += 1e-9 * np.trace(self._BtB) / len(self.coef) * np.eye(len(a))
        return knots, np.array(a), self.sigma2 * linalg.inv(S)

    def predict(self, new, derivative=0, se=False):
        """Fitted curve or its derivative; `se` adds Bayesian standard errors.

        Outside the data the curve follows its penalty: a straight line for order 2.
        """
        new = np.atleast_1d(np.asarray(new, dtype=float))
        knots, coef, cov = self._widen(new)
        B = bspline_basis(new, knots, self.degree, derivative)
        f = B @ coef
        return (f, np.sqrt(np.einsum("ij,jk,ik->i", B, cov, B))) if se else f


class SmoothingSpline:
    """Natural cubic spline with a knot at every x and penalty lam * integral f''^2."""

    def __init__(self, lam="gcv"):
        self.lam = lam

    def fit(self, x, y):
        o = np.argsort(x)
        self.x, y = np.asarray(x, dtype=float)[o], np.asarray(y, dtype=float)[o]
        if (np.diff(self.x) <= 0).any():
            raise ValueError("x values must be distinct; average replicates first")
        Q, R = second_difference_matrices(self.x)
        d, U = np.linalg.eigh(Q @ np.linalg.solve(R, Q.T))  # smoother = U / (1 + lam d) U'
        d, z, n = np.clip(d, 0, None), U.T @ y, len(y)
        d[:2] = 0.0

        def gcv(lam):
            s = 1 / (1 + lam * d)
            return n * (((1 - s) * z) ** 2).sum() / (n - s.sum()) ** 2

        if self.lam == "gcv":
            scale = np.median(np.diff(self.x)) ** 3
            grid = scale * LAMBDAS
            self.lam_ = float(grid[np.argmin([gcv(v) for v in grid])])
        else:
            self.lam_ = float(self.lam)
        s = 1 / (1 + self.lam_ * d)
        self.values, self.edf = U @ (s * z), s.sum()
        self.sigma2 = ((y - self.values) ** 2).sum() / (n - self.edf)
        return self

    def predict(self, new):
        return natural_cubic(self.x, self.values, new)


def monotone_pspline(x, y, segments=20, lam=1.0, kappa=1e6, n_iter=50, decreasing=False):
    """Increasing cubic P-spline, or a decreasing one.

    A large penalty kappa is put on first differences of the coefficients that
    have the wrong sign, and the fit is repeated until that set no longer changes.
    `lam` may be 'gcv' or 'reml'; it is then chosen without the constraint.

    `edf`, `sigma2` and the standard errors belong to the final fit. They take the
    set of active constraints as known, so they are a little too small.
    """
    base = PSpline(segments=segments, lam=lam).fit(x, y)
    D1 = difference_matrix(len(base.coef), 1) * (-1 if decreasing else 1)
    active = np.zeros(len(D1), dtype=bool)
    for _ in range(n_iter):
        S = base._BtB + base.lam_ * base._P + kappa * D1[active].T @ D1[active]
        base.coef = np.linalg.solve(S, base._Bty)
        new = D1 @ base.coef < 0
        if (new == active).all():
            break
        active = new
    a, inverse = base.coef, np.linalg.inv(S)
    rss = max(base._yy - 2 * a @ base._Bty + a @ base._BtB @ a, 0.0)
    base.edf = float(np.trace(inverse @ base._BtB))
    base.sigma2 = rss / (base._n - base.edf)
    base.cov = base.sigma2 * inverse
    return base
