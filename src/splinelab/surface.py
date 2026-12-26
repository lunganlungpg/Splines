"""Smooth surfaces: tensor-product P-splines and thin-plate splines."""

import numpy as np
from scipy.spatial.distance import cdist

from .basis import continued_basis, difference_matrix, uniform_knots

_GRID = np.logspace(-3, 5, 17)


class TensorPSpline:
    """f(u, v) = sum a_jk B_j(u) B_k(v) with a separate penalty for each direction.

    The two smoothing parameters are chosen by GCV on a grid. Outside the range of
    the data the surface goes on along its tangent in each direction.
    """

    def __init__(self, segments=(8, 8), order=2):
        self.segments, self.order = segments, order

    def _basis(self, u, v):
        Bu, Bv = continued_basis(u, self.knots[0]), continued_basis(v, self.knots[1])
        return (Bu[:, :, None] * Bv[:, None, :]).reshape(len(Bu), -1)

    def fit(self, u, v, z):
        self.knots = [uniform_knots(a.min(), a.max(), s) for a, s in zip((u, v), self.segments)]
        B = self._basis(u, v)
        mu, mv = (len(k) - 4 for k in self.knots)
        Du, Dv = difference_matrix(mu, self.order), difference_matrix(mv, self.order)
        Pu, Pv = np.kron(Du.T @ Du, np.eye(mv)), np.kron(np.eye(mu), Dv.T @ Dv)
        self.mean = z.mean()
        G, r, n = B.T @ B, B.T @ (z - self.mean), len(z)
        ridge, best = 1e-8 * np.eye(len(G)), np.inf
        for lu in _GRID:
            for lv in _GRID:
                S = np.linalg.solve(G + lu * Pu + lv * Pv + ridge, np.column_stack([r, G]))
                edf = np.trace(S[:, 1:])
                gcv = n * ((z - self.mean - B @ S[:, 0]) ** 2).sum() / (n - edf) ** 2
                if gcv < best:
                    best, self.coef, self.edf, self.lam_ = gcv, S[:, 0], edf, (lu, lv)
        return self

    def predict(self, u, v):
        return self.mean + self._basis(u, v) @ self.coef


class ThinPlateSpline:
    """Smooth surface through scattered points; the bending energy is penalised.

    f(p) = b0 + b1 p1 + b2 p2 + sum c_i r_i^2 log r_i, lam = 0 interpolates.
    """

    def __init__(self, lam="gcv"):
        self.lam = lam

    @staticmethod
    def _kernel(P, Q):
        r2 = cdist(P, Q, "sqeuclidean")
        return 0.5 * r2 * np.log(np.where(r2 > 0, r2, 1.0))

    def fit(self, points, z):
        self.points = np.asarray(points, dtype=float)
        n = len(z)
        K, T = self._kernel(self.points, self.points), np.column_stack([np.ones(n), self.points])
        Q, R = np.linalg.qr(T, mode="complete")
        Q2 = Q[:, 3:]
        d, U = np.linalg.eigh(Q2.T @ K @ Q2)
        w = U.T @ Q2.T @ z

        def gcv(lam):
            s = lam / (d + lam)  # residual share of each component
            return n * ((s * w) ** 2).sum() / s.sum() ** 2

        if self.lam == "gcv":
            grid = np.logspace(-6, 4, 101) * d.max()
            self.lam_ = float(grid[np.argmin([gcv(v) for v in grid])])
        else:
            self.lam_ = float(self.lam)
        self.c = Q2 @ (U @ (w / (d + self.lam_)))
        self.edf = n - (self.lam_ / (d + self.lam_)).sum()
        resid = z - K @ self.c - self.lam_ * self.c
        self.b = np.linalg.solve(R[:3], Q[:, :3].T @ resid)
        return self

    def predict(self, points):
        P = np.asarray(points, dtype=float)
        return self.b[0] + P @ self.b[1:] + self._kernel(P, self.points) @ self.c
